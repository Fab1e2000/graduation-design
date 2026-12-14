# -*- coding: utf-8 -*-
"""Windows后台批量执行3D相位：动态并发、逐作业导出、硬截止、断点续跑。

仅由Windows PowerShell Start-Process脱离SSH启动。
每个作业独立目录，完成后立即检查STA/ODB/DAT并导出CSV。
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

ABAQUS = r'C:\SIMULIA\Commands\abaqus.bat'
CMD = os.environ.get('COMSPEC', r'C:\Windows\System32\cmd.exe')


def completed(sta):
    if not sta.is_file():
        return False
    text = sta.read_text(encoding='utf-8', errors='ignore').upper()
    return 'THE ANALYSIS HAS COMPLETED SUCCESSFULLY' in text or 'THE ANALYSIS HAS BEEN COMPLETED' in text


def mesh_warnings(dat):
    if not dat.is_file():
        return []
    text = dat.read_text(encoding='utf-8', errors='ignore').lower()
    patterns = [r'zero volume', r'negative jacobian', r'nonpositive volume',
                r'elements with zero volume', r'elements with negative jacobian']
    hits = []
    for pat in patterns:
        for match in re.finditer(pat, text):
            hits.append(text[max(0, match.start()-100):match.end()+140].replace('\n', ' '))
    return hits


def export_job(item, root, result_dir):
    work = root / item['work_subdir']
    job = item['job_name']
    odb, dat, sta = work / (job + '.odb'), work / (job + '.dat'), work / (job + '.sta')
    csv_path = result_dir / (job + '.csv')
    status = dict(job_name=job, case=item['case'], phase_deg=item['phase_deg'],
                   exit_code='', completed=completed(sta), mesh_warning_count=len(mesh_warnings(dat)),
                   dat_present=dat.is_file(),
                   exported=False, error='', finished_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
    if not completed(sta) or not odb.is_file():
        status['error'] = 'analysis_not_completed_or_odb_missing'
        return status
    if not dat.is_file():
        status['error'] = 'dat_missing'
        return status
    if status['mesh_warning_count']:
        status['error'] = 'zero_or_negative_mesh_warning'
        return status
    if csv_path.is_file():
        try:
            with csv_path.open(encoding='utf-8-sig', newline='') as handle:
                rows = list(csv.DictReader(handle))
            row = rows[0]
            valid = (len(rows) == 1 and abs(float(row['phase_deg']) - float(item['phase_deg'])) < 1e-8 and
                     all(str(row[k]).lower() == 'true' for k in ('valid', 'converged', 'reached_target_torque')) and
                     math.isfinite(float(row['km_N_m'])) and float(row['km_N_m']) > 0 and
                     math.isfinite(float(row['ste_rad'])) and float(row['ste_rad']) > 0)
            status['exported'] = valid
            if valid:
                return status
            status['error'] = 'existing_csv_invalid'
        except Exception as exc:
            status['error'] = 'existing_csv_invalid: ' + repr(exc)
    if csv_path.is_file():
        status['exported'] = True
        return status
    env = os.environ.copy()
    env['TVMS3D_TOOTH_SIZE_MM'] = item.get('tooth_size_mm', '0.10')
    env['TVMS3D_ANALYSIS_COMPLETED'] = '1'
    cmd = [CMD, '/d', '/c', ABAQUS, 'python', str(Path(__file__).with_name('导出准静态3D.py')),
           str(odb), str(csv_path), item['phase_deg']]
    log = result_dir / (job + '.export.log')
    try:
        with log.open('w', encoding='utf-8') as handle:
            proc = subprocess.run(cmd, cwd=str(work), env=env, stdout=handle,
                                  stderr=subprocess.STDOUT, timeout=600)
        status['exit_code'] = proc.returncode
        status['exported'] = proc.returncode == 0 and csv_path.is_file()
        if status['exported']:
            with csv_path.open(encoding='utf-8-sig', newline='') as handle:
                rows = list(csv.DictReader(handle))
            row = rows[0]
            status['exported'] = (len(rows) == 1 and
                abs(float(row['phase_deg']) - float(item['phase_deg'])) < 1e-8 and
                all(str(row[k]).lower() == 'true' for k in ('valid', 'converged', 'reached_target_torque')) and
                math.isfinite(float(row['km_N_m'])) and float(row['km_N_m']) > 0 and
                math.isfinite(float(row['ste_rad'])) and float(row['ste_rad']) > 0)
            if not status['exported']:
                status['error'] = 'exported_csv_invalid'
        if not status['exported']:
            status['error'] = 'export_failed'
    except Exception as exc:
        status['error'] = repr(exc)
    return status


def write_status(status_path, rows):
    fields = ['job_name', 'case', 'phase_deg', 'exit_code', 'completed',
              'mesh_warning_count', 'dat_present', 'exported', 'error', 'finished_at']
    tmp = status_path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(status_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--parallel', type=int, default=2)
    parser.add_argument('--cpus', type=int, default=4)
    parser.add_argument('--deadline', default='2099-12-31T23:59:00+08:00')
    parser.add_argument('--max-wall-seconds', type=float, default=0)
    args = parser.parse_args()
    root = Path(args.root)
    log_handle = (root / 'runner.log').open('a', encoding='utf-8', buffering=1)
    sys.stdout = log_handle
    sys.stderr = log_handle
    result_dir = root / 'results'
    result_dir.mkdir(parents=True, exist_ok=True)
    status_path = root / 'run_status.csv'
    with open(args.manifest, encoding='utf-8-sig', newline='') as handle:
        items = sorted(csv.DictReader(handle), key=lambda r: int(r['index']))
    from datetime import datetime
    deadline = datetime.fromisoformat(args.deadline).timestamp()
    start = time.time()
    if args.max_wall_seconds > 0:
        deadline = min(deadline, start + args.max_wall_seconds)
    statuses, running = [], {}
    pending = list(items)
    cutoff_hit = False

    def finish_one(item, process=None, launch_error=''):
        work = root / item['work_subdir']
        code = process.poll() if process is not None else -1
        if launch_error:
            row = dict(job_name=item['job_name'], case=item['case'], phase_deg=item['phase_deg'],
                       exit_code=-1, completed=False, mesh_warning_count=0, exported=False,
                       error=launch_error, finished_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
        else:
            row = export_job(item, root, result_dir)
            if row['exit_code'] == '':
                row['exit_code'] = code
        statuses.append(row)
        write_status(status_path, statuses)
        print('[DONE] %s code=%s exported=%s error=%s' %
              (item['job_name'], row['exit_code'], row['exported'], row['error']), flush=True)

    print('[START] jobs=%d parallel=%d cpus=%d deadline=%s' %
          (len(items), args.parallel, args.cpus, time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(deadline))), flush=True)
    while pending or running:
        now = time.time()
        for job_name, (item, process, stage) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            if stage == 'build':
                work = root / item['work_subdir']
                build_log = work / 'build.log'
                if (code != 0 or not (work / (item['job_name'] + '.inp')).is_file() or
                        not build_log.is_file() or '[TVMS3D_BUILD_OK]' not in build_log.read_text(
                            encoding='utf-8', errors='ignore')):
                    finish_one(item, process, 'input_build_failed')
                    del running[job_name]
                    continue
                if time.time() >= deadline:
                    finish_one(item, process, 'deadline_before_analysis')
                    del running[job_name]
                    continue
                job_log = (work / 'analysis.log').open('w', encoding='utf-8')
                analysis = subprocess.Popen([CMD, '/d', '/c', ABAQUS, 'job=' + item['job_name'], 'interactive',
                                             'cpus=' + str(args.cpus)], cwd=str(work), env=os.environ.copy(),
                                            stdout=job_log, stderr=subprocess.STDOUT,
                                            creationflags=subprocess.CREATE_NO_WINDOW)
                job_log.close()
                running[job_name] = (item, analysis, 'analysis')
                print('[SOLVE] %s pid=%s' % (item['job_name'], analysis.pid), flush=True)
            else:
                finish_one(item, process)
                del running[job_name]
        while pending and len(running) < args.parallel and time.time() < deadline:
            item = pending.pop(0)
            work = root / item['work_subdir']
            if completed(work / (item['job_name'] + '.sta')):
                finish_one(item, None)
                continue
            work.mkdir(parents=True, exist_ok=True)
            if (work / (item['job_name'] + '.inp')).is_file():
                meta_path = work / (item['job_name'] + '_meta.json')
                try:
                    meta = json.loads(meta_path.read_text(encoding='utf-8-sig'))
                    if (meta['job_name'] != item['job_name'] or meta['case'] != item['case'] or
                            abs(float(meta['phase_deg']) - float(item['phase_deg'])) > 1e-8 or
                            abs(float(meta['tooth_size_mm']) - float(item.get('tooth_size_mm', 0.10))) > 1e-9):
                        raise ValueError('input metadata identity mismatch')
                except Exception as exc:
                    finish_one(item, None, 'input_meta_invalid: ' + repr(exc))
                    continue
                job_log = (work / 'analysis.log').open('w', encoding='utf-8')
                analysis = subprocess.Popen([CMD, '/d', '/c', ABAQUS, 'job=' + item['job_name'],
                                             'interactive', 'cpus=' + str(args.cpus)],
                                            cwd=str(work), env=os.environ.copy(), stdout=job_log,
                                            stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
                job_log.close()
                running[item['job_name']] = (item, analysis, 'analysis')
                print('[SOLVE-EXISTING] %s pid=%s' % (item['job_name'], analysis.pid), flush=True)
                continue
            env = os.environ.copy()
            env.update(TVMS3D_SCRIPT_DIR=item['script_dir'], TVMS3D_WORKDIR=str(work),
                       TVMS3D_CASE=item['case'], TVMS3D_PHASE_DEG=item['phase_deg'],
                       TVMS3D_JOB_NAME=item['job_name'], TVMS3D_CPUS=str(args.cpus),
                       TVMS3D_TOOTH_SIZE_MM=item.get('tooth_size_mm', '0.10'),
                       TVMS3D_ROOT_SIZE_MM=item.get('root_size_mm', '0.18'),
                       TVMS3D_BODY_SIZE_MM=item.get('body_size_mm', '2.80'),
                       TVMS3D_CRACK_SIZE_MM=item.get('crack_size_mm', '0.045'))
            build_log = work / 'build.log'
            try:
                handle = build_log.open('w', encoding='utf-8')
                process = subprocess.Popen([CMD, '/d', '/c', ABAQUS, 'cae', 'noGUI=' + item['builder']],
                                           cwd=str(work), env=env, stdout=handle,
                                           stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
                handle.close()
                running[item['job_name']] = (item, process, 'build')
                print('[BUILD] %s pid=%s phase=%s' % (item['job_name'], process.pid, item['phase_deg']), flush=True)
            except Exception as exc:
                finish_one(item, None, repr(exc))
        if pending and time.time() >= deadline:
            print('[DEADLINE] stop launching; pending=%d running=%d' % (len(pending), len(running)), flush=True)
            cutoff_hit = True
            pending.clear()
        if running:
            time.sleep(2.0)
    write_status(status_path, statuses)
    summary = dict(total_manifest=len(items), finished=len(statuses),
                   exported=sum(bool(r['exported']) for r in statuses),
                   mesh_warnings=sum(int(r['mesh_warning_count']) for r in statuses),
                   elapsed_seconds=time.time()-start,
                   stopped_at_deadline=cutoff_hit,
                   finished_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
    summary['complete'] = (len(statuses) == len(items) and
                           sum(bool(r['exported']) for r in statuses) == len(items) and
                           all(not r['error'] for r in statuses) and not cutoff_hit)
    summary['missing_jobs'] = [item['job_name'] for item in items
                               if item['job_name'] not in {r['job_name'] for r in statuses if r['exported']}]
    (root / 'run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('[FINISH] ' + json.dumps(summary), flush=True)
    if not summary['complete']:
        raise SystemExit(2)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
