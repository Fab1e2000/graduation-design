# -*- coding: utf-8 -*-
"""Windows后台批量执行3D相位：动态并发、逐作业导出、硬截止、断点续跑。

仅由Windows PowerShell Start-Process脱离SSH启动。
每个作业独立目录，完成后立即检查STA/ODB/DAT并导出CSV。
"""
import argparse
import csv
import json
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
                  exported=False, error='', finished_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
    if not completed(sta) or not odb.is_file():
        status['error'] = 'analysis_not_completed_or_odb_missing'
        return status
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
        status['exported'] = csv_path.is_file()
        if not status['exported']:
            status['error'] = 'export_failed'
    except Exception as exc:
        status['error'] = repr(exc)
    return status


def write_status(status_path, rows):
    fields = ['job_name', 'case', 'phase_deg', 'exit_code', 'completed',
              'mesh_warning_count', 'exported', 'error', 'finished_at']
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
    parser.add_argument('--deadline', default='2026-12-15T17:30:00+08:00')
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

    def finish_one(item, process=None, launch_error=''):
        work = root / item['work_subdir']
        code = process.poll() if process is not None else -1
        if launch_error:
            row = dict(job_name=item['job_name'], case=item['case'], phase_deg=item['phase_deg'],
                       exit_code=-1, completed=False, mesh_warning_count=0, exported=False,
                       error=launch_error, finished_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
        else:
            row = export_job(item, root, result_dir)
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
                if not (work / (item['job_name'] + '.inp')).is_file():
                    finish_one(item, process, 'input_build_failed')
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
            if completed(work / (item['job_name'] + '.sta')) and (result_dir / (item['job_name'] + '.csv')).is_file():
                finish_one(item, None)
                continue
            work.mkdir(parents=True, exist_ok=True)
            if (work / (item['job_name'] + '.inp')).is_file():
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
            pending.clear()
        if running:
            time.sleep(2.0)
    write_status(status_path, statuses)
    summary = dict(total_manifest=len(items), finished=len(statuses),
                   exported=sum(bool(r['exported']) for r in statuses),
                   mesh_warnings=sum(int(r['mesh_warning_count']) for r in statuses),
                   elapsed_seconds=time.time()-start,
                   stopped_at_deadline=bool(pending),
                   finished_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
    (root / 'run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('[FINISH] ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
