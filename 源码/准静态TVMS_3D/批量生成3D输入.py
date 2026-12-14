# -*- coding: utf-8 -*-
"""从单个基准CAE旋转实例生成全部相位INP，不重复几何与网格。

基准CAE的精细扇区随齿轮一起转动，因此始终覆盖当前啮合区。
"""
import csv
import json
import math
import os
import sys
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from caeModules import *
from abaqus import mdb
from abaqusConstants import *

SCRIPT_DIR = os.environ.get('TVMS3D_SCRIPT_DIR')
if not SCRIPT_DIR:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(globals()['__file__'])) if '__file__' in globals() else os.getcwd()


def main():
    args = SimpleNamespace(base_cae=os.environ.get('TVMS3D_BASE_CAE'),
                           base_meta=os.environ.get('TVMS3D_BASE_META'),
                           manifest=os.environ.get('TVMS3D_MANIFEST'),
                           root=os.environ.get('TVMS3D_BATCH_ROOT'),
                           cpus=int(os.environ.get('TVMS3D_CPUS', '4')))
    if not all((args.base_cae, args.base_meta, args.manifest, args.root)):
        raise SystemExit("Missing base CAE/meta/manifest/root; set TVMS3D_BASE_CAE/META/MANIFEST/BATCH_ROOT")
    base_meta = json.loads(Path(args.base_meta).read_text(encoding='utf-8-sig'))
    base_phase = float(base_meta['phase_deg'])
    with open(args.manifest, encoding='utf-8-sig', newline='') as handle:
        items = sorted(csv.DictReader(handle), key=lambda r: int(r['index']))
    for item in items:
        if base_meta['case'] != item['case']:
            raise ValueError('基准CAE工况与manifest不符: %s vs %s' % (base_meta['case'], item['case']))
        for key, default in (('tooth_size_mm', 0.10), ('root_size_mm', 0.18), ('body_size_mm', 2.80)):
            if abs(float(base_meta[key]) - float(item.get(key, default))) > 1e-9:
                raise ValueError('基准CAE网格参数与manifest不符: ' + key)
        work = Path(args.root) / item['work_subdir']
        work.mkdir(parents=True, exist_ok=True)
        job_name = item['job_name']
        inp = work / (job_name + '.inp')
        phase = float(item['phase_deg'])
        delta = math.radians(phase - base_phase)
        if inp.is_file():
            meta_path = work / (job_name + '_meta.json')
            if not meta_path.is_file():
                raise ValueError('已有INP缺少身份元数据，拒绝静默复用: ' + str(inp))
            old_meta = json.loads(meta_path.read_text(encoding='utf-8-sig'))
            if (old_meta['job_name'] != job_name or old_meta['case'] != item['case'] or
                    abs(float(old_meta['phase_deg']) - phase) > 1e-8 or
                    'instance_rotation_29_deg' not in old_meta or
                    abs(float(old_meta['instance_rotation_29_deg']) - math.degrees(delta)) > 1e-8):
                raise ValueError('已有INP身份不匹配，拒绝静默复用: ' + str(inp))
            print('[SKIP] ' + job_name, flush=True)
            continue
        openMdb(args.base_cae)
        model = mdb.models[base_meta['model_name']]
        model.steps['Load'].setValues(timePeriod=0.125)
        for request in model.historyOutputRequests.values():
            request.setValues(timeMarks=OFF)
        amplitude_key = next(k for k in model.amplitudes.keys() if k.upper() == 'AMP-INPUT')
        model.amplitudes[amplitude_key].setValues(data=((0.0, 0.0), (0.125, 1.0)))
        assembly = model.rootAssembly
        assembly.rotate(instanceList=('Gear_29-1',), axisPoint=(0.0, 0.0, 0.0),
                        axisDirection=(0.0, 0.0, 1.0), angle=math.degrees(delta))
        assembly.rotate(instanceList=('Gear_95-1',), axisPoint=(93.0, 0.0, 0.0),
                        axisDirection=(0.0, 0.0, 1.0), angle=-math.degrees((29.0 / 95.0) * delta))
        for name in list(mdb.jobs.keys()):
            del mdb.jobs[name]
        job = mdb.Job(name=job_name, model=model.name, type=ANALYSIS,
                      description='S1 3D reused mesh phase %.8f deg' % phase,
                      numCpus=args.cpus, numDomains=args.cpus, multiprocessingMode=DEFAULT)
        os.chdir(str(work))
        job.writeInput(consistencyChecking=OFF)
        repair = base_meta.get('mesh_repair', {})
        if repair.get('type') == 'known_crack_column':
            repair_script = Path(SCRIPT_DIR) / '修复3D网格连接.py'
            spec = importlib.util.spec_from_file_location('tvms3d_mesh_repair', repair_script)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.apply_known_repair(inp, repair['element_labels'], repair['node_order'], repair['node_updates'])
        meta = dict(base_meta)
        meta.update(job_name=job_name, phase_deg=phase, phase_rad=math.radians(phase),
                    base_cae=args.base_cae, base_phase_deg=base_phase,
                    instance_rotation_29_rad=delta, instance_rotation_95_rad=-(29.0 / 95.0) * delta,
                    instance_rotation_29_deg=math.degrees(delta),
                    instance_rotation_95_deg=-math.degrees((29.0 / 95.0) * delta),
                    mesh_reused=True, load_step_timePeriod=0.125, cpus=args.cpus, input_path=str(inp),
                    mesh_repair_applied=bool(repair.get('type') == 'known_crack_column'))
        (work / (job_name + '_meta.json')).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
        print('[INPUT] %s phase=%.8f' % (job_name, phase), flush=True)
        mdb.close()


# Abaqus noGUI 入口统一执行；本脚本不作为可导入库。
main()
