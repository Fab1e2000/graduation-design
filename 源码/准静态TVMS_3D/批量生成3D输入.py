# -*- coding: utf-8 -*-
"""从单个基准CAE旋转实例生成全部相位INP，不重复几何与网格。

基准CAE的精细扇区随齿轮一起转动，因此始终覆盖当前啮合区。
"""
import csv
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from caeModules import *
from abaqus import mdb
from abaqusConstants import *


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
        work = Path(args.root) / item['work_subdir']
        work.mkdir(parents=True, exist_ok=True)
        job_name = item['job_name']
        inp = work / (job_name + '.inp')
        if inp.is_file():
            print('[SKIP] ' + job_name, flush=True)
            continue
        phase = float(item['phase_deg'])
        delta = math.radians(phase - base_phase)
        openMdb(args.base_cae)
        model = mdb.models[base_meta['model_name']]
        assembly = model.rootAssembly
        assembly.rotate(instanceList=('Gear_29-1',), axisPoint=(0.0, 0.0, 0.0),
                        axisDirection=(0.0, 0.0, 1.0), angle=delta)
        assembly.rotate(instanceList=('Gear_95-1',), axisPoint=(93.0, 0.0, 0.0),
                        axisDirection=(0.0, 0.0, 1.0), angle=-(29.0 / 95.0) * delta)
        for name in list(mdb.jobs.keys()):
            del mdb.jobs[name]
        job = mdb.Job(name=job_name, model=model.name, type=ANALYSIS,
                      description='S1 3D reused mesh phase %.8f deg' % phase,
                      numCpus=args.cpus, numDomains=args.cpus, multiprocessingMode=DEFAULT)
        os.chdir(str(work))
        job.writeInput(consistencyChecking=OFF)
        meta = dict(base_meta)
        meta.update(job_name=job_name, phase_deg=phase, phase_rad=math.radians(phase),
                    base_cae=args.base_cae, base_phase_deg=base_phase,
                    instance_rotation_29_rad=delta, instance_rotation_95_rad=-(29.0 / 95.0) * delta,
                    mesh_reused=True, load_step_timePeriod=0.5, cpus=args.cpus, input_path=str(inp))
        (work / (job_name + '_meta.json')).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
        print('[INPUT] %s phase=%.8f' % (job_name, phase), flush=True)
        mdb.close()


# Abaqus noGUI 入口统一执行；本脚本不作为可导入库。
main()
