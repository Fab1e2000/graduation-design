# -*- coding: utf-8 -*-
"""
批量生成第一级健康齿轮逐相位准静态 TVMS 输入文件。

在 Abaqus/CAE 2024 中运行：
  abaqus cae noGUI=批量构建准静态相位.py
"""
import csv
import importlib.util
import json
import math
import os

SCRIPT_DIR = os.environ['TVMS_SCRIPT_DIR']
PHASE_SCRIPT = os.path.join(SCRIPT_DIR, '构建准静态啮合刚度_逐相位.py')
spec = importlib.util.spec_from_file_location('tvms_phase_builder', PHASE_SCRIPT)
phase_builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase_builder)

WORKDIR = os.environ.get('TVMS_BATCH_WORKDIR', r'D:\Dev\abaSimu\abaSimulation\tvms_s1_030')
TOOTH_SIZE = float(os.environ.get('TVMS_BATCH_TOOTH_SIZE_MM', '0.30'))
ROOT_SIZE = float(os.environ.get('TVMS_BATCH_ROOT_SIZE_MM', '0.40'))
BODY_SIZE = float(os.environ.get('TVMS_BATCH_BODY_SIZE_MM', '2.75'))
FRICTION = float(os.environ.get('TVMS_BATCH_FRICTION', '0.0'))
CPUS = int(os.environ.get('TVMS_BATCH_CPUS', '4'))
PHASE_START = float(os.environ.get('TVMS_BATCH_PHASE_START_DEG', '0.0'))
PHASE_END = float(os.environ.get('TVMS_BATCH_PHASE_END_DEG', str(360.0 / 29.0 * 1.1)))
PHASE_COUNT = int(os.environ.get('TVMS_BATCH_PHASE_COUNT', '67'))
ROTATION_RANGE = float(os.environ.get('TVMS_BATCH_ROTATION_RANGE_RAD', '0.01'))
OUTPUT_INTERVALS = int(os.environ.get('TVMS_BATCH_OUTPUT_INTERVALS', '21'))
SKIP_EXISTING = os.environ.get('TVMS_BATCH_SKIP_EXISTING', '0') == '1'

if not os.path.isdir(WORKDIR):
    os.makedirs(WORKDIR)

manifest = []
for index in range(PHASE_COUNT):
    if PHASE_COUNT == 1:
        phase_deg = PHASE_START
    else:
        phase_deg = PHASE_START + (PHASE_END - PHASE_START) * index / (PHASE_COUNT - 1)

    job_name = 'TVMS_S1_%03dmm_P%03d' % (int(round(TOOTH_SIZE * 1000.0)), index)
    inp_path = os.path.join(WORKDIR, job_name + '.inp')
    if SKIP_EXISTING and os.path.isfile(inp_path):
        print('[SKIP] %s' % job_name)
        continue

    phase_builder.MODE = 'tvms_disp'
    phase_builder.PHASE_DEG = phase_deg
    phase_builder.JOB_NAME = job_name
    phase_builder.WORKDIR = WORKDIR
    phase_builder.TOOTH_SIZE = TOOTH_SIZE
    phase_builder.ROOT_SIZE = ROOT_SIZE
    phase_builder.BODY_SIZE = BODY_SIZE
    phase_builder.FRICTION = FRICTION
    phase_builder.NUM_CPUS = CPUS
    phase_builder.ROTATION_RANGE = ROTATION_RANGE
    phase_builder.OUTPUT_INTERVALS = OUTPUT_INTERVALS

    phase_builder.build_phase_model()
    manifest.append({
        'index': index,
        'phase_deg': phase_deg,
        'phase_rad': math.radians(phase_deg),
        'job_name': job_name,
        'input_path': inp_path,
        'odb_path': os.path.join(WORKDIR, job_name + '.odb'),
        'tooth_size_mm': TOOTH_SIZE,
        'root_size_mm': ROOT_SIZE,
        'body_size_mm': BODY_SIZE,
        'friction': FRICTION,
        'cpus': CPUS,
        'rotation_range_rad': ROTATION_RANGE,
        'output_intervals': OUTPUT_INTERVALS,
    })
    if index % 5 == 0 or index == PHASE_COUNT - 1:
        print('[BUILD] %d/%d phase=%.6f deg job=%s' % (
            index + 1, PHASE_COUNT, phase_deg, job_name
        ))

manifest_path = os.path.join(WORKDIR, 'phase_manifest.csv')
with open(manifest_path, 'w', encoding='utf-8-sig', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(manifest[0].keys()))
    writer.writeheader()
    writer.writerows(manifest)
with open(manifest_path + '.json', 'w', encoding='utf-8') as handle:
    json.dump(manifest, handle, ensure_ascii=False, indent=2)
print('[DONE_BATCH_BUILD] count=%d manifest=%s' % (len(manifest), manifest_path))
