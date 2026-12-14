# -*- coding: utf-8 -*-
"""批量生成第一级大齿轮 15 号缺齿的逐相位准静态 TVMS 输入文件。

在 Abaqus/CAE 2024 中运行：abaqus cae noGUI=批量构建缺齿准静态相位.py
相位零点为缺齿槽中心对准啮合连线；范围用小齿轮角度表示。
"""
import csv
import importlib.util
import json
import math
import os

SCRIPT_DIR = os.environ['TVMS_SCRIPT_DIR']
PHASE_SCRIPT = os.path.join(SCRIPT_DIR, '构建缺齿准静态啮合刚度_逐相位.py')
spec = importlib.util.spec_from_file_location('tvms_missing_phase_builder', PHASE_SCRIPT)
phase_builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase_builder)

WORKDIR = os.environ.get('TVMS_BATCH_WORKDIR', r'D:\Dev\abaSimu\abaSimulation\tvms_s1_missing_t15_020')
TOOTH_SIZE = float(os.environ.get('TVMS_BATCH_TOOTH_SIZE_MM', '0.20'))
ROOT_SIZE = float(os.environ.get('TVMS_BATCH_ROOT_SIZE_MM', '0.30'))
BODY_SIZE = float(os.environ.get('TVMS_BATCH_BODY_SIZE_MM', '2.75'))
FRICTION = float(os.environ.get('TVMS_BATCH_FRICTION', '0.0'))
CPUS = int(os.environ.get('TVMS_BATCH_CPUS', '4'))
MISSING_TOOTH_IDX = int(os.environ.get('TVMS_MISSING_TOOTH_IDX', '15'))
Z1, Z2 = phase_builder.Z1, phase_builder.Z2
PITCH1_DEG = 360.0 / Z1
# 核心 ±2.5 个大齿轮齿距；两端再各留 5% 小齿轮齿距余量。
PHASE_START = float(os.environ.get('TVMS_BATCH_PHASE_START_DEG', str(-2.75 * PITCH1_DEG)))
PHASE_END = float(os.environ.get('TVMS_BATCH_PHASE_END_DEG', str(2.75 * PITCH1_DEG)))
PHASE_COUNT = int(os.environ.get('TVMS_BATCH_PHASE_COUNT', '331'))
ROTATION_RANGE = float(os.environ.get('TVMS_BATCH_ROTATION_RANGE_RAD', '0.001'))
OUTPUT_INTERVALS = int(os.environ.get('TVMS_BATCH_OUTPUT_INTERVALS', '41'))
SKIP_EXISTING = os.environ.get('TVMS_BATCH_SKIP_EXISTING', '0') == '1'
INDEX_START = int(os.environ.get('TVMS_BATCH_INDEX_START', '0'))
TOTAL_COUNT = int(os.environ.get('TVMS_BATCH_TOTAL_COUNT', str(PHASE_COUNT)))
LOCAL_COUNT = int(os.environ.get('TVMS_BATCH_LOCAL_COUNT', str(TOTAL_COUNT - INDEX_START)))

if not os.path.isdir(WORKDIR):
    os.makedirs(WORKDIR)

manifest = []
explicit_phases = os.environ.get('TVMS_BATCH_PHASES_DEG', '').strip()
phase_values = ([float(v) for v in explicit_phases.split(';') if v.strip()]
                if explicit_phases else None)
if phase_values is not None:
    PHASE_COUNT = len(phase_values)
else:
    PHASE_COUNT = LOCAL_COUNT
for local_index in range(PHASE_COUNT):
    index = INDEX_START + local_index
    if phase_values is not None:
        phase_deg = phase_values[local_index]
    else:
        phase_deg = (PHASE_START if TOTAL_COUNT == 1 else
                     PHASE_START + (PHASE_END - PHASE_START) * index / (TOTAL_COUNT - 1))
    job_name = 'TVMS_Missing_T%02d_%03dmm_P%03d' % (
        MISSING_TOOTH_IDX, int(round(TOOTH_SIZE * 1000.0)), index)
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
    phase_builder.MISSING_TOOTH_IDX = MISSING_TOOTH_IDX
    phase_builder.build_phase_model()
    manifest.append({
        'index': index,
        'phase_deg': phase_deg,
        'phase_rad': math.radians(phase_deg),
        'phase_convention': 'missing_slot_center_at_mesh_line_phase_zero',
        'phase_old_same_tooth_deg': phase_deg + 15.5 * PITCH1_DEG,
        'phase_old_health_periodic_deg': (phase_deg + 0.5 * PITCH1_DEG) % PITCH1_DEG,
        'missing_tooth_idx': MISSING_TOOTH_IDX,
        'missing_gear': 'Gear_95',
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
        'load_torque_Nmm': phase_builder.LOAD_TORQUE,
        'core_window_start_deg': -2.5 * PITCH1_DEG,
        'core_window_end_deg': 2.5 * PITCH1_DEG,
        'margin_definition': 'each_side_5pct_of_core_width',
        'margin_deg_each_side': 0.25 * PITCH1_DEG,
    })
    if index % 5 == 0 or index == PHASE_COUNT - 1:
        print('[BUILD] %d/%d phase=%.6f deg job=%s' % (index + 1, PHASE_COUNT, phase_deg, job_name))

manifest_path = os.path.join(WORKDIR, 'phase_manifest.csv')
with open(manifest_path, 'w', encoding='utf-8-sig', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(manifest[0].keys()))
    writer.writeheader()
    writer.writerows(manifest)
with open(manifest_path + '.json', 'w', encoding='utf-8') as handle:
    json.dump(manifest, handle, ensure_ascii=False, indent=2)
print('[DONE_BATCH_BUILD] count=%d manifest=%s' % (len(manifest), manifest_path))
