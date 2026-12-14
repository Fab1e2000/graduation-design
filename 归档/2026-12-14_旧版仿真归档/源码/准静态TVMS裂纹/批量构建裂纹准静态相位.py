# -*- coding: utf-8 -*-
"""批量生成大齿轮 15 号齿根裂纹逐相位输入；保留可追溯 manifest。
Abaqus/CAE 2024: abaqus cae noGUI=批量构建裂纹准静态相位.py
相位 0 为裂纹齿中心对准连心线；默认 199 点，±1.65 小齿轮齿距。
"""
import csv
import importlib.util
import json
import math
import os

SCRIPT_DIR = os.environ.get('TVMS_SCRIPT_DIR')
if not SCRIPT_DIR:
    # Abaqus noGUI 执行入口不保证定义 __file__，延迟求值避免 NameError。
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PHASE_SCRIPT = os.path.join(SCRIPT_DIR, '构建裂纹准静态啮合刚度_逐相位.py')
spec = importlib.util.spec_from_file_location('tvms_crack_phase_builder', PHASE_SCRIPT)
phase_builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase_builder)

WORKDIR = os.environ.get('TVMS_BATCH_WORKDIR', r'D:\Dev\abaSimu\abaSimulation\tvms_s1_crack_t15_020')
TOOTH_SIZE = float(os.environ.get('TVMS_BATCH_TOOTH_SIZE_MM', '0.20'))
ROOT_SIZE = float(os.environ.get('TVMS_BATCH_ROOT_SIZE_MM', '0.30'))
BODY_SIZE = float(os.environ.get('TVMS_BATCH_BODY_SIZE_MM', '2.75'))
CRACK_DEPTH = float(os.environ.get('TVMS_CRACK_DEPTH_FRACTION', '0.50'))
CRACK_ANGLE = float(os.environ.get('TVMS_CRACK_ANGLE_DEG', '45'))
CRACK_WIDTH = float(os.environ.get('TVMS_CRACK_WIDTH_MM', '0.20'))
CPUS = int(os.environ.get('TVMS_BATCH_CPUS', '4'))
PITCH1_DEG = 360.0 / phase_builder.Z1
PHASE_START = float(os.environ.get('TVMS_BATCH_PHASE_START_DEG', str(-1.65 * PITCH1_DEG)))
PHASE_END = float(os.environ.get('TVMS_BATCH_PHASE_END_DEG', str(1.65 * PITCH1_DEG)))
PHASE_COUNT = int(os.environ.get('TVMS_BATCH_PHASE_COUNT', '199'))
ROTATION_RANGE = float(os.environ.get('TVMS_BATCH_ROTATION_RANGE_RAD', '0.001'))
OUTPUT_INTERVALS = int(os.environ.get('TVMS_BATCH_OUTPUT_INTERVALS', '41'))
SKIP_EXISTING = os.environ.get('TVMS_BATCH_SKIP_EXISTING', '0') == '1'
INDEX_START = int(os.environ.get('TVMS_BATCH_INDEX_START', '0'))
TOTAL_COUNT = int(os.environ.get('TVMS_BATCH_TOTAL_COUNT', str(PHASE_COUNT)))
LOCAL_COUNT = int(os.environ.get('TVMS_BATCH_LOCAL_COUNT', str(TOTAL_COUNT - INDEX_START)))

os.makedirs(WORKDIR, exist_ok=True)
manifest_path = os.path.join(WORKDIR, 'phase_manifest.csv')
manifest = []
# 续跑时保留已完成相位的 manifest，避免 SKIP_EXISTING 破坏追踪链。
old_json = os.path.join(WORKDIR, 'phase_manifest.csv.json')
if SKIP_EXISTING and os.path.isfile(old_json):
    with open(old_json, encoding='utf-8') as handle:
        manifest = json.load(handle)

explicit_phases = os.environ.get('TVMS_BATCH_PHASES_DEG', '').strip()
phase_values = ([float(v) for v in explicit_phases.split(';') if v.strip()]
                if explicit_phases else None)
count = len(phase_values) if phase_values is not None else LOCAL_COUNT
seen = {row.get('index') for row in manifest}
for local_index in range(count):
    index = INDEX_START + local_index
    phase_deg = (phase_values[local_index] if phase_values is not None else
                 PHASE_START if TOTAL_COUNT == 1 else
                 PHASE_START + (PHASE_END - PHASE_START) * index / (TOTAL_COUNT - 1))
    job_name = 'TVMS_S1_Crack_T15_020mm_P%03d' % index
    inp_path = os.path.join(WORKDIR, job_name + '.inp')
    if SKIP_EXISTING and (os.path.isfile(inp_path) or index in seen):
        print('[SKIP] %s' % job_name)
        continue
    phase_builder.MODE = 'tvms_disp'
    phase_builder.PHASE_DEG = phase_deg
    phase_builder.JOB_NAME = job_name
    phase_builder.WORKDIR = WORKDIR
    phase_builder.TOOTH_SIZE = TOOTH_SIZE
    phase_builder.ROOT_SIZE = ROOT_SIZE
    phase_builder.BODY_SIZE = BODY_SIZE
    phase_builder.FRICTION = float(os.environ.get('TVMS_BATCH_FRICTION', '0.0'))
    phase_builder.NUM_CPUS = CPUS
    phase_builder.ROTATION_RANGE = ROTATION_RANGE
    phase_builder.OUTPUT_INTERVALS = OUTPUT_INTERVALS
    # build_phase_model 从环境读取参数，因此同步覆盖批处理参数。
    os.environ.update({
        'TVMS_CRACK_DEPTH_FRACTION': str(CRACK_DEPTH),
        'TVMS_CRACK_ANGLE_DEG': str(CRACK_ANGLE),
        'TVMS_CRACK_WIDTH_MM': str(CRACK_WIDTH),
        'TVMS_CRACK_TIP_RADIUS_MM': os.environ.get('TVMS_CRACK_TIP_RADIUS_MM', '0.05'),
        'TVMS_CRACK_MESH_SIZE_MM': os.environ.get('TVMS_CRACK_MESH_SIZE_MM', '0.05'),
        'TVMS_N_FLANK': os.environ.get('TVMS_N_FLANK', '20'),
    })
    phase_builder.build_phase_model()
    crack_geometry = phase_builder.base._crack.crack_slot_geometry(
        Z=phase_builder.Z2, angle_offset=0.0,
        config={'depth_fraction': CRACK_DEPTH, 'angle_deg': CRACK_ANGLE, 'width_mm': CRACK_WIDTH})
    manifest.append({
        'index': index, 'phase_deg': phase_deg, 'phase_rad': math.radians(phase_deg),
        'phase_convention': 'crack_tooth_center_at_mesh_line_phase_zero',
        'phase_old_health_periodic_deg': (phase_deg + 0.5 * PITCH1_DEG) % PITCH1_DEG,
        'crack_tooth_idx': phase_builder.CRACK_TOOTH_IDX,
        'crack_side': 'ccw_left_flank', 'crack_gear': 'Gear_95',
        'crack_depth_fraction': CRACK_DEPTH,
        'crack_depth_definition': 'slot_axis_length_over_root_chord_thickness',
        'crack_root_thickness_mm': crack_geometry['info']['root_thickness_chord_mm'],
        'crack_slot_length_mm': crack_geometry['info']['slot_axis_length_mm'],
        'crack_angle_deg': CRACK_ANGLE, 'crack_width_mm': CRACK_WIDTH,
        'crack_through_width_2d': True,
        'job_name': job_name, 'input_path': inp_path,
        'odb_path': os.path.join(WORKDIR, job_name + '.odb'),
        'tooth_size_mm': TOOTH_SIZE, 'root_size_mm': ROOT_SIZE,
        'body_size_mm': BODY_SIZE,
        'crack_tip_radius_mm': float(os.environ.get('TVMS_CRACK_TIP_RADIUS_MM', '0.05')),
        'crack_tip_mesh_size_mm': float(os.environ.get('TVMS_CRACK_MESH_SIZE_MM', '0.05')),
        'friction': phase_builder.FRICTION, 'cpus': CPUS,
        'rotation_range_rad': ROTATION_RANGE, 'output_intervals': OUTPUT_INTERVALS,
        'load_torque_Nmm': phase_builder.LOAD_TORQUE,
        'core_window_start_deg': -1.5 * PITCH1_DEG,
        'core_window_end_deg': 1.5 * PITCH1_DEG,
        'scan_window_start_deg': PHASE_START, 'scan_window_end_deg': PHASE_END,
        'margin_definition': '0.15_pinion_pitch_each_side_beyond_core_window',
        'margin_deg_each_side': 0.15 * PITCH1_DEG,
    })
    if index % 5 == 0 or local_index == count - 1:
        print('[BUILD] %d/%d phase=%.6f job=%s' % (index + 1, count, phase_deg, job_name))

manifest.sort(key=lambda row: int(row['index']))
if not manifest:
    print('[DONE_BATCH_BUILD] count=0; 没有新输入，保留现有 manifest')
    raise SystemExit(0)
with open(manifest_path, 'w', encoding='utf-8-sig', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(manifest[0].keys()))
    writer.writeheader()
    writer.writerows(manifest)
with open(old_json, 'w', encoding='utf-8') as handle:
    json.dump(manifest, handle, ensure_ascii=False, indent=2)
print('[DONE_BATCH_BUILD] count=%d manifest=%s' % (len(manifest), manifest_path))
