# -*- coding: utf-8 -*-
"""
第一级裂纹（大齿轮 15 号齿根贯穿直槽）逐相位准静态 TVMS/STE 建模脚本。
相位零点：裂纹槽中心位于两齿轮连心线上，小齿轮相位为 0°。
窗口按小齿轮角度记录；大齿轮裂纹编号由 TVMS_CRACK_TOOTH_IDX 指定。

每个相位单独建立模型、单独划分网格、单独求解，避免连续旋转时
接触区网格错位和接触状态切换造成的收敛问题。

环境变量：
- TVMS_MODE            tvms 或 ste，默认 tvms
- TVMS_PHASE_DEG       当前相位，单位度，默认 0
- TVMS_JOB_NAME        作业名
- TVMS_WORKDIR         Windows 工作目录
- TVMS_TOOTH_SIZE_MM   齿面网格尺寸
- TVMS_ROOT_SIZE_MM    齿根网格尺寸
- TVMS_BODY_SIZE_MM    本体网格尺寸
- TVMS_FRICTION        摩擦系数，默认 0.08
- TVMS_CPUS            线程数，默认 16
"""
import json
import math
import os
import sys

from caeModules import *
import mesh
from part import EdgeArray
from abaqus import mdb
from abaqusConstants import *

import importlib.util

SCRIPT_DIR = os.environ.get('TVMS_SCRIPT_DIR', os.path.dirname(os.path.abspath(__file__)))
BASE_PATH = os.path.join(SCRIPT_DIR, '构建裂纹准静态齿轮几何.py')
spec = importlib.util.spec_from_file_location('tvms_base', BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


MODE = os.environ.get('TVMS_MODE', 'tvms').lower()
PHASE_DEG = float(os.environ.get('TVMS_PHASE_DEG', '0.0'))
JOB_NAME = os.environ.get('TVMS_JOB_NAME', 'TVMS_Phase_%s_%06.2f' % (MODE, PHASE_DEG)).replace('.', 'p')
WORKDIR = os.environ.get('TVMS_WORKDIR', r'D:\Dev\abaSimu\abaSimulation\tvms_s1_crack_t15_phase')
TOOTH_SIZE = float(os.environ.get('TVMS_TOOTH_SIZE_MM', '0.20'))
ROOT_SIZE = float(os.environ.get('TVMS_ROOT_SIZE_MM', '0.30'))
BODY_SIZE = float(os.environ.get('TVMS_BODY_SIZE_MM', '2.75'))
FRICTION = float(os.environ.get('TVMS_FRICTION', '0.0'))
NUM_CPUS = int(os.environ.get('TVMS_CPUS', '4'))
ROTATION_RANGE = float(os.environ.get('TVMS_ROTATION_RANGE_RAD', '0.001'))
OUTPUT_INTERVALS = int(os.environ.get('TVMS_OUTPUT_INTERVALS', '41'))
CONTACT_METHOD = os.environ.get('TVMS_CONTACT_METHOD', 'hard').lower()
CONTACT_STIFFNESS = float(os.environ.get('TVMS_CONTACT_STIFFNESS', '0'))
CONTACT_INTERACTION = os.environ.get('TVMS_CONTACT_INTERACTION', 'general').lower()

Z1 = base.Z1
Z2 = base.Z2
MODULE_M = base.MODULE_M
GEAR_WIDTH = base.GEAR_WIDTH
BORE_RADIUS = base.BORE_RADIUS
CENTER_DIST = base.CENTER_DIST
LOAD_TORQUE = base.LOAD_TORQUE
PRELOAD_ANGLE = -1.0e-5
TOOTH_PITCH_DEG = 360.0 / Z1
CRACK_TOOTH_IDX = int(os.environ.get('TVMS_CRACK_TOOTH_IDX', '15'))
if CRACK_TOOTH_IDX < 0 or CRACK_TOOTH_IDX >= Z2:
    raise ValueError('裂纹编号必须位于大齿轮 0..%d' % (Z2 - 1))


def build_phase_model():
    if not os.path.isdir(WORKDIR):
        os.makedirs(WORKDIR)
    os.chdir(WORKDIR)

    for job_name in list(mdb.jobs.keys()):
        del mdb.jobs[job_name]
    for model_name in list(mdb.models.keys()):
        if model_name.startswith('Model-TVMS-Phase'):
            del mdb.models[model_name]

    phase_tag = ('%06.2f' % PHASE_DEG).replace('.', 'p')
    model = mdb.Model(name='Model-TVMS-Phase-%s-%s' % (MODE, phase_tag))

    material = model.Material(name='S45C')
    material.Density(table=((7.85e-9,),))
    material.Elastic(table=((206000.0, 0.3),))
    model.HomogeneousSolidSection(
        name='Sec_Gear_15mm', material='S45C', thickness=GEAR_WIDTH
    )

    # 两齿轮按传动比同步转动，接触点沿齿面移动，扫描真实啮合相位。
    phase_rad = math.radians(PHASE_DEG)
    # 相位 0：15 号裂纹齿中心对准左侧啮合连线（绝对角 pi）。
    # 15号齿中心过连心线：offset2 使 15*2pi/Z2+offset2=pi。
    # 健康基准姿态含 +pi/Z2 的半齿距；两轮同时平移半齿距，
    # 使裂纹槽中心对准啮合线，并保持小齿轮齿与槽的啮合关系。
    offset1 = phase_rad + math.pi / Z1
    offset2 = (math.pi - CRACK_TOOTH_IDX * 2.0 * math.pi / Z2
               - (Z1 / Z2) * phase_rad)

    base.TOOTH_SIZE = TOOTH_SIZE
    base.ROOT_SIZE = ROOT_SIZE
    base.BODY_SIZE = BODY_SIZE
    base.CRACK_TIP_RADIUS = float(os.environ.get('TVMS_CRACK_TIP_RADIUS_MM', '0.05'))
    base.CRACK_MESH_SIZE = float(os.environ.get('TVMS_CRACK_MESH_SIZE_MM', str(base.CRACK_TIP_RADIUS)))
    base.N_FLANK = int(os.environ.get('TVMS_N_FLANK', '20'))
    crack_config = {
        'tooth_idx': CRACK_TOOTH_IDX,
        'depth_fraction': float(os.environ.get('TVMS_CRACK_DEPTH_FRACTION', '0.50')),
        'angle_deg': float(os.environ.get('TVMS_CRACK_ANGLE_DEG', '45')),
        'width_mm': float(os.environ.get('TVMS_CRACK_WIDTH_MM', '0.20')),
        'tip_radius_mm': float(os.environ.get('TVMS_CRACK_TIP_RADIUS_MM', '0.05')),
        'side': 'ccw_left_flank',
    }

    part29, info29 = base.create_and_mesh_gear(
        model, 'Gear_29', Z=Z1, angle_offset=offset1,
        tooth_size=TOOTH_SIZE, root_size=ROOT_SIZE, body_size=BODY_SIZE
    )
    part95, info95 = base.create_and_mesh_gear(
        model, 'Gear_95', Z=Z2, angle_offset=offset2,
        tooth_size=TOOTH_SIZE, root_size=ROOT_SIZE, body_size=BODY_SIZE,
        crack_config=crack_config
    )

    assembly = model.rootAssembly
    assembly.DatumCsysByDefault(CARTESIAN)
    inst29 = assembly.Instance(name='Gear_29-1', part=part29, dependent=ON)
    inst95 = assembly.Instance(name='Gear_95-1', part=part95, dependent=ON)
    assembly.translate(instanceList=('Gear_95-1',), vector=(CENTER_DIST, 0.0, 0.0))

    rp1_feat = assembly.ReferencePoint(point=(0.0, 0.0, 0.0))
    rp2_feat = assembly.ReferencePoint(point=(CENTER_DIST, 0.0, 0.0))
    rp1 = assembly.referencePoints[rp1_feat.id]
    rp2 = assembly.referencePoints[rp2_feat.id]
    set_rp1 = assembly.Set(referencePoints=(rp1,), name='Set_RP1')
    set_rp2 = assembly.Set(referencePoints=(rp2,), name='Set_RP2')

    contact = model.ContactProperty('IntProp-Gear')
    if FRICTION <= 0.0:
        contact.TangentialBehavior(formulation=FRICTIONLESS)
    else:
        contact.TangentialBehavior(
            formulation=PENALTY,
            directionality=ISOTROPIC,
            slipRateDependency=OFF,
            pressureDependency=OFF,
            temperatureDependency=OFF,
            dependencies=0,
            table=((FRICTION,),),
            shearStressLimit=None,
            maximumElasticSlip=FRACTION,
            fraction=0.005,
            elasticSlipStiffness=None
        )
    if CONTACT_METHOD == 'hard':
        contact.NormalBehavior(pressureOverclosure=HARD, allowSeparation=ON)
    elif CONTACT_METHOD == 'penalty':
        contact.NormalBehavior(
            pressureOverclosure=HARD, allowSeparation=ON,
            constraintEnforcementMethod=PENALTY,
            contactStiffness=CONTACT_STIFFNESS if CONTACT_STIFFNESS > 0 else DEFAULT
        )
    elif CONTACT_METHOD == 'augmented':
        contact.NormalBehavior(
            pressureOverclosure=HARD, allowSeparation=ON,
            constraintEnforcementMethod=AUGMENTED_LAGRANGE, contactStiffness=DEFAULT
        )
    elif CONTACT_METHOD == 'linear':
        stiffness = CONTACT_STIFFNESS if CONTACT_STIFFNESS > 0 else 1.0e6
        contact.NormalBehavior(
            pressureOverclosure=LINEAR, contactStiffness=stiffness, allowSeparation=ON
        )
    else:
        raise ValueError('未知接触方法: %s' % CONTACT_METHOD)
    contact.GeometricProperties(contactArea=GEAR_WIDTH, padThickness=None)

    if CONTACT_INTERACTION == 'surface':
        model.SurfaceToSurfaceContactStd(
            'Int-Contact', 'Initial',
            inst29.surfaces['Surf_Teeth'],
            inst95.surfaces['Surf_Teeth'],
            FINITE, 'IntProp-Gear'
        )
    else:
        interaction = model.ContactStd(name='Int-Contact', createStepName='Initial')
        interaction.includedPairs.setValuesInStep(
            stepName='Initial', useAllstar=OFF,
            addPairs=((inst29.surfaces['Surf_Teeth'], inst95.surfaces['Surf_Teeth']),)
        )
        interaction.contactPropertyAssignments.appendInStep(
            stepName='Initial', assignments=((GLOBAL, SELF, 'IntProp-Gear'),)
        )

    model.Coupling(
        name='Coup_29', controlPoint=set_rp1, surface=inst29.surfaces['Surf_Bore'],
        influenceRadius=WHOLE_SURFACE, couplingType=KINEMATIC,
        u1=ON, u2=ON, u3=OFF, ur1=OFF, ur2=OFF, ur3=ON
    )
    model.Coupling(
        name='Coup_95', controlPoint=set_rp2, surface=inst95.surfaces['Surf_Bore'],
        influenceRadius=WHOLE_SURFACE, couplingType=KINEMATIC,
        u1=ON, u2=ON, u3=OFF, ur1=OFF, ur2=OFF, ur3=ON
    )

    # 预载步：固定两轮转角并施加微小干涉，先建立稳定接触。
    model.StaticStep(
        name='Preload', previous='Initial', nlgeom=ON,
        initialInc=0.1, minInc=1e-8, maxInc=1.0, maxNumInc=100
    )
    model.fieldOutputRequests['F-Output-1'].setValues(variables=('S', 'U'), numIntervals=1)
    model.DisplacementBC(
        name='Preload-RP1', createStepName='Preload', region=set_rp1,
        u1=0.0, u2=0.0, ur3=0.0
    )
    model.DisplacementBC(
        name='Preload-RP2', createStepName='Preload', region=set_rp2,
        u1=0.0, u2=0.0, ur3=PRELOAD_ANGLE
    )

    model.StaticStep(
        name='Load', previous='Preload', nlgeom=ON,
        initialInc=0.1, minInc=1e-8, maxInc=1.0, maxNumInc=100
    )
    model.fieldOutputRequests['F-Output-1'].setValues(variables=('S', 'U'), numIntervals=1)

    if MODE == 'tvms_disp':
        # 位移控制：固定从动轮，主动轮转过一个小角度，记录反力矩曲线。
        model.TabularAmplitude(
            name='Amp-Input', timeSpan=STEP,
            data=((0.0, 0.0), (1.0, 1.0))
        )
        model.boundaryConditions['Preload-RP1'].setValuesInStep(
            stepName='Load', ur3=ROTATION_RANGE, amplitude='Amp-Input'
        )
        model.DisplacementBC(
            name='Fix-RP2-U', createStepName='Load', region=set_rp2,
            u1=0.0, u2=0.0, ur3=PRELOAD_ANGLE
        )
    elif MODE == 'tvms':
        # 从动轮固定，主动轮施加扭矩并测量转角。
        model.boundaryConditions['Preload-RP1'].setValuesInStep(
            stepName='Load', ur3=FREED
        )
        model.DisplacementBC(
            name='Fix-RP1-U', createStepName='Load', region=set_rp1,
            u1=0.0, u2=0.0
        )
        model.DisplacementBC(
            name='Fix-RP2-U', createStepName='Load', region=set_rp2,
            u1=0.0, u2=0.0, ur3=PRELOAD_ANGLE
        )
        model.Moment(
            name='Load-Torque', createStepName='Load', region=set_rp1,
            cm3=LOAD_TORQUE, distributionType=UNIFORM
        )
    elif MODE == 'ste':
        # 主动轮固定，从动轮施加扭矩并测量转角。
        model.boundaryConditions['Preload-RP2'].setValuesInStep(
            stepName='Load', ur3=FREED
        )
        model.DisplacementBC(
            name='Fix-RP1-U', createStepName='Load', region=set_rp1,
            u1=0.0, u2=0.0, ur3=0.0
        )
        model.DisplacementBC(
            name='Fix-RP2-U', createStepName='Load', region=set_rp2,
            u1=0.0, u2=0.0
        )
        model.Moment(
            name='Load-Torque', createStepName='Load', region=set_rp2,
            cm3=LOAD_TORQUE, distributionType=UNIFORM
        )
    else:
        raise ValueError('TVMS_MODE 必须是 tvms_disp、tvms 或 ste')

    for region_name, region in (('Set_RP1', set_rp1), ('Set_RP2', set_rp2)):
        model.HistoryOutputRequest(
            name='H-Output-' + region_name,
            createStepName='Load',
            variables=('U1', 'U2', 'UR3', 'RM3'),
            numIntervals=OUTPUT_INTERVALS,
            region=region
        )

    assembly.regenerate()

    job = mdb.Job(
        name=JOB_NAME,
        model=model.name,
        description='Stage 1 healthy %s phase %.2f deg, tooth %.3f mm' % (
            MODE, PHASE_DEG, TOOTH_SIZE
        ),
        type=ANALYSIS,
        numCpus=NUM_CPUS,
        numDomains=NUM_CPUS,
        multiprocessingMode=DEFAULT
    )
    job.writeInput(consistencyChecking=OFF)

    cae_path = os.path.join(WORKDIR, JOB_NAME + '.cae')
    if os.environ.get('TVMS_SAVE_CAE', '1') == '1':
        mdb.saveAs(pathName=cae_path)
    else:
        cae_path = ''

    metadata = {
        'job_name': JOB_NAME,
        'mode': MODE,
        'phase_deg': PHASE_DEG,
        'phase_rad': phase_rad,
        'tooth_pitch_deg': TOOTH_PITCH_DEG,
        'z1': Z1,
        'z2': Z2,
        'module_mm': MODULE_M,
        'width_mm': GEAR_WIDTH,
        'center_distance_mm': CENTER_DIST,
        'load_torque_Nmm': LOAD_TORQUE,
        'tooth_size_mm': TOOTH_SIZE,
        'root_size_mm': ROOT_SIZE,
        'body_size_mm': BODY_SIZE,
        'crack_config': crack_config,
        'crack_tip_radius_mm': base.CRACK_TIP_RADIUS,
        'crack_tip_mesh_size_mm': base.CRACK_MESH_SIZE,
        'crack_geometry': info95.get('crack_geometry'),
        'friction': FRICTION,
        'contact_method': CONTACT_METHOD,
        'contact_interaction': CONTACT_INTERACTION,
        'contact_stiffness': CONTACT_STIFFNESS,
        'num_cpus': NUM_CPUS,
        'rotation_range_rad': ROTATION_RANGE,
        'output_intervals': OUTPUT_INTERVALS,
        'gear29': info29,
        'gear95': info95,
        'cae_path': cae_path,
        'input_path': os.path.join(WORKDIR, JOB_NAME + '.inp')
    }
    meta_path = os.path.join(WORKDIR, JOB_NAME + '_meta.json')
    with open(meta_path, 'w', encoding='utf-8') as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    if os.environ.get('TVMS_QUIET', '0') != '1':
        print('[DONE_TVMS_PHASE_BUILD]')
        print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    try:
        build_phase_model()
    except Exception:
        import traceback
        if not os.path.isdir(WORKDIR):
            os.makedirs(WORKDIR)
        with open(os.path.join(WORKDIR, 'TVMS_phase_build_error.txt'), 'w', encoding='utf-8') as handle:
            traceback.print_exc(file=handle)
        raise
