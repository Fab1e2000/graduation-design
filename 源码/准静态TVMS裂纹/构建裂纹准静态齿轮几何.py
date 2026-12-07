# -*- coding: utf-8 -*-
"""
第一级裂纹（大齿轮 15 号齿根贯穿直槽）齿轮几何与网格基础函数。
本文件由健康版本独立复制并增加裂纹支持；健康版本保持不变。

模型约定：
- 2D 平面应力，CPS4R 为主，CPS3 过渡；
- 两齿轮中心平移固定，保留转动；
- 先施加 10 N·m 预载，再按规定转角缓慢旋转小齿轮；
- 正式采集 1.1 个齿距，后续取中间 1 个齿距；
- 输出 RP1/RP2 的转角和反力矩，用于计算 TVMS 与 STE。

环境变量：
- TVMS_JOB_NAME       作业名，默认 TVMS_S1_Healthy_030
- TVMS_WORKDIR        Windows 工作目录
- TVMS_TOOTH_SIZE_MM  齿面网格尺寸，默认 0.30
- TVMS_ROOT_SIZE_MM   齿根网格尺寸，默认 0.40
- TVMS_BODY_SIZE_MM   本体网格尺寸，默认 2.75
- TVMS_INTERVALS      旋转步历史输出间隔数，默认 66
- TVMS_N_FLANK        每条渐开线型值点数，默认 20
- TVMS_MICRO_TEST=1   粗网格少量输出的接口测试
"""
import json
import math
import os
import importlib.util

_CRACK_FUNCTIONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '裂纹几何函数.py')
_spec = importlib.util.spec_from_file_location('crack_geometry', _CRACK_FUNCTIONS)
_crack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_crack)

from caeModules import *
import mesh
from part import EdgeArray
from abaqus import mdb
from abaqusConstants import *


MICRO_TEST = os.environ.get('TVMS_MICRO_TEST', '0') == '1'
JOB_NAME = os.environ.get('TVMS_JOB_NAME', 'TVMS_S1_Healthy_030')
WORKDIR = os.environ.get(
    'TVMS_WORKDIR',
    r'D:\Dev\abaSimu\abaSimulation\tvms'
)
TOOTH_SIZE = float(os.environ.get('TVMS_TOOTH_SIZE_MM', '0.50' if MICRO_TEST else '0.30'))
ROOT_SIZE = float(os.environ.get('TVMS_ROOT_SIZE_MM', '0.60' if MICRO_TEST else '0.40'))
BODY_SIZE = float(os.environ.get('TVMS_BODY_SIZE_MM', '3.00' if MICRO_TEST else '2.75'))
INTERVALS = int(os.environ.get('TVMS_INTERVALS', '12' if MICRO_TEST else '66'))
N_FLANK = int(os.environ.get('TVMS_N_FLANK', '12' if MICRO_TEST else '20'))
NUM_CPUS = int(os.environ.get('TVMS_CPUS', '16'))
CRACK_TIP_RADIUS = float(os.environ.get('TVMS_CRACK_TIP_RADIUS_MM', '0.05'))
# 几何槽尖圆角与局部网格尺寸解耦，便于固定几何做网格加密对照。
CRACK_MESH_SIZE = float(os.environ.get('TVMS_CRACK_MESH_SIZE_MM', str(CRACK_TIP_RADIUS)))

MODULE_M = 1.5
ALPHA_DEG = 20.0
GEAR_WIDTH = 15.0
BORE_RADIUS = 12.7
CENTER_DIST = 93.0
Z1 = 29
Z2 = 95
LOAD_TORQUE = 10000.0  # N·mm = 10 N·m
PRELOAD_ANGLE = -0.001  # rad，预载步固定从动轮轻微转角以建立接触
TOOTH_PITCH = 2.0 * math.pi / Z1
MARGIN_RATIO = 0.05
ROTATION_RANGE = TOOTH_PITCH * (1.0 + 2.0 * MARGIN_RATIO)


def sketch_smooth_involute_gear(sketch, Z, m=MODULE_M, alpha_deg=ALPHA_DEG,
                                angle_offset=0.0, n_flank=N_FLANK):
    """绘制标准直齿轮渐开线齿廓。"""
    alpha = math.radians(alpha_deg)
    r = 0.5 * m * Z
    rb = r * math.cos(alpha)
    ra = r + m
    rf = r - 1.25 * m
    step = 2.0 * math.pi / Z

    inv_a = math.tan(alpha) - alpha
    psi_b = math.pi / (2.0 * Z) + inv_a

    def inv_theta(rk):
        ak = math.acos(min(1.0, rb / rk))
        return psi_b - (math.tan(ak) - ak)

    r_start = max(rb, rf + 0.05)
    th_start = inv_theta(r_start)
    th_root = min(th_start + 0.08 * step, 0.40 * step)

    def polar(rad, ang):
        return (rad * math.cos(ang), rad * math.sin(ang))

    teeth_geom = []
    for i in range(Z):
        a0 = i * step + angle_offset
        p_lr = polar(rf, a0 - th_root)
        p_rr = polar(rf, a0 + th_root)

        left_flank = [p_lr]
        for k in range(n_flank + 1):
            rk = r_start + (ra - r_start) * k / float(n_flank)
            left_flank.append(polar(rk, a0 - inv_theta(rk)))

        right_flank = []
        for k in range(n_flank, -1, -1):
            rk = r_start + (ra - r_start) * k / float(n_flank)
            right_flank.append(polar(rk, a0 + inv_theta(rk)))
        right_flank.append(p_rr)
        teeth_geom.append((p_lr, left_flank, right_flank, p_rr))

    for idx in range(len(teeth_geom)):
        p_lr, left_flank, right_flank, p_rr = teeth_geom[idx]
        next_p_lr = teeth_geom[(idx + 1) % len(teeth_geom)][0]
        sketch.Spline(points=tuple(left_flank))
        sketch.ArcByCenterEnds(
            center=(0.0, 0.0),
            point1=left_flank[-1],
            point2=right_flank[0],
            direction=COUNTERCLOCKWISE
        )
        sketch.Spline(points=tuple(right_flank))
        sketch.ArcByCenterEnds(
            center=(0.0, 0.0),
            point1=p_rr,
            point2=next_p_lr,
            direction=COUNTERCLOCKWISE
        )
    return rf


def create_and_mesh_gear(model, part_name, Z, angle_offset=0.0,
                         tooth_size=TOOTH_SIZE, root_size=ROOT_SIZE,
                         body_size=BODY_SIZE, crack_config=None):
    """创建齿轮部件，并按齿面、齿根、过渡区和本体分区加密。"""
    sheet_size = max(220.0, MODULE_M * Z * 3.2)
    sketch = model.ConstrainedSketch(name='__profile_' + part_name, sheetSize=sheet_size)
    rf = sketch_smooth_involute_gear(
        sketch, Z=Z, angle_offset=angle_offset, n_flank=N_FLANK
    )
    sketch.CircleByCenterPerimeter(center=(0.0, 0.0), point1=(BORE_RADIUS, 0.0))

    part = model.Part(
        name=part_name,
        dimensionality=TWO_D_PLANAR,
        type=DEFORMABLE_BODY
    )
    part.BaseShell(sketch=sketch)
    del model.sketches['__profile_' + part_name]
    if crack_config is not None:
        # 先建完整齿轮，再用独立开口槽轮廓布尔切割；与齿廓叠在同一sketch
        # 会被 BaseShell 当作重合/非连通轮廓而拒绝。
        slot_sketch = model.ConstrainedSketch(
            name='__crack_slot_' + part_name, sheetSize=sheet_size)
        crack_info = _crack.draw_crack_slot(
            slot_sketch, Z=Z, angle_offset=angle_offset, config=crack_config)
        part.Cut(sketch=slot_sketch)
        del model.sketches['__crack_slot_' + part_name]
    else:
        crack_info = None

    # 两个分区圆：本体与齿圈过渡区。
    r_body = rf - (4.0 if Z < 50 else 8.5)
    r_transition = rf - (1.8 if Z < 50 else 2.2)
    for tag, radius in (('body', r_body), ('transition', r_transition)):
        if radius > BORE_RADIUS + 1.5:
            sp = model.ConstrainedSketch(
                name='__part_%s_%s' % (part_name, tag), sheetSize=sheet_size
            )
            sp.CircleByCenterPerimeter(center=(0.0, 0.0), point1=(radius, 0.0))
            part.PartitionFaceBySketch(faces=part.faces[:], sketch=sp)
            del model.sketches['__part_%s_%s' % (part_name, tag)]

    all_faces = part.Set(faces=part.faces[:], name='Set_AllFaces')
    part.SectionAssignment(region=all_faces, sectionName='Sec_Gear_15mm')

    bore_edges = []
    body_circle_edges = []
    transition_circle_edges = []
    root_edges = []
    tooth_edges = []
    contact_edges = []
    crack_edges = []
    ra = 0.5 * MODULE_M * Z + MODULE_M
    for edge in part.edges:
        pt = edge.pointOn[0]
        if crack_info and math.hypot(pt[0]-crack_info['tip_center_local'][0], pt[1]-crack_info['tip_center_local'][1]) < 1.0:
            crack_edges.append(edge)
            continue  # 槽壁/槽尖不得再归入齿面接触边或常规齿根边
        radius = math.hypot(pt[0], pt[1])
        if radius < BORE_RADIUS + 1.0:
            bore_edges.append(edge)
        elif abs(radius - r_body) < 0.25:
            body_circle_edges.append(edge)
        elif abs(radius - r_transition) < 0.25:
            transition_circle_edges.append(edge)
        elif radius >= rf - 0.15:
            if abs(radius - rf) < 0.30:
                root_edges.append(edge)
            else:
                tooth_edges.append(edge)
                if radius < ra - 0.05:
                    contact_edges.append(edge)

    if not tooth_edges:
        raise RuntimeError('未识别到齿面边：%s' % part_name)
    if not root_edges:
        raise RuntimeError('未识别到齿根边：%s' % part_name)
    if not contact_edges:
        raise RuntimeError('未识别到可接触齿面边：%s' % part_name)

    part.Surface(side1Edges=EdgeArray(bore_edges), name='Surf_Bore')
    part.Surface(side1Edges=EdgeArray(contact_edges), name='Surf_Teeth')

    part.seedPart(size=body_size, deviationFactor=0.06, minSizeFactor=0.5)
    if bore_edges:
        part.seedEdgeBySize(
            edges=bore_edges, size=1.25, deviationFactor=0.06,
            minSizeFactor=0.5, constraint=FINER
        )
    if body_circle_edges:
        part.seedEdgeBySize(
            edges=body_circle_edges, size=1.50, deviationFactor=0.06,
            minSizeFactor=0.5, constraint=FINER
        )
    if transition_circle_edges:
        part.seedEdgeBySize(
            edges=transition_circle_edges, size=1.00, deviationFactor=0.06,
            minSizeFactor=0.5, constraint=FINER
        )
    if root_edges:
        part.seedEdgeBySize(
            edges=root_edges, size=root_size, deviationFactor=0.06,
            minSizeFactor=0.5, constraint=FINER
        )
    if tooth_edges:
        part.seedEdgeBySize(
            edges=tooth_edges, size=tooth_size, deviationFactor=0.06,
            minSizeFactor=0.5, constraint=FINER
        )

    if crack_edges:
        part.seedEdgeBySize(edges=crack_edges, size=CRACK_MESH_SIZE,
                            deviationFactor=0.03, minSizeFactor=0.2, constraint=FINER)
    part.setMeshControls(
        regions=part.faces[:],
        elemShape=QUAD_DOMINATED,
        technique=FREE,
        algorithm=ADVANCING_FRONT
    )
    elem_quad = mesh.ElemType(
        elemCode=CPS4 if os.environ.get('TVMS_ELEMENT_CODE', 'CPS4R').upper() == 'CPS4' else CPS4R,
        elemLibrary=STANDARD
    )
    elem_tri = mesh.ElemType(elemCode=CPS3, elemLibrary=STANDARD)
    part.setElementType(regions=(part.faces[:],), elemTypes=(elem_quad, elem_tri))
    part.generateMesh()

    return part, {
        'elements': len(part.elements),
        'nodes': len(part.nodes),
        'tooth_edges': len(tooth_edges),
        'root_edges': len(root_edges),
        'bore_edges': len(bore_edges),
        'crack_tip_edges': len(crack_edges),
        'crack_tip_radius_mm': CRACK_TIP_RADIUS,
        'crack_tip_mesh_size_mm': CRACK_MESH_SIZE,
        'crack_geometry': crack_info
    }


def build_model():
    if not os.path.isdir(WORKDIR):
        os.makedirs(WORKDIR)
    error_path = os.path.join(WORKDIR, 'TVMS_build_error.txt')
    if os.path.isfile(error_path):
        os.remove(error_path)
    os.chdir(WORKDIR)

    for job_name in list(mdb.jobs.keys()):
        del mdb.jobs[job_name]
    for model_name in list(mdb.models.keys()):
        if model_name.startswith('Model-TVMS'):
            del mdb.models[model_name]

    model = mdb.Model(name='Model-TVMS-S1-Healthy')

    material = model.Material(name='S45C')
    material.Density(table=((7.85e-9,),))
    material.Elastic(table=((206000.0, 0.3),))
    model.HomogeneousSolidSection(
        name='Sec_Gear_15mm',
        material='S45C',
        thickness=GEAR_WIDTH
    )

    part29, info29 = create_and_mesh_gear(
        model, 'Gear_29', Z=Z1, angle_offset=0.0,
        tooth_size=TOOTH_SIZE, root_size=ROOT_SIZE, body_size=BODY_SIZE
    )
    offset95 = math.pi + math.pi / Z2
    part95, info95 = create_and_mesh_gear(
        model, 'Gear_95', Z=Z2, angle_offset=offset95,
        tooth_size=TOOTH_SIZE, root_size=ROOT_SIZE, body_size=BODY_SIZE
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

    # 接触属性：沿用 v3，准静态不加阻尼。
    contact = model.ContactProperty('IntProp-Gear')
    contact.TangentialBehavior(formulation=FRICTIONLESS)
    contact.NormalBehavior(pressureOverclosure=HARD, allowSeparation=ON)
    contact.GeometricProperties(contactArea=GEAR_WIDTH, padThickness=None)

    interaction = model.ContactStd(name='Int-Contact', createStepName='Initial')
    interaction.includedPairs.setValuesInStep(
        stepName='Initial',
        useAllstar=OFF,
        addPairs=((inst29.surfaces['Surf_Teeth'], inst95.surfaces['Surf_Teeth']),)
    )
    interaction.contactPropertyAssignments.appendInStep(
        stepName='Initial',
        assignments=((GLOBAL, SELF, 'IntProp-Gear'),)
    )

    # 内孔运动学耦合：轴孔视为刚体，与现有 v3 一致。
    model.Coupling(
        name='Coup_29',
        controlPoint=set_rp1,
        surface=inst29.surfaces['Surf_Bore'],
        influenceRadius=WHOLE_SURFACE,
        couplingType=KINEMATIC,
        u1=ON, u2=ON, u3=OFF, ur1=OFF, ur2=OFF, ur3=ON
    )
    model.Coupling(
        name='Coup_95',
        controlPoint=set_rp2,
        surface=inst95.surfaces['Surf_Bore'],
        influenceRadius=WHOLE_SURFACE,
        couplingType=KINEMATIC,
        u1=ON, u2=ON, u3=OFF, ur1=OFF, ur2=OFF, ur3=ON
    )

    # 预载步：RP1 转角固定，RP2 施加 10 N·m。
    model.StaticStep(
        name='Preload', previous='Initial', nlgeom=ON,
        initialInc=0.1, minInc=1e-6, maxInc=1.0
    )
    model.fieldOutputRequests['F-Output-1'].setValues(variables=('S',), numIntervals=1)
    model.DisplacementBC(
        name='Fix-RP1-U', createStepName='Preload', region=set_rp1,
        u1=0.0, u2=0.0, ur3=0.0
    )
    model.DisplacementBC(
        name='Fix-RP2-U', createStepName='Preload', region=set_rp2,
        u1=0.0, u2=0.0, ur3=PRELOAD_ANGLE
    )

    # 旋转采集步：小齿轮从 0 转到 1.1 个齿距，大齿轮转角固定。
    model.StaticStep(
        name='Rotate', previous='Preload', nlgeom=ON,
        initialInc=0.001, minInc=1e-8, maxInc=0.002, maxNumInc=1000
    )
    model.fieldOutputRequests['F-Output-1'].setValues(variables=('S',), numIntervals=1)
    model.TabularAmplitude(
        name='Amp-Rotate', timeSpan=STEP,
        data=((0.0, 0.0), (1.0, 1.0))
    )
    model.DisplacementBC(
        name='Rotate-RP1', createStepName='Rotate', region=set_rp1,
        u1=0.0, u2=0.0, ur3=ROTATION_RANGE,
        amplitude='Amp-Rotate', distributionType=UNIFORM
    )
    model.DisplacementBC(
        name='Fix-RP2-U-Rotate', createStepName='Rotate', region=set_rp2,
        u1=0.0, u2=0.0, ur3=PRELOAD_ANGLE
    )

    for region_name, region in (('Set_RP1', set_rp1), ('Set_RP2', set_rp2)):
        model.HistoryOutputRequest(
            name='H-Output-' + region_name,
            createStepName='Rotate',
            variables=('U1', 'U2', 'UR3', 'RM3'),
            numIntervals=INTERVALS,
            region=region
        )

    assembly.regenerate()

    job = mdb.Job(
        name=JOB_NAME,
        model=model.name,
        description='Stage 1 healthy TVMS/STE, tooth %.3f mm, %d intervals' % (
            TOOTH_SIZE, INTERVALS
        ),
        type=ANALYSIS,
        numCpus=NUM_CPUS,
        numDomains=NUM_CPUS,
        multiprocessingMode=DEFAULT
    )
    job.writeInput(consistencyChecking=OFF)

    cae_path = os.path.join(WORKDIR, JOB_NAME + '.cae')
    mdb.saveAs(pathName=cae_path)

    metadata = {
        'job_name': JOB_NAME,
        'micro_test': MICRO_TEST,
        'z1': Z1,
        'z2': Z2,
        'module_mm': MODULE_M,
        'pressure_angle_deg': ALPHA_DEG,
        'width_mm': GEAR_WIDTH,
        'center_distance_mm': CENTER_DIST,
        'load_torque_Nmm': LOAD_TORQUE,
        'tooth_pitch_rad': TOOTH_PITCH,
        'rotation_range_rad': ROTATION_RANGE,
        'margin_ratio': MARGIN_RATIO,
        'intervals': INTERVALS,
        'tooth_size_mm': TOOTH_SIZE,
        'root_size_mm': ROOT_SIZE,
        'body_size_mm': BODY_SIZE,
        'n_flank': N_FLANK,
        'gear29': info29,
        'gear95': info95,
        'cae_path': cae_path,
        'input_path': os.path.join(WORKDIR, JOB_NAME + '.inp')
    }
    meta_path = os.path.join(WORKDIR, JOB_NAME + '_meta.json')
    with open(meta_path, 'w', encoding='utf-8') as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print('[DONE_TVMS_BUILD]')
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    try:
        build_model()
    except Exception:
        import traceback
        if not os.path.isdir(WORKDIR):
            os.makedirs(WORKDIR)
        with open(os.path.join(WORKDIR, 'TVMS_build_error.txt'), 'w', encoding='utf-8') as handle:
            traceback.print_exc(file=handle)
        raise
