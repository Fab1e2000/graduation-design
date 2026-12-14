# -*- coding: utf-8 -*-
"""
第一级（29/95）高分辨率 2D 准静态 TVMS/STE 固定网格批量建模脚本（Abaqus CAE noGUI）。

核心改进（对应 plan_12_14.md 修复 1~3）：
1. 固定网格、逐相位旋转实例：每个工况只建一次几何、划一次网格，扫描相位时直接
   按传动比旋转已划好网格的齿轮实例，彻底消除逐相位重划带来的随机锯齿。
2. 啮合区局部超精细加密：小齿轮全齿与大齿轮 15 号齿邻域（±7 齿，覆盖超过 ±4 齿距）
   齿面加密至 0.05 mm（窄于 10 N·m 下 0.064 mm 赫兹接触带），非接触齿保持粗网格；
   渐开线型值点提升至 60 点；单元采用全积分 CPS4（无沙漏效应）+ 少量 CPS3 过渡。
3. 高分辨率加载输出：位移加载 0 -> 0.001 rad，maxInc=0.01，frequency=1 自然输出 ≥100 点，
   保留完整 M-θ 曲线供多负载窄窗口查表。
4. 统一相位坐标：健康/裂纹/缺齿共用同一相位零点（0° = 大齿轮 15 号齿中心位于两轮连心线）。

环境变量：
- TVMS2D_SCRIPT_DIR      本脚本目录
- TVMS2D_WORKDIR         Windows 求解工作目录
- TVMS2D_MANIFEST_JSON   当前工况相位清单 JSON 路径
"""
import importlib.util
import json
import math
import os
import traceback

from caeModules import *
import mesh
from abaqus import mdb
from abaqusConstants import *
from part import EdgeArray

SCRIPT_DIR = os.environ.get('TVMS2D_SCRIPT_DIR')
if not SCRIPT_DIR:
    SCRIPT_DIR = (os.path.dirname(os.path.abspath(globals()['__file__']))
                  if '__file__' in globals() else os.getcwd())

_spec = importlib.util.spec_from_file_location(
    'crack_geom_2d', os.path.join(SCRIPT_DIR, '裂纹几何函数.py')
)
_crack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_crack)

MODULE_M = 1.5
ALPHA_DEG = 20.0
GEAR_WIDTH = 15.0
BORE_RADIUS = 12.7
CENTER_DIST = 93.0
Z1 = 29
Z2 = 95
MISSING_TOOTH_IDX = 15
PRELOAD_ANGLE = -1.0e-5
ROTATION_RANGE = 0.001


def angular_distance(a, b):
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


def polar(rad, ang):
    return (rad * math.cos(ang), rad * math.sin(ang))


def sketch_involute_gear(sketch, Z, angle_offset, n_flank=60, missing_tooth_idx=-1):
    alpha = math.radians(ALPHA_DEG)
    r = 0.5 * MODULE_M * Z
    rb = r * math.cos(alpha)
    ra = r + MODULE_M
    rf = r - 1.25 * MODULE_M
    step = 2.0 * math.pi / Z

    inv_a = math.tan(alpha) - alpha
    psi_b = math.pi / (2.0 * Z) + inv_a

    def inv_theta(rk):
        ak = math.acos(min(1.0, rb / rk))
        return psi_b - (math.tan(ak) - ak)

    r_start = max(rb, rf + 0.05)
    th_start = inv_theta(r_start)
    th_root = min(th_start + 0.08 * step, 0.40 * step)

    teeth_geom = []
    for i in range(Z):
        if i == missing_tooth_idx:
            continue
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
            center=(0.0, 0.0), point1=left_flank[-1], point2=right_flank[0],
            direction=COUNTERCLOCKWISE
        )
        sketch.Spline(points=tuple(right_flank))
        sketch.ArcByCenterEnds(
            center=(0.0, 0.0), point1=p_rr, point2=next_p_lr,
            direction=COUNTERCLOCKWISE
        )
    return rf, ra, step


def verify_2d_mesh_quality(part):
    """检查 2D 网格是否存在零/负面积退化单元。"""
    # Abaqus CAE 中 element.connectivity 为 part.nodes 的 0 基下标
    node_xy = [(n.coordinates[0], n.coordinates[1]) for n in part.nodes]
    bad = 0
    min_area = 1.0e9
    for el in part.elements:
        pts = [node_xy[idx] for idx in el.connectivity]
        area2 = 0.0
        n_pts = len(pts)
        for i in range(n_pts):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n_pts]
            area2 += x1 * y2 - x2 * y1
        area = 0.5 * area2
        if area < min_area:
            min_area = area
        if area <= 1.0e-12:
            bad += 1
    if bad > 0:
        raise RuntimeError('%s 检测到 %d 个零/负面积退化单元 (min_area=%.3e)' % (part.name, bad, min_area))
    return {'elements': len(part.elements), 'nodes': len(part.nodes), 'min_area_mm2': min_area}


def create_and_mesh_gear(model, part_name, Z, base_offset,
                         tooth_size_mm, root_size_mm, body_size_mm,
                         coarse_tooth_size_mm=0.60, n_flank=60,
                         refine_center_angle=None, refine_half_teeth=None,
                         missing_tooth_idx=-1, crack_config=None,
                         crack_wall_size_mm=0.035, crack_tip_size_mm=0.020):
    """创建齿轮部件并划分固定网格；支持大齿轮局部啮合窗口加密。"""
    sheet_size = max(240.0, MODULE_M * Z * 3.2)
    sketch = model.ConstrainedSketch(name='__prof_' + part_name, sheetSize=sheet_size)
    rf, ra, step = sketch_involute_gear(
        sketch, Z=Z, angle_offset=base_offset, n_flank=n_flank,
        missing_tooth_idx=missing_tooth_idx
    )
    sketch.CircleByCenterPerimeter(center=(0.0, 0.0), point1=(BORE_RADIUS, 0.0))

    part = model.Part(name=part_name, dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)
    part.BaseShell(sketch=sketch)
    del model.sketches['__prof_' + part_name]

    crack_info = None
    if crack_config is not None:
        slot_sketch = model.ConstrainedSketch(name='__slot_' + part_name, sheetSize=sheet_size)
        crack_info = _crack.draw_crack_slot(
            slot_sketch, Z=Z, angle_offset=base_offset, config=crack_config
        )
        part.Cut(sketch=slot_sketch)
        del model.sketches['__slot_' + part_name]

    # 同心圆分区控制网格从齿面平稳过渡到轮体。
    r_body = rf - (4.0 if Z < 50 else 8.5)
    r_trans = rf - (1.8 if Z < 50 else 2.2)
    r_rim = rf - (0.6 if Z < 50 else 0.8)
    for tag, radius in (('body', r_body), ('trans', r_trans), ('rim', r_rim)):
        if radius > BORE_RADIUS + 1.5:
            sp = model.ConstrainedSketch(name='__p_%s_%s' % (part_name, tag), sheetSize=sheet_size)
            sp.CircleByCenterPerimeter(center=(0.0, 0.0), point1=(radius, 0.0))
            part.PartitionFaceBySketch(faces=part.faces[:], sketch=sp)
            del model.sketches['__p_%s_%s' % (part_name, tag)]

    all_faces = part.Set(faces=part.faces[:], name='Set_AllFaces')
    part.SectionAssignment(region=all_faces, sectionName='Sec_Gear_15mm')

    bore_edges = []
    body_edges, trans_edges, rim_edges = [], [], []
    fine_tooth_edges, fine_root_edges, coarse_tooth_edges, coarse_root_edges = [], [], [], []
    contact_edges = []
    crack_wall_edges, crack_tip_edges = [], []

    refine_span = (refine_half_teeth * step) if (refine_center_angle is not None and refine_half_teeth is not None) else None

    for edge in part.edges:
        pt = edge.pointOn[0]
        if crack_info is not None:
            dtip = math.hypot(pt[0] - crack_info['tip_center_local'][0],
                              pt[1] - crack_info['tip_center_local'][1])
            dstart = math.hypot(pt[0] - crack_info['start_point_local'][0],
                                pt[1] - crack_info['start_point_local'][1])
            if dtip < 0.25:
                crack_tip_edges.append(edge)
                continue
            elif dtip < 1.15 or dstart < 0.35:
                # 排除正常渐开线齿面边（半径明显大于齿根圆）
                if math.hypot(pt[0], pt[1]) < rf + 0.15:
                    crack_wall_edges.append(edge)
                    continue

        radius = math.hypot(pt[0], pt[1])
        ang = math.atan2(pt[1], pt[0])
        in_fine = (refine_span is None) or (angular_distance(ang, refine_center_angle) <= refine_span)

        if radius < BORE_RADIUS + 1.0:
            bore_edges.append(edge)
        elif abs(radius - r_body) < 0.20:
            body_edges.append(edge)
        elif abs(radius - r_trans) < 0.20:
            trans_edges.append(edge)
        elif abs(radius - r_rim) < 0.20:
            rim_edges.append(edge)
        elif radius >= rf - 0.15:
            if abs(radius - rf) < 0.22:
                if in_fine:
                    fine_root_edges.append(edge)
                else:
                    coarse_root_edges.append(edge)
            else:
                if in_fine:
                    fine_tooth_edges.append(edge)
                    if radius < ra - 0.03:
                        contact_edges.append(edge)
                else:
                    coarse_tooth_edges.append(edge)

    if not contact_edges:
        raise RuntimeError('未识别到可接触加密齿面边: %s' % part_name)

    part.Surface(side1Edges=EdgeArray(bore_edges), name='Surf_Bore')
    part.Surface(side1Edges=EdgeArray(contact_edges), name='Surf_Teeth')

    part.seedPart(size=body_size_mm, deviationFactor=0.05, minSizeFactor=0.3)
    if bore_edges:
        part.seedEdgeBySize(edges=bore_edges, size=1.20, deviationFactor=0.05, minSizeFactor=0.4, constraint=FINER)
    if body_edges:
        part.seedEdgeBySize(edges=body_edges, size=1.60, deviationFactor=0.05, minSizeFactor=0.4, constraint=FINER)
    if trans_edges:
        part.seedEdgeBySize(edges=trans_edges, size=0.90, deviationFactor=0.05, minSizeFactor=0.4, constraint=FINER)
    if rim_edges:
        # 仅在细化区内的过渡圆弧加密，其余保持较粗
        rim_fine = [e for e in rim_edges if refine_span is None or angular_distance(math.atan2(e.pointOn[0][1], e.pointOn[0][0]), refine_center_angle) <= refine_span + step]
        rim_coarse = [e for e in rim_edges if e not in rim_fine]
        if rim_coarse:
            part.seedEdgeBySize(edges=rim_coarse, size=0.80, deviationFactor=0.05, minSizeFactor=0.4, constraint=FINER)
        if rim_fine:
            part.seedEdgeBySize(edges=rim_fine, size=max(0.25, tooth_size_mm * 5.0), deviationFactor=0.05, minSizeFactor=0.4, constraint=FINER)
    if coarse_root_edges:
        part.seedEdgeBySize(edges=coarse_root_edges, size=coarse_tooth_size_mm, deviationFactor=0.06, minSizeFactor=0.4, constraint=FINER)
    if coarse_tooth_edges:
        part.seedEdgeBySize(edges=coarse_tooth_edges, size=coarse_tooth_size_mm, deviationFactor=0.06, minSizeFactor=0.4, constraint=FINER)
    if fine_root_edges:
        part.seedEdgeBySize(edges=fine_root_edges, size=root_size_mm, deviationFactor=0.04, minSizeFactor=0.3, constraint=FINER)
    if fine_tooth_edges:
        part.seedEdgeBySize(edges=fine_tooth_edges, size=tooth_size_mm, deviationFactor=0.04, minSizeFactor=0.3, constraint=FINER)
    if crack_wall_edges:
        part.seedEdgeBySize(edges=crack_wall_edges, size=crack_wall_size_mm, deviationFactor=0.04, minSizeFactor=0.3, constraint=FINER)
    if crack_tip_edges:
        part.seedEdgeBySize(edges=crack_tip_edges, size=crack_tip_size_mm, deviationFactor=0.04, minSizeFactor=0.3, constraint=FINER)

    part.setMeshControls(
        regions=part.faces[:],
        elemShape=QUAD_DOMINATED,
        technique=FREE,
        algorithm=ADVANCING_FRONT
    )
    elem_quad = mesh.ElemType(elemCode=CPS4, elemLibrary=STANDARD)
    elem_tri = mesh.ElemType(elemCode=CPS3, elemLibrary=STANDARD)
    part.setElementType(regions=(part.faces[:],), elemTypes=(elem_quad, elem_tri))
    part.generateMesh()

    qinfo = verify_2d_mesh_quality(part)
    qinfo.update({
        'tooth_size_mm': tooth_size_mm,
        'root_size_mm': root_size_mm,
        'body_size_mm': body_size_mm,
        'fine_tooth_edges': len(fine_tooth_edges),
        'contact_edges': len(contact_edges),
        'crack_wall_edges': len(crack_wall_edges),
        'crack_tip_edges': len(crack_tip_edges),
        'crack_info': crack_info,
    })
    return part, qinfo


def build_batch(manifest_path, workdir):
    with open(manifest_path, 'r', encoding='utf-8-sig') as handle:
        cfg = json.load(handle)

    case_name = cfg['case']
    tooth_size = float(cfg.get('tooth_size_mm', 0.05))
    root_size = float(cfg.get('root_size_mm', 0.08))
    body_size = float(cfg.get('body_size_mm', 2.75))
    n_flank = int(cfg.get('n_flank', 60))
    cpus = int(cfg.get('cpus', 4))
    max_inc = float(cfg.get('max_inc', 0.01))
    refine_half_teeth_g1 = cfg.get('refine_half_teeth_g1', None)
    refine_half_teeth_g2 = float(cfg.get('refine_half_teeth_g2', 7.5))
    phases = cfg['phases']

    if not os.path.isdir(workdir):
        os.makedirs(workdir)
    os.chdir(workdir)

    for j in list(mdb.jobs.keys()):
        del mdb.jobs[j]
    for m in list(mdb.models.keys()):
        if m.startswith('Model-2DV2'):
            del mdb.models[m]

    model = mdb.Model(name='Model-2DV2-%s' % case_name)
    material = model.Material(name='S45C')
    material.Density(table=((7.85e-9,),))
    material.Elastic(table=((206000.0, 0.3),))
    model.HomogeneousSolidSection(name='Sec_Gear_15mm', material='S45C', thickness=GEAR_WIDTH)

    # 统一基准姿态（phase_deg = 0°）：
    # 小齿轮齿槽对准 +x，大齿轮 15 号齿中心对准 -x（pi）。
    base_offset1 = math.pi / float(Z1)
    base_offset2 = math.pi - MISSING_TOOTH_IDX * 2.0 * math.pi / float(Z2)

    missing_idx = MISSING_TOOTH_IDX if case_name == 'missing' else -1
    crack_cfg = dict(_crack.DEFAULTS) if case_name == 'crack' else None

    part29, info29 = create_and_mesh_gear(
        model, 'Gear_29', Z=Z1, base_offset=base_offset1,
        tooth_size_mm=tooth_size, root_size_mm=root_size, body_size_mm=body_size,
        n_flank=n_flank,
        refine_center_angle=(0.0 if refine_half_teeth_g1 is not None else None),
        refine_half_teeth=(float(refine_half_teeth_g1) if refine_half_teeth_g1 is not None else None)
    )
    part95, info95 = create_and_mesh_gear(
        model, 'Gear_95', Z=Z2, base_offset=base_offset2,
        tooth_size_mm=tooth_size, root_size_mm=root_size, body_size_mm=body_size,
        n_flank=n_flank, refine_center_angle=math.pi, refine_half_teeth=refine_half_teeth_g2,
        missing_tooth_idx=missing_idx, crack_config=crack_cfg
    )

    # 创建共享参考点、接触属性、加载步与幅度曲线（仅建一次）。
    assembly = model.rootAssembly
    assembly.DatumCsysByDefault(CARTESIAN)
    rp1_feat = assembly.ReferencePoint(point=(0.0, 0.0, 0.0))
    rp2_feat = assembly.ReferencePoint(point=(CENTER_DIST, 0.0, 0.0))
    rp1 = assembly.referencePoints[rp1_feat.id]
    rp2 = assembly.referencePoints[rp2_feat.id]
    set_rp1 = assembly.Set(referencePoints=(rp1,), name='Set_RP1')
    set_rp2 = assembly.Set(referencePoints=(rp2,), name='Set_RP2')

    contact = model.ContactProperty('IntProp-Gear')
    contact.TangentialBehavior(formulation=FRICTIONLESS)
    contact.NormalBehavior(pressureOverclosure=HARD, allowSeparation=ON)
    contact.GeometricProperties(contactArea=GEAR_WIDTH, padThickness=None)

    model.StaticStep(
        name='Preload', previous='Initial', nlgeom=ON,
        initialInc=0.5, minInc=1e-8, maxInc=1.0, maxNumInc=100
    )
    model.fieldOutputRequests['F-Output-1'].setValues(variables=('S', 'U'), numIntervals=1)
    model.DisplacementBC(name='Pre-RP1', createStepName='Preload', region=set_rp1, u1=0.0, u2=0.0, ur3=0.0)
    model.DisplacementBC(name='Pre-RP2', createStepName='Preload', region=set_rp2, u1=0.0, u2=0.0, ur3=PRELOAD_ANGLE)

    model.StaticStep(
        name='Load', previous='Preload', nlgeom=ON, timePeriod=1.0,
        initialInc=max_inc, minInc=1e-9, maxInc=max_inc, maxNumInc=500
    )
    model.fieldOutputRequests['F-Output-1'].setValues(variables=('S', 'U'), numIntervals=1)
    model.TabularAmplitude(name='Amp-Input', timeSpan=STEP, data=((0.0, 0.0), (1.0, 1.0)))
    model.boundaryConditions['Pre-RP1'].setValuesInStep(stepName='Load', ur3=ROTATION_RANGE, amplitude='Amp-Input')
    model.boundaryConditions['Pre-RP2'].setValuesInStep(stepName='Load', ur3=PRELOAD_ANGLE)

    for rpname, rpset in (('Set_RP1', set_rp1), ('Set_RP2', set_rp2)):
        model.HistoryOutputRequest(
            name='H-' + rpname, createStepName='Load',
            variables=('U1', 'U2', 'UR3', 'RM3'),
            frequency=1, region=rpset
        )

    written = []
    for item in phases:
        job_name = str(item['job_name'])
        phase_deg = float(item['phase_deg'])
        angle2_deg = -(float(Z1) / float(Z2)) * phase_deg

        # 清理上一相位的实例与依赖实例的约束/接触（Part 上的网格保持 100% 不动！）
        for cname in ('Coup_29', 'Coup_95'):
            if cname in model.constraints:
                del model.constraints[cname]
        if 'Int-Contact' in model.interactions:
            del model.interactions['Int-Contact']
        for iname in ('Gear_29-1', 'Gear_95-1'):
            if iname in assembly.instances:
                del assembly.instances[iname]

        inst29 = assembly.Instance(name='Gear_29-1', part=part29, dependent=ON)
        inst95 = assembly.Instance(name='Gear_95-1', part=part95, dependent=ON)
        if abs(phase_deg) > 1e-12:
            assembly.rotate(
                instanceList=('Gear_29-1',), axisPoint=(0.0, 0.0, 0.0),
                axisDirection=(0.0, 0.0, 1.0), angle=phase_deg
            )
            assembly.rotate(
                instanceList=('Gear_95-1',), axisPoint=(0.0, 0.0, 0.0),
                axisDirection=(0.0, 0.0, 1.0), angle=angle2_deg
            )
        assembly.translate(instanceList=('Gear_95-1',), vector=(CENTER_DIST, 0.0, 0.0))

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
        model.SurfaceToSurfaceContactStd(
            'Int-Contact', 'Initial',
            inst29.surfaces['Surf_Teeth'], inst95.surfaces['Surf_Teeth'],
            FINITE, 'IntProp-Gear'
        )
        assembly.regenerate()

        if job_name in mdb.jobs:
            del mdb.jobs[job_name]
        job = mdb.Job(
            name=job_name, model=model.name, type=ANALYSIS,
            description='S1 2D-V2 fixed-mesh %s phase %.6f deg tooth %.3f mm' % (case_name, phase_deg, tooth_size),
            numCpus=cpus, numDomains=cpus, multiprocessingMode=DEFAULT
        )
        job.writeInput(consistencyChecking=OFF)

        meta = {
            'job_name': job_name,
            'case': case_name,
            'group': item.get('group', case_name),
            'phase_deg': phase_deg,
            'phase_rad': math.radians(phase_deg),
            'phase_zero': 'tooth15_center_on_line_of_centers',
            'fixed_mesh_rotated': True,
            'z1': Z1, 'z2': Z2, 'module_mm': MODULE_M, 'alpha_deg': ALPHA_DEG,
            'width_mm': GEAR_WIDTH, 'center_distance_mm': CENTER_DIST,
            'tooth_size_mm': tooth_size, 'root_size_mm': root_size, 'body_size_mm': body_size,
            'n_flank': n_flank, 'element_code': 'CPS4+CPS3',
            'contact': 'SurfaceToSurfaceContactStd_FRICTIONLESS_HARD_FINITE',
            'preload_angle_rad': PRELOAD_ANGLE, 'rotation_range_rad': ROTATION_RANGE,
            'max_inc': max_inc, 'cpus': cpus,
            'gear29': info29, 'gear95': info95,
            'input_path': os.path.join(workdir, job_name + '.inp'),
        }
        with open(os.path.join(workdir, job_name + '_meta.json'), 'w', encoding='utf-8') as handle:
            json.dump(meta, handle, ensure_ascii=False, indent=2)
        written.append(job_name)
        print('[INP_OK] %s (phase=%.6f deg)' % (job_name, phase_deg))

    print('[BATCH_BUILD_DONE] case=%s count=%d gear29_elems=%d gear95_elems=%d' % (
        case_name, len(written), info29['elements'], info95['elements']
    ))


if __name__ == '__main__':
    manifest = os.environ['TVMS2D_MANIFEST_JSON']
    wdir = os.environ['TVMS2D_WORKDIR']
    try:
        build_batch(manifest, wdir)
    except Exception:
        if not os.path.isdir(wdir):
            os.makedirs(wdir)
        with open(os.path.join(wdir, 'build_2dv2_error.txt'), 'w', encoding='utf-8') as h:
            traceback.print_exc(file=h)
        raise
