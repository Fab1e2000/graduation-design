# -*- coding: utf-8 -*-
"""第一级29/95半齿宽精细六面体准静态TVMS/STE建模（Abaqus Python）。

严格沿用2D相位零点、S45C、10 N.m、0.001 rad位移控制、5%~50%反力矩口径。
Z=0自由端，Z=7.5对称中面；RM3后处理乘2折回15 mm全齿宽。
每个相位单独建模。承载区仅C3D8R六面体，无四面体。
"""
import importlib.util
import json
import math
import os
import traceback
import numpy as np

from caeModules import *
import mesh
from abaqus import mdb
from abaqusConstants import *
from part import FaceArray

SCRIPT_DIR = os.environ.get('TVMS3D_SCRIPT_DIR')
if not SCRIPT_DIR:
    # abaqus cae noGUI 不保证定义 __file__，默认值必须延迟求值。
    SCRIPT_DIR = os.path.dirname(os.path.abspath(globals()['__file__'])) if '__file__' in globals() else os.getcwd()
CRACK_FILE = os.path.join(SCRIPT_DIR, '裂纹几何函数.py')
_spec = importlib.util.spec_from_file_location('tvms3d_crack_geometry', CRACK_FILE)
crack_geometry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(crack_geometry)

MODULE_M = 1.5
ALPHA_DEG = 20.0
GEAR_WIDTH = 15.0
HALF_WIDTH = 7.5
BORE_RADIUS = 12.7
CENTER_DIST = 93.0
Z1, Z2 = 29, 95
LOAD_TORQUE_NMM = 10000.0
ROTATION_RANGE = 0.001
PRELOAD_ANGLE = -1.0e-5
TOOTH_PITCH_DEG = 360.0 / Z1
N_FLANK = int(os.environ.get('TVMS3D_N_FLANK', '80'))
SPLINE_SEGMENT_POINTS = int(os.environ.get('TVMS3D_SPLINE_SEGMENT_POINTS', '1000'))
OUTPUT_INTERVALS = int(os.environ.get('TVMS3D_OUTPUT_INTERVALS', '80'))
TOOTH_SIZE = float(os.environ.get('TVMS3D_TOOTH_SIZE_MM', '0.10'))
ROOT_SIZE = float(os.environ.get('TVMS3D_ROOT_SIZE_MM', '0.18'))
BODY_SIZE = float(os.environ.get('TVMS3D_BODY_SIZE_MM', '2.80'))
CRACK_SIZE = float(os.environ.get('TVMS3D_CRACK_SIZE_MM', '0.045'))
CRACK_TIP_SIZE = float(os.environ.get('TVMS3D_CRACK_TIP_SIZE_MM', '0.025'))
PARTITION_LARGE = os.environ.get('TVMS3D_PARTITION_LARGE', '1') == '1'
SMOOTH_BAD = os.environ.get('TVMS3D_SMOOTH_BAD', '1') == '1'
CRACK_PATCH_RADIUS = float(os.environ.get('TVMS3D_CRACK_PATCH_RADIUS_MM', '0.8'))
AXIAL_LAYERS = int(os.environ.get('TVMS3D_AXIAL_LAYERS', '10'))
CPUS = int(os.environ.get('TVMS3D_CPUS', '4'))
CASE = os.environ.get('TVMS3D_CASE', 'healthy').lower()
PHASE_DEG = float(os.environ.get('TVMS3D_PHASE_DEG', '0.0'))
JOB_NAME = os.environ.get('TVMS3D_JOB_NAME', 'TVMS3D_%s_%s' % (CASE, ('%08.4f' % PHASE_DEG).replace('.', 'p')))
WORKDIR = os.environ.get('TVMS3D_WORKDIR', r'D:\Dev\abaSimu\abaSimulation\tvms_s1_3d_pilot')


def polar(radius, angle):
    return (radius * math.cos(angle), radius * math.sin(angle))


def gear_parameters(Z):
    r = 0.5 * MODULE_M * Z
    rb = r * math.cos(math.radians(ALPHA_DEG))
    rf = r - 1.25 * MODULE_M
    ra = r + MODULE_M
    step = 2.0 * math.pi / Z
    inv_a = math.tan(math.radians(ALPHA_DEG)) - math.radians(ALPHA_DEG)
    psi_b = math.pi / (2.0 * Z) + inv_a
    r_start = max(rb, rf + 0.05)
    ak = math.acos(min(1.0, rb / r_start))
    th_start = psi_b - (math.tan(ak) - ak)
    th_root = min(th_start + 0.08 * step, 0.40 * step)
    return dict(r=r, rb=rb, rf=rf, ra=ra, step=step, psi_b=psi_b,
                r_start=r_start, th_root=th_root)


def involute_angle(radius, p):
    ak = math.acos(min(1.0, p['rb'] / radius))
    return p['psi_b'] - (math.tan(ak) - ak)


def angular_distance(a, b):
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


def smooth_nonpositive_jacobian(part):
    """定位角点Jacobi非正单元并局部平滑节点；仍失败则拒绝生成输入。"""
    signs = [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
             (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]
    node_map = {node.label: i for i, node in enumerate(part.nodes)}
    labels = [node.label for node in part.nodes]
    xyz = np.array([node.coordinates for node in part.nodes], dtype=float)
    conn = np.array([element.connectivity for element in part.elements], dtype=int)
    def bad_nodes():
        coords = xyz[conn]
        bad = np.zeros(len(coords), dtype=bool)
        for xi, eta, zeta in signs:
            dN = np.array([[sx*(1+sy*eta)*(1+sz*zeta),
                            sy*(1+sx*xi)*(1+sz*zeta),
                            sz*(1+sx*xi)*(1+sy*eta)] for sx,sy,sz in signs]) / 8.0
            J = np.einsum('ni,enj->eij', dN, coords)
            bad |= np.linalg.det(J) <= 1e-12
        return np.unique(conn[bad])
    for _ in range(2):
        indices = bad_nodes()
        if not len(indices):
            return 0
        bad_labels = [labels[i] for i in indices]
        part.smoothNodes(nodes=part.nodes.sequenceFromLabels(labels=bad_labels))
    if len(bad_nodes()):
        raise RuntimeError('%s: nonpositive Jacobian remains after local smoothing' % part.name)
    return len(bad_labels)


def make_profile_sketch(model, name, Z, offset, missing=False):
    p = gear_parameters(Z)
    sketch = model.ConstrainedSketch(name=name, sheetSize=max(260.0, MODULE_M * Z * 3.2))
    centers = []
    for i in range(Z):
        if missing and i == 15:
            continue
        a0 = i * p['step'] + offset
        centers.append(a0)
        left = [polar(p['rf'], a0 - p['th_root'])]
        right = []
        for k in range(N_FLANK + 1):
            rk = p['r_start'] + (p['ra'] - p['r_start']) * k / float(N_FLANK)
            th = involute_angle(rk, p)
            left.append(polar(rk, a0 - th))
            right.append(polar(rk, a0 + th))
        right.reverse()
        right.append(polar(p['rf'], a0 + p['th_root']))
        for first in range(0, len(left) - 1, SPLINE_SEGMENT_POINTS):
            sketch.Spline(points=tuple(left[first:min(first + SPLINE_SEGMENT_POINTS + 1, len(left))]))
        sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=left[-1],
                               point2=right[0], direction=COUNTERCLOCKWISE)
        for first in range(0, len(right) - 1, SPLINE_SEGMENT_POINTS):
            sketch.Spline(points=tuple(right[first:min(first + SPLINE_SEGMENT_POINTS + 1, len(right))]))
    # 相邻齿根圆弧必须首尾相接，因此统一按已有齿中心角生成。
    for idx, a0 in enumerate(centers):
        end = polar(p['rf'], a0 + p['th_root'])
        nxt = centers[(idx + 1) % len(centers)]
        if idx == len(centers) - 1 and missing:
            nxt = centers[0] + 2.0 * math.pi
        start = polar(p['rf'], nxt - p['th_root'])
        sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=end, point2=start,
                               direction=COUNTERCLOCKWISE)
    sketch.CircleByCenterPerimeter(center=(0.0, 0.0), point1=(BORE_RADIUS, 0.0))
    return sketch, p, centers


def create_gear(model, name, Z, offset, active_direction):
    missing = CASE == 'missing' and Z == Z2
    cracked = CASE == 'crack' and Z == Z2
    sk_name = 'Profile_' + name
    sketch, p, centers = make_profile_sketch(model, sk_name, Z, offset, missing)
    part = model.Part(name=name, dimensionality=THREE_D, type=DEFORMABLE_BODY)
    part.BaseSolidExtrude(sketch=sketch, depth=HALF_WIDTH)
    del model.sketches[sk_name]
    crack_info = None
    if cracked:
        front_face = next(f for f in part.faces if abs(f.pointOn[0][2]) < 1e-6)
        edge_map = {e.index: e for e in part.edges}
        up_edge = edge_map[front_face.getEdges()[0]]
        transform = part.MakeSketchTransform(sketchPlane=front_face, origin=(0.0, 0.0, 0.0),
                                             sketchUpEdge=up_edge, sketchOrientation=RIGHT)
        slot = model.ConstrainedSketch(name='CrackSlot_' + name, sheetSize=260.0, transform=transform)
        geometry = crack_geometry.crack_slot_geometry(Z=Z, angle_offset=offset)
        matrix = np.array(transform.matrix(), dtype=float).reshape(4, 3)
        local_points = []
        for point in geometry['polygon']:
            global_point = np.array([point[0], point[1], 0.0])
            local = [float(np.dot(matrix[i], global_point - matrix[3])) for i in range(3)]
            local_points.append((local[0], local[1]))
        for i, point in enumerate(local_points):
            slot.Line(point1=point, point2=local_points[(i + 1) % len(local_points)])
        crack_info = geometry['info']
        part.CutExtrude(sketchPlane=front_face, sketchPlaneSide=SIDE1, sketchUpEdge=up_edge,
                        sketchOrientation=RIGHT, sketch=slot, depth=HALF_WIDTH,
                        flipExtrudeDirection=OFF)
        del model.sketches['CrackSlot_' + name]
        tip = crack_info['tip_center_local']
        crack_faces = [f for f in part.faces if 1e-5 < f.pointOn[0][2] < HALF_WIDTH - 1e-5 and
                       math.hypot(f.pointOn[0][0] - tip[0], f.pointOn[0][1] - tip[1]) < 1.0]
        if not crack_faces:
            raise RuntimeError('Crack cut not found at expected 15-tooth root tip')
        crack_info['actual_crack_faces_near_tip'] = len(crack_faces)
        # 在槽口/槽尖周围建立小圆柱分区，避免_root圆弧与槽壁交线处生成交叉四边形。
        front_face = next(f for f in part.faces if abs(f.pointOn[0][2]) < 1e-6)
        edge_map = {e.index: e for e in part.edges}
        up_edge = edge_map[front_face.getEdges()[0]]
        transform = part.MakeSketchTransform(sketchPlane=front_face, origin=(0.0, 0.0, 0.0),
                                             sketchUpEdge=up_edge, sketchOrientation=RIGHT)
        matrix = np.array(transform.matrix(), dtype=float).reshape(4, 3)
        start_point = np.array([crack_info['start_point_local'][0], crack_info['start_point_local'][1], 0.0])
        tip_point = np.array([tip[0], tip[1], 0.0])
        center_global = 0.5 * (start_point + tip_point)
        center_local = [float(np.dot(matrix[i], center_global - matrix[3])) for i in range(3)]
        patch_sketch = model.ConstrainedSketch(name='CrackPatch_' + name, sheetSize=260.0, transform=transform)
        patch_sketch.CircleByCenterPerimeter(center=(center_local[0], center_local[1]),
                                             point1=(center_local[0] + CRACK_PATCH_RADIUS, center_local[1]))
        part.PartitionCellBySketch(cells=part.cells[:], sketch=patch_sketch,
                                   sketchPlane=front_face, sketchUpEdge=up_edge)
        del model.sketches['CrackPatch_' + name]

    # 用两条径向datum平面分出当前±3齿扇形，阻止局部0.10mm种子向整圈传播。
    # 仅大齿轮需要扇区隔离；小齿轮分区会在扫掠角点产生退化单元。
    sector_boundaries = ()
    if Z >= 50 and PARTITION_LARGE:
        sector_boundaries = (active_direction - 3.5 * gear_parameters(Z)['step'],
                             active_direction + 3.5 * gear_parameters(Z)['step'])
        for boundary in sector_boundaries:
            direction = (math.cos(boundary), math.sin(boundary))
            datum = part.DatumPlaneByThreePoints(point1=(0.0, 0.0, 0.0),
                                                 point2=(direction[0], direction[1], 0.0),
                                                 point3=(direction[0], direction[1], HALF_WIDTH))
            part.PartitionCellByDatumPlane(cells=part.cells[:], datumPlane=part.datums[datum.id])

    front_edges, contact_edges, root_edges, fine_edges, partition_edges = [], [], [], [], []
    bore_edges, axial_edges, crack_edges, crack_tip_edges = [], [], [], []
    active_centers = [a for a in centers if angular_distance(a, active_direction) <= 3.5 * p['step']]
    for edge in part.edges:
        pts = [tuple(edge.pointOn[0]), tuple(edge.pointOn[-1])]
        pt = edge.pointOn[0]
        zvals = [v[2] for v in pts]
        radial = math.hypot(pt[0], pt[1])
        if abs(zvals[1] - zvals[0]) > 1e-5 or abs(edge.getSize() - HALF_WIDTH) < 1e-5:
            axial_edges.append(edge)
        elif abs(pt[2]) < 1e-6:
            front_edges.append(edge)
            # 径向分区边不是齿面，绝不能以0.10mm沿整条半径播种。
            is_partition = False
            if math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) > 5.0:
                for boundary in sector_boundaries:
                    if (abs(pts[0][0] * math.sin(boundary) - pts[0][1] * math.cos(boundary)) < 1e-4 and
                            abs(pts[1][0] * math.sin(boundary) - pts[1][1] * math.cos(boundary)) < 1e-4):
                        is_partition = True
                        break
            if is_partition:
                partition_edges.append(edge)
                continue
            near_tip = crack_info and math.hypot(pt[0] - crack_info['tip_center_local'][0],
                                                 pt[1] - crack_info['tip_center_local'][1]) < 1.0
            if near_tip:
                crack_edges.append(edge)
                fine_edges.append(edge)
                if math.hypot(pt[0] - crack_info['tip_center_local'][0],
                              pt[1] - crack_info['tip_center_local'][1]) < 0.15:
                    crack_tip_edges.append(edge)
            elif radial < BORE_RADIUS + 0.3:
                bore_edges.append(edge)
            elif radial >= p['rf'] - 0.15:
                if abs(radial - p['rf']) <= 0.30:
                    angle = math.atan2(pt[1], pt[0])
                    if any(angular_distance(angle, a) <= 0.55 * p['step'] for a in active_centers):
                        root_edges.append(edge)
                else:
                    angle = math.atan2(pt[1], pt[0])
                    if any(angular_distance(angle, a) <= 0.55 * p['step'] for a in active_centers):
                        fine_edges.append(edge)
                        if radial < p['ra'] - 0.05:
                            contact_edges.append(edge)
    if not contact_edges or not bore_edges:
        raise RuntimeError('%s contact/bore faces empty: %d/%d' % (name, len(contact_edges), len(bore_edges)))
    if not axial_edges:
        raise RuntimeError('%s has no axial sweep edges' % name)

    # 2D横截面网格沿轴向扫掠，保证所有承载单元为六面体。
    part.seedPart(size=BODY_SIZE, deviationFactor=0.05, minSizeFactor=0.4)
    part.seedEdgeBySize(edges=fine_edges, size=TOOTH_SIZE, deviationFactor=0.04,
                        minSizeFactor=0.4, constraint=FINER)
    part.seedEdgeBySize(edges=root_edges, size=ROOT_SIZE, deviationFactor=0.05,
                        minSizeFactor=0.4, constraint=FINER)
    if partition_edges:
        part.seedEdgeBySize(edges=partition_edges, size=BODY_SIZE, deviationFactor=0.05,
                            minSizeFactor=0.4, constraint=FINER)
    part.seedEdgeBySize(edges=bore_edges, size=1.25, deviationFactor=0.05,
                        minSizeFactor=0.5, constraint=FINER)
    if crack_edges:
        part.seedEdgeBySize(edges=crack_edges, size=CRACK_SIZE, deviationFactor=0.02,
                            minSizeFactor=0.25, constraint=FINER)
    if crack_tip_edges:
        part.seedEdgeBySize(edges=crack_tip_edges, size=CRACK_TIP_SIZE, deviationFactor=0.01,
                            minSizeFactor=0.2, constraint=FINER)
    axial_end1 = [edge for edge in axial_edges if edge.pointOn[0][2] < HALF_WIDTH / 2.0]
    axial_end2 = [edge for edge in axial_edges if edge.pointOn[0][2] >= HALF_WIDTH / 2.0]
    if axial_end1:
        part.seedEdgeByBias(biasMethod=SINGLE, end1Edges=axial_end1,
                            minSize=0.50, maxSize=1.05, constraint=FINER)
    if axial_end2:
        part.seedEdgeByBias(biasMethod=SINGLE, end2Edges=axial_end2,
                            minSize=0.50, maxSize=1.05, constraint=FINER)
    axial_labels = {e.index for e in axial_edges}
    front_labels = {e.index for e in front_edges}
    front_faces = [f for f in part.faces if all(e in front_labels for e in f.getEdges())]
    if not front_faces:
        raise RuntimeError('No sweep source face')
    # 3D拉伸实体默认采用六面体扫掠；显式C3D8R并在生成后断言无四面体。
    part.setMeshControls(regions=part.cells[:], elemShape=HEX, technique=SWEEP, minTransition=ON, algorithm=MEDIAL_AXIS)
    part.setElementType(regions=(part.cells[:],),
                        elemTypes=(mesh.ElemType(elemCode=C3D8R, elemLibrary=STANDARD,
                                                 hourglassControl=ENHANCED),))

    # 面心Z位于两端面之间的是拉伸侧面；按径号和齿角分类。
    bore_side, contact_side = [], []
    for face in part.faces:
        center = part.getCentroid(faces=FaceArray([face]))
        if not (1e-5 < center[2] < HALF_WIDTH - 1e-5):
            continue
        radial = math.hypot(center[0], center[1])
        if radial < BORE_RADIUS + 0.3:
            bore_side.append(face)
        elif p["rf"] + 0.02 < radial < p["ra"] - 0.05:
            angle = math.atan2(center[1], center[0])
            if any(angular_distance(angle, b) < 0.05 * p["step"] for b in sector_boundaries):
                continue
            if any(angular_distance(angle, a) <= 0.55 * p["step"] for a in active_centers):
                if not (crack_info and math.hypot(center[0] - crack_info['tip_center_local'][0],
                                                  center[1] - crack_info['tip_center_local'][1]) < 0.5):
                    contact_side.append(face)
    if not bore_side or not contact_side:
        raise RuntimeError("side classification failed bore=%d contact=%d" %
                           (len(bore_side), len(contact_side)))
    part.Surface(side1Faces=FaceArray(bore_side), name="Surf_Bore")
    part.Surface(side1Faces=FaceArray(contact_side), name="Surf_Teeth")
    mid_faces = [f for f in part.faces if abs(f.pointOn[0][2] - HALF_WIDTH) < 1e-5]
    if not mid_faces:
        raise RuntimeError('mid face empty z=%r' % ([f.pointOn[0][2] for f in part.faces],))
    part.Set(faces=FaceArray(mid_faces), name='Set_Symmetry')
    if os.environ.get('TVMS3D_SKIP_MESH', '0') == '1':
        return part, dict(elements=0, nodes=0, active_tooth_centers_deg=[math.degrees(a) for a in active_centers],
                          contact_faces=len(contact_side), bore_faces=len(bore_side),
                          fine_edge_lengths=[e.getSize() for e in fine_edges],
                          root_edge_lengths=[e.getSize() for e in root_edges],
                          front_edge_count=len(front_edges), axial_edge_count=len(axial_edges),
                          element_code='C3D8R', all_elements_hex=True, mesh_skipped=True)
    part.generateMesh()
    if len(part.elements) == 0:
        raise RuntimeError('%s generated zero elements' % name)
    smoothed = smooth_nonpositive_jacobian(part) if SMOOTH_BAD else -1
    bad = [e.index for e in part.elements if e.type != C3D8R]
    if bad:
        raise RuntimeError('Non-C3D8R elements in load path: %d' % len(bad))
    return part, dict(elements=len(part.elements), nodes=len(part.nodes),
                      active_tooth_centers_deg=[math.degrees(a) for a in active_centers],
                      contact_faces=len(part.surfaces['Surf_Teeth'].faces),
                      bore_faces=len(part.surfaces['Surf_Bore'].faces),
                      axial_layers=AXIAL_LAYERS,
                      axial_bias_min_mm=0.50, axial_bias_max_mm=1.05,
                      axial_node_layers=len({round(n.coordinates[2], 6) for n in part.nodes}),
                      front_edge_count=len(front_edges), fine_edge_count=len(fine_edges),
                      root_edge_count=len(root_edges), axial_edge_count=len(axial_edges),
                      element_code='C3D8R',
                      crack_geometry=crack_info, crack_mesh_mm=CRACK_SIZE if cracked else None,
                      crack_tip_mesh_mm=CRACK_TIP_SIZE if cracked else None,
                      all_elements_hex=True, locally_smoothed_nodes=smoothed)


def build():
    os.makedirs(WORKDIR, exist_ok=True)
    os.chdir(WORKDIR)
    for j in list(mdb.jobs.keys()):
        del mdb.jobs[j]
    for m in list(mdb.models.keys()):
        if m.startswith('Model-TVMS3D'):
            del mdb.models[m]
    model = mdb.Model(name='Model-TVMS3D-%s' % CASE)
    material = model.Material(name='S45C')
    material.Density(table=((7.85e-9,),))
    material.Elastic(table=((206000.0, 0.3),))
    model.HomogeneousSolidSection(name='Sec_S45C', material='S45C')
    phase_rad = math.radians(PHASE_DEG)
    if CASE == 'healthy':
        offset1 = phase_rad
        offset2 = math.pi + math.pi / Z2 - (Z1 / Z2) * phase_rad
    else:
        # 与2D故障脚本逐字一致：两轮同时平移半齿距，15号齿中心过连心线。
        offset1 = phase_rad + math.pi / Z1
        offset2 = math.pi - 15 * 2.0 * math.pi / Z2 - (Z1 / Z2) * phase_rad
    part29, info29 = create_gear(model, 'Gear_29', Z1, offset1, 0.0)
    part95, info95 = create_gear(model, 'Gear_95', Z2, offset2, math.pi)
    for part in (part29, part95):
        region = part.Set(cells=part.cells[:], name='AllCells_' + part.name)
        part.SectionAssignment(region=region, sectionName='Sec_S45C')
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
    for inst, rpset, cname in ((inst29, set_rp1, 'Coup_29'), (inst95, set_rp2, 'Coup_95')):
        model.Coupling(name=cname, controlPoint=rpset, surface=inst.surfaces['Surf_Bore'],
                       influenceRadius=WHOLE_SURFACE, couplingType=KINEMATIC,
                       u1=ON, u2=ON, ur3=ON)
        model.DisplacementBC(name='Sym-' + inst.name, createStepName='Initial',
                             region=inst.sets['Set_Symmetry'], u3=0.0)
        model.DisplacementBC(name='Axis-' + inst.name, createStepName='Initial', region=rpset,
                             u3=0.0, ur1=0.0, ur2=0.0)
    contact = model.ContactProperty('IntProp-Gear')
    contact.TangentialBehavior(formulation=FRICTIONLESS)
    contact.NormalBehavior(pressureOverclosure=HARD, allowSeparation=ON)
    model.SurfaceToSurfaceContactStd('Int-Contact', 'Initial', inst29.surfaces['Surf_Teeth'],
                                     inst95.surfaces['Surf_Teeth'], FINITE, 'IntProp-Gear')
    model.StaticStep(name='Preload', previous='Initial', nlgeom=ON,
                     initialInc=0.1, minInc=1e-8, maxInc=1.0, maxNumInc=100)
    model.fieldOutputRequests['F-Output-1'].setValues(variables=('S', 'U'), numIntervals=1)
    model.DisplacementBC(name='Pre-RP1', createStepName='Preload', region=set_rp1,
                         u1=0.0, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)
    model.DisplacementBC(name='Pre-RP2', createStepName='Preload', region=set_rp2,
                         u1=0.0, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=PRELOAD_ANGLE)
    model.StaticStep(name='Load', previous='Preload', nlgeom=ON, timePeriod=0.125,
                     initialInc=0.01, minInc=1e-9, maxInc=0.0125, maxNumInc=200)
    model.fieldOutputRequests['F-Output-1'].setValues(variables=('S', 'U'), numIntervals=1)
    model.TabularAmplitude(name='Amp-Input', timeSpan=STEP, data=((0.0, 0.0), (0.125, 1.0)))
    model.boundaryConditions['Pre-RP1'].setValuesInStep(stepName='Load', ur3=ROTATION_RANGE,
                                                       amplitude='Amp-Input')
    model.boundaryConditions['Pre-RP2'].setValuesInStep(stepName='Load', ur3=PRELOAD_ANGLE)
    for rpname, rpset in (('Set_RP1', set_rp1), ('Set_RP2', set_rp2)):
        model.HistoryOutputRequest(name='H-' + rpname, createStepName='Load',
                                   variables=('U1', 'U2', 'U3', 'UR3', 'RM3'),
                                   numIntervals=OUTPUT_INTERVALS, timeMarks=OFF, region=rpset)
    assembly.regenerate()
    job = mdb.Job(name=JOB_NAME, model=model.name, type=ANALYSIS,
                  description='S1 3D %s phase %.8f deg half-width symmetry' % (CASE, PHASE_DEG),
                  numCpus=CPUS, numDomains=CPUS, multiprocessingMode=DEFAULT)
    job.writeInput(consistencyChecking=OFF)
    if os.environ.get('TVMS3D_SAVE_CAE', '0') == '1':
        mdb.saveAs(pathName=os.path.join(WORKDIR, JOB_NAME + '.cae'))
    metadata = dict(job_name=JOB_NAME, model_name=model.name, case=CASE, phase_deg=PHASE_DEG,
                    phase_rad=phase_rad, phase_zero_definition='tooth15_center_on_line_of_centers',
                    full_cycle_offset_deg=192.4137931034483, z1=Z1, z2=Z2,
                    module_mm=MODULE_M, pressure_angle_deg=ALPHA_DEG,
                    full_width_mm=GEAR_WIDTH, half_width_symmetry=True, modeled_width_mm=HALF_WIDTH,
                    reaction_scale_to_full_width=2.0, center_distance_mm=CENTER_DIST,
                    load_torque_Nmm=LOAD_TORQUE_NMM, rotation_range_rad=ROTATION_RANGE,
                    preload_angle_rad=PRELOAD_ANGLE, output_intervals=OUTPUT_INTERVALS,
                    max_increment=0.0125, load_step_timePeriod=0.125, n_flank=N_FLANK,
                    spline_segment_points=SPLINE_SEGMENT_POINTS, tooth_size_mm=TOOTH_SIZE,
                    root_size_mm=ROOT_SIZE, body_size_mm=BODY_SIZE, crack_size_mm=CRACK_SIZE,
                    axial_layers=AXIAL_LAYERS, partition_large_gear=PARTITION_LARGE,
                    element_code='C3D8R', cpus=CPUS,
                    contact='SurfaceToSurfaceContactStd_FRICTLESS_HARD_FINITE_SLIDING',
                    stiffness_method='tangent_5_50pct', gear29=info29, gear95=info95,
                    input_path=os.path.join(WORKDIR, JOB_NAME + '.inp'),
                    cae_path=os.path.join(WORKDIR, JOB_NAME + '.cae') if os.environ.get('TVMS3D_SAVE_CAE', '0') == '1' else '')
    with open(JOB_NAME + '_meta.json', 'w', encoding='utf-8') as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    print('[TVMS3D_BUILD_OK]')
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == '__main__':
    try:
        build()
    except Exception:
        os.makedirs(WORKDIR, exist_ok=True)
        with open(os.path.join(WORKDIR, JOB_NAME + '_build_error.txt'), 'w', encoding='utf-8') as handle:
            traceback.print_exc(file=handle)
        raise
