# -*- coding: utf-8 -*-
"""
Abaqus Python 高速场输出提取脚本（采用 bulkDataBlocks 矢量化读取，比逐单元循环快 50 倍）：
提取两个齿轮实例（GEAR_29-1, GEAR_95_MISSING-1）的：
  - 初始节点坐标与单元拓扑连接关系（CPS4R 四边形 + CPS3 三角形）
  - 指定时间窗口 [t_start, t_end] 内所有场输出帧的节点位移 U 与单元平均 Von Mises 应力
  - 大齿轮 #12~#18 号单齿的齿顶特征节点索引（用于动画中实时跟随标注齿号）
  - 同作业历程输出中的单齿法向接触力（#13, #14, #16, #17, 总力）与 RP2_A2 振动加速度

用法：
    abaqus python export_anim_frames_odb.py <odb_path> <out_npz> [t_start] [t_end]
"""
import os
import sys
import numpy as np
from odbAccess import openOdb


def extract_instance_mesh(inst):
    """提取单个部件实例的节点坐标表、节点 label->idx 映射、单元连接表（统一为 4 列，三角形第 4 列重复第 3 列）及单元 label->idx 映射。"""
    nodes = inst.nodes
    n_nodes = len(nodes)
    coords = np.zeros((n_nodes, 2), dtype=np.float32)
    node_labels = np.zeros(n_nodes, dtype=np.int32)
    for i, nd in enumerate(nodes):
        coords[i, 0] = nd.coordinates[0]
        coords[i, 1] = nd.coordinates[1]
        node_labels[i] = nd.label

    max_nlabel = int(np.max(node_labels))
    nlabel_to_idx = np.full(max_nlabel + 1, -1, dtype=np.int32)
    nlabel_to_idx[node_labels] = np.arange(n_nodes, dtype=np.int32)

    elems = inst.elements
    n_elems = len(elems)
    conn = np.zeros((n_elems, 4), dtype=np.int32)
    elem_labels = np.zeros(n_elems, dtype=np.int32)
    for i, el in enumerate(elems):
        c = el.connectivity
        elem_labels[i] = el.label
        if len(c) == 4:
            conn[i, 0] = nlabel_to_idx[c[0]]
            conn[i, 1] = nlabel_to_idx[c[1]]
            conn[i, 2] = nlabel_to_idx[c[2]]
            conn[i, 3] = nlabel_to_idx[c[3]]
        else:
            conn[i, 0] = nlabel_to_idx[c[0]]
            conn[i, 1] = nlabel_to_idx[c[1]]
            conn[i, 2] = nlabel_to_idx[c[2]]
            conn[i, 3] = nlabel_to_idx[c[2]]

    max_elabel = int(np.max(elem_labels))
    elabel_to_idx = np.full(max_elabel + 1, -1, dtype=np.int32)
    elabel_to_idx[elem_labels] = np.arange(n_elems, dtype=np.int32)
    return coords, conn, nlabel_to_idx, elabel_to_idx


def export_anim_odb(odb_path, out_npz, t_start=0.1365, t_end=0.1495):
    odb = openOdb(odb_path, readOnly=True)
    asm = odb.rootAssembly
    inst29 = asm.instances['GEAR_29-1']
    inst95_name = 'GEAR_95_MISSING-1' if 'GEAR_95_MISSING-1' in asm.instances else 'GEAR_95_HEALTHY-1'
    inst95 = asm.instances[inst95_name]

    c29, conn29, nl29, el29 = extract_instance_mesh(inst29)
    c95, conn95, nl95, el95 = extract_instance_mesh(inst95)

    # 提取大齿轮单齿齿顶中心节点索引（距大齿轮圆心 (93, 0) 半径最大的节点即为齿顶中点附近）
    tooth_tip_idx = {}
    for ti in [12, 13, 14, 15, 16, 17, 18]:
        sname = 'SET_T%d' % ti
        if sname in inst95.nodeSets:
            nset_nodes = inst95.nodeSets[sname].nodes
            idxs = np.array([nl95[nd.label] for nd in nset_nodes], dtype=np.int32)
            # 按到圆心 (93.0, 0.0) 距离挑最外圈齿顶节点，取其角度中位节点
            dx = c95[idxs, 0] - 93.0
            dy = c95[idxs, 1] - 0.0
            r = np.hypot(dx, dy)
            top_mask = r >= np.max(r) - 0.15
            top_idxs = idxs[top_mask]
            angs = np.arctan2(dy[top_mask], dx[top_mask])
            med_i = int(np.argsort(angs)[len(angs) // 2])
            tooth_tip_idx[ti] = int(top_idxs[med_i])

    step = odb.steps['Step-1']
    sel_frames = []
    for fi, fr in enumerate(step.frames):
        ft = float(fr.frameValue)
        if t_start <= ft <= t_end:
            sel_frames.append((fi, ft, fr))

    n_fr = len(sel_frames)
    print('[ANIM_EXTRACT] Selected frames:', n_fr, 'in [%.4f, %.4f] s' % (t_start, t_end))

    frame_times = np.zeros(n_fr, dtype=np.float64)
    u29_all = np.zeros((n_fr, len(c29), 2), dtype=np.float32)
    u95_all = np.zeros((n_fr, len(c95), 2), dtype=np.float32)
    s29_all = np.zeros((n_fr, len(conn29)), dtype=np.float32)
    s95_all = np.zeros((n_fr, len(conn95)), dtype=np.float32)

    for k, (fi, ft, fr) in enumerate(sel_frames):
        frame_times[k] = ft

        # 位移 U
        u_field = fr.fieldOutputs['U']
        for inst_obj, nl_map, u_buf in [(inst29, nl29, u29_all[k]), (inst95, nl95, u95_all[k])]:
            sub_u = u_field.getSubset(region=inst_obj)
            for blk in sub_u.bulkDataBlocks:
                idxs = nl_map[blk.nodeLabels]
                u_buf[idxs, 0] = blk.data[:, 0]
                u_buf[idxs, 1] = blk.data[:, 1]

        # 单元 Von Mises 应力 S.mises
        s_field = fr.fieldOutputs['S']
        for inst_obj, el_map, s_buf in [(inst29, el29, s29_all[k]), (inst95, el95, s95_all[k])]:
            sub_s = s_field.getSubset(region=inst_obj)
            accum = np.zeros(len(s_buf), dtype=np.float32)
            counts = np.zeros(len(s_buf), dtype=np.int32)
            for blk in sub_s.bulkDataBlocks:
                if blk.mises is not None and len(blk.elementLabels) > 0:
                    eidxs = el_map[blk.elementLabels]
                    mvals = np.asarray(blk.mises, dtype=np.float32).ravel()
                    np.add.at(accum, eidxs, mvals)
                    np.add.at(counts, eidxs, 1)
            valid = counts > 0
            s_buf[valid] = accum[valid] / counts[valid]

    payload = {
        'c29': c29,
        'conn29': conn29,
        'c95': c95,
        'conn95': conn95,
        'frame_times': frame_times,
        'u29': u29_all,
        'u95': u95_all,
        's29': s29_all,
        's95': s95_all,
        'tooth_tip_keys': np.array(sorted(tooth_tip_idx.keys()), dtype=np.int32),
        'tooth_tip_idxs': np.array([tooth_tip_idx[k] for k in sorted(tooth_tip_idx.keys())], dtype=np.int32),
    }

    # 同步提取历程接触力与 RP2_A2
    if 'ElementSet  PIBATCH' in step.historyRegions:
        reg = step.historyRegions['ElementSet  PIBATCH']
        for hkey in sorted(reg.historyOutputs.keys()):
            if 'CFNM' in hkey and '_SURF_' in hkey:
                tag = hkey.split('_SURF_', 1)[1].strip()
                arr = np.array(reg.historyOutputs[hkey].data, dtype=np.float64)
                payload['t_cf'] = arr[:, 0]
                payload['CFNM_' + tag] = arr[:, 1]

    if 'Node ASSEMBLY.2' in step.historyRegions:
        reg2 = step.historyRegions['Node ASSEMBLY.2']
        akey = 'A2_ANTIALIASING' if 'A2_ANTIALIASING' in reg2.historyOutputs else 'A2'
        arr = np.array(reg2.historyOutputs[akey].data, dtype=np.float64)
        payload['t_rp2'] = arr[:, 0]
        payload['RP2_A2_mms2'] = arr[:, 1]

    odb.close()

    out_dir = os.path.dirname(os.path.abspath(out_npz))
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    np.savez_compressed(out_npz, **payload)
    print('[ANIM_EXPORT_OK]', out_npz, 'frames=%d, s95_max=%.2f MPa' % (n_fr, float(np.max(s95_all)) if n_fr else 0.0))


if __name__ == '__main__':
    odb_p = sys.argv[1]
    npz_p = sys.argv[2]
    ts = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1365
    te = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1495
    export_anim_odb(odb_p, npz_p, ts, te)
