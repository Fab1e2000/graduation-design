# -*- coding: utf-8 -*-
"""
Abaqus Python 脚本：从 v3 显式动力学 ODB 提取全量历程输出（四通道振动、轴承支反力、能量、总/单齿接触力），
保存为压缩 .npz 文件，供后续 Python 3.11 (scipy) 零相位抗混叠降采样并导出标准 12800 Hz CSV。

用法：
    abaqus python export_stage1_v3_odb.py <odb_path> <out_npz_path>
"""
import os
import sys
import numpy as np
from odbAccess import openOdb


def _to_arrays(hist_obj):
    arr = np.array(hist_obj.data, dtype=np.float64)
    return arr[:, 0], arr[:, 1]


def export_odb_to_npz(odb_path, out_npz):
    odb = openOdb(odb_path, readOnly=True)
    step = odb.steps['Step-1']
    payload = {}

    # 1. 四通道节点加速度（RP1 = Node ASSEMBLY.1, RP2 = Node ASSEMBLY.2）
    for rp_idx, rp_name in [('1', 'RP1'), ('2', 'RP2')]:
        reg = step.historyRegions['Node ASSEMBLY.' + rp_idx]
        for var in ['A1', 'A2', 'V1', 'V2', 'U1', 'U2', 'RF1', 'RF2']:
            key = var + '_ANTIALIASING'
            if key not in reg.historyOutputs:
                key = var
            if key in reg.historyOutputs:
                t, v = _to_arrays(reg.historyOutputs[key])
                if 't_rp' not in payload:
                    payload['t_rp'] = t
                payload['%s_%s' % (rp_name, var)] = v

    # 2. 轴承连接器支反力（Element ASSEMBLY.1 = RP1, Element ASSEMBLY.2 = RP2）
    for el_idx, rp_name in [('1', 'RP1'), ('2', 'RP2')]:
        rkey = 'Element ASSEMBLY.' + el_idx
        if rkey in step.historyRegions:
            reg = step.historyRegions[rkey]
            for var in ['CTF1', 'CTF2']:
                key = var + '_ANTIALIASING'
                if key not in reg.historyOutputs:
                    key = var
                if key in reg.historyOutputs:
                    t, v = _to_arrays(reg.historyOutputs[key])
                    if 't_bearing' not in payload:
                        payload['t_bearing'] = t
                    payload['%s_%s' % (rp_name, var)] = v

    # 3. 能量平衡
    if 'Assembly ASSEMBLY' in step.historyRegions:
        reg = step.historyRegions['Assembly ASSEMBLY']
        for var in ['ALLIE', 'ALLKE', 'ALLWK', 'ETOTAL']:
            if var in reg.historyOutputs:
                t, v = _to_arrays(reg.historyOutputs[var])
                if 't_energy' not in payload:
                    payload['t_energy'] = t
                payload['ENERGY_' + var] = v

    # 4. 齿面接触力（整圈总接触力 + 局部单齿接触力）
    if 'ElementSet  PIBATCH' in step.historyRegions:
        reg = step.historyRegions['ElementSet  PIBATCH']
        for hkey in sorted(reg.historyOutputs.keys()):
            # 例如: 'CFNM_ANTIALIASING on surface ASSEMBLY_GEAR_95_HEALTHY-1_SURF_T14'
            if ' on surface ' not in hkey:
                continue
            var_part, surf_part = hkey.split(' on surface ', 1)
            var_clean = var_part.replace('_ANTIALIASING', '').strip()
            # 提取 SURF_ 之后的部分，如 'TEETH', 'T14', 'T15'
            if '_SURF_' in surf_part:
                tag = surf_part.split('_SURF_', 1)[1].strip()
            else:
                tag = surf_part.strip()
            t, v = _to_arrays(reg.historyOutputs[hkey])
            if 't_cf' not in payload:
                payload['t_cf'] = t
            payload['CF_%s_%s' % (tag, var_clean)] = v

    odb.close()

    out_dir = os.path.dirname(os.path.abspath(out_npz))
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    np.savez_compressed(out_npz, **payload)
    print('[EXPORT_ODB_OK]', out_npz, 'keys:', len(payload))


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('Usage: abaqus python export_stage1_v3_odb.py <odb_path> <out_npz_path>')
        sys.exit(1)
    export_odb_to_npz(sys.argv[1], sys.argv[2])
