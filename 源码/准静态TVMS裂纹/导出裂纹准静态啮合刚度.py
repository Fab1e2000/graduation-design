# -*- coding: utf-8 -*-
"""
从单个准静态 TVMS/STE ODB 中提取参考点转角和反力矩，并计算刚度。

用法（Abaqus Python）：
  abaqus python 导出准静态啮合刚度.py <odb> <csv> <mode> <phase_deg> <tooth_size_mm>
"""
import csv
import json
import math
import os
import sys

import numpy as np
from odbAccess import openOdb


Z1 = 29.0
Z2 = 95.0
MODULE_MM = 1.5
ALPHA_DEG = 20.0
TORQUE_NMM = 10000.0
RB1_MM = 0.5 * MODULE_MM * Z1 * math.cos(math.radians(ALPHA_DEG))
RB2_MM = 0.5 * MODULE_MM * Z2 * math.cos(math.radians(ALPHA_DEG))


def find_region(step, set_name):
    for region in step.historyRegions.values():
        description = getattr(region, 'description', '')
        if set_name in description:
            return region
    raise KeyError('未找到历史输出区域: %s' % set_name)


def last_value(region, variable_name):
    output = region.historyOutputs[variable_name]
    data = output.data
    if not data:
        raise ValueError('%s 没有历史数据' % variable_name)
    return float(data[-1][1])


def write_result(row, csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, 'w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    with open(csv_path + '.json', 'w', encoding='utf-8') as handle:
        json.dump(row, handle, ensure_ascii=False, indent=2)


def export_one(odb_path, csv_path, mode, phase_deg, tooth_size_mm):
    odb = openOdb(odb_path, readOnly=True)
    try:
        step_name = 'Load' if 'Load' in odb.steps else list(odb.steps.keys())[-1]
        step = odb.steps[step_name]
        rp1 = find_region(step, 'SET_RP1')
        rp2 = find_region(step, 'SET_RP2')

        theta1 = last_value(rp1, 'UR3')
        theta2 = last_value(rp2, 'UR3')
        reaction1 = last_value(rp1, 'RM3')
        reaction2 = last_value(rp2, 'RM3')

        row = {
            'mode': mode,
            'phase_deg': float(phase_deg),
            'phase_rad': math.radians(float(phase_deg)),
            'tooth_size_mm': float(tooth_size_mm),
            'theta1_rad': theta1,
            'theta2_rad': theta2,
            'reaction1_Nmm': reaction1,
            'reaction2_Nmm': reaction2,
            'torque_Nmm': TORQUE_NMM,
            'rb1_mm': RB1_MM,
            'rb2_mm': RB2_MM,
            'valid': True,
            'contact_active': True,
            'fit_point_count': 0,
            'quality_note': '',
        }

        if mode == 'tvms_disp':
            theta_data = rp1.historyOutputs['UR3'].data
            reaction_data = rp1.historyOutputs['RM3'].data
            time_s = np.array([item[0] for item in theta_data], dtype=float)
            theta = np.array([item[1] for item in theta_data], dtype=float)
            reaction = np.array([item[1] for item in reaction_data], dtype=float)
            reaction_abs = np.abs(reaction)

            order = np.argsort(theta)
            theta_sorted = theta[order]
            reaction_sorted = reaction_abs[order]
            reaction_envelope = np.maximum.accumulate(reaction_sorted)

            if reaction_envelope[-1] < TORQUE_NMM:
                row.update({
                    'valid': False, 'contact_active': False,
                    'max_reaction_Nmm': float(reaction_envelope[-1]),
                    'quality_note': 'target_torque_not_reached',
                })
                write_result(row, csv_path)
                raise ValueError('当前转角范围未达到 10 N·m，最大反力矩仅 %.2f N·mm；已保存无效相位记录' % reaction_envelope[-1])

            theta_target = float(np.interp(TORQUE_NMM, reaction_envelope, theta_sorted))

            # 接触建立段不能计入弹性刚度。先用 5%～50% 最大反力矩区间
            # 拟合线性段，再由零载荷截距得到接触建立后的 STE。
            fit_mask = (
                (reaction_abs >= 0.05 * reaction_envelope[-1])
                & (reaction_abs <= 0.50 * reaction_envelope[-1])
            )
            row['fit_point_count'] = int(np.count_nonzero(fit_mask))
            if np.count_nonzero(fit_mask) >= 3:
                slope, intercept = np.polyfit(theta[fit_mask], reaction_abs[fit_mask], 1)
                if slope <= 0:
                    raise ValueError('反力矩—转角拟合斜率为负')
                theta_contact = float(-intercept / slope)
                ste_rad = theta_target - theta_contact
                k_theta = float(slope)
                k_theta_secant = TORQUE_NMM / ste_rad if abs(ste_rad) > 1e-16 else 0.0
                stiffness_method = 'tangent_5_50pct'
            else:
                above = np.where(reaction_abs >= max(100.0, 0.01 * reaction_envelope[-1]))[0]
                if len(above) == 0:
                    raise ValueError('未检测到接触建立')
                theta_contact = float(theta[above[0]])
                ste_rad = theta_target - theta_contact
                k_theta = TORQUE_NMM / ste_rad if abs(ste_rad) > 1e-16 else 0.0
                k_theta_secant = k_theta
                stiffness_method = 'secant_after_contact'

            deformation_mm = abs(ste_rad) * RB1_MM
            load_n = TORQUE_NMM / RB1_MM
            k_line_n_m = k_theta / (RB1_MM ** 2) * 1000.0
            k_line_secant_n_m = k_theta_secant / (RB1_MM ** 2) * 1000.0

            curve_path = csv_path.replace('.csv', '_曲线.csv')
            with open(curve_path, 'w', encoding='utf-8-sig', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['time_s', 'theta1_rad', 'reaction1_Nmm', 'reaction_abs_Nmm'])
                for ti, thi, mi in zip(time_s, theta, reaction):
                    writer.writerow([ti, thi, mi, abs(mi)])

            row.update({
                'theta1_rad': theta_target,
                'theta2_rad': float(theta2),
                'reaction1_Nmm': float(reaction[-1]),
                'reaction2_Nmm': float(reaction2),
                'relative_rotation_rad': ste_rad,
                'mesh_deformation_mm': deformation_mm,
                'mesh_load_n': load_n,
                'km_N_m': k_line_n_m,
                'km_secant_N_m': k_line_secant_n_m,
                'ktheta_Nmm_rad': k_theta,
                'ktheta_secant_Nmm_rad': k_theta_secant,
                'theta_contact_rad': theta_contact,
                'ste_rad': ste_rad,
                'ste_mm': ste_rad * RB1_MM,
                'stiffness_method': stiffness_method,
                'max_reaction_Nmm': float(reaction_envelope[-1]),
                'curve_csv': curve_path,
            })
        elif mode == 'tvms':
            relative_rotation = theta1 - theta2
            deformation_mm = abs(relative_rotation) * RB1_MM
            load_n = TORQUE_NMM / RB1_MM
            k_line_n_m = load_n / deformation_mm * 1000.0 if deformation_mm > 1e-16 else 0.0
            k_theta_nmm_rad = TORQUE_NMM / relative_rotation if abs(relative_rotation) > 1e-16 else 0.0
            row.update({
                'relative_rotation_rad': relative_rotation,
                'mesh_deformation_mm': deformation_mm,
                'mesh_load_n': load_n,
                'km_N_m': k_line_n_m,
                'ktheta_Nmm_rad': k_theta_nmm_rad,
                'ste_rad': 0.0,
            })
        elif mode == 'ste':
            ste_rad = theta2 + (Z1 / Z2) * theta1
            ste_mm = ste_rad * RB2_MM
            row.update({
                'relative_rotation_rad': theta1 - theta2,
                'mesh_deformation_mm': abs(ste_mm),
                'mesh_load_n': TORQUE_NMM / RB2_MM,
                'km_N_m': 0.0,
                'ktheta_Nmm_rad': 0.0,
                'ste_rad': ste_rad,
                'ste_mm': ste_mm,
            })
        else:
            raise ValueError('mode 必须是 tvms_disp、tvms 或 ste')

        write_result(row, csv_path)
        print(json.dumps(row, ensure_ascii=False, indent=2))
    finally:
        odb.close()


if __name__ == '__main__':
    if len(sys.argv) != 6:
        print('用法: abaqus python 导出准静态啮合刚度.py <odb> <csv> <tvms_disp|tvms|ste> <phase_deg> <tooth_size_mm>')
        sys.exit(2)
    export_one(sys.argv[1], sys.argv[2], sys.argv[3].lower(), float(sys.argv[4]), float(sys.argv[5]))
