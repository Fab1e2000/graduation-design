# -*- coding: utf-8 -*-
"""
从单个 2D 准静态 ODB 中导出完整原始 M-θ 曲线与收敛元数据（Abaqus Python）。
不在此阶段做武断截断，确保所有原始加载点永久保留、支持后续任意多负载查表。

用法：
  abaqus python 导出原始曲线.py <odb_path> <meta_json> <out_curve_csv> <out_summary_json>
"""
import csv
import json
import os
import sys

from odbAccess import openOdb


def find_region(step, set_name):
    for region in step.historyRegions.values():
        desc = getattr(region, 'description', '')
        if set_name in desc:
            return region
    raise KeyError('未找到历史输出区域: %s' % set_name)


def export_raw(odb_path, meta_path, curve_csv, summary_json):
    with open(meta_path, 'r', encoding='utf-8-sig') as h:
        meta = json.load(h)

    odb = openOdb(odb_path, readOnly=True)
    try:
        step = odb.steps['Load']
        rp1 = find_region(step, 'SET_RP1')
        rp2 = find_region(step, 'SET_RP2')

        ur1 = rp1.historyOutputs['UR3'].data
        rm1 = rp1.historyOutputs['RM3'].data
        ur2 = rp2.historyOutputs['UR3'].data
        rm2 = rp2.historyOutputs['RM3'].data

        n = min(len(ur1), len(rm1), len(ur2), len(rm2))
        if n < 5:
            raise ValueError('历史输出点数过少: %d' % n)

        os.makedirs(os.path.dirname(os.path.abspath(curve_csv)), exist_ok=True)
        max_m = 0.0
        end_t = 0.0
        with open(curve_csv, 'w', encoding='utf-8-sig', newline='') as h:
            writer = csv.writer(h)
            writer.writerow([
                'time_s', 'theta1_rad', 'theta2_rad',
                'reaction1_Nmm', 'reaction2_Nmm', 'reaction_abs_Nmm'
            ])
            for i in range(n):
                ti = float(ur1[i][0])
                th1 = float(ur1[i][1])
                th2 = float(ur2[i][1])
                m1 = float(rm1[i][1])
                m2 = float(rm2[i][1])
                m_abs = abs(m1)
                if m_abs > max_m:
                    max_m = m_abs
                end_t = ti
                writer.writerow([ti, th1, th2, m1, m2, m_abs])

        # 裂纹开口检查：仅对裂纹工况额外记录最终载荷步槽口附近最大位移幅值提示
        summary = {
            'job_name': meta['job_name'],
            'case': meta['case'],
            'group': meta.get('group', meta['case']),
            'phase_deg': float(meta['phase_deg']),
            'tooth_size_mm': float(meta['tooth_size_mm']),
            'gear29_elements': int(meta['gear29']['elements']),
            'gear95_elements': int(meta['gear95']['elements']),
            'n_points': int(n),
            'end_time_s': float(end_t),
            'converged': bool(end_t >= 0.999),
            'max_reaction_Nmm': float(max_m),
            'curve_csv': os.path.basename(curve_csv),
        }
        with open(summary_json, 'w', encoding='utf-8') as h:
            json.dump(summary, h, ensure_ascii=False, indent=2)
        print('[EXPORT_OK] %s n=%d end_t=%.4f maxM=%.1f Nmm' % (
            meta['job_name'], n, end_t, max_m
        ))
    finally:
        odb.close()


if __name__ == '__main__':
    if len(sys.argv) != 5:
        print('用法: abaqus python 导出原始曲线.py <odb> <meta_json> <out_curve_csv> <out_summary_json>')
        sys.exit(2)
    export_raw(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
