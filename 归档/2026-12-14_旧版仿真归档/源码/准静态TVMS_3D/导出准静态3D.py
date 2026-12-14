# -*- coding: utf-8 -*-
"""3D ODB后处理：RM3由半齿宽乘2折回全齿宽；列名与2D正式表一致。"""
import csv
import json
import math
import os
import sys
import numpy as np
from odbAccess import openOdb

TOOTH_SIZE = float(os.environ.get('TVMS3D_TOOTH_SIZE_MM', '0.10'))
ANALYSIS_COMPLETED = os.environ.get('TVMS3D_ANALYSIS_COMPLETED', '0') == '1'

RB1_MM = 0.5 * 1.5 * 29 * math.cos(math.radians(20.0))
RB2_MM = 0.5 * 1.5 * 95 * math.cos(math.radians(20.0))
TORQUE_NMM = 10000.0
WIDTH_SCALE = 2.0


def find_region(step, name):
    for region in step.historyRegions.values():
        if name in getattr(region, 'description', '').upper():
            return region
    raise KeyError(name)


def export_one(odb_path, csv_path, phase_deg):
    odb = openOdb(odb_path, readOnly=True)
    try:
        step = odb.steps['Load']
        rp1, rp2 = find_region(step, 'SET_RP1'), find_region(step, 'SET_RP2')
        theta = np.array([v[1] for v in rp1.historyOutputs['UR3'].data], dtype=float)
        reaction = np.array([v[1] for v in rp1.historyOutputs['RM3'].data], dtype=float) * WIDTH_SCALE
        theta2 = float(rp2.historyOutputs['UR3'].data[-1][1])
        reaction2 = float(rp2.historyOutputs['RM3'].data[-1][1]) * WIDTH_SCALE
        order = np.argsort(theta)
        theta, reaction = theta[order], np.abs(reaction[order])
        envelope = np.maximum.accumulate(reaction)
        max_reaction = float(envelope[-1])
        row = dict(mode='tvms_disp', phase_deg=float(phase_deg),
                   phase_rad=math.radians(float(phase_deg)), tooth_size_mm=TOOTH_SIZE,
                   theta1_rad=0.0, theta2_rad=theta2, reaction1_Nmm=0.0,
                   reaction2_Nmm=reaction2, torque_Nmm=TORQUE_NMM,
                   rb1_mm=RB1_MM, rb2_mm=RB2_MM, half_width_symmetry=True,
                   reaction_scale_to_full_width=WIDTH_SCALE)
        if max_reaction < TORQUE_NMM:
            row.update(valid=False, reached_target_torque=False, quality_reason='target_torque_not_reached',
                       max_reaction_Nmm=max_reaction, km_N_m='', ste_rad='')
        else:
            theta_target = float(np.interp(TORQUE_NMM, envelope, theta))
            mask = (reaction >= 0.05 * max_reaction) & (reaction <= 0.50 * max_reaction)
            if np.count_nonzero(mask) < 3:
                raise ValueError('5%-50% fit has fewer than 3 points')
            slope, intercept = np.polyfit(theta[mask], reaction[mask], 1)
            if slope <= 0:
                raise ValueError('nonpositive fit slope')
            theta_contact = float(-intercept / slope)
            ste_rad = theta_target - theta_contact
            if ste_rad <= 0:
                raise ValueError('nonpositive STE')
            ktheta = float(slope)
            ktheta_secant = TORQUE_NMM / ste_rad
            row.update(theta1_rad=theta_target, reaction1_Nmm=float(reaction[-1]),
                       relative_rotation_rad=ste_rad, mesh_deformation_mm=ste_rad * RB1_MM,
                       mesh_load_n=TORQUE_NMM / RB1_MM, km_N_m=ktheta / RB1_MM**2 * 1000.0,
                       km_secant_N_m=ktheta_secant / RB1_MM**2 * 1000.0,
                       ktheta_Nmm_rad=ktheta, ktheta_secant_Nmm_rad=ktheta_secant,
                       theta_contact_rad=theta_contact, ste_rad=ste_rad, ste_mm=ste_rad * RB1_MM,
                       stiffness_method='tangent_5_50pct', max_reaction_Nmm=max_reaction,
                       fit_point_count=int(np.count_nonzero(mask)), history_points=len(theta),
                       valid=ANALYSIS_COMPLETED, contact_active=True,
                       converged=ANALYSIS_COMPLETED, reached_target_torque=True)
            curve_path = csv_path.replace('.csv', '_曲线.csv')
            with open(curve_path, 'w', encoding='utf-8-sig', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['time_s', 'theta1_rad', 'reaction1_Nmm_fullwidth', 'reaction_abs_Nmm_fullwidth'])
                # 原始时间与转角均保留。
                raw = rp1.historyOutputs['UR3'].data
                raw_m = rp1.historyOutputs['RM3'].data
                for (t, th), (_, moment) in zip(raw, raw_m):
                    writer.writerow([t, th, moment * WIDTH_SCALE, abs(moment * WIDTH_SCALE)])
            row['curve_csv'] = curve_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, 'w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        with open(csv_path + '.json', 'w', encoding='utf-8') as handle:
            json.dump(row, handle, ensure_ascii=False, indent=2)
        print(json.dumps(row, ensure_ascii=False))
    finally:
        odb.close()


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('usage: abaqus python 导出准静态3D.py <odb> <csv> <phase_deg>')
    export_one(sys.argv[1], sys.argv[2], float(sys.argv[3]))
