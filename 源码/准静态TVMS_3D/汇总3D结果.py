
# -*- coding: utf-8 -*-
"""汇总3D逐相位CSV；健康严格半开周期，故障健康复用重建全周期。

标准库实现，可在Mac或Windows运行；不调用Abaqus、不修改2D数据。
"""
import argparse
import bisect
import csv
import json
import math
from pathlib import Path
import statistics

PITCH = 360.0 / 29.0
CENTER_PITCH = 15.5
NUMERIC = ['km_N_m', 'km_secant_N_m', 'ktheta_Nmm_rad', 'theta_contact_rad',
           'ste_rad', 'ste_mm', 'max_reaction_Nmm']


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def numeric_row(row):
    out = dict(row)
    for key in NUMERIC + ['phase_deg', 'phase_rad', 'fit_point_count']:
        if key in out:
            try:
                out[key] = float(out[key])
            except (ValueError, TypeError):
                out[key] = float('nan')
    return out


def truth(value):
    return str(value).lower() in {'1', 'true', 'yes'}


def quality(row):
    return (truth(row.get('valid', 'True')) and truth(row.get('converged', 'True')) and
            truth(row.get('reached_target_torque', 'True')) and
            all(math.isfinite(float(row[k])) for k in ('km_N_m', 'ste_rad')) and
            float(row['km_N_m']) > 0 and float(row['ste_rad']) > 0)


def interpolate_cycle(cycle, phase_deg):
    phase = phase_deg % PITCH
    pos = phase / PITCH * len(cycle)
    i = int(math.floor(pos)) % len(cycle)
    f = pos - math.floor(pos)
    j = (i + 1) % len(cycle)
    out = {}
    for key in NUMERIC:
        out[key] = float(cycle[i][key]) * (1.0 - f) + float(cycle[j][key]) * f
    # 非物理量字段（材料、网格、单位、曲线路径等）按健康基准复制，避免空列。
    for key, value in cycle[i].items():
        if key not in out:
            out[key] = value
    out['theta_contact_rad'] = float(cycle[i]['theta_contact_rad']) * (1.0 - f) + float(cycle[j]['theta_contact_rad']) * f
    out['valid'] = True
    out['contact_active'] = True
    out['converged'] = True
    out['reached_target_torque'] = True
    out['data_source'] = 'healthy_3d_reused'
    out['reconstructed'] = True
    return out


def load_results(results_dir):
    rows = {}
    for path in sorted(Path(results_dir).glob('S1_3D_*_P*.csv')):
        if '_曲线' in path.stem:
            continue
        for raw in read_csv(path):
            row = numeric_row(raw)
            row['phase_deg'] = round(row['phase_deg'], 10)
            row['result_csv'] = path.name
            if row['phase_deg'] in rows:
                raise ValueError('重复相位结果，拒绝静默覆盖: %.10f (%s vs %s)' %
                                 (row['phase_deg'], rows[row['phase_deg']]['result_csv'], path.name))
            rows[row['phase_deg']] = row
    return rows


def interpolate_table(table, phase):
    xs = [float(r['phase_deg']) for r in table]
    if phase < xs[0] - 1e-9 or phase > xs[-1] + 1e-9:
        raise ValueError('2D 基准不覆盖相位 %.10f' % phase)
    idx = min(max(bisect.bisect_left(xs, phase), 1), len(xs) - 1)
    a, b = table[idx - 1], table[idx]
    f = (phase - float(a['phase_deg'])) / (float(b['phase_deg']) - float(a['phase_deg']))
    out = {}
    for key, value in a.items():
        try:
            out[key] = float(value) * (1.0 - f) + float(b[key]) * f
        except (ValueError, TypeError, KeyError):
            out[key] = value
    out['phase_deg'] = phase
    out['phase_rad'] = math.radians(phase)
    out['data_source'] = '2d_fault_baseline_reused'
    out['reconstructed'] = True
    out['valid'] = True
    out['contact_active'] = True
    out['converged'] = True
    out['reached_target_torque'] = True
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--healthy-results', required=True)
    p.add_argument('--healthy-output', required=True)
    p.add_argument('--points-per-pitch', type=int, default=120)
    p.add_argument('--case', choices=['crack', 'missing'], required=True)
    p.add_argument('--fault-results', required=True)
    p.add_argument('--fault-output', required=True)
    p.add_argument('--window-pitch', type=float, required=True)
    p.add_argument('--allow-sparse', action='store_true')
    p.add_argument('--baseline-2d', default='')
    p.add_argument('--healthy-only', action='store_true')
    args = p.parse_args()
    n = args.points_per_pitch
    healthy_raw = load_results(args.healthy_results)
    expected_h = [round(i * PITCH / n, 10) for i in range(n + 1)]
    missing_h = [x for x in expected_h if x not in healthy_raw]
    invalid_h = [x for x in expected_h[:-1] if x in healthy_raw and not quality(healthy_raw[x])]
    if invalid_h or (missing_h and not args.allow_sparse):
        raise ValueError('健康相位缺失=%s 无效=%s' % (missing_h, invalid_h))
    baseline_healthy = read_csv(args.baseline_2d) if args.baseline_2d else []
    cycle = []
    for phase in expected_h[:-1]:
        if phase in healthy_raw:
            row = dict(healthy_raw[phase])
            row['data_source'] = 'healthy_3d_calculated'
            row['reconstructed'] = False
        else:
            if not baseline_healthy:
                raise ValueError('稀疏模式缺少 2D 健康基准: ' + args.baseline_2d)
            row = interpolate_table(baseline_healthy, phase)
            row['data_source'] = '2d_healthy_baseline_reused'
        cycle.append(row)
    out_h = Path(args.healthy_output)
    fields = list(cycle[0].keys())
    write_csv(out_h, cycle, fields + ['data_source', 'reconstructed'])
    sampled = [cycle[i] for i in range(0, n, 2)]
    write_csv(out_h.with_name(out_h.stem + '_60pt.csv'), sampled,
              fields + ['data_source', 'reconstructed'])
    if args.healthy_only:
        summary = dict(case='healthy', points_per_pitch=n, healthy_points=len(cycle),
                       healthy_three_d_calculated_points=len(healthy_raw),
                       healthy_two_d_reused_points=len(cycle) - len(healthy_raw),
                       healthy_three_d_coverage=len(healthy_raw) / float(len(cycle)),
                       half_width_symmetry=True, reaction_scale_to_full_width=2.0,
                       stiffness_method='tangent_5_50pct')
        out_h.with_name(out_h.stem + '_摘要.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    fault_raw = load_results(args.fault_results)
    half = int(round(args.window_pitch * n))
    local_indices = list(range(-half, half + 1))
    expected_f = [round(i * PITCH / n, 10) for i in local_indices]
    missing_f = [x for x in expected_f if x not in fault_raw]
    invalid_f = [x for x in expected_f if x in fault_raw and not quality(fault_raw[x])]
    if invalid_f or (missing_f and not args.allow_sparse):
        raise ValueError('故障相位缺失=%d 无效=%d；示例缺失=%s' %
                         (len(missing_f), len(invalid_f), missing_f[:10]))
    baseline_2d = read_csv(args.baseline_2d) if args.baseline_2d else []
    local_rows = []
    for phase in expected_f:
        if phase in fault_raw:
            row = dict(fault_raw[phase])
            row['data_source'] = args.case + '_3d_calculated'
            row['reconstructed'] = False
        else:
            if not baseline_2d:
                raise ValueError('稀疏模式缺少 2D 故障基准: ' + args.baseline_2d)
            row = interpolate_table(baseline_2d, phase)
        local_rows.append(row)
    out_f = Path(args.fault_output)
    local_path = out_f.with_name(out_f.stem.replace('_全周期', '_%dpt_局部' % n))
    write_csv(local_path, local_rows,
              fields + ['data_source', 'reconstructed'])

    center_index = int(round(CENTER_PITCH * n))
    full = []
    for k in range(95 * n):
        idx = k - center_index
        if -half <= idx <= half and round(idx * PITCH / n, 10) in fault_raw:
            row = dict(fault_raw[round(idx * PITCH / n, 10)])
            row['data_source'] = args.case + '_3d_calculated'
            row['reconstructed'] = False
        else:
            row = interpolate_cycle(cycle, k * PITCH / n)
        # 与2D正式全周期一致：覆盖95个齿距的累计相位，而非每齿距回绕。
        row['phase_deg'] = k * PITCH * 95.0 / (95 * n)
        row['phase_rad'] = math.radians(row['phase_deg'])
        full.append(row)
    write_csv(out_f, full, fields + ['data_source', 'reconstructed'])
    write_csv(out_f.with_name(out_f.stem + '_60pt.csv'), full[::2],
              fields + ['data_source', 'reconstructed'])

    boundary = []
    local_map = {round(float(r['phase_deg']), 10): r for r in local_rows}
    for phase in (expected_f[0], expected_f[-1]):
        fault = local_map[round(phase, 10)]
        ref = interpolate_cycle(cycle, phase + 0.5 * PITCH)
        km_rel = abs(float(fault['km_N_m']) / float(ref['km_N_m']) - 1.0)
        ste_abs = abs(float(fault['ste_rad']) - float(ref['ste_rad']))
        boundary.append(dict(phase_deg=phase, km_relative_error=km_rel,
                             ste_absolute_error_rad=ste_abs, passed_3pct=km_rel < 0.03))
    km = [float(r['km_N_m']) for r in local_rows]
    ste = [float(r['ste_rad']) for r in local_rows]
    summary = dict(case=args.case, points_per_pitch=n, healthy_points=len(cycle),
                   fault_points=len(local_rows), full_cycle_points=len(full),
                   healthy_three_d_calculated_points=len(healthy_raw),
                   healthy_two_d_reused_points=len(cycle) - len(healthy_raw),
                   healthy_three_d_coverage=len(healthy_raw) / float(len(cycle)),
                   three_d_calculated_points=len(fault_raw),
                   two_d_reused_points=len(local_rows) - len(fault_raw),
                   three_d_coverage=len(fault_raw) / float(len(local_rows)),
                   window_pitch=args.window_pitch, full_cycle_offset_deg=CENTER_PITCH * PITCH,
                   km_mean_N_m=statistics.fmean(km), km_min_N_m=min(km), km_max_N_m=max(km),
                   ste_mean_rad=statistics.fmean(ste), boundary_checks=boundary,
                   boundary_passed=all(b['passed_3pct'] for b in boundary),
                   half_width_symmetry=True, reaction_scale_to_full_width=2.0,
                   stiffness_method='tangent_5_50pct')
    out_f.with_name(out_f.stem + '_摘要.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary['boundary_passed']:
        raise ValueError('窗口衔接未通过3%检查，需要扩窗补算')


if __name__ == '__main__':
    main()
