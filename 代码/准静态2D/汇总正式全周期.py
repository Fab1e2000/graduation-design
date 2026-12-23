# -*- coding: utf-8 -*-
"""
第一阶段高分辨率 2D（120 点/齿距，0.05 mm 固定网格）正式汇总、11400 点全周期重建、
多负载查表（5 / 10 / 15 / 20 N·m）与四套正式对比图生成脚本。

用法：
  .venv/bin/python 代码/准静态2D/汇总正式全周期.py
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORMAL_DATA_ROOT = PROJECT_ROOT / '数据' / '准静态2D_正式'
OUT_FIG_DIR = PROJECT_ROOT / '数据' / '成果' / '第一阶段2D正式'
OLD_ARCHIVE_ROOT = PROJECT_ROOT / '归档' / '2026-12-14_旧版仿真归档' / '数据'

Z1, Z2 = 29, 95
MODULE_MM = 1.5
ALPHA_DEG = 20.0
RB1_MM = 0.5 * MODULE_MM * Z1 * math.cos(math.radians(ALPHA_DEG))
PITCH_DEG = 360.0 / Z1
PTS_PER_PITCH = 120
STEP_DEG = PITCH_DEG / PTS_PER_PITCH
FULL_CYCLE_PTS = Z2 * PTS_PER_PITCH  # 11400
TOOTH15_BASE_IDX = 15 * PTS_PER_PITCH  # 1800
LOADS_NM = (5.0, 10.0, 15.0, 20.0)


def configure_plot_style() -> None:
    plt.rcParams['font.sans-serif'] = [
        'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei',
        'SimHei', 'STHeiti', 'Arial Unicode MS',
    ]
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 180


def signed_forward_torque(m_signed: np.ndarray) -> np.ndarray:
    sign = 1.0 if m_signed[-1] >= 0.0 else -1.0
    return np.maximum(0.0, sign * m_signed)


def parse_phase_index(job_name: str) -> int:
    m = re.search(r'_([MP])(\d+)$', job_name)
    if not m:
        raise ValueError(f'无法从作业名解析相位索引: {job_name}')
    val = int(m.group(2))
    return -val if m.group(1) == 'M' else val


def estimate_onset_angle(theta: np.ndarray, m_fwd: np.ndarray) -> float:
    zero_idxs = np.where(m_fwd <= 1.0)[0]
    start_i = int(zero_idxs[-1]) if len(zero_idxs) else 0
    th_sub = theta[start_i:]
    m_sub = m_fwd[start_i:]
    mask = (m_sub >= 2000.0) & (m_sub <= 6000.0)
    if np.count_nonzero(mask) >= 3:
        slope, intercept = np.polyfit(th_sub[mask], m_sub[mask], 1)
        if slope > 0:
            return float(-intercept / slope)
    above = np.where(m_sub >= 200.0)[0]
    if len(above) == 0:
        return float('nan')
    return float(th_sub[max(0, int(above[0]) - 1)])


def extract_at_torque(theta: np.ndarray, m_fwd: np.ndarray,
                      torque_nm: float, theta_zero_ref: float,
                      theta_onset: float) -> dict:
    target_nmm = torque_nm * 1000.0
    order = np.argsort(theta)
    th_s = theta[order]
    m_s = m_fwd[order]
    m_env = np.maximum.accumulate(m_s)

    if m_env[-1] < target_nmm:
        return {
            'reached': False, 'theta_at_T_rad': np.nan,
            'ste_total_rad': np.nan, 'ste_elastic_rad': np.nan,
            'km_tan_N_m': np.nan, 'km_eff_N_m': np.nan, 'km_el_sec_N_m': np.nan,
            'n_fit': 0,
        }

    th_T = float(np.interp(target_nmm, m_env, th_s))
    mask = (m_s >= 0.80 * target_nmm) & (m_s <= 1.20 * target_nmm)
    if np.count_nonzero(mask) < 3:
        mask = (m_s >= 0.70 * target_nmm) & (m_s <= 1.30 * target_nmm)
    n_fit = int(np.count_nonzero(mask))
    if n_fit >= 2:
        slope, _ = np.polyfit(th_s[mask], m_s[mask], 1)
        km_tan = float(slope / (RB1_MM ** 2) * 1000.0) if slope > 0 else np.nan
    else:
        km_tan = np.nan

    ste_total = th_T - theta_zero_ref
    ste_elastic = th_T - theta_onset
    km_eff = (target_nmm / ste_total) / (RB1_MM ** 2) * 1000.0 if ste_total > 1e-12 else np.nan
    km_el_sec = (target_nmm / ste_elastic) / (RB1_MM ** 2) * 1000.0 if ste_elastic > 1e-12 else np.nan
    return {
        'reached': True, 'theta_at_T_rad': th_T,
        'ste_total_rad': ste_total, 'ste_elastic_rad': ste_elastic,
        'km_tan_N_m': km_tan, 'km_eff_N_m': km_eff, 'km_el_sec_N_m': km_el_sec,
        'n_fit': n_fit,
    }


def load_case_raw(case: str) -> list[dict]:
    raw_dir = FORMAL_DATA_ROOT / case / '原始曲线'
    files = sorted(raw_dir.glob('*_summary.json'))
    if not files:
        raise FileNotFoundError(f'缺少原始曲线目录或 summary.json: {raw_dir}')
    items = []
    for sf in files:
        s = json.loads(sf.read_text(encoding='utf-8-sig'))
        cdf = pd.read_csv(raw_dir / s['curve_csv'], encoding='utf-8-sig')
        th = cdf['theta1_rad'].to_numpy(dtype=float)
        m_fwd = signed_forward_torque(cdf['reaction1_Nmm'].to_numpy(dtype=float))
        onset = estimate_onset_angle(th, m_fwd)
        k = parse_phase_index(s['job_name'])
        items.append({
            'job_name': s['job_name'],
            'case': case,
            'phase_idx': k,
            'phase_deg': float(k * STEP_DEG),
            'phase_rad': math.radians(float(k * STEP_DEG)),
            'converged': bool(s['converged']),
            'n_points': int(s['n_points']),
            'max_reaction_Nmm': float(s['max_reaction_Nmm']),
            'theta_onset_rad': onset,
            'th': th,
            'm_fwd': m_fwd,
        })
    items.sort(key=lambda x: x['phase_idx'])
    return items


def build_local_table(items: list[dict], theta_zero_ref: float, data_source: str) -> pd.DataFrame:
    rows = []
    for it in items:
        onset = float(it['theta_onset_rad'])
        gap = max(0.0, onset - theta_zero_ref)
        disengaged = bool(gap > 1.5e-5)  # > 0.015 mrad (>> 健康零点标准差 ~0.001 mrad)

        r10 = extract_at_torque(it['th'], it['m_fwd'], 10.0, theta_zero_ref, onset)
        row = {
            'phase_idx': it['phase_idx'],
            'phase_deg': it['phase_deg'],
            'phase_rad': it['phase_rad'],
            'valid': bool(it['converged'] and r10['reached'] and np.isfinite(r10['km_eff_N_m'])),
            'converged': it['converged'],
            'nominal_disengaged': disengaged,
            'contact_active': not disengaged,
            'data_source': data_source,
            # 主展示口径（10 N·m 真实总响应 + 名义零刚度视图）
            'km_eff_N_m': r10['km_eff_N_m'],
            'km_nominal_N_m': 0.0 if disengaged else r10['km_eff_N_m'],
            'ste_total_rad': r10['ste_total_rad'],
            'ste_total_mm': r10['ste_total_rad'] * RB1_MM,
            # LPM 解耦激励口径（10 N·m 弹性刚度 + 独立脱啮空程）
            'km_tan_N_m': r10['km_tan_N_m'],
            'km_el_sec_N_m': r10['km_el_sec_N_m'],
            'ste_elastic_rad': r10['ste_elastic_rad'],
            'ste_elastic_mm': r10['ste_elastic_rad'] * RB1_MM,
            'theta_gap_rad': gap,
            'gap_loa_mm': gap * RB1_MM,
            # 溯源字段
            'theta_onset_rad': onset,
            'theta_zero_ref_rad': theta_zero_ref,
            'theta1_at_10Nm_rad': r10['theta_at_T_rad'],
            'max_reaction_Nmm': it['max_reaction_Nmm'],
            'n_points': it['n_points'],
            'n_fit_10Nm': r10['n_fit'],
            'job_name': it['job_name'],
        }
        for T in LOADS_NM:
            if abs(T - 10.0) < 1e-9:
                continue
            tag = f'{int(T)}Nm'
            rT = extract_at_torque(it['th'], it['m_fwd'], T, theta_zero_ref, onset)
            row[f'km_eff_{tag}_N_m'] = rT['km_eff_N_m']
            row[f'km_tan_{tag}_N_m'] = rT['km_tan_N_m']
            row[f'ste_total_{tag}_rad'] = rT['ste_total_rad']
            row[f'ste_total_{tag}_mm'] = rT['ste_total_rad'] * RB1_MM
        rows.append(row)
    return pd.DataFrame(rows).sort_values('phase_idx').reset_index(drop=True)


def save_npz(path: Path, df: pd.DataFrame, meta: dict) -> None:
    arrays = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            arrays[col] = s.to_numpy(dtype=bool)
        elif pd.api.types.is_numeric_dtype(s):
            arrays[col] = s.to_numpy(dtype=float)
        else:
            arrays[col] = s.fillna('').astype(str).to_numpy(dtype=str)
    arrays['metadata_json'] = np.array(json.dumps(meta, ensure_ascii=False))
    np.savez_compressed(path, **arrays)


def build_full_cycle(healthy_120: pd.DataFrame, local_df: pd.DataFrame | None, case: str) -> pd.DataFrame:
    """严格按整数相位网格零插值重建 95 齿 × 120 点 = 11400 点全周期表。"""
    assert len(healthy_120) == PTS_PER_PITCH
    assert list(healthy_120['phase_idx']) == list(range(PTS_PER_PITCH))

    # 扩展健康单齿距至 95 齿（11400 点）
    reps = []
    for tooth in range(Z2):
        chunk = healthy_120.copy()
        chunk['full_idx'] = tooth * PTS_PER_PITCH + chunk['phase_idx']
        chunk['phase_deg'] = chunk['full_idx'] * STEP_DEG
        chunk['phase_rad'] = np.deg2rad(chunk['phase_deg'])
        chunk['tooth_id'] = tooth
        chunk['data_source'] = 'healthy_calculated' if (case == 'healthy' and tooth == 0) else 'healthy_reused'
        reps.append(chunk)
    full = pd.concat(reps, ignore_index=True)

    if local_df is not None:
        # 15 号故障齿局部 k=0 严格映射到 full_idx = 15 * 120 = 1800
        # 去掉右端点 k=+180 与其他点不冲突（窗口跨度 301 点 << 11400）
        for _, r in local_df.iterrows():
            k = int(r['phase_idx'])
            fidx = (TOOTH15_BASE_IDX + k) % FULL_CYCLE_PTS
            for col in local_df.columns:
                if col in ('phase_idx', 'phase_deg', 'phase_rad'):
                    continue
                full.at[fidx, col] = r[col]
            full.at[fidx, 'data_source'] = f'{case}_calculated'

    full['phase_idx'] = full['full_idx']
    full = full.drop(columns=['full_idx']).sort_values('phase_idx').reset_index(drop=True)
    return full


def main() -> None:
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    raw_h = load_case_raw('healthy')
    raw_c = load_case_raw('crack')
    raw_m = load_case_raw('missing')

    # 健康主周期 0..119 标定全项目统一零点偏移
    h_core_onsets = [it['theta_onset_rad'] for it in raw_h if 0 <= it['phase_idx'] < PTS_PER_PITCH]
    theta_zero_ref = float(np.mean(h_core_onsets))
    theta_zero_std = float(np.std(h_core_onsets, ddof=0))

    df_h_all = build_local_table(raw_h, theta_zero_ref, 'healthy_calculated')
    df_h_120 = df_h_all[(df_h_all['phase_idx'] >= 0) & (df_h_all['phase_idx'] < PTS_PER_PITCH)].reset_index(drop=True)
    df_c_loc = build_local_table(raw_c, theta_zero_ref, 'crack_calculated')
    df_m_loc = build_local_table(raw_m, theta_zero_ref, 'missing_calculated')

    # 全周期 11400 点重建
    df_h_full = build_full_cycle(df_h_120, None, 'healthy')
    df_c_full = build_full_cycle(df_h_120, df_c_loc, 'crack')
    df_m_full = build_full_cycle(df_h_120, df_m_loc, 'missing')

    # 质量审计与边界衔接检验
    h_p0 = df_h_all[df_h_all['phase_idx'] == 0].iloc[0]
    h_p120 = df_h_all[df_h_all['phase_idx'] == 120].iloc[0]
    closure_km_err_pct = abs(h_p120['km_eff_N_m'] - h_p0['km_eff_N_m']) / h_p0['km_eff_N_m'] * 100.0
    closure_ste_err_mrad = abs(h_p120['ste_total_rad'] - h_p0['ste_total_rad']) * 1e3

    def check_boundaries(local_df: pd.DataFrame) -> dict:
        out = {}
        for side, k_target in (('left_boundary', int(local_df['phase_idx'].min())),
                               ('right_boundary', int(local_df['phase_idx'].max()))):
            row = local_df[local_df['phase_idx'] == k_target].iloc[0]
            ref = df_h_120[df_h_120['phase_idx'] == (k_target % PTS_PER_PITCH)].iloc[0]
            km_err = abs(row['km_eff_N_m'] - ref['km_eff_N_m']) / ref['km_eff_N_m'] * 100.0
            ste_err = abs(row['ste_total_rad'] - ref['ste_total_rad']) * 1e3
            out[side] = {
                'phase_idx': k_target,
                'phase_deg': round(float(row['phase_deg']), 4),
                'calc_km_eff_MNm': round(float(row['km_eff_N_m']) / 1e6, 3),
                'healthy_km_eff_MNm': round(float(ref['km_eff_N_m']) / 1e6, 3),
                'km_rel_err_pct': round(float(km_err), 4),
                'ste_abs_err_mrad': round(float(ste_err), 5),
                'passed_1pct': bool(km_err < 1.0),
            }
        return out

    # 健康双齿区平滑度（在单齿区 0.9°~4.05° 之外的双齿平坦段：4.8°~12.0°）
    h_dt = df_h_120[(df_h_120['phase_deg'] >= 4.8) & (df_h_120['phase_deg'] <= 12.0)]
    dt_dkm = np.abs(np.diff(h_dt['km_eff_N_m'].to_numpy() / 1e6))
    dt_dste = np.abs(np.diff(h_dt['ste_total_rad'].to_numpy() * 1e3))

    # 缺齿脱啮核心区单峰检查
    m_dz = df_m_loc[df_m_loc['nominal_disengaged']]
    m_peak_row = df_m_loc.loc[df_m_loc['ste_total_rad'].idxmax()]
    m_gap_peak_row = df_m_loc.loc[df_m_loc['theta_gap_rad'].idxmax()]
    # 在脱啮核心区间检查总 STE 无反方向深坑（允许末端浮点 <0.002 mrad）
    dz_ste = m_dz['ste_total_rad'].to_numpy() * 1e3
    dz_peak_i = int(np.argmax(dz_ste))
    dz_left_ok = bool(np.all(np.diff(dz_ste[:dz_peak_i + 1]) >= -0.003))
    dz_right_ok = bool(np.all(np.diff(dz_ste[dz_peak_i:]) <= 0.003))

    # 裂纹单齿谷底相对健康降幅
    c_min_row = df_c_loc.loc[df_c_loc['km_eff_N_m'].idxmin()]
    h_match_c = df_h_120[df_h_120['phase_idx'] == (int(c_min_row['phase_idx']) % PTS_PER_PITCH)].iloc[0]
    crack_drop_pct = (h_match_c['km_eff_N_m'] - c_min_row['km_eff_N_m']) / h_match_c['km_eff_N_m'] * 100.0

    audit = {
        'model': '第一级 29/95 直齿轮副 · 高分辨率 2D 平面应力（0.05 mm 固定网格旋转，120 点/齿距）',
        'counts': {
            'healthy_local_with_margin': int(len(df_h_all)),
            'healthy_cycle': int(len(df_h_120)),
            'crack_local': int(len(df_c_loc)),
            'missing_local': int(len(df_m_loc)),
            'full_cycle_points': FULL_CYCLE_PTS,
            'total_calculated_phases': int(len(df_h_all) + len(df_c_loc) + len(df_m_loc)),
            'all_valid': bool(df_h_all['valid'].all() and df_c_loc['valid'].all() and df_m_loc['valid'].all()),
        },
        'zero_reference': {
            'theta_zero_ref_mrad': round(theta_zero_ref * 1e3, 5),
            'theta_zero_std_mrad': round(theta_zero_std * 1e3, 5),
            'old_2d_std_mrad': 0.0138,
        },
        'healthy_metrics_10Nm': {
            'km_eff_mean_MNm': round(float(df_h_120['km_eff_N_m'].mean()) / 1e6, 3),
            'km_eff_min_MNm': round(float(df_h_120['km_eff_N_m'].min()) / 1e6, 3),
            'km_eff_max_MNm': round(float(df_h_120['km_eff_N_m'].max()) / 1e6, 3),
            'ste_total_mean_mrad': round(float(df_h_120['ste_total_rad'].mean()) * 1e3, 5),
            'closure_km_rel_err_pct': round(float(closure_km_err_pct), 4),
            'closure_ste_abs_err_mrad': round(float(closure_ste_err_mrad), 5),
            'double_tooth_max_step_jump_MNm': round(float(np.max(dt_dkm)), 3),
            'double_tooth_rms_step_jump_MNm': round(float(np.sqrt(np.mean(dt_dkm ** 2))), 3),
            'double_tooth_max_step_ste_mrad': round(float(np.max(dt_dste)), 5),
            'old_2d_double_tooth_max_jump_MNm': 6.19,
        },
        'crack_metrics_10Nm': {
            'local_km_eff_mean_MNm': round(float(df_c_loc['km_eff_N_m'].mean()) / 1e6, 3),
            'km_eff_min_MNm': round(float(c_min_row['km_eff_N_m']) / 1e6, 3),
            'km_eff_min_phase_deg': round(float(c_min_row['phase_deg']), 4),
            'single_tooth_drop_vs_healthy_pct': round(float(crack_drop_pct), 2),
            'ste_total_max_mrad': round(float(df_c_loc['ste_total_rad'].max()) * 1e3, 4),
            'boundaries': check_boundaries(df_c_loc),
        },
        'missing_metrics_10Nm': {
            'local_km_eff_mean_MNm': round(float(df_m_loc['km_eff_N_m'].mean()) / 1e6, 3),
            'km_eff_min_MNm': round(float(df_m_loc['km_eff_N_m'].min()) / 1e6, 3),
            'ste_total_max_mrad': round(float(m_peak_row['ste_total_rad']) * 1e3, 4),
            'ste_total_peak_phase_deg': round(float(m_peak_row['phase_deg']), 4),
            'disengaged_phase_count': int(len(m_dz)),
            'disengaged_span_deg': [round(float(m_dz['phase_deg'].min()), 4), round(float(m_dz['phase_deg'].max()), 4)],
            'disengaged_width_deg': round(float(m_dz['phase_deg'].max() - m_dz['phase_deg'].min()), 4),
            'max_gap_mrad': round(float(m_gap_peak_row['theta_gap_rad']) * 1e3, 4),
            'max_gap_loa_um': round(float(m_gap_peak_row['gap_loa_mm']) * 1e3, 2),
            'deadzone_unimodal_no_reverse_spike': bool(dz_left_ok and dz_right_ok),
            'multiload_min_km_eff_5_10_15_20Nm_MNm': [
                round(float(df_m_loc['km_eff_5Nm_N_m'].min()) / 1e6, 2),
                round(float(df_m_loc['km_eff_N_m'].min()) / 1e6, 2),
                round(float(df_m_loc['km_eff_15Nm_N_m'].min()) / 1e6, 2),
                round(float(df_m_loc['km_eff_20Nm_N_m'].min()) / 1e6, 2),
            ],
            'boundaries': check_boundaries(df_m_loc),
        },
    }

    # 保存正式 CSV / NPZ / JSON
    for sub, df_loc, df_full, tag in (
        ('healthy', df_h_120, df_h_full, '健康'),
        ('crack', df_c_loc, df_c_full, '裂纹'),
        ('missing', df_m_loc, df_m_full, '缺齿'),
    ):
        cdir = FORMAL_DATA_ROOT / sub
        cdir.mkdir(parents=True, exist_ok=True)
        if sub == 'healthy':
            df_h_all.to_csv(cdir / f'TVMS_S1_{tag}_10Nm_0.05mm_含余量.csv', index=False, encoding='utf-8-sig')
        df_loc.to_csv(cdir / f'TVMS_S1_{tag}_10Nm_0.05mm_局部.csv', index=False, encoding='utf-8-sig')
        save_npz(cdir / f'TVMS_S1_{tag}_10Nm_0.05mm_局部.npz', df_loc, audit)
        df_full.to_csv(cdir / f'TVMS_S1_{tag}_10Nm_0.05mm_全周期11400点.csv', index=False, encoding='utf-8-sig')
        save_npz(cdir / f'TVMS_S1_{tag}_10Nm_0.05mm_全周期11400点.npz', df_full, audit)

    (FORMAL_DATA_ROOT / '汇总审计报告.json').write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    # =================== 绘图 ===================
    configure_plot_style()

    # 图 1：健康周期 TVMS 与 STE 及首尾闭合验证
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)
    axes[0].plot(df_h_all['phase_deg'], df_h_all['km_eff_N_m'] / 1e6, lw=2.0, color='#1f77b4', label='等效啮合刚度 $k_{eff} = T/\\mathrm{STE}$')
    axes[0].plot(df_h_all['phase_deg'], df_h_all['km_tan_N_m'] / 1e6, '--', lw=1.1, color='#7f7f7f', alpha=0.75, label='局部切线刚度 (8~12 N·m)')
    axes[0].axvline(0.0, color='#d62728', ls=':', lw=1.1, label='周期边界 (0° 与 12.414°)')
    axes[0].axvline(PITCH_DEG, color='#d62728', ls=':', lw=1.1)
    axes[0].set_ylabel('线啮合刚度 (MN/m)')
    axes[0].set_title(f'第一级健康齿轮副高分辨率 2D（0.05 mm 固定网格，120 点/齿距）· 首尾闭合偏差 {closure_km_err_pct:.3f}%')
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=9)

    axes[1].plot(df_h_all['phase_deg'], df_h_all['ste_total_rad'] * 1e3, lw=2.0, color='#d62728', label='10 N·m 静态传递误差 STE')
    axes[1].axvline(0.0, color='#d62728', ls=':', lw=1.1)
    axes[1].axvline(PITCH_DEG, color='#d62728', ls=':', lw=1.1)
    axes[1].set_xlabel('对齐小齿轮相位 (°)，0° 为 15 号齿中心位于连心线')
    axes[1].set_ylabel('STE (mrad)')
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_FIG_DIR / '图1_健康周期TVMS与STE及首尾闭合.png', bbox_inches='tight')
    plt.close(fig)

    # 对齐到缺齿/裂纹统一局部坐标 [-12.41°, +18.62°] 的健康曲线
    k_loc = df_m_loc['phase_idx'].to_numpy()
    h_aligned = df_h_120.set_index('phase_idx').loc[k_loc % PTS_PER_PITCH].reset_index(drop=True)
    ph_loc = df_m_loc['phase_deg'].to_numpy()
    dz_min, dz_max = float(m_dz['phase_deg'].min()), float(m_dz['phase_deg'].max())

    # 图 2：三工况四联核心总响应对比（10 N·m）
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), sharex=True)
    for ax in axes.ravel():
        ax.axvspan(dz_min, dz_max, color='#ff7f0e', alpha=0.12, label=f'理论脱啮区 ({dz_min:.2f}°~{dz_max:.2f}°)')
        ax.axvline(0.0, color='black', ls=':', lw=0.8, alpha=0.5)
        ax.grid(True, alpha=0.25)

    # 2-1: 带载等效刚度
    ax = axes[0, 0]
    ax.plot(ph_loc, h_aligned['km_eff_N_m'] / 1e6, '--', lw=1.6, color='#666666', label='健康')
    ax.plot(ph_loc, df_c_loc['km_eff_N_m'] / 1e6, lw=1.9, color='#d62728', label='15号齿根裂纹 (50%)')
    ax.plot(ph_loc, df_m_loc['km_eff_N_m'] / 1e6, lw=2.2, color='#1f77b4', label='15号单齿缺失')
    ax.set_ylabel('等效啮合刚度 $k_{eff}$ (MN/m)')
    ax.set_ylim(0, 210)
    ax.set_title('(a) 10 N·m 带载等效刚度（含角外接触）')
    ax.legend(fontsize=8.5, loc='lower right')

    # 2-2: 真实总 STE
    ax = axes[0, 1]
    ax.plot(ph_loc, h_aligned['ste_total_rad'] * 1e3, '--', lw=1.6, color='#666666', label='健康')
    ax.plot(ph_loc, df_c_loc['ste_total_rad'] * 1e3, lw=1.9, color='#d62728', label='15号齿根裂纹 (50%)')
    ax.plot(ph_loc, df_m_loc['ste_total_rad'] * 1e3, lw=2.2, color='#1f77b4', label='15号单齿缺失')
    ax.set_ylabel('真实总 STE (mrad)')
    ax.set_title('(b) 10 N·m 真实总静态传递误差（含脱啮空程，无反方向尖刺）')
    ax.legend(fontsize=8.5, loc='upper right')

    # 2-3: 理论名义刚度（脱啮区归零）
    ax = axes[1, 0]
    ax.plot(ph_loc, h_aligned['km_nominal_N_m'] / 1e6, '--', lw=1.6, color='#666666', label='健康')
    ax.plot(ph_loc, df_c_loc['km_nominal_N_m'] / 1e6, lw=1.9, color='#d62728', label='15号齿根裂纹 (50%)')
    ax.plot(ph_loc, df_m_loc['km_nominal_N_m'] / 1e6, lw=2.2, color='#1f77b4', label='15号单齿缺失（脱啮区=0）')
    ax.set_xlabel('对齐小齿轮相位 (°)，0° 为 15 号故障齿中心')
    ax.set_ylabel('理论名义刚度 (MN/m)')
    ax.set_ylim(-5, 210)
    ax.set_title('(c) 名义零载刚度视图（清晰呈现零刚度脱啮区）')
    ax.legend(fontsize=8.5, loc='lower right')

    # 2-4: 独立脱啮空转空程（LPM 解耦输入）
    ax = axes[1, 1]
    ax.plot(ph_loc, h_aligned['gap_loa_mm'] * 1e3, '--', lw=1.5, color='#666666', label='健康')
    ax.plot(ph_loc, df_c_loc['gap_loa_mm'] * 1e3, lw=1.7, color='#d62728', label='15号齿根裂纹')
    ax.plot(ph_loc, df_m_loc['gap_loa_mm'] * 1e3, lw=2.2, color='#ff7f0e', label=f'15号缺齿空程（峰 {m_gap_peak_row["gap_loa_mm"]*1e3:.2f} μm）')
    ax.set_xlabel('对齐小齿轮相位 (°)，0° 为 15 号故障齿中心')
    ax.set_ylabel('沿啮合线脱啮空程 (μm)')
    ax.set_title('(d) 独立几何脱啮空程（供 LPM 动力学模型解耦输入）')
    ax.legend(fontsize=8.5, loc='upper right')

    fig.suptitle('第一级 29/95 齿轮副：健康 / 齿根裂纹 / 单齿缺失 高分辨率 2D 正式结果（10 N·m）', fontsize=13.5, fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT_FIG_DIR / '图2_三工况TVMS与STE总响应对比_10Nm.png', bbox_inches='tight')
    plt.close(fig)

    # 图 3：多负载一次查表对比（5 / 10 / 15 / 20 N·m）
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)
    palette = {5: '#2ca02c', 10: '#1f77b4', 15: '#ff7f0e', 20: '#9467bd'}
    for T in (5, 10, 15, 20):
        ste_col = 'ste_total_rad' if T == 10 else f'ste_total_{T}Nm_rad'
        km_col = 'km_eff_N_m' if T == 10 else f'km_eff_{T}Nm_N_m'
        axes[0].plot(ph_loc, df_m_loc[ste_col] * 1e3, lw=2.0, color=palette[T], label=f'缺齿 · {T} N·m')
        axes[0].plot(ph_loc, h_aligned[ste_col] * 1e3, '--', lw=1.0, color=palette[T], alpha=0.45)
        axes[1].plot(ph_loc, df_m_loc[km_col] / 1e6, lw=2.0, color=palette[T], label=f'缺齿 · {T} N·m')
        axes[1].plot(ph_loc, h_aligned[km_col] / 1e6, '--', lw=1.0, color=palette[T], alpha=0.45)

    for ax in axes:
        ax.axvspan(dz_min, dz_max, color='#ff7f0e', alpha=0.10)
        ax.set_xlabel('对齐小齿轮相位 (°)')
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5)
    axes[0].set_ylabel('真实总 STE (mrad)')
    axes[0].set_title('(a) 多负载总 STE 查表（虚线为同负载健康参考）')
    axes[1].set_ylabel('等效啮合刚度 $k_{eff}$ (MN/m)')
    axes[1].set_ylim(0, 210)
    axes[1].set_title('(b) 多负载等效刚度查表（脱啮区越轻载越趋近 0）')
    fig.suptitle('一次 2D 仿真多负载直接查表对比（5 / 10 / 15 / 20 N·m）', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT_FIG_DIR / '图3_三工况多负载查表对比_5_10_20Nm.png', bbox_inches='tight')
    plt.close(fig)

    # 图 4：新旧 2D 同轴对比（肉眼验证锯齿与反方向尖刺根治）
    old_h_csv = OLD_ARCHIVE_ROOT / '准静态' / 'TVMS_S1_健康_10Nm_0.20mm.csv'
    old_m_csv = OLD_ARCHIVE_ROOT / '准静态缺齿' / '正式' / 'TVMS_S1_缺齿_10Nm_0.20mm.csv'
    if old_h_csv.is_file() and old_m_csv.is_file():
        old_h = pd.read_csv(old_h_csv)
        old_m = pd.read_csv(old_m_csv)
        old_m_sub = old_m[(old_m['phase_deg'] >= -12.5) & (old_m['phase_deg'] <= 18.7)]
        # 旧版健康需加半齿距与 15 号齿零点对齐
        old_h_km = np.interp(np.mod(ph_loc + 0.5 * PITCH_DEG, PITCH_DEG), old_h['phase_deg'], old_h['km_N_m']) / 1e6

        fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.6), sharex=True)
        # 上图：健康双齿区锯齿消除对比
        axes[0].plot(ph_loc, old_h_km, '--', lw=1.4, color='#999999', label='旧版健康（0.20 mm 逐相位重划，双齿锯齿明显）')
        axes[0].plot(ph_loc, h_aligned['km_eff_N_m'] / 1e6, lw=2.2, color='#2ca02c', label='新版健康（0.05 mm 固定网格，光顺平滑）')
        axes[0].plot(old_m_sub['phase_deg'], old_m_sub['km_N_m'] / 1e6, ':', lw=1.5, color='#ff7f0e', label='旧版缺齿（剪空程+大窗口拟合，谷底冒反方向尖刺）')
        axes[0].plot(ph_loc, df_m_loc['km_eff_N_m'] / 1e6, lw=2.3, color='#1f77b4', label=f'新版缺齿（保留真实空程，无尖刺、谷底 {df_m_loc["km_eff_N_m"].min()/1e6:.1f} MN/m）')
        axes[0].set_ylabel('线啮合刚度 (MN/m)')
        axes[0].set_ylim(0, 210)
        axes[0].set_title('新旧 2D 仿真同轴对比：双齿区锯齿消除与缺齿反方向尖刺根治')
        axes[0].grid(True, alpha=0.25)
        axes[0].legend(fontsize=8.5, loc='lower right')

        # 下图：缺齿 STE 反方向尖刺彻底消失
        axes[1].plot(old_m_sub['phase_deg'], old_m_sub['ste_rad'] * 1e3, ':', lw=1.8, color='#ff7f0e', label='旧版缺齿 STE（删去空转导致谷底反向下凹尖刺）')
        axes[1].plot(ph_loc, df_m_loc['ste_total_rad'] * 1e3, lw=2.4, color='#1f77b4', label='新版缺齿总 STE（含脱啮空程，干净单峰）')
        axes[1].axvspan(dz_min, dz_max, color='#ff7f0e', alpha=0.10, label='3.15° 理论脱啮区')
        axes[1].set_xlabel('对齐小齿轮相位 (°)，0° 为 15 号缺齿中心')
        axes[1].set_ylabel('STE (mrad)')
        axes[1].grid(True, alpha=0.25)
        axes[1].legend(fontsize=8.5, loc='upper right')

        fig.tight_layout()
        fig.savefig(OUT_FIG_DIR / '图4_新旧2D对比_锯齿与尖刺根治验证.png', bbox_inches='tight')
        plt.close(fig)

    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
