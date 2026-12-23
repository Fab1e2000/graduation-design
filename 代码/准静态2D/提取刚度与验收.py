# -*- coding: utf-8 -*-
"""
第一阶段 2D-V2 阶段 A（关键相位试算）双口径提取与五项门禁验收脚本（纯 Python）。

核心口径（对应 plan_12_14.md 修复 4~5）：
1. 统一系统零点基准：由健康组所有相位在低载段（2~6 N·m）线性外推得到的初始接触角均值
   theta_zero_ref（主要反映 PRELOAD_ANGLE=-1e-5 带来的确定性初始微隙 0.0328 mrad），
   只扣除该统一基准，绝不扣除缺齿本身的真实脱啮空转角。
2. 目标负载窄窗口查表：对任意指定目标负载 T（默认 5 / 10 / 20 N·m），
   仅在 [0.8T, 1.2T] 窄区间内线性拟合局部切线刚度 km_tan(T)，互不串扰。
3. 双口径输出：
   - 真实总 STE（含缺齿脱啮空转）：ste_total_rad = theta1(T) - theta_zero_ref
   - 等效割线刚度：km_eff(T) = T / (ste_total_rad * rb1^2)
   - 独立脱啮空程：theta_gap_rad = max(0, theta_onset - theta_zero_ref)
   - 纯弹性变形与弹性刚度：ste_elastic_rad = theta1(T) - theta_onset，供 LPM 严格解耦调用
   - 名义零载脱啮标志：nominal_disengaged（theta_gap_rad > 0.015 mrad）

用法：
  .venv/bin/python 代码/准静态2D/提取刚度与验收.py --raw-dir 数据/准静态2D_试算/原始曲线 --out-data 数据/准静态2D_试算 --out-fig 数据/成果/阶段A试算
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

Z1, Z2 = 29, 95
MODULE_MM = 1.5
ALPHA_DEG = 20.0
RB1_MM = 0.5 * MODULE_MM * Z1 * math.cos(math.radians(ALPHA_DEG))
LOADS_NM = (5.0, 10.0, 20.0)


def configure_plot_style() -> None:
    plt.rcParams['font.sans-serif'] = [
        'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei',
        'SimHei', 'STHeiti', 'Arial Unicode MS',
    ]
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 160


def signed_forward_torque(m_signed: np.ndarray) -> np.ndarray:
    """按加载末端方向统一正向反力矩，将预载步残留的齿背反向力矩置零，避免 abs() 误判接触起点。"""
    sign = 1.0 if m_signed[-1] >= 0.0 else -1.0
    return np.maximum(0.0, sign * m_signed)


def estimate_onset_angle(theta: np.ndarray, m_fwd: np.ndarray) -> float:
    """用低载稳态正向接触段（2~6 N·m）线性外推零载荷截距，精准定位首次接触建立角。"""
    # 仅在首次达到零载之后的递增段拟合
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
    idx = int(above[0])
    return float(th_sub[max(0, idx - 1)])


def extract_at_torque(theta: np.ndarray, m_nmm: np.ndarray,
                      torque_nm: float, theta_zero_ref: float,
                      theta_onset: float) -> dict:
    """围绕目标负载 T 的窄区间 [0.8T, 1.2T] 提取局部切线刚度、总 STE 与等效割线刚度。"""
    target_nmm = torque_nm * 1000.0
    order = np.argsort(theta)
    th_s = theta[order]
    m_s = m_nmm[order]
    m_env = np.maximum.accumulate(m_s)

    if m_env[-1] < target_nmm:
        return {
            'reached': False, 'theta_at_T_rad': np.nan,
            'ste_total_rad': np.nan, 'ste_elastic_rad': np.nan,
            'km_tan_N_m': np.nan, 'km_eff_N_m': np.nan, 'km_el_sec_N_m': np.nan,
            'n_fit': 0,
        }

    th_T = float(np.interp(target_nmm, m_env, th_s))
    lo, hi = 0.80 * target_nmm, 1.20 * target_nmm
    mask = (m_s >= lo) & (m_s <= hi)
    # 若窄窗口不足 3 点，适度扩到 [0.7T, 1.3T] 保证稳定拟合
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
        'reached': True,
        'theta_at_T_rad': th_T,
        'ste_total_rad': ste_total,
        'ste_elastic_rad': ste_elastic,
        'km_tan_N_m': km_tan,
        'km_eff_N_m': km_eff,
        'km_el_sec_N_m': km_el_sec,
        'n_fit': n_fit,
    }


def run(raw_dir: Path, out_data: Path, out_fig: Path) -> dict:
    out_data.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    summary_files = sorted(raw_dir.glob('*_summary.json'))
    if not summary_files:
        raise FileNotFoundError(f'未找到任何试算 summary.json: {raw_dir}')

    records = []
    curves = {}
    for sfile in summary_files:
        s = json.loads(sfile.read_text(encoding='utf-8-sig'))
        cpath = raw_dir / s['curve_csv']
        cdf = pd.read_csv(cpath, encoding='utf-8-sig')
        th = cdf['theta1_rad'].to_numpy(dtype=float)
        m_nmm = signed_forward_torque(cdf['reaction1_Nmm'].to_numpy(dtype=float))
        onset = estimate_onset_angle(th, m_nmm)
        s['theta_onset_rad'] = onset
        records.append(s)
        curves[s['job_name']] = (th, m_nmm)

    base_df = pd.DataFrame(records)
    # 1. 健康基准组（0.05 mm）测算统一系统零点偏移
    h_main = base_df[(base_df['case'] == 'healthy') & (base_df['group'] == 'healthy_005')]
    if h_main.empty:
        h_main = base_df[base_df['case'] == 'healthy']
    theta_zero_ref = float(h_main['theta_onset_rad'].mean())
    theta_zero_std = float(h_main['theta_onset_rad'].std(ddof=0))

    # 2. 对多负载统一提取
    rows = []
    for _, r in base_df.iterrows():
        th, m_nmm = curves[r['job_name']]
        onset = float(r['theta_onset_rad'])
        gap = max(0.0, onset - theta_zero_ref)
        item = {
            'job_name': r['job_name'],
            'case': r['case'],
            'group': r['group'],
            'phase_deg': float(r['phase_deg']),
            'tooth_size_mm': float(r['tooth_size_mm']),
            'converged': bool(r['converged']),
            'n_points': int(r['n_points']),
            'max_reaction_Nm': float(r['max_reaction_Nmm']) / 1000.0,
            'theta_onset_mrad': onset * 1e3,
            'theta_zero_ref_mrad': theta_zero_ref * 1e3,
            'theta_gap_mrad': gap * 1e3,
            'gap_loa_um': gap * RB1_MM * 1e3,
            'nominal_disengaged': bool(gap > 1.5e-5),
        }
        for T in LOADS_NM:
            tag = f'{int(T)}Nm'
            res = extract_at_torque(th, m_nmm, T, theta_zero_ref, onset)
            item[f'km_tan_{tag}_MNm'] = res['km_tan_N_m'] / 1e6
            item[f'km_eff_{tag}_MNm'] = res['km_eff_N_m'] / 1e6
            item[f'km_el_sec_{tag}_MNm'] = res['km_el_sec_N_m'] / 1e6
            item[f'ste_total_{tag}_mrad'] = res['ste_total_rad'] * 1e3
            item[f'ste_elastic_{tag}_mrad'] = res['ste_elastic_rad'] * 1e3
            item[f'n_fit_{tag}'] = res['n_fit']
        rows.append(item)

    df = pd.DataFrame(rows).sort_values(['group', 'phase_deg']).reset_index(drop=True)
    csv_out = out_data / '阶段A_多负载提取汇总.csv'
    df.to_csv(csv_out, index=False, encoding='utf-8-sig')

    # 3. 五项门禁自动量化核验
    gates = {}
    # 门禁1：健康双齿区 6 相位平滑度（以积分量等效割线刚度 km_eff 与总 STE 抖动为主判据，同时记录局部切线刚度）
    h_dt = df[(df['group'] == 'healthy_005') & (df['phase_deg'] < 0)].sort_values('phase_deg')
    if len(h_dt) >= 2:
        dkm_eff = np.abs(np.diff(h_dt['km_eff_10Nm_MNm'].to_numpy()))
        dkm_tan = np.abs(np.diff(h_dt['km_tan_10Nm_MNm'].to_numpy()))
        dste = np.abs(np.diff(h_dt['ste_total_10Nm_mrad'].to_numpy()))
        gates['gate1_healthy_double_tooth_smoothness'] = {
            'n_phases': int(len(h_dt)),
            'km_eff_10Nm_values_MNm': [round(float(x), 3) for x in h_dt['km_eff_10Nm_MNm']],
            'km_tan_10Nm_values_MNm': [round(float(x), 3) for x in h_dt['km_tan_10Nm_MNm']],
            'ste_total_10Nm_values_mrad': [round(float(x), 5) for x in h_dt['ste_total_10Nm_mrad']],
            'max_step_jump_km_eff_MNm': round(float(np.max(dkm_eff)), 4),
            'rms_step_jump_km_eff_MNm': round(float(np.sqrt(np.mean(dkm_eff ** 2))), 4),
            'max_step_jump_ste_mrad': round(float(np.max(dste)), 5),
            'max_step_jump_km_tan_MNm': round(float(np.max(dkm_tan)), 4),
            'old_2d_max_jump_MNm': 6.19,
            'passed': bool(np.max(dkm_eff) < 1.5 and np.max(dste) < 0.001),
        }

    # 门禁2：0.05 mm vs 0.035 mm 网格无关性
    h_fine = df[df['group'] == 'healthy_0035'].sort_values('phase_deg')
    mesh_cmp = []
    for _, rf in h_fine.iterrows():
        m05 = df[(df['group'] == 'healthy_005') & (np.isclose(df['phase_deg'], rf['phase_deg'], atol=1e-3))]
        if not m05.empty:
            k05 = float(m05['km_tan_10Nm_MNm'].iloc[0])
            k35 = float(rf['km_tan_10Nm_MNm'])
            rel = abs(k05 - k35) / k35
            mesh_cmp.append({
                'phase_deg': round(float(rf['phase_deg']), 4),
                'km_005_MNm': round(k05, 3),
                'km_0035_MNm': round(k35, 3),
                'relative_diff_pct': round(rel * 100.0, 4),
            })
    gates['gate2_mesh_independence_005_vs_0035'] = {
        'pairs': mesh_cmp,
        'max_relative_diff_pct': round(max((p['relative_diff_pct'] for p in mesh_cmp), default=99.0), 4),
        'passed': bool(mesh_cmp and all(p['relative_diff_pct'] < 1.0 for p in mesh_cmp)),
    }

    # 门禁3：缺齿脱啮区总 STE 单峰无反方向尖刺 + 空转角吻合几何理论 (~0.36~0.44 mrad)
    m_df = df[df['group'] == 'missing_005'].sort_values('phase_deg')
    if len(m_df) >= 3:
        tot_ste = m_df['ste_total_10Nm_mrad'].to_numpy()
        peak_idx = int(np.argmax(tot_ste))
        # 单峰判据：峰值左侧单调递增、峰值右侧单调递减
        left_mono = bool(np.all(np.diff(tot_ste[:peak_idx + 1]) >= -1e-4))
        right_mono = bool(np.all(np.diff(tot_ste[peak_idx:]) <= 1e-4))
        max_gap = float(m_df['theta_gap_mrad'].max())
        gates['gate3_missing_deadzone_unimodal'] = {
            'phases_deg': [round(float(x), 4) for x in m_df['phase_deg']],
            'ste_total_10Nm_mrad': [round(float(x), 4) for x in tot_ste],
            'theta_gap_mrad': [round(float(x), 4) for x in m_df['theta_gap_mrad']],
            'km_eff_10Nm_MNm': [round(float(x), 2) for x in m_df['km_eff_10Nm_MNm']],
            'peak_phase_deg': round(float(m_df['phase_deg'].iloc[peak_idx]), 4),
            'peak_ste_total_mrad': round(float(tot_ste[peak_idx]), 4),
            'max_gap_mrad': round(max_gap, 4),
            'all_marked_disengaged': bool(m_df['nominal_disengaged'].all()),
            'unimodal_no_reverse_spike': bool(left_mono and right_mono),
            'passed': bool(left_mono and right_mono and 0.30 <= max_gap <= 0.55),
        }

    # 门禁4：裂纹单齿谷底刚度相对健康合理下降（约 12%~22%）
    c_df = df[df['group'] == 'crack_005'].sort_values('phase_deg')
    h_st = df[(df['group'] == 'healthy_005') & (np.isclose(df['phase_deg'], 2.4828, atol=0.05))]
    c_st = c_df[np.isclose(c_df['phase_deg'], 2.4828, atol=0.05)]
    if not h_st.empty and not c_st.empty:
        kh = float(h_st['km_tan_10Nm_MNm'].iloc[0])
        kc = float(c_st['km_tan_10Nm_MNm'].iloc[0])
        drop_pct = (kh - kc) / kh * 100.0
        gates['gate4_crack_single_tooth_drop'] = {
            'phase_deg': round(float(c_st['phase_deg'].iloc[0]), 4),
            'healthy_km_MNm': round(kh, 3),
            'crack_km_MNm': round(kc, 3),
            'drop_pct': round(drop_pct, 2),
            'passed': bool(10.0 <= drop_pct <= 25.0),
        }

    # 门禁5：多负载（5 / 10 / 20 N·m）查表一致性（缺齿谷底等效刚度随负载单调递增）
    if not m_df.empty:
        p_mid = m_df.iloc[int(np.argmax(m_df['theta_gap_mrad'].to_numpy()))]
        k5, k10, k20 = float(p_mid['km_eff_5Nm_MNm']), float(p_mid['km_eff_10Nm_MNm']), float(p_mid['km_eff_20Nm_MNm'])
        gates['gate5_multiload_lookup'] = {
            'phase_deg': round(float(p_mid['phase_deg']), 4),
            'missing_km_eff_5_10_20Nm_MNm': [round(k5, 2), round(k10, 2), round(k20, 2)],
            'monotonic_with_load': bool(k5 < k10 < k20),
            'passed': bool(np.isfinite(k5) and np.isfinite(k10) and np.isfinite(k20) and k5 < k10 < k20),
        }

    report = {
        'theta_zero_ref_mrad': round(theta_zero_ref * 1e3, 5),
        'theta_zero_std_mrad': round(theta_zero_std * 1e3, 5),
        'all_converged': bool(df['converged'].all()),
        'total_phases': int(len(df)),
        'gates': gates,
        'all_gates_passed': bool(df['converged'].all() and all(g.get('passed', False) for g in gates.values())),
    }
    (out_data / '阶段A_门禁验收报告.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    # 4. 绘制四联诊断图
    configure_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))

    # 图1：健康双齿区连续 6 相位（0.05 mm vs 0.035 mm）
    ax = axes[0, 0]
    if not h_dt.empty:
        ax.plot(h_dt['phase_deg'], h_dt['km_eff_10Nm_MNm'], 'o-', lw=2.2, color='#1f77b4', label='新版 0.05 mm 等效刚度 (T/STE)')
        ax.plot(h_dt['phase_deg'], h_dt['km_tan_10Nm_MNm'], 's--', lw=1.3, color='#7f7f7f', alpha=0.75, label='局部切线刚度 (8~12 N·m)')
        h_f_dt = h_fine[h_fine['phase_deg'] < 0]
        if not h_f_dt.empty:
            ax.scatter(h_f_dt['phase_deg'], h_f_dt['km_eff_10Nm_MNm'], s=65, marker='D', color='#d62728', zorder=5, label='0.035 mm 细网格验证')
        ym = float(h_dt['km_eff_10Nm_MNm'].mean())
        ax.set_ylim(ym - 8, ym + 8)
    ax.set_title('门禁1 & 2：健康双齿区连续相位平滑度 (10 N·m)')
    ax.set_xlabel('对齐相位 (°)')
    ax.set_ylabel('线啮合刚度 $k_m$ (MN/m)')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 图2：缺齿脱啮交接区总 STE（无反方向尖刺）与独立空转角
    ax = axes[0, 1]
    if not m_df.empty:
        ax.plot(m_df['phase_deg'], m_df['ste_total_10Nm_mrad'], 'o-', lw=2.2, color='#1f77b4', label='新版真实总 STE (10 N·m)')
        ax.plot(m_df['phase_deg'], m_df['theta_gap_mrad'], 's--', lw=1.6, color='#ff7f0e', label='独立脱啮空转角 (零载)')
        ax.plot(m_df['phase_deg'], m_df['ste_elastic_10Nm_mrad'], '^:', lw=1.4, color='#7f7f7f', label='接触后纯弹性变形')
    ax.set_title('门禁3：缺齿脱啮核心区（反方向尖刺消除验证）')
    ax.set_xlabel('对齐相位 (°)')
    ax.set_ylabel('转角 (mrad)')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 图3：缺齿核心区多负载查表（5 / 10 / 20 N·m 等效刚度）
    ax = axes[1, 0]
    if not m_df.empty:
        for T, col, sty in ((5, '#2ca02c', 's-'), (10, '#1f77b4', 'o-'), (20, '#9467bd', '^-')):
            ax.plot(m_df['phase_deg'], m_df[f'km_eff_{T}Nm_MNm'], sty, lw=1.9, color=col, label=f'负载 {T} N·m 等效刚度')
    ax.set_title('门禁5：缺齿脱啮区多负载查表（越轻载越趋近 0）')
    ax.set_xlabel('对齐相位 (°)')
    ax.set_ylabel('等效割线刚度 (MN/m)')
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 图4：单齿区三工况对比（健康 / 裂纹 / 缺齿）原始 M-θ 曲线
    ax = axes[1, 1]
    for grp, lbl, col in (('healthy_005', '健康 (2.48°)', '#555555'),
                          ('crack_005', '50%裂纹 (2.48°)', '#d62728'),
                          ('missing_005', '缺齿 (2.69° 谷底)', '#1f77b4')):
        target_ph = 2.6897 if grp == 'missing_005' else 2.4828
        sub = df[(df['group'] == grp) & (np.isclose(df['phase_deg'], target_ph, atol=0.05))]
        if not sub.empty:
            jname = str(sub['job_name'].iloc[0])
            th, m_nmm = curves[jname]
            ax.plot((th - theta_zero_ref) * 1e3, m_nmm / 1000.0, lw=1.9, color=col, label=lbl)
    ax.axhline(10.0, color='black', ls='--', lw=0.9, alpha=0.6, label='额定 10 N·m')
    ax.set_title('门禁4：三工况原始力矩—净转角曲线对比')
    ax.set_xlabel('相对健康零点转角 (mrad)')
    ax.set_ylabel('反力矩 $M$ (N·m)')
    ax.set_xlim(left=-0.02)
    ax.set_ylim(0, 32)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle('第一阶段高分辨率 2D（0.05 mm 固定网格）阶段 A 门禁验收总览', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out_fig / '阶段A_五项门禁验收总览.png', bbox_inches='tight')
    plt.close(fig)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description='第一阶段 2D-V2 阶段 A 双口径提取与门禁验收')
    parser.add_argument('--raw-dir', required=True)
    parser.add_argument('--out-data', required=True)
    parser.add_argument('--out-fig', required=True)
    args = parser.parse_args()
    run(Path(args.raw_dir), Path(args.out_data), Path(args.out_fig))


if __name__ == '__main__':
    main()
