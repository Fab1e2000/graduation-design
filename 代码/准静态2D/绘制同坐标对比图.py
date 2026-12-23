# -*- coding: utf-8 -*-
"""
按旧版三工况 TVMS & STE 对齐图的完全相同排版与横轴范围（-37.2° ~ +37.2°），
绘制修复后单图与修复前后左右对照图。
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NEW_ROOT = PROJECT_ROOT / '数据' / '准静态2D_正式'
OLD_ROOT = PROJECT_ROOT / '归档' / '2026-12-14_旧版仿真归档' / '数据'
OUT_DIR = PROJECT_ROOT / '数据' / '成果' / '第一阶段2D正式'

Z1 = 29
PITCH_DEG = 360.0 / Z1
PTS_PER_PITCH = 120
STEP_DEG = PITCH_DEG / PTS_PER_PITCH
TOOTH15_BASE_IDX = 15 * PTS_PER_PITCH
FULL_PTS = 95 * PTS_PER_PITCH


def configure_style() -> None:
    plt.rcParams['font.sans-serif'] = [
        'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei',
        'SimHei', 'STHeiti', 'Arial Unicode MS',
    ]
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 200


def slice_centered_full(df_full: pd.DataFrame, half_pitches: float = 3.0) -> pd.DataFrame:
    """从 11400 点全周期表围绕 15 号齿（idx=1800）切片 [-half_pitches, +half_pitches] 齿距。"""
    n_half = int(round(half_pitches * PTS_PER_PITCH))
    ks = np.arange(-n_half, n_half + 1, dtype=int)
    fidxs = (TOOTH15_BASE_IDX + ks) % FULL_PTS
    sub = df_full.iloc[fidxs].copy().reset_index(drop=True)
    sub['aligned_deg'] = ks * STEP_DEG
    return sub


def load_old_centered() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    old_h = pd.read_csv(OLD_ROOT / '准静态' / 'TVMS_S1_健康_10Nm_0.20mm.csv')
    old_c = pd.read_csv(OLD_ROOT / '准静态裂纹' / '正式' / 'TVMS_S1_裂纹_10Nm_全周期.csv')
    old_m = pd.read_csv(OLD_ROOT / '准静态缺齿' / '正式' / 'TVMS_S1_缺齿_10Nm_全周期.csv')

    # 旧版全周期中 15 号齿中心偏移为 15.5 * PITCH_DEG
    center = 15.5 * PITCH_DEG
    half_deg = 3.0 * PITCH_DEG

    def clip_old(df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d['aligned_deg'] = d['phase_deg'] - center
        return d[(d['aligned_deg'] >= -half_deg - 1e-6) & (d['aligned_deg'] <= half_deg + 1e-6)].sort_values('aligned_deg')

    oc = clip_old(old_c)
    om = clip_old(old_m)
    ph = om['aligned_deg'].to_numpy()
    oh_km = np.interp(np.mod(ph + 0.5 * PITCH_DEG, PITCH_DEG), old_h['phase_deg'], old_h['km_N_m']) / 1e6
    oh_ste = np.interp(np.mod(ph + 0.5 * PITCH_DEG, PITCH_DEG), old_h['phase_deg'], old_h['ste_rad']) * 1e3
    oc_km = np.interp(ph, oc['aligned_deg'], oc['km_N_m']) / 1e6
    oc_ste = np.interp(ph, oc['aligned_deg'], oc['ste_rad']) * 1e3
    om_km = om['km_N_m'].to_numpy() / 1e6
    om_ste = om['ste_rad'].to_numpy() * 1e3
    return ph, oh_km, oh_ste, oc_km, oc_ste, om_km, om_ste


def main() -> None:
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    new_h = slice_centered_full(pd.read_csv(NEW_ROOT / 'healthy' / 'TVMS_S1_健康_10Nm_0.05mm_全周期11400点.csv'))
    new_c = slice_centered_full(pd.read_csv(NEW_ROOT / 'crack' / 'TVMS_S1_裂纹_10Nm_0.05mm_全周期11400点.csv'))
    new_m = slice_centered_full(pd.read_csv(NEW_ROOT / 'missing' / 'TVMS_S1_缺齿_10Nm_0.05mm_全周期11400点.csv'))
    ph_n = new_m['aligned_deg'].to_numpy()

    # 1. 同款排版单图（修复版）
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True)

    ax = axes[0]
    ax.plot(ph_n, new_h['km_eff_N_m'] / 1e6, '--', lw=1.4, color='#7f7f7f', label='健康')
    ax.plot(ph_n, new_c['km_eff_N_m'] / 1e6, lw=1.6, color='#d62728', label='15号齿根裂纹')
    ax.plot(ph_n, new_m['km_eff_N_m'] / 1e6, lw=1.8, color='#1f77b4', label='15号缺齿（带载等效）')
    ax.plot(ph_n, new_m['km_nominal_N_m'] / 1e6, ':', lw=1.4, color='#1f77b4', alpha=0.65, label='15号缺齿（名义零刚度区）')
    ax.axvline(0.0, color='black', ls=':', lw=1.0, alpha=0.8)
    ax.set_ylabel('线啮合刚度 $k_m$ (MN/m)')
    ax.set_ylim(-6, 208)
    ax.set_xlim(-38.5, 38.5)
    ax.set_title('第一级齿轮副：健康 / 齿根裂纹 / 单齿缺失 TVMS 与 STE（修复后 · 0.05 mm 固定网格，10 N·m）')
    ax.grid(True, alpha=0.22)
    ax.legend(ncol=4, fontsize=8.5, loc='lower left', frameon=True)

    ax = axes[1]
    ax.plot(ph_n, new_h['ste_total_rad'] * 1e3, '--', lw=1.4, color='#7f7f7f', label='健康')
    ax.plot(ph_n, new_c['ste_total_rad'] * 1e3, lw=1.6, color='#d62728', label='15号齿根裂纹')
    ax.plot(ph_n, new_m['ste_total_rad'] * 1e3, lw=1.8, color='#1f77b4', label='15号缺齿（含脱啮空程）')
    ax.axvline(0.0, color='black', ls=':', lw=1.0, alpha=0.8)
    ax.set_xlabel('对齐小齿轮相位 (°)；0°为15号故障齿中心')
    ax.set_ylabel('总 STE (mrad)')
    ax.set_ylim(0.10, 0.63)
    ax.grid(True, alpha=0.22)
    ax.legend(ncol=3, fontsize=8.5, loc='upper right', frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / '图5_三工况TVMS与STE对齐对比_修复版_同坐标.png', bbox_inches='tight')
    plt.close(fig)

    # 2. 修复前 vs 修复后左右并排对照图（严格统一坐标范围！）
    ph_o, oh_km, oh_ste, oc_km, oc_ste, om_km, om_ste = load_old_centered()

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 7.6), sharex=True, sharey='row')

    # 左上：修复前 TVMS
    ax = axes[0, 0]
    ax.plot(ph_o, oh_km, '--', lw=1.3, color='#7f7f7f', label='健康')
    ax.plot(ph_o, oc_km, lw=1.4, color='#d62728', label='15号齿根裂纹')
    ax.plot(ph_o, om_km, lw=1.5, color='#1f77b4', label='15号缺齿')
    ax.axvline(0.0, color='black', ls=':', lw=1.0, alpha=0.75)
    ax.set_title('修复前（旧版：0.20 mm 逐相位重划 + 剪去空转）', fontsize=11.5, fontweight='bold', color='#a33')
    ax.set_ylabel('线啮合刚度 $k_m$ (MN/m)')
    ax.set_ylim(-6, 208)
    ax.set_xlim(-38.5, 38.5)
    ax.grid(True, alpha=0.22)
    ax.legend(ncol=3, fontsize=8.5, loc='lower left')

    # 右上：修复后 TVMS
    ax = axes[0, 1]
    ax.plot(ph_n, new_h['km_eff_N_m'] / 1e6, '--', lw=1.3, color='#7f7f7f', label='健康')
    ax.plot(ph_n, new_c['km_eff_N_m'] / 1e6, lw=1.5, color='#d62728', label='15号齿根裂纹')
    ax.plot(ph_n, new_m['km_eff_N_m'] / 1e6, lw=1.7, color='#1f77b4', label='15号缺齿（带载等效）')
    ax.plot(ph_n, new_m['km_nominal_N_m'] / 1e6, ':', lw=1.3, color='#1f77b4', alpha=0.65, label='名义零刚度区')
    ax.axvline(0.0, color='black', ls=':', lw=1.0, alpha=0.75)
    ax.set_title('修复后（新版：0.05 mm 固定网格 + 保留脱啮空程）', fontsize=11.5, fontweight='bold', color='#1b6e3c')
    ax.grid(True, alpha=0.22)
    ax.legend(ncol=2, fontsize=8.5, loc='lower left')

    # 左下：修复前 STE
    ax = axes[1, 0]
    ax.plot(ph_o, oh_ste, '--', lw=1.3, color='#7f7f7f', label='健康')
    ax.plot(ph_o, oc_ste, lw=1.4, color='#d62728', label='15号齿根裂纹')
    ax.plot(ph_o, om_ste, lw=1.5, color='#1f77b4', label='15号缺齿（扣空转，谷底反向下凹）')
    ax.axvline(0.0, color='black', ls=':', lw=1.0, alpha=0.75)
    ax.set_xlabel('对齐小齿轮相位 (°)；0°为15号故障齿中心')
    ax.set_ylabel('STE (mrad)')
    ax.set_ylim(0.10, 0.63)
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=8.5, loc='upper right')

    # 右下：修复后 STE
    ax = axes[1, 1]
    ax.plot(ph_n, new_h['ste_total_rad'] * 1e3, '--', lw=1.3, color='#7f7f7f', label='健康')
    ax.plot(ph_n, new_c['ste_total_rad'] * 1e3, lw=1.5, color='#d62728', label='15号齿根裂纹')
    ax.plot(ph_n, new_m['ste_total_rad'] * 1e3, lw=1.7, color='#1f77b4', label='15号缺齿（真实总 STE，干净单峰）')
    ax.axvline(0.0, color='black', ls=':', lw=1.0, alpha=0.75)
    ax.set_xlabel('对齐小齿轮相位 (°)；0°为15号故障齿中心')
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=8.5, loc='upper right')

    fig.suptitle('第一级齿轮副三工况 TVMS 与 STE：修复前后严格同坐标对比（10 N·m）', fontsize=13.5, fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT_DIR / '图6_修复前后三工况TVMS与STE左右对照.png', bbox_inches='tight')
    plt.close(fig)
    print('DONE: 图5 与 图6 已生成')


if __name__ == '__main__':
    main()
