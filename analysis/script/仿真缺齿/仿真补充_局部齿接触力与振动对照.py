# -*- coding: utf-8 -*-
"""
缺齿仿真（v3）：局部单齿接触力（#13~#17）与四通道振动加速度时域对照分析

产出（保存至 analysis/result/graphs/仿真缺齿/）：
  1. 仿真缺齿_局部齿接触力_图1_单齿接触力与四通道振动时域对照.png
     - 聚焦第 3 次缺齿过啮合瞬间（保留真实时间刻度，窗口约 16 ms）
     - 上两行：健康基准 vs 缺齿故障局部单齿法向接触力 CFNM（#13~#17 单齿交替 + 总啮合力），
       直观展现“#14 卸载 → #15 缺齿处总接触力断崖归零（空程脱啮） → #16 重入啮合碰撞尖峰”
     - 下两行：同时间轴下中间轴（RP2_A2/A1）与输入轴（RP1_A2/A1）四通道振动加速度对照
  2. 仿真缺齿_局部齿接触力_图2_五周期稳态总接触力与振动联动.png
     - 展示 0.05 ~ 0.648 s 完整 5 个缺齿周期内总啮合接触力与主力通道 RP2_A2 振动加速度的锁相演化
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 数据读取模块 import (
    SIM_IMPACT_CENTERS,
    SIM_MISSING_GRAPH_DIR as RESULT_GRAPH_DIR,
    SIM_TRIM_END_S,
    SIM_TRIM_START_S,
    configure_plot_style,
    load_contact_force_csv,
    load_simulation_csv,
)

configure_plot_style(plt, dpi=180)

HEALTHY_ACC_FILE = "sim_healthy_30Hz_12800Hz_v2.csv"
MISSING_ACC_FILE = "sim_missing_30Hz_12800Hz_v2.csv"

C_HEALTHY = "#2563EB"
C_MISSING = "#DC2626"

TOOTH_COLORS = {
    13: "#64748B",
    14: "#0284C7",
    15: "#16A34A",
    16: "#EA580C",
    17: "#9333EA",
}


def find_impact_center(t: np.ndarray, acc: np.ndarray, approx_t: float, half_win: float = 0.015) -> float:
    m = (t >= approx_t - half_win) & (t <= approx_t + half_win)
    if not np.any(m):
        return approx_t
    idx = int(np.argmax(np.abs(acc[m])))
    return float(t[m][idx])


def main() -> None:
    RESULT_GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    df_cf_h = load_contact_force_csv("healthy", trim_start_s=SIM_TRIM_START_S, trim_end_s=SIM_TRIM_END_S)
    df_cf_m = load_contact_force_csv("missing", trim_start_s=SIM_TRIM_START_S, trim_end_s=SIM_TRIM_END_S)

    acc_h = {}
    acc_m = {}
    for ch in ("RP2_A2", "RP2_A1", "RP1_A2", "RP1_A1"):
        th, ah, _, _ = load_simulation_csv(HEALTHY_ACC_FILE, column=ch, trim_start_s=SIM_TRIM_START_S, trim_end_s=SIM_TRIM_END_S)
        tm, am, _, _ = load_simulation_csv(MISSING_ACC_FILE, column=ch, trim_start_s=SIM_TRIM_START_S, trim_end_s=SIM_TRIM_END_S)
        acc_h[ch] = (th, ah)
        acc_m[ch] = (tm, am)

    # 自动精定位第 3 次冲击中心
    t0 = find_impact_center(acc_m["RP2_A2"][0], acc_m["RP2_A2"][1], SIM_IMPACT_CENTERS[2])
    t_win_l = t0 - 0.0065
    t_win_r = t0 + 0.0095

    # === 图 1：局部单齿接触力（#13~#17）与四通道振动时域同轴对照 ===
    fig, axes = plt.subplots(4, 1, figsize=(13.0, 11.2), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.25, 1.0, 1.0]})

    # Row 0: 健康单齿接触力交替
    ax = axes[0]
    mh = (df_cf_h["Time_s"] >= t_win_l) & (df_cf_h["Time_s"] <= t_win_r)
    th_cf = df_cf_h.loc[mh, "Time_s"].to_numpy()
    if "TEETH_CFNM_N" in df_cf_h.columns:
        ax.plot(th_cf, df_cf_h.loc[mh, "TEETH_CFNM_N"], color="#0F172A", linewidth=1.6, linestyle="--", alpha=0.85, label="总法向接触力 (理论均值 149.4 N)")
    for ti in (13, 14, 15, 16, 17):
        col = f"T{ti}_CFNM_N"
        if col in df_cf_h.columns:
            ax.plot(th_cf, df_cf_h.loc[mh, col], color=TOOTH_COLORS[ti], linewidth=1.55, label=f"#{ti} 齿")
    ax.axhline(149.36, color="#94A3B8", linestyle=":", linewidth=0.9)
    ax.set_ylabel("法向接触力 (N)", fontsize=9.8)
    ax.set_title("① 健康基准：局部单齿接触力平滑交替（重合度 1.746，双齿分担 ~75 N / 单齿独担 ~150 N）", fontsize=10.8, fontweight="bold", loc="left")
    ax.legend(loc="upper right", ncol=6, fontsize=8.3, framealpha=0.92)
    ax.grid(True, alpha=0.28)

    # Row 1: 缺齿单齿接触力突变
    ax = axes[1]
    mm = (df_cf_m["Time_s"] >= t_win_l) & (df_cf_m["Time_s"] <= t_win_r)
    tm_cf = df_cf_m.loc[mm, "Time_s"].to_numpy()
    cf_all_m = df_cf_m.loc[mm, "TEETH_CFNM_N"].to_numpy() if "TEETH_CFNM_N" in df_cf_m.columns else None
    if cf_all_m is not None:
        ax.plot(tm_cf, cf_all_m, color="#0F172A", linewidth=1.7, linestyle="--", alpha=0.88, label="总法向接触力")
    for ti in (13, 14, 16, 17):
        col = f"T{ti}_CFNM_N"
        if col in df_cf_m.columns:
            ax.plot(tm_cf, df_cf_m.loc[mm, col], color=TOOTH_COLORS[ti], linewidth=1.75, label=f"#{ti} 齿")
    # 高亮 #15 缺齿失啮 → #16 重啮合碰撞核心区（动态定位 #14 卸载至 #16 碰撞主峰区间）
    if cf_all_m is not None:
        pk_idx = int(np.argmax(cf_all_m))
        t_cf_pk, v_cf_pk = float(tm_cf[pk_idx]), float(cf_all_m[pk_idx])
        ax.axvspan(t_cf_pk - 0.0012, t_cf_pk + 0.0004, color="#FEF08A", alpha=0.55, zorder=0, label="#15 缺齿脱啮与 #16 碰撞冲击区")
        ax.scatter([t_cf_pk], [v_cf_pk], color="#DC2626", s=38, zorder=5)
        ax.annotate(
            f"#16 重啮合碰撞峰值\n{v_cf_pk:.1f} N ({v_cf_pk/149.36:.2f}× 均值)",
            xy=(t_cf_pk, v_cf_pk),
            xytext=(t_cf_pk + 0.0012, v_cf_pk * 0.78),
            fontsize=8.6, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
            arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0),
        )
        ymax_cf = max(320.0, v_cf_pk * 1.18)
        axes[0].set_ylim(-10, ymax_cf)
        ax.set_ylim(-10, ymax_cf)
    ax.set_ylabel("法向接触力 (N)", fontsize=9.8)
    ax.set_title("② 缺齿故障（#15 齿全缺）：#14 卸载 → #15 空档脱啮归零 → #16 滞后碰撞打出尖峰", fontsize=10.8, fontweight="bold", loc="left")
    ax.legend(loc="upper right", ncol=4, fontsize=8.3, framealpha=0.92)
    ax.grid(True, alpha=0.28)

    # Row 2: 中间轴 RP2 两通道振动（切向 Y + 径向 X）
    ax = axes[2]
    for ch, ls, lbl_prefix in [("RP2_A2", "-", "RP2_Y (切向)"), ("RP2_A1", "--", "RP2_X (径向)")]:
        th, ah = acc_h[ch]
        tm, am = acc_m[ch]
        mh_a = (th >= t_win_l) & (th <= t_win_r)
        mm_a = (tm >= t_win_l) & (tm <= t_win_r)
        ax.plot(th[mh_a], ah[mh_a], color=C_HEALTHY, linestyle=ls, linewidth=1.1, alpha=0.65, label=f"健康 {lbl_prefix}")
        ax.plot(tm[mm_a], am[mm_a], color=C_MISSING, linestyle=ls, linewidth=1.45, alpha=0.95, label=f"缺齿 {lbl_prefix}")
    ax.set_ylabel(r"加速度 ($\mathrm{m/s^2}$)", fontsize=9.8)
    ax.set_title("③ 中间轴 RP2（故障所在轴）两通道振动响应：与 #16 齿碰撞尖峰同步爆发剧烈双极性冲击", fontsize=10.8, fontweight="bold", loc="left")
    ax.legend(loc="upper right", ncol=4, fontsize=8.2, framealpha=0.92)
    ax.grid(True, alpha=0.28)

    # Row 3: 输入轴 RP1 两通道振动（切向 Y + 径向 X）
    ax = axes[3]
    for ch, ls, lbl_prefix in [("RP1_A2", "-", "RP1_Y (切向)"), ("RP1_A1", "--", "RP1_X (径向)")]:
        th, ah = acc_h[ch]
        tm, am = acc_m[ch]
        mh_a = (th >= t_win_l) & (th <= t_win_r)
        mm_a = (tm >= t_win_l) & (tm <= t_win_r)
        ax.plot(th[mh_a], ah[mh_a], color=C_HEALTHY, linestyle=ls, linewidth=1.1, alpha=0.65, label=f"健康 {lbl_prefix}")
        ax.plot(tm[mm_a], am[mm_a], color=C_MISSING, linestyle=ls, linewidth=1.45, alpha=0.95, label=f"缺齿 {lbl_prefix}")
    ax.set_ylabel(r"加速度 ($\mathrm{m/s^2}$)", fontsize=9.8)
    ax.set_title("④ 输入轴 RP1 两通道振动响应：同瞬态同步激振，印证力源—响应严格因果闭环", fontsize=10.8, fontweight="bold", loc="left")
    ax.set_xlabel(f"仿真时间 (s)（保留原始时间刻度，第 3 次缺齿冲击局部窗口 {t_win_l:.4f} ~ {t_win_r:.4f} s）", fontsize=10.0)
    ax.legend(loc="upper right", ncol=4, fontsize=8.2, framealpha=0.92)
    ax.grid(True, alpha=0.28)
    ax.set_xlim(t_win_l, t_win_r)

    fig.suptitle("局部单齿接触力变化（#13~#17）与四通道振动加速度时域对照（第 3 次缺齿过啮合窗口）", fontsize=13.5, fontweight="bold", y=0.994)
    fig.tight_layout()
    g1 = RESULT_GRAPH_DIR / "仿真缺齿_局部齿接触力_图1_单齿接触力与四通道振动时域对照.png"
    fig.savefig(g1, bbox_inches="tight")
    plt.close(fig)

    # === 图 2：全稳态 5 周期（0.05 ~ 0.648 s）总啮合接触力与 RP2_A2 振动加速度联动 ===
    fig, axes = plt.subplots(2, 1, figsize=(13.0, 6.8), sharex=True)

    ax = axes[0]
    ax.plot(df_cf_h["Time_s"], df_cf_h["TEETH_CFNM_N"], color=C_HEALTHY, linewidth=0.85, alpha=0.72, label="健康基准 总法向接触力")
    ax.plot(df_cf_m["Time_s"], df_cf_m["TEETH_CFNM_N"], color=C_MISSING, linewidth=0.95, alpha=0.92, label="缺齿故障 总法向接触力（5 次周期脱啮归零+碰撞尖峰）")
    ax.axhline(149.36, color="#475569", linestyle="--", linewidth=0.9, label="理论稳态法向力 149.4 N")
    for idx_i, tc in enumerate(SIM_IMPACT_CENTERS):
        ax.axvline(tc, color="#D97706", linestyle=":", linewidth=0.9, alpha=0.7)
        ax.text(tc + 0.004, ax.get_ylim()[1] * 0.90 if ax.get_ylim()[1] > 10 else 300, f"#{idx_i+1}", color="#B45309", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("总法向接触力 (N)", fontsize=9.8)
    ax.set_title("① 稳态 5 周期总啮合接触力演化（0.05 ~ 0.648 s）：每隔 0.1092 s 稳定复现“脱啮归零 + 碰撞尖峰”", fontsize=10.8, fontweight="bold", loc="left")
    ax.legend(loc="upper right", fontsize=8.6)
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    th, ah = acc_h["RP2_A2"]
    tm, am = acc_m["RP2_A2"]
    ax.plot(th, ah, color=C_HEALTHY, linewidth=0.75, alpha=0.72, label="健康基准 RP2_A2")
    ax.plot(tm, am, color=C_MISSING, linewidth=0.85, alpha=0.92, label="缺齿故障 RP2_A2")
    for tc in SIM_IMPACT_CENTERS:
        ax.axvline(tc, color="#D97706", linestyle=":", linewidth=0.9, alpha=0.7)
    ax.set_xlim(SIM_TRIM_START_S, SIM_TRIM_END_S)
    ax.set_xticks(np.arange(0.05, 0.651, 0.05))
    ax.set_ylabel(r"RP2_A2 加速度 ($\mathrm{m/s^2}$)", fontsize=9.8)
    ax.set_xlabel("仿真时间 (s)（保留原始时间刻度，稳态段完整覆盖 5 个缺齿故障周期）", fontsize=9.8)
    ax.set_title("② 同时间轴中间轴主力振动通道 RP2_A2：5 次周期性冲击脉冲与接触力突变严格锁相", fontsize=10.8, fontweight="bold", loc="left")
    ax.legend(loc="upper right", fontsize=8.6)
    ax.grid(True, alpha=0.25)

    fig.suptitle("稳态 5 周期总啮合接触力与轴心振动加速度锁相对照（健康 vs 缺齿）", fontsize=13.2, fontweight="bold", y=0.992)
    fig.tight_layout()
    g2 = RESULT_GRAPH_DIR / "仿真缺齿_局部齿接触力_图2_五周期稳态总接触力与振动联动.png"
    fig.savefig(g2, bbox_inches="tight")
    plt.close(fig)

    print("已生成局部齿接触力与振动对照图:")
    print(" -", g1)
    print(" -", g2)


if __name__ == "__main__":
    main()
