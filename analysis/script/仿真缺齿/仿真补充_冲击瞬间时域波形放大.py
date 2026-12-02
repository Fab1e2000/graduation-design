"""
缺齿仿真（v2）：冲击瞬间局部时域波形放大与健康基准对照

产出（保存至 analysis/result/graphs/仿真缺齿/）：
  1. 仿真缺齿_冲击瞬间_图1_典型单次冲击四通道时域放大.png
     - 聚焦第 3 次冲击瞬间（t ≈ 0.3613 s，窗口 0.353 ~ 0.375 s，共 22 ms）
     - 四通道同窗叠加健康基准（蓝）与缺齿故障（红），清晰展示“正常啮合 → 失齿卸荷 → 碰撞冲击 → 阻尼衰减”全过程
  2. 仿真缺齿_冲击瞬间_图2_四次周期性冲击局部细节对比.png
     - 展示中间轴主力通道 RP2_A1 / RP2_A2 在 0.5 s 内全部 4 次周期性缺齿冲击（间距 T_mid ≈ 0.1092 s）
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
    load_simulation_csv,
)

# 兼容 Windows 与 macOS 的中文字体配置
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Hiragino Sans GB",
    "PingFang HK",
    "STHeiti",
    "Arial Unicode MS",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180

HEALTHY_FILE = "sim_healthy_30Hz_12800Hz_v2.csv"
MISSING_FILE = "sim_missing_30Hz_12800Hz_v2.csv"

C_HEALTHY = "#2563EB"  # 蓝色：健康基准
C_MISSING = "#DC2626"  # 红色：缺齿故障
C_DIFF = "#F59E0B"     # 琥珀：冲击高亮区
C_GRID = "#CBD5E1"

TM1_MS = 1000.0 / 870.0  # 一级啮合周期 ≈ 1.1494 ms

CHANNELS = [
    ("RP2_A2", "中间轴 RP2 · Y向（切向/主力测点）"),
    ("RP2_A1", "中间轴 RP2 · X向（径向/中心距方向）"),
    ("RP1_A2", "输入轴 RP1 · Y向（切向/啮合受力方向）"),
    ("RP1_A1", "输入轴 RP1 · X向（径向/中心距方向）"),
]

IMPACT_CENTERS = SIM_IMPACT_CENTERS


def load_pair(channel: str):
    th, ah, _, _ = load_simulation_csv(HEALTHY_FILE, column=channel, trim_start_s=0.0)
    tm, am, _, _ = load_simulation_csv(MISSING_FILE, column=channel, trim_start_s=0.0)
    return th, ah, tm, am


def plot_single_impact_4ch(data: dict) -> Path:
    """图 1：第 3 次冲击瞬间（t ≈ 0.3613 s）四通道健康 vs 缺齿局部放大。"""
    t0 = 0.3613
    win_left_ms = -8.0
    win_right_ms = 14.0
    t_start = t0 + win_left_ms / 1000.0
    t_end = t0 + win_right_ms / 1000.0

    fig, axes = plt.subplots(4, 1, figsize=(12.5, 10.2), sharex=True)

    for ax, (col, desc) in zip(axes, CHANNELS):
        th, ah, tm, am = data[col]
        mh = (th >= t_start) & (th <= t_end)
        mm = (tm >= t_start) & (tm <= t_end)

        th_ms = (th[mh] - t0) * 1000.0
        tm_ms = (tm[mm] - t0) * 1000.0
        ah_w = ah[mh]
        am_w = am[mm]

        # 峰值定位
        idx_pk = int(np.argmax(np.abs(am_w)))
        t_pk_ms = float(tm_ms[idx_pk])
        v_pk = float(am_w[idx_pk])
        h_pk = float(np.max(np.abs(ah_w)))
        ratio = abs(v_pk) / h_pk if h_pk > 0 else 0.0

        # 高亮冲击区（-1.5 ms ~ +4.5 ms）
        ax.axvspan(-1.5, 4.5, color=C_DIFF, alpha=0.12, zorder=0)

        # 啮合周期参考竖线
        k_min = int(np.ceil(win_left_ms / TM1_MS))
        k_max = int(np.floor(win_right_ms / TM1_MS))
        for k in range(k_min, k_max + 1):
            ax.axvline(k * TM1_MS, color="#94A3B8", linestyle=":", linewidth=0.65, alpha=0.55, zorder=1)

        # 绘制健康与缺齿波形
        ax.plot(th_ms, ah_w, color=C_HEALTHY, linewidth=1.15, alpha=0.78, label="健康基准 (v2)", zorder=2)
        ax.plot(tm_ms, am_w, color=C_MISSING, linewidth=1.35, alpha=0.95, label="缺齿故障 (SS1.5-95 单齿全缺)", zorder=3)

        # 标注冲击峰值点
        ax.scatter([t_pk_ms], [v_pk], color="#991B1B", s=36, zorder=5)
        ylim = max(float(np.max(np.abs(am_w))), float(np.max(np.abs(ah_w)))) * 1.24
        ax.set_ylim(-ylim, ylim)

        offset_y = 0.14 * ylim if v_pk < 0 else -0.18 * ylim
        va_align = "bottom" if v_pk < 0 else "top"
        ax.annotate(
            f"峰值 {v_pk:+.1f} m/s²\n(健康峰值 {h_pk:.1f}，{ratio:.2f}×)",
            xy=(t_pk_ms, v_pk),
            xytext=(t_pk_ms + 2.2, v_pk + offset_y),
            fontsize=8.6,
            fontweight="bold",
            color="#7F1D1D",
            va=va_align,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.9),
            arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0, connectionstyle="arc3,rad=0.12"),
            zorder=6,
        )

        ax.set_ylabel(r"加速度 ($\mathrm{m/s^2}$)", fontsize=9.5)
        ax.set_title(f"{col} — {desc}", fontsize=10.5, fontweight="bold", loc="left", pad=5)
        ax.grid(True, axis="y", color=C_GRID, alpha=0.55, linewidth=0.7)
        if col == "RP2_A2":
            ax.legend(loc="upper right", fontsize=9.0, framealpha=0.92)

    axes[-1].set_xlim(win_left_ms, win_right_ms)
    axes[-1].set_xticks(np.arange(win_left_ms, win_right_ms + 0.1, 2.0))
    axes[-1].set_xlabel(
        rf"相对冲击中心时间 $\Delta t$ (ms)（中心时刻 $t_0 = {t0:.4f}\ \mathrm{{s}}$，竖虚线间距 = 1 个啮合周期 $T_{{m1}} \approx 1.15\ \mathrm{{ms}}$）",
        fontsize=9.8,
    )

    fig.suptitle(
        "缺齿仿真（v2）第 3 次冲击瞬间四通道时域波形放大对照（健康 vs 缺齿）",
        fontsize=13.5,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout()

    out_path = RESULT_GRAPH_DIR / "仿真缺齿_冲击瞬间_图1_典型单次冲击四通道时域放大.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_all_four_impacts_rp2(data: dict) -> Path:
    """图 2：中间轴 RP2_A2 与 RP2_A1 全部 5 次周期性冲击瞬间细节对照。"""
    win_half_ms = 9.0  # 每窗共 18 ms（-9 ~ +9 ms）
    n_imp = len(IMPACT_CENTERS)
    fig, axes = plt.subplots(2, n_imp, figsize=(3.6 * n_imp, 6.8), sharex=True, sharey="row")

    rp2_rows = [
        ("RP2_A2", "中间轴 RP2_A2（Y向·切向）"),
        ("RP2_A1", "中间轴 RP2_A1（X向·径向）"),
    ]

    for row_idx, (col, row_label) in enumerate(rp2_rows):
        th, ah, tm, am = data[col]
        # 统一每行纵轴
        row_ylim = float(max(np.max(np.abs(ah[th >= 0.05])), np.max(np.abs(am[tm >= 0.05])))) * 1.18

        for col_idx, tc in enumerate(IMPACT_CENTERS):
            ax = axes[row_idx, col_idx]
            t_start = tc - win_half_ms / 1000.0
            t_end = tc + win_half_ms / 1000.0
            mh = (th >= t_start) & (th <= t_end)
            mm = (tm >= t_start) & (tm <= t_end)

            th_ms = (th[mh] - tc) * 1000.0
            tm_ms = (tm[mm] - tc) * 1000.0
            ah_w = ah[mh]
            am_w = am[mm]

            idx_pk = int(np.argmax(np.abs(am_w)))
            t_pk_ms = float(tm_ms[idx_pk])
            v_pk = float(am_w[idx_pk])

            ax.axvspan(-1.5, 4.5, color=C_DIFF, alpha=0.12, zorder=0)
            ax.plot(th_ms, ah_w, color=C_HEALTHY, linewidth=1.0, alpha=0.72, label="健康基准")
            ax.plot(tm_ms, am_w, color=C_MISSING, linewidth=1.25, alpha=0.95, label="缺齿故障")
            ax.scatter([t_pk_ms], [v_pk], color="#991B1B", s=26, zorder=5)

            ax.text(
                0.96, 0.92,
                f"峰值 {v_pk:+.1f} m/s²",
                transform=ax.transAxes,
                ha="right", va="top",
                fontsize=8.2, fontweight="bold", color="#7F1D1D",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.8),
            )

            ax.set_ylim(-row_ylim, row_ylim)
            ax.set_xlim(-win_half_ms, win_half_ms)
            ax.grid(True, color=C_GRID, alpha=0.55, linewidth=0.65)

            if row_idx == 0:
                ax.set_title(f"第 {col_idx + 1} 次冲击 (t ≈ {tc:.4f} s)", fontsize=10.2, fontweight="bold", pad=6)
            if col_idx == 0:
                ax.set_ylabel(f"{row_label}\n" + r"加速度 ($\mathrm{m/s^2}$)", fontsize=9.2)
            if row_idx == 1:
                ax.set_xlabel(r"相对时间 $\Delta t$ (ms)", fontsize=9.2)
            if row_idx == 0 and col_idx == 0:
                ax.legend(loc="lower left", fontsize=8.3, framealpha=0.9)

    fig.suptitle(
        rf"中间轴 RP2 全部 {n_imp} 次周期性缺齿冲击瞬间对照（周期 $T_{{\mathrm{{mid}}}} \approx 0.1092\ \mathrm{{s}}$，$f_{{\mathrm{{mid}}}} = 9.16\ \mathrm{{Hz}}$）",
        fontsize=13.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()

    out_path = RESULT_GRAPH_DIR / "仿真缺齿_冲击瞬间_图2_四次周期性冲击局部细节对比.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    RESULT_GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    data = {col: load_pair(col) for col, _ in CHANNELS}

    g1 = plot_single_impact_4ch(data)
    g2 = plot_all_four_impacts_rp2(data)
    print("已生成冲击瞬间时域图:")
    print(" -", g1)
    print(" -", g2)


if __name__ == "__main__":
    main()
