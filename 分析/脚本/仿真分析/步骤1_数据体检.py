"""1 步仿真分析：支持 --工况 健康|缺齿。"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 通用配置 import 获取命令行工况
from 数据读取 import (
    SIM_TRIM_END_S,
    SIM_TRIM_START_S,
    configure_plot_style,
    load_simulation_csv,
)

configure_plot_style(plt, dpi=150)

SIM_FILE = ""
CHANNELS = [
    ("RP1_A1", "输入轴 RP1 · X向 (径向/中心距方向)", "#1f77b4"),
    ("RP1_A2", "输入轴 RP1 · Y向 (切向/啮合受力方向)", "#d62728"),
    ("RP2_A1", "中间轴 RP2 · X向 (径向/中心距方向)", "#2ca02c"),
    ("RP2_A2", "中间轴 RP2 · Y向 (切向/啮合受力方向)", "#9467bd"),
]

# 健康与缺齿统一稳态波形纵轴上限（彻底剔除 <0.05s 启动段后）
UNIFIED_WAVE_YLIM = 800.0
UNIFIED_ZOOM_YLIM = 135.0


def main() -> None:
    global SIM_FILE, RESULT_DATA_DIR, RESULT_GRAPH_DIR
    工况 = 获取命令行工况()
    SIM_FILE = 工况["数据文件"]
    RESULT_DATA_DIR = 工况["表格目录"]
    RESULT_GRAPH_DIR = 工况["图形目录"]
    RESULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    all_data = {}
    rows = []

    for col, desc, color in CHANNELS:
        t, acc, _, meta = load_simulation_csv(filename=SIM_FILE, column=col, trim_start_s=0.0)
        all_data[col] = (t, acc, desc, color, meta)

        steady = (t >= SIM_TRIM_START_S) & (t <= SIM_TRIM_END_S)
        acc_st = acc[steady]
        rows.append({
            "通道": col,
            "物理位置与方向": desc,
            "总点数": len(t),
            "稳态有效区间_s": f"{SIM_TRIM_START_S:.2f}~{SIM_TRIM_END_S:.3f}",
            "稳态点数": int(np.sum(steady)),
            "稳态均值_m_s2": round(float(np.mean(acc_st)), 2),
            "稳态RMS_m_s2": round(float(np.sqrt(np.mean(acc_st ** 2))), 2),
            "稳态峰值_m_s2": round(float(np.max(np.abs(acc_st))), 2),
            "稳态峰峰值_m_s2": round(float(np.max(acc_st) - np.min(acc_st)), 2),
        })

    df = pd.DataFrame(rows)
    csv_path = RESULT_DATA_DIR / 工况["表"][1]
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    yticks = np.linspace(-UNIFIED_WAVE_YLIM, UNIFIED_WAVE_YLIM, 5)

    # === 图 1：四通道稳态时段波形（0.05 ~ 0.648 s，彻底剔除未稳定启动段） ===
    fig, axes = plt.subplots(4, 1, figsize=(12, 9.6), sharex=True, sharey=True)
    for ax, (col, desc, color) in zip(axes, CHANNELS):
        t, acc, _, _, _ = all_data[col]
        steady = (t >= SIM_TRIM_START_S) & (t <= SIM_TRIM_END_S)
        st_rms = float(np.sqrt(np.mean(acc[steady] ** 2)))
        st_pk = float(np.max(np.abs(acc[steady])))
        ax.plot(t[steady], acc[steady], color=color, linewidth=0.65)
        if 工况["缺齿"]:
            for idx_imp, tc in enumerate(工况["冲击时刻"]):
                lbl_imp = f"{len(工况['冲击时刻'])} 次缺齿冲击时刻 (ΔT ≈ 0.1092 s)" if idx_imp == 0 else None
                ax.axvline(tc, color="#b45309", linestyle=":", linewidth=0.95, alpha=0.75, label=lbl_imp)
            if col == "RP1_A1":
                ax.legend(loc="upper right", fontsize=8.5)
        ax.set_ylim(-UNIFIED_WAVE_YLIM, UNIFIED_WAVE_YLIM)
        ax.set_yticks(yticks)
        ax.set_ylabel(r"加速度 ($\mathrm{m/s^2}$)", fontsize=9)
        ax.set_title(
            rf"{col} — {desc}    [稳态 RMS = {st_rms:.1f}, 峰值 = {st_pk:.1f} $\mathrm{{m/s^2}}$]",
            fontsize=10.0,
            fontweight="bold",
        )
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlim(SIM_TRIM_START_S, SIM_TRIM_END_S)
    axes[-1].set_xticks(np.arange(0.05, 0.651, 0.05))
    axes[-1].set_xlabel(
        f"仿真时间 (s)（稳态段 {SIM_TRIM_START_S:.2f}~{SIM_TRIM_END_S:.3f} s，保留原始时间刻度；统一纵轴 ±{UNIFIED_WAVE_YLIM:.0f} m/s²）",
        fontsize=9.5,
    )
    故障说明 = "（SS1.5-95 单齿全缺）" if 工况["缺齿"] else ""
    fig.suptitle(f"{工况['显示名']}仿真{故障说明}四通道稳态时域波形对照（30 Hz，5 周期稳态段）", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout()
    g1 = RESULT_GRAPH_DIR / 工况["图"][1][0]
    fig.savefig(g1, bbox_inches="tight")
    plt.close(fig)

    # === 图 2：时间步长均匀性检查 + 0.01 s 极局部啮合周期波形 ===
    t0, acc_rp2_y, _, _, _ = all_data["RP2_A2"]
    _, acc_rp2_x, _, _, _ = all_data["RP2_A1"]
    dt_us = np.diff(t0) * 1e6
    ideal_dt_us = 1e6 / 12800.0  # 78.125 us

    fig, axes = plt.subplots(2, 1, figsize=(12, 6.6))

    axes[0].plot(t0[1:], dt_us, color="#1f77b4", linewidth=0.7, label="Abaqus 实际输出时间步长")
    axes[0].axhline(ideal_dt_us, color="#d62728", linestyle="--", linewidth=1.1, label=f"理想等间隔步长 ({ideal_dt_us:.3f} μs = 1/12800 s)")
    axes[0].set_title(
        f"预处理检查 1：时间步长均匀性（范围 {dt_us.min():.3f} ~ {dt_us.max():.3f} μs）——做 FFT 前重采样为严格等间隔",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("仿真时间 (s)", fontsize=9)
    axes[0].set_ylabel("相邻采样步长 (μs)", fontsize=9)
    axes[0].set_xlim(SIM_TRIM_START_S, SIM_TRIM_END_S)
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    mask_zoom = (t0 >= 0.20) & (t0 <= 0.21)
    t_ms = (t0[mask_zoom] - 0.20) * 1000.0
    axes[1].plot(t_ms, acc_rp2_y[mask_zoom], color="#9467bd", linewidth=1.2, label="RP2_A2（中间轴 Y向·切向）")
    axes[1].plot(t_ms, acc_rp2_x[mask_zoom], color="#2ca02c", linewidth=1.0, alpha=0.85, label="RP2_A1（中间轴 X向·径向）")

    tm1_ms = 1000.0 / 870.0
    for k in range(1, 9):
        axes[1].axvline(k * tm1_ms, color="#888888", linestyle=":", linewidth=0.9, alpha=0.7)
    zoom_title = (
        rf"预处理检查 2：缺齿相邻两次冲击之间的平稳啮合段 10 ms 放大（$T_{{m1}} \approx 1.15\ \mathrm{{ms}}$）"
        if 工况["缺齿"] else
        rf"预处理检查 2：稳态局部 10 ms 放大（竖虚线间距 = 1 个啮合周期 $T_{{m1}} = 1/870\ \mathrm{{s}} \approx 1.15\ \mathrm{{ms}}$）"
    )
    axes[1].set_title(zoom_title, fontsize=10.5, fontweight="bold")
    zoom_xlabel = "相对时间 (ms)（非冲击常规啮合窗口 0.20 ~ 0.21 s，第 1 与第 2 次冲击之间）" if 工况["缺齿"] else "相对时间 (ms)（非冲击常规啮合窗口 0.20 ~ 0.21 s）"
    axes[1].set_xlabel(zoom_xlabel, fontsize=9)
    axes[1].set_ylabel(r"加速度 ($\mathrm{m/s^2}$)", fontsize=9)
    axes[1].set_xlim(0.0, 10.0)
    axes[1].set_ylim(-UNIFIED_ZOOM_YLIM, UNIFIED_ZOOM_YLIM)
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    g2 = RESULT_GRAPH_DIR / 工况["图"][1][1]
    fig.savefig(g2, bbox_inches="tight")
    plt.close(fig)

    print(f"{工况['显示名']}体检表已保存:", csv_path)
    print(df.to_string(index=False))
    print(f"\n时间步长统计: min={dt_us.min():.4f} us, median={np.median(dt_us):.4f} us, max={dt_us.max():.4f} us")
    print("已生成图表:")
    print(" -", g1)
    print(" -", g2)


if __name__ == "__main__":
    main()
