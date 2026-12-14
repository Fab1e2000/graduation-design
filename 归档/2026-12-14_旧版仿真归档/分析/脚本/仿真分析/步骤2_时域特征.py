"""2 步仿真分析：支持 --工况 健康|缺齿。"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 通用配置 import 获取命令行工况
from 数据读取 import (
    SIM_TRIM_END_S,
    SIM_TRIM_START_S,
    configure_plot_style,
    load_simulation_steady_uniform,
)

configure_plot_style(plt, dpi=150)

SIM_FILE = ""
CHANNELS = [
    ("RP1_A1", "RP1_X\n(输入径向)", "#1f77b4"),
    ("RP1_A2", "RP1_Y\n(输入切向)", "#d62728"),
    ("RP2_A1", "RP2_X\n(中间径向)", "#2ca02c"),
    ("RP2_A2", "RP2_Y\n(中间切向)", "#9467bd"),
]

# 与缺齿步骤 2 严格共享相同的坐标轴范围，便于打印图集上下直接比高低
UNIFIED_DIM_YLIM = 1650.0
UNIFIED_NODIM_YLIM = 7.5


def extract_time_features(x: np.ndarray) -> dict:
    """提取 6 个经典机械振动时域统计指标。"""
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    p2p = float(np.max(x) - np.min(x))
    mean_abs = float(np.mean(np.abs(x)))
    kurt = float(kurtosis(x, fisher=False))  # 标准正态分布基准 = 3.0，纯正弦 = 1.5
    crest = peak / rms if rms > 0 else 0.0
    impulse = peak / mean_abs if mean_abs > 0 else 0.0
    return {
        "有效值RMS_m_s2": round(rms, 2),
        "峰值_m_s2": round(peak, 2),
        "峰峰值_m_s2": round(p2p, 2),
        "峭度": round(kurt, 3),
        "峰值因子": round(crest, 3),
        "脉冲因子": round(impulse, 3),
    }


def main() -> None:
    global SIM_FILE, RESULT_DATA_DIR, RESULT_GRAPH_DIR
    工况 = 获取命令行工况()
    SIM_FILE = 工况["数据文件"]
    RESULT_DATA_DIR = 工况["表格目录"]
    RESULT_GRAPH_DIR = 工况["图形目录"]
    RESULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    signals = {}
    rows = []
    for col, short_label, _ in CHANNELS:
        _, x = load_simulation_steady_uniform(filename=SIM_FILE, column=col)
        signals[col] = x
        feat = extract_time_features(x)
        rows.append({"通道": col, "标签": short_label.replace("\n", " "), **feat})

    df = pd.DataFrame(rows)
    csv_path = RESULT_DATA_DIR / 工况["表"][2]
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # === 图 1：左图（有量纲）+ 右图（无量纲），与缺齿严格统一纵轴 ===
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x_pos = np.arange(len(CHANNELS))
    width = 0.25
    x_labels = [c[1] for c in CHANNELS]

    ax = axes[0]
    b1 = ax.bar(x_pos - width, df["有效值RMS_m_s2"], width, label="有效值 RMS", color="#1f77b4")
    b2 = ax.bar(x_pos, df["峰值_m_s2"], width, label="峰值 Peak", color="#ff7f0e")
    b3 = ax.bar(x_pos + width, df["峰峰值_m_s2"], width, label="峰峰值 Peak-to-Peak", color="#2ca02c")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=9.5)
    ax.set_ylabel(r"加速度 ($\mathrm{m/s^2}$)", fontsize=10)
    ax.set_title("有量纲指标（反映振动整体强弱，健康/缺齿同纵轴）", fontsize=11.2, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + UNIFIED_DIM_YLIM * 0.015, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_ylim(0, UNIFIED_DIM_YLIM)

    ax = axes[1]
    b4 = ax.bar(x_pos - width, df["峭度"], width, label="峭度 Kurtosis", color="#9467bd")
    b5 = ax.bar(x_pos, df["峰值因子"], width, label="峰值因子 Crest", color="#d62728")
    b6 = ax.bar(x_pos + width, df["脉冲因子"], width, label="脉冲因子 Impulse", color="#17becf")
    ax.axhline(3.0, color="#9467bd", linestyle="--", linewidth=1.1, alpha=0.75, label="标准正态峭度基准 = 3.0")
    ax.axhline(1.5, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.75, label="纯正弦波峭度基准 = 1.5")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=9.5)
    ax.set_ylabel("无量纲比值", fontsize=10)
    ax.set_title("无量纲指标（反映波形尖锐度，健康/缺齿同纵轴）", fontsize=11.2, fontweight="bold")
    ax.legend(fontsize=8.3, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)
    for bars in (b4, b5, b6):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + UNIFIED_NODIM_YLIM * 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, UNIFIED_NODIM_YLIM)

    fig.suptitle(
        f"{工况['显示名']}仿真（30 Hz 稳态段 {SIM_TRIM_START_S:.2f}~{SIM_TRIM_END_S:.3f} s）时域特征",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    g1 = RESULT_GRAPH_DIR / 工况["图"][2][0]
    fig.savefig(g1, bbox_inches="tight")
    plt.close(fig)

    # === 图 2：标准化加速度分布直方图 vs 标准正态曲线（统一 ±6σ 范围） ===
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharex=True, sharey=True)
    focus = [
        ("RP2_A2", "主力监测通道：RP2_A2（中间轴 Y向·缺齿延伸至 ±4.0σ 重尾）" if 工况["缺齿"] else "主力监测通道：RP2_A2（中间轴 Y向）", "#9467bd"),
        ("RP1_A2", "对照通道：RP1_A2（输入轴 Y向）", "#d62728"),
    ]
    z_grid = np.linspace(-6, 6, 480)
    normal_pdf = norm.pdf(z_grid, 0, 1)

    for ax, (col, title, color) in zip(axes, focus):
        x = signals[col]
        z = x / np.std(x)
        k_val = float(kurtosis(x, fisher=False))
        ax.hist(z, bins=80, range=(-6, 6), density=True, color=color, alpha=0.55, edgecolor="white", linewidth=0.3, label=f"{工况['显示名']}仿真分布 (峭度={k_val:.2f})")
        ax.plot(z_grid, normal_pdf, color="black", linestyle="--", linewidth=1.4, label="标准正态分布 (峭度=3.00)")
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.set_xlabel(r"标准化加速度 ($x / \sigma$，单位：倍标准差)", fontsize=9.5)
        ax.set_xlim(-6.0, 6.0)
        ax.set_ylim(0, 0.55)
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("概率密度", fontsize=9.5)

    dist_title = (
        f"{工况['显示名']}仿真标准化分布：常规啮合双峰外侧延伸出 ±4σ 冲击重尾，推高峭度与峰值因子"
        if 工况["缺齿"] else
        f"{工况['显示名']}仿真标准化分布：强周期啮合波呈类正弦双峰/平顶形态"
    )
    fig.suptitle(dist_title, fontsize=12.0, fontweight="bold", y=0.99)
    fig.tight_layout()
    g2 = RESULT_GRAPH_DIR / 工况["图"][2][1]
    fig.savefig(g2, bbox_inches="tight")
    plt.close(fig)

    print(f"{工况['显示名']}时域特征表已保存:", csv_path)
    print(df.to_string(index=False))
    print("\n已生成图表:")
    print(" -", g1)
    print(" -", g2)


if __name__ == "__main__":
    main()
