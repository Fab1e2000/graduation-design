"""
仿真步骤 3（健康基准）：全奈奎斯特频带（0~6400 Hz）频谱分析、耦合模态标定与边频带基线
改进要点：
  1. 基于 [0.05, 0.648] s 双端截断稳态信号，采用 32768 点零填充汉宁窗 FFT 消除栅栏效应（Scalloping Loss）
  2. 频谱上限由 4000 Hz 拓展至完整奈奎斯特带宽 6400 Hz，完整揭示 RP1 在 5fm1=4350 Hz 处的高频耦合共振主峰
  3. 叠加预载耦合模态固有频率参考线（fn1=846.5 Hz, fn2=1522.8 Hz, fn3=1751.4 Hz 及小齿轮轴承模态 4710 Hz）
  4. 与缺齿步骤 3 严格锁定完全一致的各子图纵轴刻度

产出：
  1. analysis/result/data/仿真健康/仿真步骤3_健康频域特征基线表.csv
  2. analysis/result/graphs/仿真健康/仿真步骤3_图1_四通道全频谱_0至6400Hz.png
  3. analysis/result/graphs/仿真健康/仿真步骤3_图2_啮合频率边频带基线放大.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 数据读取模块 import (
    SIM_FS_TARGET,
    SIM_HEALTHY_DATA_DIR as RESULT_DATA_DIR,
    SIM_HEALTHY_GRAPH_DIR as RESULT_GRAPH_DIR,
    configure_plot_style,
    load_simulation_steady_uniform,
)

configure_plot_style(plt, dpi=150)

SIM_FILE = "sim_healthy_30Hz_12800Hz_v2.csv"
FM1 = 870.0                  # 一级啮合频率 (30 Hz * 29 齿)
F_MID = 30.0 * 29.0 / 95.0   # 中间轴转频 ≈ 9.1579 Hz
NFFT_PADDED = 32768          # 零填充细化频率网格 (df_grid = 0.39 Hz)，消除幅值栅栏损失

CHANNELS = [
    ("RP1_A1", "输入轴 RP1 · X向 (径向)", "#1f77b4"),
    ("RP1_A2", "输入轴 RP1 · Y向 (切向)", "#d62728"),
    ("RP2_A1", "中间轴 RP2 · X向 (径向)", "#2ca02c"),
    ("RP2_A2", "中间轴 RP2 · Y向 (切向)", "#9467bd"),
]

# 健康与缺齿统一纵轴上限
UNIFIED_RP1_YLIM = 460.0
UNIFIED_RP2_YLIM = 96.0
ZOOM_YLIMS = {
    ("RP2_A2", 870.0): 25.0,
    ("RP2_A2", 1740.0): 96.0,
    ("RP1_A2", 870.0): 12.0,
    ("RP1_A2", 1740.0): 135.0,
}

# 预载 10 N·m 耦合模态固有频率（来自 stage1_modal_frequencies.md）
COUPLED_MODES = [
    (846.5, r"$f_{n1}$=846Hz"),
    (1522.8, r"$f_{n2}$=1523Hz"),
    (1751.4, r"$f_{n3}$=1751Hz(近共振)"),
    (4710.2, r"小轮轴承模态 4710Hz"),
]


def load_steady_fft(col: str) -> tuple[np.ndarray, np.ndarray]:
    """读取双端截断稳态信号 -> 汉宁窗 + 零填充单边精确幅值谱。"""
    _, x = load_simulation_steady_uniform(filename=SIM_FILE, column=col)
    n = len(x)
    win = np.hanning(n)
    amp = np.abs(np.fft.rfft(x * win, n=NFFT_PADDED)) * (2.0 / np.sum(win))
    freqs = np.fft.rfftfreq(NFFT_PADDED, d=1.0 / SIM_FS_TARGET)
    return freqs, amp


def peak_near(freqs: np.ndarray, amp: np.ndarray, target_hz: float, tol_hz: float = 2.5) -> float:
    mask = np.abs(freqs - target_hz) <= tol_hz
    return float(np.max(amp[mask])) if np.any(mask) else 0.0


def sideband_mean(freqs: np.ndarray, amp: np.ndarray, center_hz: float, f_mod: float = F_MID, orders: int = 3) -> float:
    vals = []
    for k in range(1, orders + 1):
        vals.append(peak_near(freqs, amp, center_hz - k * f_mod, tol_hz=1.5))
        vals.append(peak_near(freqs, amp, center_hz + k * f_mod, tol_hz=1.5))
    return float(np.mean(vals))


def main() -> None:
    RESULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    # 清理旧版 0至4000Hz 遗留文件，避免目录中存在新旧两套图
    old_g1 = RESULT_GRAPH_DIR / "仿真步骤3_图1_四通道全频谱_0至4000Hz.png"
    if old_g1.exists():
        old_g1.unlink()

    spectra = {}
    rows = []
    for col, desc, color in CHANNELS:
        f, a = load_steady_fft(col)
        spectra[col] = (f, a, desc, color)

        a1 = peak_near(f, a, 1 * FM1)
        a2 = peak_near(f, a, 2 * FM1)
        a3 = peak_near(f, a, 3 * FM1)
        a4 = peak_near(f, a, 4 * FM1)
        a5 = peak_near(f, a, 5 * FM1)
        a6 = peak_near(f, a, 6 * FM1)
        sb1 = sideband_mean(f, a, 1 * FM1)
        sb2 = sideband_mean(f, a, 2 * FM1)

        rows.append({
            "通道": col,
            "方向": desc,
            "1fm1_870Hz幅值": round(a1, 2),
            "2fm1_1740Hz幅值": round(a2, 2),
            "3fm1_2610Hz幅值": round(a3, 2),
            "4fm1_3480Hz幅值": round(a4, 2),
            "5fm1_4350Hz幅值": round(a5, 2),
            "6fm1_5220Hz幅值": round(a6, 2),
            "1fm1两侧边频均值": round(sb1, 2),
            "2fm1两侧边频均值": round(sb2, 2),
            "2fm1边频比_%": round(sb2 / a2 * 100.0, 2) if a2 > 0 else 0.0,
        })

    df = pd.DataFrame(rows)
    csv_path = RESULT_DATA_DIR / "仿真步骤3_健康频域特征基线表.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # === 图 1：四通道 0 ~ 6400 Hz 完整奈奎斯特全频谱 ===
    fmax = 6400.0
    fig, axes = plt.subplots(4, 1, figsize=(13.0, 10.0), sharex=True)
    harmonics = [(k * FM1, rf"${k}f_{{m1}}$={int(k*FM1)}") for k in range(1, 8)]

    for idx, (col, desc, color) in enumerate(CHANNELS):
        ax = axes[idx]
        f, a, _, _ = spectra[col]
        m = f <= fmax
        ax.plot(f[m], a[m], color=color, linewidth=0.9)
        ylim = UNIFIED_RP1_YLIM if col.startswith("RP1") else UNIFIED_RP2_YLIM
        ax.set_ylim(0, ylim)
        ax.set_yticks(np.linspace(0, ylim, 5))
        ax.set_ylabel(r"幅值 ($\mathrm{m/s^2}$)", fontsize=9)
        ax.set_title(f"{col} — {desc}", fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.25)

        # 高亮 4000~6000 Hz 小齿轮轴承-啮合高频耦合模态区
        ax.axvspan(4000.0, 6000.0, color="#f1f5f9", alpha=0.75, zorder=0)

        for hf, hlabel in harmonics:
            if hf <= fmax:
                ax.axvline(hf, color="#dc2626", linestyle="--", linewidth=0.85, alpha=0.58)
                if idx == 0:
                    if hf > 5800:
                        ax.text(hf - 25, ylim * 0.90, hlabel, color="#dc2626", fontsize=7.8, va="top", ha="right")
                    else:
                        ax.text(hf + 22, ylim * 0.90, hlabel, color="#dc2626", fontsize=7.8, va="top")

        for mf, mlabel in COUPLED_MODES:
            ax.axvline(mf, color="#0284c7", linestyle="-.", linewidth=0.85, alpha=0.55)
            if idx == 3:
                y_pos = ylim * 0.86 if mf != 1522.8 else ylim * 0.68
                ax.text(mf + 20, y_pos, mlabel, color="#0369a1", fontsize=7.6, va="top")

    axes[-1].set_xlim(0, fmax)
    axes[-1].set_xticks(np.arange(0, fmax + 1, 500))
    axes[-1].set_xlabel(
        "频率 (Hz)（红虚线：啮合倍频 1~7fm1；蓝点划线：系统耦合固有频率；灰底：4~6 kHz 小齿轮高频模态区）",
        fontsize=9.2,
    )
    fig.suptitle("健康仿真（30 Hz 稳态段）四通道全频谱 0 ~ 6400 Hz（完整奈奎斯特带宽 + 模态对标）", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout()
    g1 = RESULT_GRAPH_DIR / "仿真步骤3_图1_四通道全频谱_0至6400Hz.png"
    fig.savefig(g1, bbox_inches="tight")
    plt.close(fig)

    # === 图 2：1fm1 (870 Hz) 与 2fm1 (1740 Hz) 两侧边频带基线放大（与缺齿同纵轴） ===
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6))
    focus_rows = [
        ("RP2_A2", "主力监测通道：RP2_A2（中间轴 Y向·缺齿所在轴）", "#9467bd"),
        ("RP1_A2", "对照通道：RP1_A2（输入轴 Y向）", "#d62728"),
    ]
    centers = [
        (FM1, r"一级啮合基频 $f_{m1}=870\ \mathrm{Hz}$ 两侧（±50 Hz）"),
        (2 * FM1, r"二倍啮合频率 $2f_{m1}=1740\ \mathrm{Hz}$ 两侧（±50 Hz，紧邻 $f_{n3}=1751.4\ \mathrm{Hz}$）"),
    ]

    for r_idx, (col, r_title, color) in enumerate(focus_rows):
        f, a, _, _ = spectra[col]
        for c_idx, (fc, c_title) in enumerate(centers):
            ax = axes[r_idx, c_idx]
            m = (f >= fc - 50.0) & (f <= fc + 50.0)
            ax.plot(f[m], a[m], color=color, linewidth=1.25)
            ax.set_ylim(0, ZOOM_YLIMS[(col, fc)])

            ax.axvline(fc, color="#d62728", linestyle="--", linewidth=1.2, label=f"中心 {fc:.0f} Hz")
            if fc == 1740.0:
                ax.axvline(1751.4, color="#0284c7", linestyle="-.", linewidth=1.0, alpha=0.8, label=r"3阶耦合模态 $f_{n3}=1751.4\ \mathrm{Hz}$")
            for k in (-3, -2, -1, 1, 2, 3):
                fsb = fc + k * F_MID
                lbl = r"理论缺齿边频 $\pm n f_{\mathrm{mid}}$ ($\pm 9.16\ \mathrm{Hz}$)" if k == 1 else None
                ax.axvline(fsb, color="#1f77b4", linestyle=":", linewidth=1.0, alpha=0.75, label=lbl)

            ax.set_xlim(fc - 50.0, fc + 50.0)
            ax.set_xticks(np.arange(fc - 50.0, fc + 51.0, 10.0))
            ax.set_title(f"{r_title}\n{c_title}", fontsize=9.6, fontweight="bold")
            ax.grid(True, alpha=0.25)
            if r_idx == 1:
                ax.set_xlabel("频率 (Hz)", fontsize=9.5)
            if c_idx == 0:
                ax.set_ylabel(r"幅值 ($\mathrm{m/s^2}$)", fontsize=9.5)
            if r_idx == 0 and c_idx == 1:
                ax.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        r"健康仿真边频带基线检查（与缺齿严格同纵轴）：蓝点线处（$f_c \pm n \times 9.16\ \mathrm{Hz}$）平贴底噪无调制峰",
        fontsize=12.2,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    g2 = RESULT_GRAPH_DIR / "仿真步骤3_图2_啮合频率边频带基线放大.png"
    fig.savefig(g2, bbox_inches="tight")
    plt.close(fig)

    print("健康频域基线表已保存:", csv_path)
    print(df.to_string(index=False))
    print("\n已生成图表:")
    print(" -", g1)
    print(" -", g2)


if __name__ == "__main__":
    main()
