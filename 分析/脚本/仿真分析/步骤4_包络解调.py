"""4 步仿真分析：支持 --工况 健康|缺齿。"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import kurtosis

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 通用配置 import 获取命令行工况
from 数据读取 import (
    SIM_FS_TARGET,
    configure_plot_style,
    load_simulation_csv,
)

configure_plot_style(plt, dpi=150)

SIM_FILE = ""
PAD_START_S = 0.032
PAD_END_S = 0.6495
STEADY_START_S = 0.050
STEADY_END_S = 0.645
BAND_LOW = 2000.0            # 谱峭度优选带下限（避开 2fm1=1740 Hz 强啮合载波）
BAND_HIGH = 2500.0           # 谱峭度优选带上限（避开 3fm1=2610 Hz 强啮合载波）
NFFT_ENV = 32768
F_MID = 30.0 * 29.0 / 95.0   # 中间轴转频 ≈ 9.1579 Hz
F_IN = 30.0                  # 输入轴转频 = 30.0 Hz

CHANNELS = [
    ("RP1_A1", "输入轴 RP1 · X向 (径向)", "#1f77b4"),
    ("RP1_A2", "输入轴 RP1 · Y向 (切向)", "#d62728"),
    ("RP2_A1", "中间轴 RP2 · X向 (径向)", "#2ca02c"),
    ("RP2_A2", "中间轴 RP2 · Y向 (切向)", "#9467bd"),
]

# 与缺齿步骤 4 严格统一纵轴刻度
UNIFIED_FIG1_WAVE_YLIM = 35.0
UNIFIED_FIG1_SPEC_YLIM = 1.60
UNIFIED_RP1_YLIM = 4.0
UNIFIED_RP2_YLIM = 1.4


def bandpass_and_envelope_steady(filename: str, col: str):
    """带保护垫片零相位带通滤波 -> 截取稳态段 -> 希尔伯特包络 -> 零填充包络谱。"""
    t_raw, acc_raw, _, _ = load_simulation_csv(filename=filename, column=col, trim_start_s=0.0, trim_end_s=None)
    t_pad = np.arange(PAD_START_S, PAD_END_S, 1.0 / SIM_FS_TARGET)
    x_pad = np.interp(t_pad, t_raw, acc_raw)
    st_mask = (t_pad >= STEADY_START_S) & (t_pad <= STEADY_END_S)
    x_pad = x_pad - float(np.mean(x_pad[st_mask]))

    nyq = 0.5 * SIM_FS_TARGET
    b, a = butter(4, [BAND_LOW / nyq, BAND_HIGH / nyq], btype="bandpass")
    xf_pad = filtfilt(b, a, x_pad)

    t = t_pad[st_mask]
    x_filt = xf_pad[st_mask]
    filt_kurt = float(kurtosis(x_filt, fisher=False))

    env = np.abs(hilbert(x_filt))
    env0 = env - float(np.mean(env))
    n = len(env0)
    win = np.hanning(n)
    env_amp = np.abs(np.fft.rfft(env0 * win, n=NFFT_ENV)) * (2.0 / np.sum(win))
    freqs = np.fft.rfftfreq(NFFT_ENV, d=1.0 / SIM_FS_TARGET)
    return t, x_filt, env, filt_kurt, freqs, env_amp


def peak_near(freqs: np.ndarray, amp: np.ndarray, target_hz: float, tol_hz: float = 1.5) -> float:
    mask = np.abs(freqs - target_hz) <= tol_hz
    return float(np.max(amp[mask])) if np.any(mask) else 0.0


def true_background_floor(freqs: np.ndarray, amp: np.ndarray) -> float:
    """计算 3~60 Hz 内剔除 1~6 阶 f_mid 与 f_in 主瓣后的真实纯背景底噪均值。"""
    mask = (freqs >= 3.0) & (freqs <= 60.0)
    for k in range(1, 7):
        mask &= np.abs(freqs - k * F_MID) > 2.8
    mask &= np.abs(freqs - F_IN) > 2.8
    return float(np.mean(amp[mask]))


def main() -> None:
    global SIM_FILE, RESULT_DATA_DIR, RESULT_GRAPH_DIR
    工况 = 获取命令行工况()
    SIM_FILE = 工况["数据文件"]
    RESULT_DATA_DIR = 工况["表格目录"]
    RESULT_GRAPH_DIR = 工况["图形目录"]
    RESULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    rows = []

    for col, desc, color in CHANNELS:
        t, x_filt, env, filt_kurt, f_env, a_env = bandpass_and_envelope_steady(SIM_FILE, col)
        results[col] = (t, x_filt, env, filt_kurt, f_env, a_env, desc, color)

        bg_floor = true_background_floor(f_env, a_env)
        a_1x = peak_near(f_env, a_env, 1 * F_MID)
        a_2x = peak_near(f_env, a_env, 2 * F_MID)
        a_3x = peak_near(f_env, a_env, 3 * F_MID)
        a_in = peak_near(f_env, a_env, F_IN)

        rows.append({
            "通道": col,
            "方向": desc,
            "解调频带_Hz": f"{int(BAND_LOW)}-{int(BAND_HIGH)}",
            "带通滤波峭度": round(filt_kurt, 2),
            "1x中间轴_9.16Hz": round(a_1x, 3),
            "2x中间轴_18.32Hz": round(a_2x, 3),
            "3x中间轴_27.47Hz": round(a_3x, 3),
            "输入轴_30Hz": round(a_in, 3),
            "纯背景底噪": round(bg_floor, 3),
            "9.16Hz峰噪比": round(a_1x / bg_floor, 2) if bg_floor > 0 else 0.0,
        })

    df = pd.DataFrame(rows)
    csv_path = RESULT_DATA_DIR / 工况["表"][4]
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # === 图 1：主力通道 RP2_A2 全稳态段包络提取与包络谱基线（与缺齿同纵轴） ===
    t, x_filt, env, filt_kurt, f_env, a_env, _, _ = results["RP2_A2"]

    fig, axes = plt.subplots(2, 1, figsize=(12.2, 6.8))

    axes[0].plot(t, x_filt, color="#9467bd", alpha=0.55, linewidth=0.7, label=f"① 优选频带滤波波 ({int(BAND_LOW)}~{int(BAND_HIGH)} Hz，峭度 = {filt_kurt:.2f})")
    axes[0].plot(t, env, color="#d62728", linewidth=1.5, label=f"② 希尔伯特提取的包络外轮廓（{工况['显示名']}）")
    if 工况["缺齿"]:
        for idx_i, tc in enumerate(工况["冲击时刻"]):
            axes[0].axvline(tc, color="#b45309", linestyle=":", linewidth=0.95, alpha=0.7)
            axes[0].text(tc + 0.003, -UNIFIED_FIG1_WAVE_YLIM * 0.88, f"冲击#{idx_i+1}", color="#b45309", fontsize=8.3, fontweight="bold")
        axes[0].text(
            0.012, 0.93,
            "谱峭度选带对照：1500~2000 Hz 强载波带峭度仅 ~1.55；改选 2000~2500 Hz 瞬态带后峭度跃升数十倍",
            transform=axes[0].transAxes,
            fontsize=8.2,
            va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor="#f59e0b", alpha=0.92),
        )
    axes[0].set_title(f"{工况['显示名']}主力通道 RP2_A2：优选频带（2000~2500 Hz）包络提取", fontsize=11, fontweight="bold")
    wave_xlabel = (
        f"仿真时间 (s)（稳态段 {STEADY_START_S:.2f} ~ {STEADY_END_S:.3f} s，冲击间隔 ΔT ≈ 0.1092 s）"
        if 工况["缺齿"] else
        f"仿真时间 (s)（全稳态段 {STEADY_START_S:.2f} ~ {STEADY_END_S:.3f} s，与缺齿同纵轴 ±{UNIFIED_FIG1_WAVE_YLIM:.0f} m/s²）"
    )
    axes[0].set_xlabel(wave_xlabel, fontsize=9.5)
    axes[0].set_ylabel(r"加速度 ($\mathrm{m/s^2}$)", fontsize=9.5)
    axes[0].set_xlim(STEADY_START_S, STEADY_END_S)
    axes[0].set_ylim(-UNIFIED_FIG1_WAVE_YLIM, UNIFIED_FIG1_WAVE_YLIM)
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.25)

    m60 = f_env <= 60.0
    axes[1].plot(f_env[m60], a_env[m60], color="#d62728", linewidth=1.3)
    axes[1].set_ylim(0, UNIFIED_FIG1_SPEC_YLIM)
    for k in range(1, 7):
        fx = k * F_MID
        lbl = r"理论缺齿冲击谐波簇 $k \times f_{\mathrm{mid}}$ (9.16 Hz 整数倍)" if k == 1 else None
        axes[1].axvline(fx, color="#1f77b4", linestyle="--", linewidth=1.0, alpha=0.8, label=lbl)
        axes[1].text(fx + 0.35, 1.12, f"{k}x", color="#1f77b4", fontsize=8.2, va="bottom")
    axes[1].axvline(F_IN, color="#2ca02c", linestyle=":", linewidth=1.1, alpha=0.85, label="输入轴转频 30.0 Hz")
    rp2_snr = float(df.loc[df["通道"] == "RP2_A2", "9.16Hz峰噪比"].iloc[0])
    env_title = f"③ {工况['显示名']}包络谱（0 ~ 60 Hz），9.16 Hz 峰噪比 {rp2_snr:.2f}"
    axes[1].set_title(env_title, fontsize=10.8, fontweight="bold")
    axes[1].set_xlabel("包络频率 (Hz)", fontsize=9.5)
    axes[1].set_ylabel(r"包络幅值 ($\mathrm{m/s^2}$)", fontsize=9.5)
    axes[1].set_xlim(0, 60.0)
    axes[1].set_xticks(np.arange(0, 61, 5))
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    g1 = RESULT_GRAPH_DIR / 工况["图"][4][0]
    fig.savefig(g1, bbox_inches="tight")
    plt.close(fig)

    # === 图 2：四通道健康包络谱基线对照（0 ~ 60 Hz，与缺齿严格同纵轴） ===
    fig, axes = plt.subplots(4, 1, figsize=(12.2, 9.4), sharex=True)
    for idx, (col, desc, color) in enumerate(CHANNELS):
        ax = axes[idx]
        _, _, _, fk, f_env, a_env, _, _ = results[col]
        snr_val = float(df.loc[df["通道"] == col, "9.16Hz峰噪比"].iloc[0])
        m = f_env <= 60.0
        ax.plot(f_env[m], a_env[m], color=color, linewidth=1.25)
        ylim = UNIFIED_RP1_YLIM if col.startswith("RP1") else UNIFIED_RP2_YLIM
        ax.set_ylim(0, ylim)
        ax.set_yticks(np.linspace(0, ylim, 5))
        ax.set_ylabel(r"包络幅值 ($\mathrm{m/s^2}$)", fontsize=9)
        ax.set_title(
            f"{col} — {desc}    [2000~2500 Hz 滤波峭度 = {fk:.2f} | 9.16 Hz 峰噪比 = {snr_val:.2f}]",
            fontsize=10.0,
            fontweight="bold",
        )
        ax.grid(True, alpha=0.25)

        for k in range(1, 7):
            fx = k * F_MID
            ax.axvline(fx, color="#1f77b4", linestyle="--", linewidth=0.85, alpha=0.68)
            if idx == 0:
                ax.text(fx + 0.35, ylim * 0.88, f"{k}f_mid", color="#1f77b4", fontsize=7.8, va="top")
        ax.axvline(F_IN, color="#2ca02c", linestyle=":", linewidth=1.0, alpha=0.75)
        if idx == 0:
            ax.text(F_IN + 0.35, ylim * 0.65, "f_in=30Hz", color="#2ca02c", fontsize=7.8, va="top")

    axes[-1].set_xlim(0, 60.0)
    axes[-1].set_xticks(np.arange(0, 61, 5))
    envelope_xlabel = (
        "包络频率 (Hz)（四通道全线检出 9.16 Hz 及其整数倍冲击谐波）"
        if 工况["缺齿"] else
        "包络频率 (Hz)（健康与缺齿严格统一纵轴：RP1 为 0~4.0，RP2 为 0~1.4 m/s²）"
    )
    axes[-1].set_xlabel(envelope_xlabel, fontsize=9.5)
    fig.suptitle(f"{工况['显示名']}仿真四通道包络谱（0 ~ 60 Hz，谱峭度优选带 2000~2500 Hz）", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout()
    g2 = RESULT_GRAPH_DIR / 工况["图"][4][1]
    fig.savefig(g2, bbox_inches="tight")
    plt.close(fig)

    print(f"{工况['显示名']}包络特征表已保存:", csv_path)
    print(df.to_string(index=False))
    print("\n已生成图表:")
    print(" -", g1)
    print(" -", g2)


if __name__ == "__main__":
    main()
