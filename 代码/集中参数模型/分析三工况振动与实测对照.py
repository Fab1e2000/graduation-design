# -*- coding: utf-8 -*-
"""
第二阶段正式分析脚本：基于新版高分辨率 2D 激励的 LPM 三工况（健康 / 齿根裂纹 / 单齿缺失）
振动特征提取、五张正式对比图生成与试验台实测虚实对照。

用法：
  .venv/bin/python 代码/集中参数模型/分析三工况振动与实测对照.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import math
from scipy.signal import butter, hilbert, sosfiltfilt, stft

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "代码" / "实测处理"))
from 数据读取 import G_TO_MS2, _read_float32_wav, load_health_case  # noqa: E402

IN_DIR = PROJECT_ROOT / "数据" / "集中参数_正式"
NPZ_PATH = IN_DIR / "LPM_三工况内部动力学量_30Hz_10Nm.npz"
META_PATH = IN_DIR / "LPM_计算与收敛审计报告.json"
BENCH_MISSING_DIR = PROJECT_ROOT / "数据" / "采集数据" / "缺齿" / "12月1日数据" / "中间轴_30Hz_缺齿"

OUT_DIR = PROJECT_ROOT / "数据" / "成果" / "第二阶段LPM正式"

FS = 12800.0
TRIM_START_S = 0.05
TRIM_END_S = 1.198
F_IN = 30.0
F_M1 = 29.0 * F_IN          # 870.0 Hz
F_MID = F_IN * 29.0 / 95.0  # 9.15789 Hz
CHANNELS = ["RP1_A1", "RP1_A2", "RP2_A1", "RP2_A2"]
CH_LABEL = {
    "RP1_A1": "小齿轮 X (RP1_A1)",
    "RP1_A2": "小齿轮 Y (RP1_A2)",
    "RP2_A1": "大齿轮 X (RP2_A1)",
    "RP2_A2": "大齿轮 Y (RP2_A2)",
}
CASES = (("healthy", "健康"), ("crack", "齿根裂纹"), ("missing", "单齿缺失"))
COLORS = {
    "healthy": "#2563eb",
    "crack": "#ea580c",
    "missing": "#dc2626",
}


def setup_style() -> None:
    plt.rcParams["font.sans-serif"] = [
        "STHeiti",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["mathtext.fontset"] = "stixsans"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["grid.linestyle"] = "--"


def single_sided_fft(x: np.ndarray, fs: float, min_nfft: int = 32768) -> tuple[np.ndarray, np.ndarray]:
    x0 = x - float(np.mean(x))
    n = len(x0)
    win = np.hanning(n)
    nfft = 1 << int(np.ceil(np.log2(max(n, min_nfft))))
    spec = 2.0 * np.abs(np.fft.rfft(x0 * win, n=nfft)) / float(np.sum(win))
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    return freqs, spec


def bandpass_envelope(
    x: np.ndarray,
    fs: float,
    band: tuple[float, float],
    trim_idx: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对全时段信号带通滤波后求 Hilbert 包络，再按稳态索引截断计算包络谱。"""
    sos = butter(4, [band[0] / (0.5 * fs), band[1] / (0.5 * fs)], btype="bandpass", output="sos")
    xf = sosfiltfilt(sos, x - float(np.mean(x)))
    env_full = np.abs(hilbert(xf))
    if trim_idx is not None:
        env = env_full[trim_idx[0] : trim_idx[1]]
    else:
        env = env_full
    freqs, spec = single_sided_fft(env, fs)
    return env, freqs, spec


def peak_near(freqs: np.ndarray, spec: np.ndarray, target_hz: float, tol_hz: float = 1.5) -> float:
    m = (freqs >= target_hz - tol_hz) & (freqs <= target_hz + tol_hz)
    return float(np.max(spec[m])) if np.any(m) else 0.0


def envelope_metrics(freqs: np.ndarray, spec: np.ndarray, f_target: float = F_MID) -> tuple[float, float]:
    pk = peak_near(freqs, spec, f_target, tol_hz=1.0)
    bg = (freqs >= 4.0) & (freqs <= 50.0)
    for k in range(1, 6):
        bg &= np.abs(freqs - k * f_target) > 1.5
    med = float(np.median(spec[bg])) if np.any(bg) else 1e-12
    return pk, pk / max(med, 1e-12)


def compute_metrics_table(data: dict, steady_mask: np.ndarray, trim_idx: tuple[int, int]) -> pd.DataFrame:
    rows = []
    for ch in CHANNELS:
        for case, case_cn in CASES:
            sig_full = data[f"{case}_{ch}"]
            x = sig_full[steady_mask]
            x0 = x - float(np.mean(x))
            rms = float(np.sqrt(np.mean(x0**2)))
            peak = float(np.max(np.abs(x0)))
            p2p = float(np.max(x0) - np.min(x0))
            mean_abs = float(np.mean(np.abs(x0)))
            kurt = float(np.mean(x0**4) / (np.mean(x0**2) ** 2))
            cf = peak / max(rms, 1e-12)
            imf = peak / max(mean_abs, 1e-12)

            freqs, spec = single_sided_fft(x0, FS)
            a_1fm = peak_near(freqs, spec, F_M1, 2.0)
            a_2fm = peak_near(freqs, spec, 2.0 * F_M1, 2.0)
            a_3fm = peak_near(freqs, spec, 3.0 * F_M1, 2.0)
            sb_2fm = 0.5 * (
                peak_near(freqs, spec, 2.0 * F_M1 - F_MID, 1.5)
                + peak_near(freqs, spec, 2.0 * F_M1 + F_MID, 1.5)
            )
            sb_ratio_pct = 100.0 * sb_2fm / max(a_2fm, 1e-12)

            _, ef20, es20 = bandpass_envelope(sig_full, FS, (2000.0, 2500.0), trim_idx)
            env20_pk, env20_snr = envelope_metrics(ef20, es20, F_MID)
            _, ef14, es14 = bandpass_envelope(sig_full, FS, (1400.0, 2000.0), trim_idx)
            env14_pk, env14_snr = envelope_metrics(ef14, es14, F_MID)

            rows.append(
                {
                    "通道": ch,
                    "工况": case_cn,
                    "case": case,
                    "RMS_m_s2": round(rms, 4),
                    "Peak_m_s2": round(peak, 4),
                    "P2P_m_s2": round(p2p, 4),
                    "峭度_Kurtosis": round(kurt, 4),
                    "峰值因子_CF": round(cf, 4),
                    "脉冲因子_IF": round(imf, 4),
                    "1fm1_870Hz": round(a_1fm, 4),
                    "2fm1_1740Hz": round(a_2fm, 4),
                    "3fm1_2610Hz": round(a_3fm, 4),
                    "2fm1一阶边频均值": round(sb_2fm, 5),
                    "2fm1边频比_%": round(sb_ratio_pct, 4),
                    "包络2000_2500_fmid幅值": round(env20_pk, 5),
                    "包络2000_2500_SNR": round(env20_snr, 2),
                    "包络1400_2000_fmid幅值": round(env14_pk, 5),
                    "包络1400_2000_SNR": round(env14_snr, 2),
                }
            )
    return pd.DataFrame(rows)


def plot_fig1_time_and_force(data: dict) -> Path:
    t = data["t"]
    impacts = data["impact_times_s"]
    t_zoom0 = float(impacts[1])  # 第 2 次稳态冲击 (~0.252 s)

    fig = plt.figure(figsize=(12.2, 8.8))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.0], hspace=0.38, wspace=0.22)

    # (a) 0.05..0.65 s 全局稳态时域波形 (RP2_A2)
    ax0 = fig.add_subplot(gs[0, :])
    m_glob = (t >= 0.05) & (t <= 0.65)
    for case, case_cn in (("missing", "单齿缺失"), ("crack", "齿根裂纹"), ("healthy", "健康")):
        a = data[f"{case}_RP2_A2"][m_glob]
        a = a - float(np.mean(a))
        lw = 0.85 if case == "missing" else (0.95 if case == "crack" else 1.0)
        alpha = 0.90 if case == "missing" else (0.85 if case == "crack" else 0.78)
        ax0.plot(t[m_glob], a, color=COLORS[case], lw=lw, alpha=alpha, label=case_cn)
    for ti in impacts:
        if 0.05 <= ti <= 0.65:
            ax0.axvline(ti, color="#94a3b8", ls=":", lw=0.9, zorder=0)
    ax0.set_xlim(0.05, 0.65)
    ax0.set_ylabel("加速度 (m/s$^2$)")
    ax0.set_xlabel("时间 (s)")
    ax0.set_title("(a) 大齿轮切向加速度 RP2_A2 稳态全局波形（覆盖 5 次 15 号齿通过周期，T = 0.1092 s）", fontsize=10.5, fontweight="bold", loc="left")
    ax0.legend(loc="upper right", frameon=True, ncol=3, fontsize=9)

    # (b1) 单次 15 号齿通过窗口局部放大
    ax1 = fig.add_subplot(gs[1, 0])
    m_loc = (t >= t_zoom0 - 0.012) & (t <= t_zoom0 + 0.022)
    dt_ms = (t[m_loc] - t_zoom0) * 1000.0
    for case, case_cn in (("missing", "单齿缺失"), ("crack", "齿根裂纹"), ("healthy", "健康")):
        a = data[f"{case}_RP2_A2"][m_loc]
        ax1.plot(dt_ms, a, color=COLORS[case], lw=1.15, alpha=0.9, label=case_cn)
    ax1.axvline(0.0, color="#64748b", ls="--", lw=0.9)
    ax1.set_xlabel("相对 15 号齿冲击时刻 Δt (ms)")
    ax1.set_ylabel("RP2_A2 (m/s$^2$)")
    ax1.set_title("(b) 单次 15 号齿过啮合时域局部放大", fontsize=10.5, fontweight="bold", loc="left")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)

    # (b2) 裂纹相对健康的局部残差（清晰凸显早期裂纹瞬态扰动）
    ax2 = fig.add_subplot(gs[1, 1])
    diff_crack = data["crack_RP2_A2"][m_loc] - data["healthy_RP2_A2"][m_loc]
    ax2.plot(dt_ms, diff_crack, color=COLORS["crack"], lw=1.25, label="裂纹 - 健康（RP2_A2 残差）")
    ax2.axhline(0.0, color="#94a3b8", lw=0.8)
    ax2.axvline(0.0, color="#64748b", ls="--", lw=0.9)
    ax2.set_xlabel("相对 15 号齿冲击时刻 Δt (ms)")
    ax2.set_ylabel("残差加速度 (m/s$^2$)")
    ax2.set_title("(c) 齿根裂纹相对健康的瞬态微冲击残差（峰值 ±3.8 m/s$^2$）", fontsize=10.5, fontweight="bold", loc="left")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)

    # (c1) 法向啮合力 Fm(t)
    ax3 = fig.add_subplot(gs[2, 0])
    m_fm = (t >= t_zoom0 - 0.006) & (t <= t_zoom0 + 0.014)
    dt_fm = (t[m_fm] - t_zoom0) * 1000.0
    for case, case_cn in (("missing", "单齿缺失"), ("crack", "齿根裂纹"), ("healthy", "健康")):
        ax3.plot(dt_fm, data[f"{case}_Fm"][m_fm], color=COLORS[case], lw=1.25, label=case_cn)
    ax3.axhline(149.36, color="#64748b", ls=":", lw=0.9, label="理论均值 149.4 N")
    ax3.set_xlabel("相对 15 号齿冲击时刻 Δt (ms)")
    ax3.set_ylabel("法向啮合力 Fm (N)")
    ax3.set_title("(d) 法向动态啮合力（缺齿完全脱啮 Fm=0 → 361 N 重啮合撞击）", fontsize=10.5, fontweight="bold", loc="left")
    ax3.legend(loc="upper right", frameon=True, fontsize=8.2, ncol=2)

    # (c2) 沿啮合线动态相对压紧量 DTE(t)
    ax4 = fig.add_subplot(gs[2, 1])
    for case, case_cn in (("missing", "单齿缺失"), ("crack", "齿根裂纹"), ("healthy", "健康")):
        ax4.plot(dt_fm, data[f"{case}_DTE"][m_fm] * 1e6, color=COLORS[case], lw=1.25, label=case_cn)
    ax4.axhline(0.0, color="#475569", ls="--", lw=0.9, label="脱啮分界线 (δ = 0)")
    ax4.fill_between(dt_fm, -10.0, 0.0, color="#fef3c7", alpha=0.45)
    ax4.set_ylim(-6.5, 4.2)
    ax4.set_xlabel("相对 15 号齿冲击时刻 Δt (ms)")
    ax4.set_ylabel("动态压紧量 δ (μm)")
    ax4.set_title("(e) 沿啮合线动态相对压紧量（δ < 0 对应真实空程脱啮）", fontsize=10.5, fontweight="bold", loc="left")
    ax4.legend(loc="lower right", frameon=True, fontsize=8.2, ncol=2)

    fig.suptitle("第二阶段 LPM 三工况时域响应与啮合脱啮—撞击动力学对比（30 Hz, 10 N·m）", fontsize=12.5, fontweight="bold", y=0.985)
    out = OUT_DIR / "图1_三工况时域波形与单周期冲击细节对比.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_fft_and_sidebands(data: dict, steady_mask: np.ndarray) -> Path:
    fig = plt.figure(figsize=(12.2, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.98, 1.08], hspace=0.38, wspace=0.22)

    # 采用 65536 点零填充细化频率网格（df ≈ 0.195 Hz），确保线性刻度下主峰与边频峰形圆润平滑
    specs = {}
    for case, _ in CASES:
        f, s = single_sided_fft(data[f"{case}_RP2_A2"][steady_mask], FS, min_nfft=65536)
        specs[case] = (f, s)

    # (a) 全频带幅值谱 0..5400 Hz
    ax0 = fig.add_subplot(gs[0, :])
    for case, case_cn in (("missing", "单齿缺失"), ("crack", "齿根裂纹"), ("healthy", "健康")):
        f, s = specs[case]
        m = f <= 5400.0
        lw = 1.05
        alp = 0.88
        ax0.plot(f[m], s[m], color=COLORS[case], lw=lw, alpha=alp, label=case_cn)
    for k in range(1, 7):
        fk = k * F_M1
        ax0.axvline(fk, color="#cbd5e1", ls=":", lw=0.9, zorder=0)
        y_lbl = 34.0 if k <= 4 else 23.0
        lbl_k = f"{k}倍啮合频 ({int(fk)} Hz)" if k <= 2 else f"{k}倍啮合频"
        ax0.text(fk + 22, y_lbl, lbl_k, fontsize=8.3, color="#475569")
    ax0.set_xlim(0, 5400)
    ax0.set_ylim(0, 41.0)
    ax0.set_xlabel("频率 (Hz)")
    ax0.set_ylabel("加速度幅值 (m/s$^2$)")
    ax0.set_title("(a) 全频带幅值谱（二倍啮合频 1740 Hz 紧邻系统第 3 阶固有频率 1724 Hz，受近共振放大）", fontsize=10.4, fontweight="bold", loc="left")
    ax0.legend(loc="upper right", frameon=True, ncol=3, fontsize=9)

    # (b) & (c) 一倍啮合频 (870±50 Hz) 与二倍啮合频 (1740±50 Hz) 两侧调制边频带线性刻度放大
    panel_cfg = [
        (F_M1, 6.0, 1.0, "(b) 一倍啮合频（870 Hz）两侧调制边频带（±50 Hz）", False),
        (2.0 * F_M1, 12.0, 2.0, "(c) 二倍啮合频（1740 Hz）两侧调制边频带（±50 Hz）", True),
    ]
    fn3_hz = 1723.9
    for col, (center_hz, y_max, y_step, title_tag, clip_carrier) in enumerate(panel_cfg):
        ax = fig.add_subplot(gs[1, col])
        ax.axvline(center_hz, color="#64748b", ls="--", lw=1.05, zorder=1)
        for k in (-4, -3, -2, -1, 1, 2, 3, 4):
            fk = center_hz + k * F_MID
            ax.axvline(fk, color="#94a3b8", ls=":", lw=0.85, alpha=0.72, zorder=0)
        if clip_carrier:
            ax.axvline(fn3_hz, color="#0284c7", ls="-.", lw=0.95, alpha=0.80, zorder=1)
            ax.text(fn3_hz - 1.0, 6.0, "第3阶固有频率\n1724 Hz", fontsize=7.9, color="#0369a1", ha="right", va="center")

        for case, case_cn in (("healthy", "健康"), ("crack", "齿根裂纹"), ("missing", "单齿缺失")):
            f, s = specs[case]
            m = (f >= center_hz - 50.0) & (f <= center_hz + 50.0)
            lw = 1.40 if case == "missing" else (1.15 if case == "crack" else 1.10)
            alp = 0.95 if case == "missing" else 0.85
            ax.plot(f[m], s[m], color=COLORS[case], lw=lw, alpha=alp, label=case_cn)

        ax.set_xlim(center_hz - 50.0, center_hz + 50.0)
        ax.set_xticks(np.arange(center_hz - 50.0 if col == 0 else 1700.0, center_hz + 51.0, 20.0))
        ax.set_ylim(0.0, y_max)
        ax.set_yticks(np.arange(0.0, y_max + 0.1, y_step))
        ax.set_xlabel(f"频率 (Hz)（竖虚线间距 = 大齿轮转频 {F_MID:.2f} Hz）")
        ax.set_ylabel("幅值 (m/s$^2$)")
        ax.set_title(title_tag, fontsize=10.2, fontweight="bold", loc="left")
        ax.legend(loc="upper left", frameon=True, fontsize=8.4)

        if clip_carrier:
            ax.text(
                center_hz + 3.4,
                y_max * 0.92,
                "↑ 1740 Hz 主峰 (36.2 m/s$^2$) 超出纵轴\n截顶放大以清晰展示两侧调制边频",
                fontsize=7.9,
                color="#334155",
                va="top",
            )

    fig.suptitle("从动大齿轮竖向振动加速度频谱与啮合倍频调制边频带对比", fontsize=12.4, fontweight="bold", y=0.985)
    out = OUT_DIR / "图2_三工况频谱与啮合倍频边频带演化.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_envelope(data: dict, trim_idx: tuple[int, int]) -> Path:
    t = data["t"][trim_idx[0] : trim_idx[1]]
    impacts = data["impact_times_s"]
    m_time = (t >= 0.05) & (t <= 0.65)

    fig = plt.figure(figsize=(12.2, 7.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1.0], hspace=0.38, wspace=0.22)

    for row, (case, case_cn) in enumerate(CASES):
        env, ef, es = bandpass_envelope(data[f"{case}_RP2_A2"], FS, (2000.0, 2500.0), trim_idx)
        pk, snr = envelope_metrics(ef, es, F_MID)

        # 左列：带通包络时域波形
        ax_t = fig.add_subplot(gs[row, 0])
        ax_t.plot(t[m_time], env[m_time], color=COLORS[case], lw=1.05)
        for ti in impacts:
            if 0.05 <= ti <= 0.65:
                ax_t.axvline(ti, color="#cbd5e1", ls=":", lw=0.85, zorder=0)
        ax_t.set_xlim(0.05, 0.65)
        ax_t.set_ylabel("包络幅值 (m/s$^2$)")
        if row == 2:
            ax_t.set_xlabel("时间 (s)（竖虚线为故障齿每转一圈 0.109 s 啮合时刻）")
        ax_t.set_title(f"{case_cn} · 2000–2500 Hz 高频滤波包络时域波形", fontsize=9.9, fontweight="bold", loc="left")
        if case == "healthy":
            ax_t.set_ylim(0, max(0.05, float(np.max(env[m_time])) * 1.3))

        # 右列：包络幅值谱 (0..60 Hz)
        ax_f = fig.add_subplot(gs[row, 1])
        mf = ef <= 60.0
        ax_f.plot(ef[mf], es[mf], color=COLORS[case], lw=1.2)
        for k in range(1, 7):
            ax_f.axvline(k * F_MID, color="#cbd5e1", ls=":", lw=0.85, zorder=0)
        ax_f.set_xlim(0, 60.0)
        ax_f.set_ylabel("包络谱幅值 (m/s$^2$)")
        if row == 2:
            ax_f.set_xlabel("包络频率 (Hz)（竖虚线 = 大轮转频 9.16 Hz 及其倍频）")
        tag = f"故障转频 {F_MID:.2f} Hz 峰值 = {pk:.3f} m/s$^2$（信噪比 {snr:.0f} 倍）" if case != "healthy" else "9.16 Hz 处幅值 ≈ 0（无周期故障冲击）"
        ax_f.set_title(f"{case_cn} · 包络频谱（{tag}）", fontsize=9.8, fontweight="bold", loc="left")
        if case == "healthy":
            ax_f.set_ylim(0, 0.02)

    fig.suptitle("2000–2500 Hz 高频冲击带包络解调对比（避开啮合倍频稳态载波，提取 9.16 Hz 故障冲击周期）", fontsize=12.0, fontweight="bold", y=0.985)
    out = OUT_DIR / "图3_三工况包络解调时域脉冲与包络谱对比.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig4_feature_evolution(df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    x = np.arange(len(CHANNELS))
    w = 0.25

    # (a) 四通道 RMS 对比
    ax = axes[0, 0]
    for idx, (case, case_cn) in enumerate(CASES):
        sub = df[df["case"] == case].set_index("通道").loc[CHANNELS]
        ax.bar(x + (idx - 1) * w, sub["RMS_m_s2"], width=w, color=COLORS[case], alpha=0.88, label=case_cn)
    ax.set_xticks(x)
    ax.set_xticklabels(CHANNELS)
    ax.set_ylabel("有效值 RMS (m/s$^2$)")
    ax.set_title("(a) 四通道加速度 RMS（小轮 > 大轮，切向 A2 > 径向 A1）", fontsize=10.2, fontweight="bold", loc="left")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    # (b) 四通道峭度对比
    ax = axes[0, 1]
    for idx, (case, case_cn) in enumerate(CASES):
        sub = df[df["case"] == case].set_index("通道").loc[CHANNELS]
        vals = sub["峭度_Kurtosis"].to_numpy()
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=COLORS[case], alpha=0.88, label=case_cn)
        if case == "missing":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, color=COLORS[case], fontweight="bold")
    ax.axhline(3.0, color="#64748b", ls="--", lw=0.9, label="正态基准 (3.0)")
    ax.set_xticks(x)
    ax.set_xticklabels(CHANNELS)
    ax.set_ylim(0, 72.0)
    ax.set_ylabel("峭度 Kurtosis")
    ax.set_title("(b) 四通道峭度演化（缺齿跃升 3.8×，早期裂纹难以单靠峭度区分）", fontsize=10.2, fontweight="bold", loc="left")
    ax.legend(loc="upper right", frameon=True, fontsize=8.2)

    # (c) RP2_A2 故障敏感特征对数阶梯（凸显健康→裂纹→缺齿跨量级单调递增）
    ax = axes[1, 0]
    rp2 = df[df["通道"] == "RP2_A2"].set_index("case")
    feat_keys = [
        ("2fm1一阶边频均值", "2fm1 一阶边频\n(1740±9.16 Hz)"),
        ("包络2000_2500_fmid幅值", "2000-2500 Hz\n包络 f_mid"),
        ("包络1400_2000_fmid幅值", "1400-2000 Hz\n包络 f_mid"),
    ]
    xf = np.arange(len(feat_keys))
    for idx, (case, case_cn) in enumerate(CASES):
        vals = [max(float(rp2.loc[case, k]), 1e-5) for k, _ in feat_keys]
        bars = ax.bar(xf + (idx - 1) * w, vals, width=w, color=COLORS[case], alpha=0.9, label=case_cn)
        for b, v in zip(bars, vals):
            txt = "<1e-4" if v < 1e-3 else f"{v:.3f}"
            ax.text(b.get_x() + b.get_width() / 2, v * 1.22, txt, ha="center", va="bottom", fontsize=7.8, color=COLORS[case], fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 95.0)
    ax.set_xticks(xf)
    ax.set_xticklabels([lbl for _, lbl in feat_keys])
    ax.set_ylabel("特征幅值 (m/s$^2$，对数刻度)")
    ax.set_title("(c) 故障敏感频域/包络指标（健康 → 裂纹 → 缺齿 跨量级单调区分）", fontsize=10.2, fontweight="bold", loc="left")
    ax.legend(loc="upper center", frameon=True, ncol=3, fontsize=8.5)

    # (d) RP2_A2 相对健康的变化倍数对比
    ax = axes[1, 1]
    ratio_items = [
        ("RMS_m_s2", "RMS"),
        ("Peak_m_s2", "Peak"),
        ("峭度_Kurtosis", "峭度"),
        ("峰值因子_CF", "峰值因子"),
        ("脉冲因子_IF", "脉冲因子"),
    ]
    xr = np.arange(len(ratio_items))
    r_crack = [float(rp2.loc["crack", k]) / float(rp2.loc["healthy", k]) for k, _ in ratio_items]
    r_miss = [float(rp2.loc["missing", k]) / float(rp2.loc["healthy", k]) for k, _ in ratio_items]
    b1 = ax.bar(xr - 0.17, r_crack, width=0.32, color=COLORS["crack"], alpha=0.9, label="齿根裂纹 / 健康")
    b2 = ax.bar(xr + 0.17, r_miss, width=0.32, color=COLORS["missing"], alpha=0.9, label="单齿缺失 / 健康")
    ax.axhline(1.0, color="#64748b", ls="--", lw=0.9)
    for b, v in zip(b1, r_crack):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}×", ha="center", va="bottom", fontsize=8, color=COLORS["crack"])
    for b, v in zip(b2, r_miss):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}×", ha="center", va="bottom", fontsize=8, color=COLORS["missing"], fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels([lbl for _, lbl in ratio_items])
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("相对健康倍数")
    ax.set_title("(d) 主力通道 RP2_A2 时域指标相对健康变化倍数", fontsize=10.2, fontweight="bold", loc="left")
    ax.legend(loc="upper right", frameon=True, ncol=2, fontsize=8.3)

    fig.suptitle("第二阶段 LPM 三工况诊断特征演化全景对比（健康 → 齿根裂纹 → 单齿缺失）", fontsize=12.5, fontweight="bold", y=0.985)
    out = OUT_DIR / "图4_三工况故障演化特征指标全景对比.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def load_bench_missing_30hz() -> tuple[np.ndarray, float]:
    cfg = json.loads((BENCH_MISSING_DIR / "采集配置.json").read_text(encoding="utf-8"))
    fs = float(cfg["actual_rate_hz"])
    ch_idx = int(cfg["channels"][0])
    sens = float(cfg["sensitivities_mV_per_g"][ch_idx])
    acc = _read_float32_wav(BENCH_MISSING_DIR / cfg["full_sample_wav"]) * (G_TO_MS2 / (sens / 1000.0))
    return acc - float(np.mean(acc)), fs


def plot_fig5_sim_vs_bench(data: dict, steady_mask: np.ndarray, trim_idx: tuple[int, int]) -> Path:
    # 读取实测健康（第一级_30Hz）与实测缺齿（中间轴_30Hz_缺齿），各取 10 s 稳态段做高精度频谱/包络
    _, bh_all, fs_bh, _ = load_health_case("第一级_30Hz", remove_dc=True)
    bm_all, fs_bm = load_bench_missing_30hz()
    bh = bh_all[int(2 * fs_bh) : int(12 * fs_bh)]
    bm = bm_all[int(2 * fs_bm) : int(12 * fs_bm)]

    # 实测实际电机转频略有滑差 (~29.77 Hz)，由 2fm1 峰值精确标定实测 f_mid
    fb_h, sb_h = single_sided_fft(bh, fs_bh)
    fb_m, sb_m = single_sided_fft(bm, fs_bm)
    m2 = (fb_m >= 1700.0) & (fb_m <= 1760.0)
    f_2fm_real = float(fb_m[m2][int(np.argmax(sb_m[m2]))])
    f_fm1_real = 0.5 * f_2fm_real
    f_mid_real = f_fm1_real / 95.0

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))
    plt.subplots_adjust(hspace=0.36, wspace=0.22)

    # (a) 左上：LPM 仿真归一化频谱 (0..3600 Hz)
    ax = axes[0, 0]
    for case, case_cn in (("missing", "LPM 单齿缺失"), ("healthy", "LPM 健康")):
        f, s = single_sided_fft(data[f"{case}_RP2_A2"][steady_mask], FS)
        m = f <= 3600.0
        s_norm = s[m] / max(float(np.max(s[m])), 1e-12)
        ax.plot(f[m], s_norm, color=COLORS[case], lw=1.05, alpha=0.88, label=case_cn)
    for k in (1, 2, 3, 4):
        ax.axvline(k * F_M1, color="#94a3b8", ls=":", lw=0.85, zorder=0)
        y_t = 0.88 if k <= 2 else 0.72
        ax.text(k * F_M1 - 30 if k == 4 else k * F_M1 + 25, y_t, f"{k}fm1", fontsize=8, color="#475569", ha="right" if k == 4 else "left")
    ax.set_xlim(0, 3600)
    ax.set_ylim(0, 1.16)
    ax.set_xlabel("频率 (Hz)")
    ax.set_ylabel("归一化幅值")
    ax.set_title("(a) LPM 仿真频谱（RP2_A2，2fm1 = 1740 Hz 主导）", fontsize=10.2, fontweight="bold", loc="left")
    ax.legend(loc="upper right", frameon=True, ncol=2, fontsize=8.3)

    # (b) 右上：试验台实测归一化频谱 (0..3600 Hz)
    ax = axes[0, 1]
    for f, s, col, lbl in (
        (fb_m, sb_m, COLORS["missing"], "实测单齿缺失（中间轴 30 Hz）"),
        (fb_h, sb_h, COLORS["healthy"], "实测健康（第一级 30 Hz）"),
    ):
        m = f <= 3600.0
        s_norm = s[m] / max(float(np.max(s[m])), 1e-12)
        ax.plot(f[m], s_norm, color=col, lw=0.95, alpha=0.82, label=lbl)
    for k in (1, 2, 3, 4):
        fk = k * f_fm1_real
        ax.axvline(fk, color="#94a3b8", ls=":", lw=0.85, zorder=0)
        ax.text(fk - 30 if k == 4 else fk + 25, 0.94 if k <= 2 else 0.94, f"{k}fm1", fontsize=8, color="#475569", ha="right" if k == 4 else "left")
    ax.set_xlim(0, 3600)
    ax.set_ylim(0, 1.22)
    ax.set_xlabel("频率 (Hz)")
    ax.set_ylabel("归一化幅值")
    ax.set_title(f"(b) 试验台实测频谱（滑差修正 1fm1 ≈ {f_fm1_real:.1f} Hz，2fm1 缺齿抬升 2.4×）", fontsize=10.2, fontweight="bold", loc="left")
    ax.legend(loc="upper right", frameon=True, ncol=1, fontsize=8.0)

    # (c) 左下：LPM 1400-2000 Hz 包络谱（围绕 2fm1 共振区）
    ax = axes[1, 0]
    for case, case_cn in (("missing", "单齿缺失"), ("crack", "齿根裂纹"), ("healthy", "健康")):
        _, ef, es = bandpass_envelope(data[f"{case}_RP2_A2"], FS, (1400.0, 2000.0), trim_idx)
        mf = (ef >= 1.0) & (ef <= 55.0)
        pk, snr = envelope_metrics(ef, es, F_MID)
        lbl = f"{case_cn} (SNR={snr:.0f}×)" if case != "healthy" else f"{case_cn} (≈0)"
        ax.plot(ef[mf], es[mf], color=COLORS[case], lw=1.2, alpha=0.9, label=lbl)
    for k in range(1, 6):
        ax.axvline(k * F_MID, color="#cbd5e1", ls=":", lw=0.9, zorder=0)
    ax.set_xlim(1, 55)
    ax.set_ylim(0, 6.2)
    ax.set_xlabel("调制频率 (Hz)")
    ax.set_ylabel("包络谱幅值 (m/s$^2$)")
    ax.set_title(f"(c) LPM 仿真 1400-2000 Hz 包络谱（理论 f_mid = {F_MID:.2f} Hz）", fontsize=10.2, fontweight="bold", loc="left")
    ax.legend(loc="upper center", frameon=True, ncol=3, fontsize=8.0, columnspacing=1.0, handlelength=1.6)

    # (d) 右下：试验台实测 1400-2000 Hz 包络谱
    ax = axes[1, 1]
    _, ef_bh, es_bh = bandpass_envelope(bh, fs_bh, (1400.0, 2000.0))
    _, ef_bm, es_bm = bandpass_envelope(bm, fs_bm, (1400.0, 2000.0))
    _, snr_bh = envelope_metrics(ef_bh, es_bh, f_mid_real)
    pk_bm, snr_bm = envelope_metrics(ef_bm, es_bm, f_mid_real)
    for ef, es, col, lbl in (
        (ef_bm, es_bm, COLORS["missing"], f"实测单齿缺失 (f_mid SNR={snr_bm:.1f}×)"),
        (ef_bh, es_bh, COLORS["healthy"], f"实测健康 (f_mid SNR={snr_bh:.1f}×)"),
    ):
        mf = (ef >= 1.0) & (ef <= 55.0)
        ax.plot(ef[mf], es[mf] * 1000.0, color=col, lw=1.15, alpha=0.9, label=lbl)
    for k in range(1, 6):
        ax.axvline(k * f_mid_real, color="#cbd5e1", ls=":", lw=0.9, zorder=0)
    ax.annotate(
        f"1f_mid ≈ {f_mid_real:.2f} Hz",
        xy=(f_mid_real, pk_bm * 1000.0),
        xytext=(f_mid_real + 3.0, pk_bm * 1000.0 + 0.65),
        fontsize=8.2,
        color=COLORS["missing"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["missing"], lw=1.0),
    )
    ax.set_xlim(1, 55)
    ax.set_ylim(0, 4.0)
    ax.set_xlabel("调制频率 (Hz)")
    ax.set_ylabel("包络谱幅值 (mm/s$^2$)")
    ax.set_title(f"(d) 试验台实测 1400-2000 Hz 包络谱（实测 f_mid ≈ {f_mid_real:.2f} Hz）", fontsize=10.2, fontweight="bold", loc="left")
    ax.legend(loc="upper right", frameon=True, fontsize=8.2)

    fig.suptitle("第二阶段 LPM 仿真与试验台 30 Hz 实测数据频域及包络调制虚实对照", fontsize=12.5, fontweight="bold", y=0.985)
    out = OUT_DIR / "图5_LPM仿真与试验台实测频域及包络虚实对照.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig6_stft_three_cases(data: dict) -> list[Path]:
    """
    按旧版五步报告步骤 5 规范（inferno 统一色标 + 上半 STFT 时频热力图 + 下半双频带瞬时幅值双轨曲线），
    绘制健康、50% 齿根裂纹、15 号单齿缺失三张独立上下联图及一张三列并排总览图。
    """
    t = data["t"]
    impacts = [float(ti) for ti in data["impact_times_s"] if 0.05 <= float(ti) <= 0.65]

    # 取 0.02..0.68 s 真实连续稳态段计算 STFT（boundary=None），再截取 0.05..0.65 s，彻底消除两端窗边界效应
    mpad = (t >= 0.02) & (t <= 0.68)
    t_pad = t[mpad]
    st_local = (t_pad >= 0.05) & (t_pad <= 0.65)

    nperseg, noverlap, nfft = 256, 240, 512
    db_span = 48.0

    stft_cache = {}
    max_db_all = -100.0
    max_2fm1_all = 0.0
    max_inter_all = 0.0

    for case, case_cn in CASES:
        x = data[f"{case}_RP2_A2"][mpad].copy()
        x -= float(np.mean(x[st_local]))
        f_s, ts, Zxx = stft(
            x, fs=FS, window="hann", nperseg=nperseg, noverlap=noverlap, nfft=nfft, boundary=None
        )
        ts = float(t_pad[0]) + ts
        mk = (ts >= 0.05) & (ts <= 0.65)
        ts = ts[mk]
        amp = np.abs(Zxx[:, mk]) * 2.0
        amp_db = 20.0 * np.log10(np.maximum(amp, 1e-6))

        m_4k5 = f_s <= 4500.0
        m_2fm1 = (f_s >= 2.0 * F_M1 - 100.0) & (f_s <= 2.0 * F_M1 + 100.0)
        m_inter = (f_s >= 2000.0) & (f_s <= 2500.0)
        band_2fm1_t = np.max(amp[m_2fm1], axis=0)
        band_inter_t = np.max(amp[m_inter], axis=0)

        max_db_all = max(max_db_all, float(np.max(amp_db[m_4k5])))
        max_2fm1_all = max(max_2fm1_all, float(np.max(band_2fm1_t)))
        max_inter_all = max(max_inter_all, float(np.max(band_inter_t)))
        stft_cache[case] = (f_s, ts, amp_db, m_4k5, band_2fm1_t, band_inter_t, case_cn)

    vmax = float(math.ceil((max_db_all + 0.8) * 2.0) / 2.0)   # 36.5 dB
    vmin = vmax - db_span                                      # -11.5 dB
    ylim_2fm1 = 90.0                                           # 留出右上角双行图例净空，零遮挡
    ylim_inter = 12.0

    case_meta = {
        "healthy": (
            "图6a_STFT时频与双频带演化_健康.png",
            "LPM 健康基准主力通道 RP2_A2（大齿轮切向）STFT 时频图（0 ~ 4500 Hz，稳态 5 周期，三工况统一色标）",
            "2fm1 啮合载波带 (1740±100 Hz) 瞬时峰值 [左轴：稳定于 34.0 m/s$^2$]",
            "2000~2500 Hz 瞬态冲击带峰值 [右轴：平稳基线 ~0.05 m/s$^2$]",
            "仿真时间 (s)（健康稳态下紫线笔直稳定在 ~34 m/s$^2$，红线平贴底噪无周期冲击尖峰）",
        ),
        "crack": (
            "图6b_STFT时频与双频带演化_齿根裂纹.png",
            "LPM 50% 齿根裂纹主力通道 RP2_A2（大齿轮切向）STFT 时频图（0 ~ 4500 Hz，稳态 5 周期，三工况统一色标）",
            "2fm1 啮合载波带 (1740±100 Hz) 瞬时峰值 [左轴：局部微扰动 34.5 m/s$^2$]",
            f"2000~2500 Hz 瞬态冲击带峰值 [右轴：{len(impacts)} 次周期微脉冲峰 0.53 m/s$^2$，健康 10×]",
            "仿真时间 (s)（早期裂纹在统一量程下可见 5 次周期微脉冲峰 0.53 m/s$^2$，约为健康基线的 10 倍）",
        ),
        "missing": (
            "图6c_STFT时频与双频带演化_单齿缺失.png",
            f"LPM 15 号单齿缺失主力通道 RP2_A2（大齿轮切向）STFT 时频图（0 ~ 4500 Hz，{len(impacts)} 条宽频冲击亮带）",
            "2fm1 啮合载波带 (1740±100 Hz) 瞬时峰值 [左轴：脱啮与重啮合瞬间扰动至 59.7 m/s$^2$]",
            f"2000~2500 Hz 瞬态冲击带峰值 [右轴：{len(impacts)} 次碰撞尖峰 7.83 m/s$^2$ 突出]",
            "仿真时间 (s)（双轨联动印证：脱啮与重啮合扰动 2fm1 载波，同时激发 2000~2500 Hz 周期强冲击尖峰）",
        ),
    }

    out_paths: list[Path] = []

    # 1) 三张独立上下双联图（严格对齐旧版 LPM步骤5_*_图2 版式与比例）
    for case, _ in CASES:
        f_s, ts, amp_db, m_4k5, b_2fm1, b_inter, _ = stft_cache[case]
        fname, top_title, lbl_left, lbl_right, bot_xlabel = case_meta[case]

        fig = plt.figure(figsize=(12.4, 7.4))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.024], height_ratios=[2.1, 1.05], wspace=0.02, hspace=0.15)
        ax0 = fig.add_subplot(gs[0, 0])
        cax = fig.add_subplot(gs[0, 1])
        ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)

        for sp in ax0.spines.values():
            sp.set_visible(True)
        ax0.grid(False)

        pcm = ax0.pcolormesh(ts, f_s[m_4k5], amp_db[m_4k5], shading="gouraud", cmap="inferno", vmin=vmin, vmax=vmax)
        cbar = fig.colorbar(pcm, cax=cax)
        cbar.set_label("幅值 (dB)", fontsize=9.2)

        ax0.axhspan(2000.0, 2500.0, color="#38bdf8", alpha=0.14)
        ax0.text(0.060, 2235, "优选冲击监测带 (2000~2500 Hz)", color="#bae6fd", fontsize=8.6, va="center")
        for k in range(1, 6):
            ax0.axhline(k * F_M1, color="white", linestyle=":", linewidth=0.85, alpha=0.60)
            ax0.text(0.643, k * F_M1 + 58, f"{k}fm1 = {int(k * F_M1)} Hz", color="white", fontsize=8.3, ha="right")

        if case in ("crack", "missing"):
            ls_imp = "-." if case == "missing" else ":"
            alp_imp = 0.65 if case == "missing" else 0.45
            tag_imp = "冲击" if case == "missing" else "微冲击"
            for idx_i, tc in enumerate(impacts):
                ax0.axvline(tc, color="#fde047", linestyle=ls_imp, linewidth=0.9, alpha=alp_imp)
                ax0.text(tc + 0.004, 4180, f"{tag_imp}#{idx_i + 1}", color="#fef08a", fontsize=8.0, fontweight="bold")

        ax0.set_ylabel("频率 (Hz)", fontsize=9.8)
        ax0.set_ylim(0, 4500)
        ax0.set_yticks(np.arange(0, 4501, 500))
        ax0.tick_params(labelbottom=False)
        ax0.set_title(top_title, fontsize=11.0, fontweight="bold")

        ax1.plot(ts, b_2fm1, color="#9467bd", linewidth=1.55, label=lbl_left)
        ax1.set_ylim(0, ylim_2fm1)
        ax1.set_ylabel("2fm1 幅值 (m/s$^2$)", fontsize=9.5, color="#6b21a8")

        ax1_r = ax1.twinx()
        ax1_r.spines["top"].set_visible(False)
        ax1_r.grid(False)
        ax1_r.plot(ts, b_inter, color="#dc2626", linewidth=1.40, label=lbl_right)
        ax1_r.set_ylim(0, ylim_inter)
        ax1_r.set_ylabel("冲击带幅值 (m/s$^2$)", fontsize=9.5, color="#b91c1c")

        l1, lb1 = ax1.get_legend_handles_labels()
        l2, lb2 = ax1_r.get_legend_handles_labels()
        ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", frameon=True, fontsize=8.4)
        ax1.set_xlabel(bot_xlabel, fontsize=9.6)
        ax1.set_xlim(0.05, 0.65)
        ax1.set_xticks(np.arange(0.05, 0.651, 0.05))

        out_p = OUT_DIR / fname
        fig.savefig(out_p, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_p)

    # 2) 三工况并排总览图（上排 STFT 热力图 + 下排双频带瞬时幅值演化，统一色标与纵轴）
    fig = plt.figure(figsize=(15.6, 7.2))
    gs = fig.add_gridspec(
        2, 4, width_ratios=[1.0, 1.0, 1.0, 0.035], height_ratios=[2.05, 1.08], wspace=0.20, hspace=0.16
    )
    col_titles = {
        "healthy": "(a) 健康基准：仅见平稳的水平啮合倍频亮带",
        "crack": "(b) 50% 齿根裂纹：高频带检出周期微脉冲 (0.53 m/s$^2$)",
        "missing": "(c) 单齿缺失：每转一圈触发宽频竖向冲击条纹 (7.83 m/s$^2$)",
    }
    pcm_ref = None
    for col_idx, (case, _) in enumerate(CASES):
        f_s, ts, amp_db, m_4k5, b_2fm1, b_inter, _ = stft_cache[case]
        ax0 = fig.add_subplot(gs[0, col_idx])
        ax1 = fig.add_subplot(gs[1, col_idx], sharex=ax0)

        for sp in ax0.spines.values():
            sp.set_visible(True)
        ax0.grid(False)
        pcm_ref = ax0.pcolormesh(
            ts, f_s[m_4k5], amp_db[m_4k5], shading="gouraud", cmap="inferno", vmin=vmin, vmax=vmax
        )
        ax0.axhspan(2000.0, 2500.0, color="#38bdf8", alpha=0.16)
        if col_idx == 0:
            ax0.text(0.062, 2245, "2000~2500 Hz 冲击监测带（避开水平啮合载波）", color="#bae6fd", fontsize=7.9, va="center")
        for k in range(1, 6):
            ax0.axhline(k * F_M1, color="white", linestyle=":", linewidth=0.75, alpha=0.55)
            if col_idx == 0:
                tag_k = f"{k}倍啮合频 ({int(k * F_M1)} Hz)" if k <= 2 else f"{k}倍啮合频"
                ax0.text(0.642, k * F_M1 + 65, tag_k, color="white", fontsize=7.6, ha="right")
        if case in ("crack", "missing"):
            for idx_i, tc in enumerate(impacts):
                ax0.axvline(
                    tc,
                    color="#fde047",
                    linestyle="-." if case == "missing" else ":",
                    linewidth=0.85,
                    alpha=0.62 if case == "missing" else 0.42,
                )
                if case == "missing":
                    ax0.text(tc + 0.004, 4160, f"第{idx_i + 1}转", color="#fef08a", fontsize=7.5, fontweight="bold")
        ax0.set_ylim(0, 4500)
        ax0.set_yticks(np.arange(0, 4501, 500))
        if col_idx == 0:
            ax0.set_ylabel("频率 (Hz)", fontsize=9.5)
        ax0.tick_params(labelbottom=False, labelsize=8.6)
        ax0.set_title(col_titles[case], fontsize=9.9, fontweight="bold", loc="left")

        ax1.plot(ts, b_2fm1, color="#9467bd", linewidth=1.4, label="二倍啮合载波带 (1740±100 Hz，左轴)")
        ax1.set_ylim(0, ylim_2fm1)
        if col_idx == 0:
            ax1.set_ylabel("二倍啮合带幅值 (m/s$^2$)", fontsize=8.8, color="#6b21a8")
        ax1.tick_params(labelsize=8.5)

        ax1_r = ax1.twinx()
        ax1_r.spines["top"].set_visible(False)
        ax1_r.grid(False)
        ax1_r.plot(ts, b_inter, color="#dc2626", linewidth=1.35, label="高频纯冲击监测带 (2000~2500 Hz，右轴)")
        ax1_r.set_ylim(0, ylim_inter)
        if col_idx == 2:
            ax1_r.set_ylabel("高频冲击带幅值 (m/s$^2$)", fontsize=8.8, color="#b91c1c")
        ax1_r.tick_params(labelsize=8.5)

        if col_idx == 0:
            l1, lb1 = ax1.get_legend_handles_labels()
            l2, lb2 = ax1_r.get_legend_handles_labels()
            ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", frameon=True, fontsize=7.6)
        ax1.set_xlim(0.05, 0.65)
        ax1.set_xticks(np.arange(0.05, 0.651, 0.10))
        ax1.set_xlabel("仿真时间 (s)（故障齿每 0.109 s 啮合一次）", fontsize=8.9)

    cax = fig.add_subplot(gs[0, 3])
    cbar = fig.colorbar(pcm_ref, cax=cax)
    cbar.set_label("幅值 (dB)", fontsize=9.2)

    fig.suptitle(
        f"从动大齿轮竖向振动加速度短时傅里叶（STFT）时频谱与双频带瞬时幅值演化（统一色标 {vmin:.1f} ~ {vmax:.1f} dB）",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    overview_p = OUT_DIR / "图6_三工况STFT时频与双频带演化对比.png"
    fig.savefig(overview_p, bbox_inches="tight")
    plt.close(fig)
    out_paths.append(overview_p)

    return out_paths


def main() -> None:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    npz = np.load(NPZ_PATH)
    data = {k: npz[k] for k in npz.files}
    t = data["t"]
    steady_mask = (t >= TRIM_START_S) & (t <= TRIM_END_S)
    idx = np.flatnonzero(steady_mask)
    trim_idx = (int(idx[0]), int(idx[-1]) + 1)

    df = compute_metrics_table(data, steady_mask, trim_idx)
    csv_out = OUT_DIR / "表1_三工况四通道振动特征对比总表.csv"
    df.to_csv(csv_out, index=False, encoding="utf-8-sig")
    print(f"已生成特征总表: {csv_out.relative_to(PROJECT_ROOT)}")

    print("\n=== 主力通道 RP2_A2 三工况核心特征摘要 ===")
    rp2 = df[df["通道"] == "RP2_A2"][
        [
            "工况",
            "RMS_m_s2",
            "Peak_m_s2",
            "峭度_Kurtosis",
            "峰值因子_CF",
            "2fm1一阶边频均值",
            "包络2000_2500_fmid幅值",
            "包络2000_2500_SNR",
        ]
    ]
    print(rp2.to_string(index=False))

    figs = [
        plot_fig1_time_and_force(data),
        plot_fig2_fft_and_sidebands(data, steady_mask),
        plot_fig3_envelope(data, trim_idx),
        plot_fig4_feature_evolution(df),
        plot_fig5_sim_vs_bench(data, steady_mask, trim_idx),
        *plot_fig6_stft_three_cases(data),
    ]
    print(f"\n已生成 {len(figs)} 张正式对比图：")
    for p in figs:
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
