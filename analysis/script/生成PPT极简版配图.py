# -*- coding: utf-8 -*-
"""
生成组会汇报专用【极简清爽版】配图集（保存至 analysis/result/ppt_graphs/）：
  - 彻底移除 < 0.05 s 未稳定启动段，保留真实仿真时间刻度 0.05 ~ 0.648 s（完整 5 个缺齿周期）
  - 放大字号与线宽、去掉冗余长括号说明，统一蓝（健康）红（缺齿）直觉视觉对比
  - 兼顾主力通道 RP2_A2 极简主图与四通道监测全景对比
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert, stft

sys.path.insert(0, str(Path(__file__).resolve().parent))

from 数据读取模块 import (
    RESULT_GRAPH_DIR,
    SIM_FS_TARGET,
    SIM_HEALTHY_DATA_DIR,
    SIM_IMPACT_CENTERS,
    SIM_MISSING_DATA_DIR,
    SIM_TRIM_END_S,
    SIM_TRIM_START_S,
    configure_plot_style,
    load_contact_force_csv,
    load_simulation_csv,
    load_simulation_steady_uniform,
)

configure_plot_style(plt, dpi=220)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["SimSun", "NSimSun", "Songti SC"]
plt.rcParams["mathtext.fontset"] = "stix"

OUT_DIR = RESULT_GRAPH_DIR.parent / "ppt_graphs"
HEALTHY_CSV = "sim_healthy_30Hz_12800Hz_v2.csv"
MISSING_CSV = "sim_missing_30Hz_12800Hz_v2.csv"
FM1 = 870.0
F_MID = 30.0 * 29.0 / 95.0

C_H = "#2563EB"
C_M = "#DC2626"


def _style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.22, linewidth=0.7)
    ax.tick_params(labelsize=11)


def fig1_steady_wave_and_metrics() -> None:
    """极简图 1：RP2_A2 5 周期稳态波形（无启动段）+ 四通道无量纲敏感倍数。"""
    th, ah, _, _ = load_simulation_csv(HEALTHY_CSV, "RP2_A2", SIM_TRIM_START_S, SIM_TRIM_END_S)
    tm, am, _, _ = load_simulation_csv(MISSING_CSV, "RP2_A2", SIM_TRIM_START_S, SIM_TRIM_END_S)
    s2_h = pd.read_csv(SIM_HEALTHY_DATA_DIR / "仿真步骤2_健康时域特征表.csv").set_index("通道")
    s2_m = pd.read_csv(SIM_MISSING_DATA_DIR / "仿真步骤2_缺齿时域特征表.csv").set_index("通道")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.8), gridspec_kw={"width_ratios": [1.45, 1.0]})

    ax1.plot(th, ah, color=C_H, linewidth=0.9, alpha=0.75, label="健康基准")
    ax1.plot(tm, am, color=C_M, linewidth=1.0, alpha=0.92, label="缺齿故障 (5 周期冲击)")
    for i, tc in enumerate(SIM_IMPACT_CENTERS):
        ax1.axvline(tc, color="#D97706", linestyle=":", linewidth=1.0, alpha=0.75)
        ax1.text(tc + 0.005, 255, f"#{i+1}", color="#B45309", fontsize=10, fontweight="bold")
    ax1.set_xlim(SIM_TRIM_START_S, SIM_TRIM_END_S)
    ax1.set_xticks(np.arange(0.05, 0.651, 0.10))
    ax1.set_ylim(-290, 290)
    ax1.set_xlabel("时间 (s)", fontsize=12)
    ax1.set_ylabel(r"RP2_A2 加速度 ($\mathrm{m/s^2}$)", fontsize=12)
    ax1.set_title("稳态时域波形（5 个缺齿周期，ΔT = 0.1092 s）", fontsize=13, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=10.5, frameon=False)
    _style_ax(ax1)

    chs = ["RP1_A1", "RP1_A2", "RP2_A1", "RP2_A2"]
    x = np.arange(len(chs))
    w = 0.25
    r_rms = [float(s2_m.loc[c, "有效值RMS_m_s2"] / s2_h.loc[c, "有效值RMS_m_s2"]) for c in chs]
    r_cf = [float(s2_m.loc[c, "峰值因子"] / s2_h.loc[c, "峰值因子"]) for c in chs]
    r_ku = [float(s2_m.loc[c, "峭度"] / s2_h.loc[c, "峭度"]) for c in chs]

    for off, vals, col, lbl in [
        (-w, r_rms, "#64748B", "RMS"),
        (0.0, r_cf, "#F59E0B", "峰值因子"),
        (w, r_ku, C_M, "峭度"),
    ]:
        bars = ax2.bar(x + off, vals, w, color=col, label=lbl)
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.06, f"{h:.2f}×", ha="center", va="bottom", fontsize=8.8)
    ax2.axhline(1.0, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["RP1_X", "RP1_Y", "RP2_X", "RP2_Y"], fontsize=11)
    ax2.set_ylabel("缺齿 / 健康倍数", fontsize=12)
    ax2.set_title("四通道时域指标敏感度对比", fontsize=13, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=10, frameon=False)
    _style_ax(ax2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "PPT_01_稳态波形与四通道时域指标.png", bbox_inches="tight")
    plt.close(fig)


def fig2_local_contact_vs_vibration() -> None:
    """极简图 2：局部单齿接触力（#14~#16）vs RP2_A2 振动加速度同轴对照。"""
    df_h = load_contact_force_csv("healthy", SIM_TRIM_START_S, SIM_TRIM_END_S)
    df_m = load_contact_force_csv("missing", SIM_TRIM_START_S, SIM_TRIM_END_S)
    th, ah, _, _ = load_simulation_csv(HEALTHY_CSV, "RP2_A2", SIM_TRIM_START_S, SIM_TRIM_END_S)
    tm, am, _, _ = load_simulation_csv(MISSING_CSV, "RP2_A2", SIM_TRIM_START_S, SIM_TRIM_END_S)

    m_loc = (tm >= SIM_IMPACT_CENTERS[2] - 0.015) & (tm <= SIM_IMPACT_CENTERS[2] + 0.015)
    t0 = float(tm[m_loc][int(np.argmax(np.abs(am[m_loc])))])
    tl, tr = t0 - 0.0055, t0 + 0.0085

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]})

    mm = (df_m["Time_s"] >= tl) & (df_m["Time_s"] <= tr)
    mh = (df_h["Time_s"] >= tl) & (df_h["Time_s"] <= tr)
    t_cf = df_m.loc[mm, "Time_s"].to_numpy()
    cf_all = df_m.loc[mm, "TEETH_CFNM_N"].to_numpy()

    ax1.plot(df_h.loc[mh, "Time_s"], df_h.loc[mh, "TEETH_CFNM_N"], color=C_H, linewidth=1.3, alpha=0.55, linestyle="--", label="健康总接触力")
    ax1.plot(t_cf, cf_all, color="#0F172A", linewidth=1.8, label="缺齿总接触力")
    for ti, col in [(14, "#0284C7"), (16, "#EA580C"), (17, "#9333EA")]:
        cname = f"T{ti}_CFNM_N"
        if cname in df_m.columns:
            ax1.plot(t_cf, df_m.loc[mm, cname], color=col, linewidth=1.7, alpha=0.9, label=f"#{ti} 单齿")
    t_cf_pk = float(t_cf[int(np.argmax(cf_all))])
    ax1.axvspan(t_cf_pk - 0.0012, t_cf_pk + 0.0004, color="#FEF08A", alpha=0.55, zorder=0, label="#15 脱啮与 #16 碰撞区")
    ax1.set_ylabel("法向接触力 (N)", fontsize=12)
    ax1.set_title("单齿接触力变化（#14 卸载 → #15 归零脱啮 → #16 碰撞尖峰）", fontsize=13, fontweight="bold")
    ax1.legend(loc="upper right", ncol=3, fontsize=9.8, frameon=False)
    _style_ax(ax1)

    mh_a = (th >= tl) & (th <= tr)
    mm_a = (tm >= tl) & (tm <= tr)
    ax2.plot(th[mh_a], ah[mh_a], color=C_H, linewidth=1.3, alpha=0.72, label="健康 RP2_A2")
    ax2.plot(tm[mm_a], am[mm_a], color=C_M, linewidth=1.7, label="缺齿 RP2_A2")
    ax2.set_xlim(tl, tr)
    ax2.set_xlabel("时间 (s)", fontsize=12)
    ax2.set_ylabel(r"RP2_A2 加速度 ($\mathrm{m/s^2}$)", fontsize=12)
    ax2.set_title("同时间轴振动响应对照（接触力尖峰同步触发剧烈冲击）", fontsize=13, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=10.5, frameon=False)
    _style_ax(ax2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "PPT_02_局部单齿接触力与振动对照.png", bbox_inches="tight")
    plt.close(fig)


def fig3_spectrum_and_sideband() -> None:
    """极简图 3：RP2_A2 全频谱 + 2fm1 边频带同轴放大。"""
    nfft = 32768
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.6))
    for fn, col, lbl, lw in [(HEALTHY_CSV, C_H, "健康基准", 1.2), (MISSING_CSV, C_M, "缺齿故障", 1.35)]:
        _, x = load_simulation_steady_uniform(fn, "RP2_A2")
        win = np.hanning(len(x))
        amp = np.abs(np.fft.rfft(x * win, n=nfft)) * (2.0 / np.sum(win))
        freqs = np.fft.rfftfreq(nfft, 1.0 / SIM_FS_TARGET)
        ax1.plot(freqs, amp, color=col, linewidth=lw, alpha=0.88, label=lbl)
        m = (freqs >= 1690.0) & (freqs <= 1790.0)
        ax2.plot(freqs[m], amp[m], color=col, linewidth=lw + 0.1, alpha=0.9, label=lbl)

    for k in range(1, 6):
        ax1.axvline(k * FM1, color="#94A3B8", linestyle=":", linewidth=0.9)
    ax1.annotate(
        "动态耦合共振带\n(~1676 Hz)",
        xy=(1676, 7.1),
        xytext=(1080, 26.0),
        fontsize=10.5,
        color=C_M,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_M, lw=1.1),
    )
    ax1.set_xlim(0, 5000)
    ax1.set_xlabel("频率 (Hz)", fontsize=12)
    ax1.set_ylabel(r"幅值 ($\mathrm{m/s^2}$)", fontsize=12)
    ax1.set_title("RP2_A2 频谱（二阶啮合 1740 Hz 近共振主峰）", fontsize=13, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=10.5, frameon=False)
    _style_ax(ax1)

    for k in (-4, -3, -2, -1, 1, 2, 3, 4):
        ax2.axvline(1740.0 + k * F_MID, color="#94A3B8", linestyle=":", linewidth=0.9)
    ax2.text(1693.0, 15.2, "下边频踩中左侧共振带\n幅值左高右低（频率无偏移）", fontsize=10.2, color=C_M, fontweight="bold")
    ax2.set_xlim(1690, 1790)
    ax2.set_ylim(0, 22)
    ax2.set_xlabel("频率 (Hz)（虚线 = 1740 ± k×9.16 Hz）", fontsize=12)
    ax2.set_ylabel(r"幅值 ($\mathrm{m/s^2}$)", fontsize=12)
    ax2.set_title("二阶啮合频率两侧调制边频带放大", fontsize=13, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=10.5, frameon=False)
    _style_ax(ax2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "PPT_03_频谱与2fm1边频带对比.png", bbox_inches="tight")
    plt.close(fig)


def fig4_envelope_and_stft_mechanism() -> None:
    """极简图 4：包络谱同轴对比 + 步骤五图二载波凹陷/冲击带突出联动（纯稳态 5 周期）。"""
    nyq = 0.5 * SIM_FS_TARGET
    b, a = butter(4, [2000.0 / nyq, 2500.0 / nyq], btype="bandpass")
    nfft = 32768

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.8))

    # 左：0~60 Hz 包络谱
    for fn, col, lbl in [(HEALTHY_CSV, C_H, "健康基准"), (MISSING_CSV, C_M, "缺齿故障")]:
        tr, ar, _, _ = load_simulation_csv(fn, "RP2_A2", 0.0, None)
        tp = np.arange(0.032, min(0.6495, float(tr[-1])), 1.0 / SIM_FS_TARGET)
        xp = np.interp(tp, tr, ar)
        st = (tp >= SIM_TRIM_START_S) & (tp <= SIM_TRIM_END_S - 0.003)
        xp -= float(np.mean(xp[st]))
        xf = filtfilt(b, a, xp)[st]
        env = np.abs(hilbert(xf))
        env0 = env - float(np.mean(env))
        win = np.hanning(len(env0))
        ea = np.abs(np.fft.rfft(env0 * win, n=nfft)) * (2.0 / np.sum(win))
        ef = np.fft.rfftfreq(nfft, 1.0 / SIM_FS_TARGET)
        m60 = ef <= 60.0
        ax1.plot(ef[m60], ea[m60], color=col, linewidth=1.5, label=lbl)
    for k in range(1, 7):
        ax1.axvline(k * F_MID, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax1.set_xlim(0, 60)
    ax1.set_xlabel("包络频率 (Hz)", fontsize=12)
    ax1.set_ylabel(r"包络幅值 ($\mathrm{m/s^2}$)", fontsize=12)
    ax1.set_title("2000~2500 Hz 优选带包络谱（1x~6x f_mid）", fontsize=13, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=10.5, frameon=False)
    _style_ax(ax1)

    # 右：STFT 双轨演化（2fm1 载波凹陷 vs 2000~2500 Hz 冲击带突出）
    pad_s = 0.030
    tr, ar, _, _ = load_simulation_csv(MISSING_CSV, "RP2_A2", 0.0, None)
    tu = np.arange(pad_s, min(SIM_TRIM_END_S + 0.0015, float(tr[-1])), 1.0 / SIM_FS_TARGET)
    xu = np.interp(tu, tr, ar)
    xu -= float(np.mean(xu[tu >= SIM_TRIM_START_S]))
    f_s, t_s, Z = stft(xu, fs=SIM_FS_TARGET, window="hann", nperseg=256, noverlap=240, nfft=512, boundary="zeros")
    t_s = pad_s + t_s
    mk = (t_s >= SIM_TRIM_START_S) & (t_s <= 0.638)
    t_s, amp_s = t_s[mk], np.abs(Z[:, mk]) * 2.0

    b_2fm1 = np.max(amp_s[(f_s >= 1640) & (f_s <= 1840)], axis=0)
    b_imp = np.max(amp_s[(f_s >= 2000) & (f_s <= 2500)], axis=0)

    l1 = ax2.plot(t_s, b_2fm1, color="#7C3AED", linewidth=1.7, label="2fm1 啮合载波带 [左轴：脱啮凹陷]")
    ax2.set_ylim(0, 105)
    ax2.set_xlim(SIM_TRIM_START_S, 0.638)
    ax2.set_xticks(np.arange(0.05, 0.641, 0.10))
    ax2.set_xlabel("时间 (s)", fontsize=12)
    ax2.set_ylabel(r"$2f_{m1}$ 载波幅值 ($\mathrm{m/s^2}$)", fontsize=12, color="#6D28D9")
    ax2.set_title("STFT 双轨演化：载波凹陷 vs 宽频冲击突出", fontsize=13, fontweight="bold")
    _style_ax(ax2)

    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(t_s, b_imp, color=C_M, linewidth=1.6, label="2000~2500 Hz 冲击带 [右轴：碰撞突出]")
    ax2_r.set_ylim(0, 10.5)
    ax2_r.set_ylabel(r"冲击带幅值 ($\mathrm{m/s^2}$)", fontsize=12, color="#B91C1C")
    ax2_r.spines["top"].set_visible(False)
    ax2.legend(l1 + l2, [x.get_label() for x in (l1 + l2)], loc="upper right", fontsize=9.6, frameon=False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "PPT_04_包络谱与STFT载波凹陷机理.png", bbox_inches="tight")
    plt.close(fig)


def fig4_envelope_dedicated() -> None:
    """极简图 4（P6 专用）：2000~2500 Hz 优选带包络时域脉冲串（5 周期）+ 0~60 Hz 包络谱同轴对比。"""
    nyq = 0.5 * SIM_FS_TARGET
    b, a = butter(4, [2000.0 / nyq, 2500.0 / nyq], btype="bandpass")
    nfft = 32768

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.7))

    # 左：缺齿 RP2_A2 滤波包络线（清晰呈现 5 次针状脉冲）
    for fn, col, lbl, lw, alp in [
        (HEALTHY_CSV, C_H, "健康基准包络", 1.2, 0.75),
        (MISSING_CSV, C_M, "缺齿故障包络 (5 次周期尖峰)", 1.5, 0.95),
    ]:
        tr, ar, _, _ = load_simulation_csv(fn, "RP2_A2", 0.0, None)
        tp = np.arange(0.032, min(0.6495, float(tr[-1])), 1.0 / SIM_FS_TARGET)
        xp = np.interp(tp, tr, ar)
        st = (tp >= SIM_TRIM_START_S) & (tp <= SIM_TRIM_END_S - 0.003)
        xp -= float(np.mean(xp[st]))
        xf = filtfilt(b, a, xp)[st]
        t_st = tp[st]
        env = np.abs(hilbert(xf))
        ax1.plot(t_st, env, color=col, linewidth=lw, alpha=alp, label=lbl)

        env0 = env - float(np.mean(env))
        win = np.hanning(len(env0))
        ea = np.abs(np.fft.rfft(env0 * win, n=nfft)) * (2.0 / np.sum(win))
        ef = np.fft.rfftfreq(nfft, 1.0 / SIM_FS_TARGET)
        m60 = ef <= 60.0
        ax2.plot(ef[m60], ea[m60], color=col, linewidth=lw + 0.1, label=lbl.replace("包络 (5 次周期尖峰)", "").replace("包络", ""))

    for i, tc in enumerate(SIM_IMPACT_CENTERS):
        ax1.axvline(tc, color="#D97706", linestyle=":", linewidth=0.95, alpha=0.7)
        ax1.text(tc + 0.005, 25.0, f"#{i+1}", color="#B45309", fontsize=9.8, fontweight="bold")
    ax1.set_xlim(SIM_TRIM_START_S, SIM_TRIM_END_S - 0.003)
    ax1.set_xticks(np.arange(0.05, 0.651, 0.10))
    ax1.set_ylim(0, 35)
    ax1.set_xlabel("时间 (s)", fontsize=12)
    ax1.set_ylabel(r"包络幅值 ($\mathrm{m/s^2}$)", fontsize=12)
    ax1.set_title("2000~2500 Hz 优选带包络波形（滤波峭度 51.9）", fontsize=13, fontweight="bold")
    ax1.legend(loc="upper center", ncol=2, fontsize=10, frameon=False)
    _style_ax(ax1)

    for k in range(1, 7):
        ax2.axvline(k * F_MID, color="#94A3B8", linestyle="--", linewidth=0.9)
        ax2.text(k * F_MID + 0.4, 1.05, f"{k}x", color="#475569", fontsize=9.5, fontweight="bold")
    ax2.set_xlim(0, 60)
    ax2.set_ylim(0, 1.32)
    ax2.set_xlabel("包络频率 (Hz)", fontsize=12)
    ax2.set_ylabel(r"包络谱幅值 ($\mathrm{m/s^2}$)", fontsize=12)
    ax2.set_title("0~60 Hz 包络谱（9.16 Hz SNR：1.67 → 18.07）", fontsize=13, fontweight="bold")
    ax2.legend(loc="upper center", ncol=2, fontsize=10.5, frameon=False)
    _style_ax(ax2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "PPT_04_优选带包络滤波与包络谱.png", bbox_inches="tight")
    plt.close(fig)


def fig5_stft_dedicated() -> None:
    """极简图 5（P7 专用）：缺齿 RP2_A2 稳态 STFT 时频图 + 2fm1 载波凹陷 / 冲击带突出双轨联动。"""
    pad_s = 0.030
    tr, ar, _, _ = load_simulation_csv(MISSING_CSV, "RP2_A2", 0.0, None)
    tu = np.arange(pad_s, min(SIM_TRIM_END_S + 0.0015, float(tr[-1])), 1.0 / SIM_FS_TARGET)
    xu = np.interp(tu, tr, ar)
    xu -= float(np.mean(xu[tu >= SIM_TRIM_START_S]))
    f_s, t_s, Z = stft(xu, fs=SIM_FS_TARGET, window="hann", nperseg=256, noverlap=240, nfft=512, boundary="zeros")
    t_s = pad_s + t_s
    mk = (t_s >= SIM_TRIM_START_S) & (t_s <= 0.638)
    t_s = t_s[mk]
    amp_s = np.abs(Z[:, mk]) * 2.0
    amp_db = 20.0 * np.log10(np.maximum(amp_s, 1e-6))

    b_2fm1 = np.max(amp_s[(f_s >= 1640) & (f_s <= 1840)], axis=0)
    b_imp = np.max(amp_s[(f_s >= 2000) & (f_s <= 2500)], axis=0)

    fig = plt.figure(figsize=(8.6, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.03], height_ratios=[1.45, 1.0], wspace=0.03, hspace=0.14)
    ax0 = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)

    m45 = f_s <= 4500.0
    pcm = ax0.pcolormesh(t_s, f_s[m45], amp_db[m45], shading="gouraud", cmap="inferno", vmin=-9.5, vmax=38.5)
    cbar = fig.colorbar(pcm, cax=cax)
    cbar.set_label("幅值 (dB)", fontsize=10)
    ax0.axhspan(2000.0, 2500.0, color="#38BDF8", alpha=0.18)
    ax0.text(0.06, 2240, "冲击带 2000~2500 Hz", color="#E0F2FE", fontsize=9.5, fontweight="bold", va="center")
    for k in (1, 2, 3, 4):
        ax0.axhline(k * FM1, color="white", linestyle=":", linewidth=0.8, alpha=0.55)
        ax0.text(0.633, k * FM1 + 70, f"{k}fm1", color="white", fontsize=8.8, ha="right")
    ax0.set_ylim(0, 4500)
    ax0.set_ylabel("频率 (Hz)", fontsize=11.5)
    ax0.tick_params(labelbottom=False, labelsize=10.5)
    ax0.set_title("缺齿 RP2_A2 稳态 STFT 时频图（5 条宽频竖向冲击亮条）", fontsize=12.2, fontweight="bold")

    l1 = ax1.plot(t_s, b_2fm1, color="#7C3AED", linewidth=1.7, label="二阶啮合载波带 [左轴：凹陷，谷底滞后 ~5 ms]")
    ax1.set_ylim(0, 105)
    ax1.set_xlim(SIM_TRIM_START_S, 0.638)
    ax1.set_xticks(np.arange(0.05, 0.641, 0.10))
    ax1.set_xlabel("时间 (s)", fontsize=11.5)
    ax1.set_ylabel(r"载波幅值 ($\mathrm{m/s^2}$)", fontsize=11, color="#6D28D9")
    _style_ax(ax1)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(t_s, b_imp, color=C_M, linewidth=1.6, label="2000~2500 Hz 冲击带 [右轴：碰撞突出]")
    ax1_r.set_ylim(0, 10.5)
    ax1_r.set_ylabel(r"冲击带幅值 ($\mathrm{m/s^2}$)", fontsize=11, color="#B91C1C")
    ax1_r.spines["top"].set_visible(False)
    ax1_r.tick_params(labelsize=10.5)
    ax1.legend(l1 + l2, [x.get_label() for x in (l1 + l2)], loc="upper right", fontsize=9.2, frameon=False)

    fig.savefig(OUT_DIR / "PPT_05_STFT时频与载波凹陷双轨图.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig1_steady_wave_and_metrics()
    fig2_local_contact_vs_vibration()
    fig3_spectrum_and_sideband()
    fig4_envelope_and_stft_mechanism()
    fig4_envelope_dedicated()
    fig5_stft_dedicated()
    print("已生成全部极简 PPT 配图至:", OUT_DIR)


if __name__ == "__main__":
    main()
