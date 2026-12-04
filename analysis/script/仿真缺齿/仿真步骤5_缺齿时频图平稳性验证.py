"""
仿真步骤 5（缺齿故障）：全奈奎斯特带宽（0~6400 Hz）STFT 时频分析与周期冲击演化
与健康基线脚本（仿真步骤5_时频图平稳性验证.py）严格共享相同参数、相同 dB 色标与相同双轴量程：
  - 图 1 清晰展现 0.143 / 0.252 / 0.361 / 0.471 / 0.580 s 五条贯穿宽频带的竖向冲击亮条
  - 图 2 双轨曲线同步揭示“失齿瞬间 2fm1 载波凹陷振荡 + 2000~2500 Hz 冲击带脉冲飙升 6 倍”的物理联动

产出：
  1. analysis/result/data/仿真缺齿/仿真步骤5_缺齿时频平稳性特征表.csv
  2. analysis/result/graphs/仿真缺齿/仿真步骤5_缺齿_图1_四通道STFT时频图_0至6400Hz.png
  3. analysis/result/graphs/仿真缺齿/仿真步骤5_缺齿_图2_主力通道RP2_A2时频与能量演化.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import stft

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 数据读取模块 import (
    SIM_FS_TARGET,
    SIM_IMPACT_CENTERS,
    SIM_MISSING_DATA_DIR as RESULT_DATA_DIR,
    SIM_MISSING_GRAPH_DIR as RESULT_GRAPH_DIR,
    SIM_TRIM_END_S,
    SIM_TRIM_START_S,
    configure_plot_style,
    load_simulation_csv,
)

configure_plot_style(plt, dpi=150)

SIM_FILE = "sim_missing_30Hz_12800Hz_v2.csv"
FM1 = 870.0
NPERSEG = 256
NOVERLAP = 240
NFFT = 512
IMPACT_CENTERS = SIM_IMPACT_CENTERS
PAD_START_S = 0.030

CHANNELS = [
    ("RP1_A1", "输入轴 RP1 · X向 (径向)"),
    ("RP1_A2", "输入轴 RP1 · Y向 (切向)"),
    ("RP2_A1", "中间轴 RP2 · X向 (径向)"),
    ("RP2_A2", "中间轴 RP2 · Y向 (切向)"),
]

CHANNEL_DB_VMAX = {
    "RP1_A1": 43.0,
    "RP1_A2": 52.5,
    "RP2_A1": 28.0,
    "RP2_A2": 38.5,
}
DB_SPAN = 48.0


def load_padded_uniform(col: str) -> tuple[np.ndarray, np.ndarray]:
    """读取带前后垫片的 [0.030, 0.6495] s 信号做 STFT，随后裁切至纯稳态 [0.05, 0.648] s。"""
    t, acc, _, _ = load_simulation_csv(filename=SIM_FILE, column=col, trim_start_s=0.0, trim_end_s=None)
    t_end_pad = min(SIM_TRIM_END_S + 0.0015, float(t[-1]))
    t_u = np.arange(PAD_START_S, t_end_pad, 1.0 / SIM_FS_TARGET)
    x = np.interp(t_u, t, acc)
    x = x - float(np.mean(x[t_u >= SIM_TRIM_START_S]))
    return t_u, x


def compute_stft_db(x: np.ndarray, fs: float):
    f, t_seg, Zxx = stft(
        x,
        fs=fs,
        window="hann",
        nperseg=NPERSEG,
        noverlap=NOVERLAP,
        nfft=NFFT,
        boundary="zeros",
    )
    t_seg = PAD_START_S + t_seg
    m_keep = (t_seg >= SIM_TRIM_START_S) & (t_seg <= SIM_TRIM_END_S)
    t_seg = t_seg[m_keep]
    amp = np.abs(Zxx[:, m_keep]) * 2.0
    amp_db = 20.0 * np.log10(np.maximum(amp, 1e-6))
    return f, t_seg, amp, amp_db


def main() -> None:
    RESULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    old_g1 = RESULT_GRAPH_DIR / "仿真步骤5_缺齿_图1_四通道STFT时频图_0至4000Hz.png"
    if old_g1.exists():
        old_g1.unlink()

    stft_res = {}
    rows = []

    for col, desc in CHANNELS:
        _, x = load_padded_uniform(col)
        f, t_seg, amp, amp_db = compute_stft_db(x, SIM_FS_TARGET)
        stft_res[col] = (f, t_seg, amp, amp_db, desc)

        m_st = (t_seg >= 0.06) & (t_seg <= SIM_TRIM_END_S - 0.015)
        m_band_2fm1 = (f >= 2 * FM1 - 100.0) & (f <= 2 * FM1 + 100.0)
        m_band_inter = (f >= 2000.0) & (f <= 2500.0)

        frame_energy_all = np.sum(amp[:, m_st] ** 2, axis=0)
        frame_energy_2fm1 = np.sum(amp[m_band_2fm1][:, m_st] ** 2, axis=0)
        frame_energy_inter = np.sum(amp[m_band_inter][:, m_st] ** 2, axis=0)
        band_ratio = float(np.mean(frame_energy_2fm1 / np.maximum(frame_energy_all, 1e-12)) * 100.0)

        rms_frame = np.sqrt(frame_energy_all)
        cv_pct = float(np.std(rms_frame) / np.mean(rms_frame) * 100.0)

        rms_inter = np.sqrt(frame_energy_inter)
        cv_inter_pct = float(np.std(rms_inter) / np.mean(rms_inter) * 100.0)

        rows.append({
            "通道": col,
            "方向": desc,
            "稳态帧数": int(np.sum(m_st)),
            "全频带能量波动CV_%": round(cv_pct, 2),
            "2000_2500Hz冲击带CV_%": round(cv_inter_pct, 2),
            "2fm1频带能量占比_%": round(band_ratio, 2),
            "全频带峰值分贝_dB": round(float(np.max(amp_db[:, m_st])), 2),
        })

    df = pd.DataFrame(rows)
    csv_path = RESULT_DATA_DIR / "仿真步骤5_缺齿时频平稳性特征表.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # === 图 1：四通道 2x2 STFT 时频图（0.05~0.648 s，0~6400 Hz，与健康同色标） ===
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), sharex=True, sharey=True)
    for idx, (col, desc) in enumerate(CHANNELS):
        r, c = divmod(idx, 2)
        ax = axes[r, c]
        f, t_seg, _, amp_db, _ = stft_res[col]

        vmax = CHANNEL_DB_VMAX[col]
        vmin = vmax - DB_SPAN

        pcm = ax.pcolormesh(
            t_seg,
            f,
            amp_db,
            shading="gouraud",
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
        )
        cbar = fig.colorbar(pcm, ax=ax, pad=0.015)
        cbar.set_label("幅值 (dB)", fontsize=8.5)

        for tc in IMPACT_CENTERS:
            ax.axvline(tc, color="#fde047", linestyle="-.", linewidth=0.75, alpha=0.45)
        for k in range(1, 8):
            ax.axhline(k * FM1, color="white", linestyle=":", linewidth=0.7, alpha=0.5)
            if c == 1 and k <= 6:
                ax.text(SIM_TRIM_END_S - 0.006, k * FM1 + 65, f"{k}fm1", color="white", fontsize=7.6, ha="right", alpha=0.85)

        ax.set_title(f"{col} — {desc}（色标 {vmin:.1f} ~ {vmax:.1f} dB）", fontsize=10.2, fontweight="bold")
        if r == 1:
            ax.set_xlabel(f"仿真时间 (s)（黄点划线标出 {len(IMPACT_CENTERS)} 次缺齿宽频竖向冲击条，间距 ΔT ≈ 0.1092 s）", fontsize=9)
        if c == 0:
            ax.set_ylabel("频率 (Hz)", fontsize=9.5)
        ax.set_xlim(SIM_TRIM_START_S, SIM_TRIM_END_S)
        ax.set_ylim(0.0, 6400.0)
        ax.set_xticks(np.arange(0.05, 0.651, 0.05))
        ax.set_yticks(np.arange(0.0, 6401.0, 800.0))

    fig.suptitle("缺齿仿真（SS1.5-95 单齿全缺）四通道 STFT 时频图（0 ~ 6400 Hz，窗长 20 ms，与健康严格统一色标）", fontsize=12.2, fontweight="bold", y=0.995)
    fig.tight_layout()
    g1 = RESULT_GRAPH_DIR / "仿真步骤5_缺齿_图1_四通道STFT时频图_0至6400Hz.png"
    fig.savefig(g1, bbox_inches="tight")
    plt.close(fig)

    # === 图 2：主力通道 RP2_A2 时频图 + 2fm1 载波带与 2000~2500 Hz 冲击带双轨演化 ===
    f, t_seg, amp, amp_db, _ = stft_res["RP2_A2"]
    m_4k5 = f <= 4500.0
    m_2fm1 = (f >= 2 * FM1 - 100.0) & (f <= 2 * FM1 + 100.0)
    m_inter = (f >= 2000.0) & (f <= 2500.0)

    band_2fm1_t = np.max(amp[m_2fm1], axis=0)
    band_inter_t = np.max(amp[m_inter], axis=0)

    fig = plt.figure(figsize=(12.4, 7.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.024], height_ratios=[2.1, 1.05], wspace=0.02, hspace=0.15)
    ax0 = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)

    vmax = CHANNEL_DB_VMAX["RP2_A2"]
    vmin = vmax - DB_SPAN
    pcm = ax0.pcolormesh(t_seg, f[m_4k5], amp_db[m_4k5], shading="gouraud", cmap="inferno", vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(pcm, cax=cax)
    cbar.set_label("幅值 (dB)", fontsize=9)
    ax0.axhspan(2000.0, 2500.0, color="#38bdf8", alpha=0.14)
    ax0.text(0.06, 2230, "步骤4优选冲击监测带 (2000~2500 Hz)", color="#bae6fd", fontsize=8.3, va="center")
    for idx_i, tc in enumerate(IMPACT_CENTERS):
        ax0.axvline(tc, color="#fde047", linestyle="-.", linewidth=0.9, alpha=0.65)
        ax0.text(tc + 0.004, 4220, f"冲击#{idx_i+1}", color="#fef08a", fontsize=8.0, fontweight="bold")
    for k in range(1, 6):
        ax0.axhline(k * FM1, color="white", linestyle=":", linewidth=0.85, alpha=0.6)
        ax0.text(SIM_TRIM_END_S - 0.008, k * FM1 + 55, rf"${k}f_{{m1}}={int(k*FM1)}\ \mathrm{{Hz}}$", color="white", fontsize=8.3, ha="right")
    ax0.set_ylabel("频率 (Hz)", fontsize=9.5)
    ax0.set_ylim(0, 4500)
    ax0.set_yticks(np.arange(0, 4501, 500))
    ax0.tick_params(labelbottom=False)
    ax0.set_title(f"缺齿主力通道 RP2_A2（中间轴 Y向）STFT 时频图（0 ~ 4500 Hz，稳态段，{len(IMPACT_CENTERS)} 条宽频冲击亮带）", fontsize=11, fontweight="bold")

    ax1.plot(t_seg, band_2fm1_t, color="#9467bd", linewidth=1.5, label=r"$2f_{m1}$ 啮合载波带 (1740±100 Hz) 瞬时峰值 [左轴：失齿脱啮瞬间凹陷]")
    ax1.set_ylim(0, 105.0)
    ax1.set_ylabel(r"$2f_{m1}$ 幅值 ($\mathrm{m/s^2}$)", fontsize=9.2, color="#6b21a8")

    ax1_r = ax1.twinx()
    ax1_r.plot(t_seg, band_inter_t, color="#dc2626", linewidth=1.45, linestyle="-", label=f"2000~2500 Hz 瞬态冲击带峰值 [右轴：{len(IMPACT_CENTERS)} 次碰撞尖峰突出]")
    ax1_r.set_ylim(0, 10.5)
    ax1_r.set_ylabel(r"冲击带幅值 ($\mathrm{m/s^2}$)", fontsize=9.2, color="#b91c1c")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.0)

    ax1.set_xlabel("仿真时间 (s)（双轨联动印证：脱啮断供使 2fm1 载波凹陷，重啮合碰撞脉冲激发 2000~2500 Hz 宽频突出）", fontsize=9.3)
    ax1.set_xlim(SIM_TRIM_START_S, SIM_TRIM_END_S)
    ax1.set_xticks(np.arange(0.05, 0.651, 0.05))
    ax1.grid(True, alpha=0.25)

    g2 = RESULT_GRAPH_DIR / "仿真步骤5_缺齿_图2_主力通道RP2_A2时频与能量演化.png"
    fig.savefig(g2, bbox_inches="tight")
    plt.close(fig)

    print("缺齿时频特征表已保存:", csv_path)
    print(df.to_string(index=False))
    print("\n已生成图表:")
    print(" -", g1)
    print(" -", g2)


if __name__ == "__main__":
    main()
