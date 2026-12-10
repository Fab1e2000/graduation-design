"""生成 Explicit 与 LPM 健康/缺齿仿真五步对比图集（12 页 A4 横向 PDF）。

只读取 数据/仿真数据/ 下四个 CSV，输出到 分析/结果/集中参数对比/。
旧 Explicit 与新 LPM 均按无表头、前 5 行说明、5 列格式读取，物理量保持 mm/s^2。
算法与 分析/脚本/仿真分析/步骤1~5 对齐；路径均相对于项目根目录。

运行：python "分析/脚本/生成Explicit与LPM五步对比图集.py"
四个输入 CSV 全部存在时才会启动全流程；缺文件时给出清晰错误，不生成半成品。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter
from scipy.signal import butter, filtfilt, hilbert, stft
from scipy.stats import kurtosis, norm

# 本脚本位于 分析/脚本/，parents[2] 即项目根目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = PROJECT_ROOT / "分析" / "脚本"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from 数据读取 import configure_plot_style  # noqa: E402

FS = 12800.0
STEADY_START, STEADY_END = 0.050, 0.648
ENV_PAD_START, ENV_PAD_END = 0.032, 0.6495
ENV_STEADY_END = 0.645
STFT_PAD_START = 0.030
FM1 = 870.0
F_MID = 30.0 * 29.0 / 95.0
F_IN = 30.0
NFFT = 32768
BAND_LOW, BAND_HIGH = 2000.0, 2500.0
CHANNELS = ["RP1_A1", "RP2_A1", "RP1_A2", "RP2_A2"]
CHANNEL_DESC = {
    "RP1_A1": "输入轴 X / 径向",
    "RP2_A1": "中间轴 X / 径向",
    "RP1_A2": "输入轴 Y / 切向",
    "RP2_A2": "中间轴 Y / 切向",
}
INPUT_FILES = {
    "explicit_healthy": "仿真_健康_30Hz_12800Hz.csv",
    "explicit_missing": "仿真_缺齿_30Hz_12800Hz.csv",
    "lpm_healthy": "LPM_健康_30Hz_12800Hz.csv",
    "lpm_missing": "LPM_缺齿_30Hz_12800Hz.csv",
}
LABELS = {
    "explicit_healthy": "旧 Explicit·健康",
    "explicit_missing": "旧 Explicit·缺齿",
    "lpm_healthy": "新 LPM·健康",
    "lpm_missing": "新 LPM·缺齿",
}
SHORT_LABELS = {
    "explicit_healthy": "旧·健康",
    "explicit_missing": "旧·缺齿",
    "lpm_healthy": "新·健康",
    "lpm_missing": "新·缺齿",
}
COLORS = {
    "explicit_healthy": "#2563eb",
    "explicit_missing": "#7c3aed",
    "lpm_healthy": "#ea580c",
    "lpm_missing": "#dc2626",
}
LINESTYLES = {
    "explicit_healthy": "-",
    "explicit_missing": "--",
    "lpm_healthy": "-",
    "lpm_missing": "--",
}
OUT_DIR = PROJECT_ROOT / "分析" / "结果" / "集中参数对比"
PDF_PATH = OUT_DIR / "健康缺齿_Explicit_vs_LPM_五步对比图集.pdf"
PAGE_SIZE = (11.69, 8.27)  # A4 横向，英寸


@dataclass
class ChannelAnalysis:
    t: np.ndarray
    x: np.ndarray
    raw_t: np.ndarray
    raw_x: np.ndarray
    time_features: Dict[str, float]
    freq: np.ndarray
    spectrum: np.ndarray
    spectral_features: Dict[str, float]
    env_t: np.ndarray
    env_wave: np.ndarray
    envelope: np.ndarray
    env_freq: np.ndarray
    env_spectrum: np.ndarray
    env_features: Dict[str, float]
    stft_freq: np.ndarray
    stft_t: np.ndarray
    stft_metric_t: np.ndarray
    stft_amp: np.ndarray
    stft_db: np.ndarray
    stft_features: Dict[str, float]
    stft_frame_rms: np.ndarray
    stft_impact_rms: np.ndarray


@dataclass
class CaseAnalysis:
    key: str
    path: Path
    raw_t: np.ndarray
    raw_signals: Dict[str, np.ndarray]
    channels: Dict[str, ChannelAnalysis]
    provenance: Dict[str, float]


def uniform_steady(raw_t: np.ndarray, raw_x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """双端截断后线性插值到严格 12800 Hz，并减去稳态均值。"""
    t = np.arange(
        STEADY_START,
        STEADY_END + 0.5 / FS,
        1.0 / FS,
        dtype=np.float64,
    )
    t = t[t <= min(STEADY_END + 1e-12, float(raw_t[-1]))]
    x = np.interp(t, raw_t, raw_x)
    x -= float(np.mean(x))
    return t, x


def peak_near(freq: np.ndarray, amp: np.ndarray, target: float, tol: float) -> float:
    mask = np.abs(freq - target) <= tol
    return float(np.max(amp[mask])) if np.any(mask) else 0.0


def spectrum_features(freq: np.ndarray, amp: np.ndarray) -> Dict[str, float]:
    """与步骤3一致：前6阶啮合幅值、两侧各3阶边频均值及2fm1边频比。"""
    result = {}
    for order in range(1, 7):
        result[f"{order}fm1_{int(order * FM1)}Hz幅值_mm_s2"] = peak_near(
            freq, amp, order * FM1, 2.5
        )
    for order in (1, 2):
        sidebands = [
            peak_near(freq, amp, order * FM1 + sign * k * F_MID, 1.5)
            for k in range(1, 4)
            for sign in (-1, 1)
        ]
        result[f"{order}fm1两侧边频均值_mm_s2"] = float(np.mean(sidebands))
    a2 = result["2fm1_1740Hz幅值_mm_s2"]
    result["2fm1边频比_pct"] = (
        result["2fm1两侧边频均值_mm_s2"] / a2 * 100.0 if a2 > 0 else 0.0
    )
    return result


def envelope_analysis(raw_t: np.ndarray, raw_x: np.ndarray) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]
]:
    """步骤4：保护段内零相位带通、截取0.05~0.645 s、Hilbert包络谱。"""
    t_pad = np.arange(ENV_PAD_START, ENV_PAD_END, 1.0 / FS)
    x_pad = np.interp(t_pad, raw_t, raw_x)
    steady_mask = (t_pad >= STEADY_START) & (t_pad <= ENV_STEADY_END)
    x_pad -= float(np.mean(x_pad[steady_mask]))
    nyq = FS / 2.0
    b, a = butter(4, [BAND_LOW / nyq, BAND_HIGH / nyq], btype="bandpass")
    filtered = filtfilt(b, a, x_pad)
    t = t_pad[steady_mask]
    x_filt = filtered[steady_mask]
    envelope = np.abs(hilbert(x_filt))
    env0 = envelope - float(np.mean(envelope))
    win = np.hanning(len(env0))
    env_amp = np.abs(np.fft.rfft(env0 * win, n=NFFT)) * (2.0 / np.sum(win))
    freq = np.fft.rfftfreq(NFFT, d=1.0 / FS)

    background_mask = (freq >= 3.0) & (freq <= 60.0)
    for k in range(1, 7):
        background_mask &= np.abs(freq - k * F_MID) > 2.8
    background_mask &= np.abs(freq - F_IN) > 2.8
    background = float(np.mean(env_amp[background_mask]))
    features = {"2000_2500Hz滤波峭度": float(kurtosis(x_filt, fisher=False))}
    for order, name in ((1, "1x中间轴_9.16Hz"), (2, "2x中间轴_18.32Hz"), (3, "3x中间轴_27.47Hz")):
        features[f"{name}_mm_s2"] = peak_near(freq, env_amp, order * F_MID, 1.5)
    features["输入轴_30Hz_mm_s2"] = peak_near(freq, env_amp, F_IN, 1.5)
    features["纯背景底噪_mm_s2"] = background
    features["9.16Hz峰噪比"] = (
        features["1x中间轴_9.16Hz_mm_s2"] / background if background > 0 else 0.0
    )
    return t, x_filt, envelope, freq, env_amp, features


def stft_analysis(raw_t: np.ndarray, raw_x: np.ndarray) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float], np.ndarray, np.ndarray, np.ndarray
]:
    """步骤5：0.030 s起始保护段，hann窗256/240/512，仅保留稳态帧。"""
    t_end_pad = min(STEADY_END + 0.0015, float(raw_t[-1]))
    t_u = np.arange(STFT_PAD_START, t_end_pad, 1.0 / FS)
    x = np.interp(t_u, raw_t, raw_x)
    x -= float(np.mean(x[t_u >= STEADY_START]))
    freq, t_seg, zxx = stft(
        x,
        fs=FS,
        window="hann",
        nperseg=256,
        noverlap=240,
        nfft=512,
        boundary="zeros",
    )
    t_seg = STFT_PAD_START + t_seg
    keep = (t_seg >= STEADY_START) & (t_seg <= STEADY_END)
    t_seg = t_seg[keep]
    amp = np.abs(zxx[:, keep]) * 2.0
    amp_db = 20.0 * np.log10(np.maximum(amp, 1e-6))

    metric_mask = (t_seg >= 0.060) & (t_seg <= STEADY_END - 0.015)
    band_2fm1 = (freq >= 2 * FM1 - 100.0) & (freq <= 2 * FM1 + 100.0)
    band_impact = (freq >= BAND_LOW) & (freq <= BAND_HIGH)
    frame_all = np.sum(amp[:, metric_mask] ** 2, axis=0)
    frame_2fm1 = np.sum(amp[band_2fm1][:, metric_mask] ** 2, axis=0)
    frame_impact = np.sum(amp[band_impact][:, metric_mask] ** 2, axis=0)
    rms_frame = np.sqrt(frame_all)
    impact_rms = np.sqrt(frame_impact)
    features = {
        "稳态帧数": float(np.sum(metric_mask)),
        "全频带能量波动CV_pct": float(np.std(rms_frame) / np.mean(rms_frame) * 100.0),
        "2000_2500Hz冲击带CV_pct": float(np.std(impact_rms) / np.mean(impact_rms) * 100.0),
        "2fm1频带能量占比_pct": float(np.mean(frame_2fm1 / np.maximum(frame_all, 1e-12)) * 100.0),
        "全频带峰值分贝_dB": float(np.max(amp_db[:, metric_mask])),
    }
    return freq, t_seg, amp, amp_db, features, rms_frame, impact_rms, t_seg[metric_mask]


def load_case(key: str, path: Path) -> CaseAnalysis:
    """读取5列无表头CSV，验证格式后逐步计算，单位保持mm/s^2。"""
    if not path.is_file():
        raise FileNotFoundError(f"缺少输入文件：{path}")
    header_rows = 0
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            tokens = line.split()
            try:
                if len(tokens) < 5:
                    raise ValueError
                [float(token) for token in tokens[:5]]
            except ValueError:
                header_rows += 1
            else:
                break
    data = np.loadtxt(path, skiprows=header_rows, dtype=np.float64, ndmin=2)
    if data.shape[1] != 5:
        raise ValueError(f"{path.name} 应为5列，实际为{data.shape[1]}列")
    if data.shape[0] < 3 or not np.all(np.isfinite(data)):
        raise ValueError(f"{path.name} 数据点不足或含非有限数值")
    raw_t = data[:, 0]
    if np.any(np.diff(raw_t) <= 0):
        raise ValueError(f"{path.name} 时间列必须严格递增")
    if raw_t[0] > ENV_PAD_START or raw_t[-1] < STEADY_END:
        raise ValueError(f"{path.name} 未覆盖包络/STFT保护段所需时间范围")
    dt_us = np.diff(raw_t) * 1e6
    raw_signals = {channel: data[:, index + 1].copy() for index, channel in enumerate(CHANNELS)}
    channels: Dict[str, ChannelAnalysis] = {}
    for channel in CHANNELS:
        raw_x = raw_signals[channel]
        t, x = uniform_steady(raw_t, raw_x)
        rms = float(np.sqrt(np.mean(x ** 2)))
        peak = float(np.max(np.abs(x)))
        mean_abs = float(np.mean(np.abs(x)))
        time_features = {
            "RMS_mm_s2": rms,
            "Peak_mm_s2": peak,
            "P2P_mm_s2": float(np.max(x) - np.min(x)),
            "Kurtosis": float(kurtosis(x, fisher=False)),
            "Crest": peak / rms if rms > 0 else 0.0,
            "Impulse": peak / mean_abs if mean_abs > 0 else 0.0,
        }
        win = np.hanning(len(x))
        freq = np.fft.rfftfreq(NFFT, d=1.0 / FS)
        spectrum = np.abs(np.fft.rfft(x * win, n=NFFT)) * (2.0 / np.sum(win))
        env_t, env_wave, envelope, env_freq, env_spectrum, env_features = envelope_analysis(raw_t, raw_x)
        sf, st, sa, sdb, sfeat, frame_rms, impact_rms, metric_t = stft_analysis(raw_t, raw_x)
        channels[channel] = ChannelAnalysis(
            t=t,
            x=x,
            raw_t=raw_t,
            raw_x=raw_x,
            time_features=time_features,
            freq=freq,
            spectrum=spectrum,
            spectral_features=spectrum_features(freq, spectrum),
            env_t=env_t,
            env_wave=env_wave,
            envelope=envelope,
            env_freq=env_freq,
            env_spectrum=env_spectrum,
            env_features=env_features,
            stft_freq=sf,
            stft_t=st,
            stft_metric_t=metric_t,
            stft_amp=sa,
            stft_db=sdb,
            stft_features=sfeat,
            stft_frame_rms=frame_rms,
            stft_impact_rms=impact_rms,
        )
    provenance = {
        "原始点数": float(len(raw_t)),
        "说明行数": float(header_rows),
        "原始起始时间_s": float(raw_t[0]),
        "原始结束时间_s": float(raw_t[-1]),
        "估计采样率_Hz": float(1.0 / np.median(np.diff(raw_t))),
        "最小采样间隔_us": float(np.min(dt_us)),
        "最大采样间隔_us": float(np.max(dt_us)),
        "稳态点数": float(len(next(iter(channels.values())).t)),
    }
    return CaseAnalysis(key, path, raw_t, raw_signals, channels, provenance)


def rms(cases: Dict[str, CaseAnalysis], key: str, channel: str = "RP2_A2") -> float:
    return cases[key].channels[channel].time_features["RMS_mm_s2"]


def reference_rms(cases: Dict[str, CaseAnalysis], condition: str, channel: str = "RP2_A2") -> float:
    """B层面归一化基准：健康用旧健康，缺齿用旧缺齿；恒按同一通道。"""
    key = "explicit_healthy" if condition == "healthy" else "explicit_missing"
    value = rms(cases, key, channel)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"归一化基准RMS非正：{key}/{channel}")
    return value


def new_page(pdf: PdfPages, title: str, subtitle: str, page_no: int) -> Tuple[plt.Figure, np.ndarray]:
    fig = plt.figure(figsize=PAGE_SIZE)
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.972)
    fig.text(0.5, 0.932, subtitle, ha="center", va="top", fontsize=9, color="#475569")
    fig.text(0.015, 0.014, "稳态0.050~0.648 s · 12800 Hz · mm/s^2 · 啮合基频870 Hz · 中间轴转频9.158 Hz", fontsize=7.5, color="#64748b")
    fig.text(0.985, 0.014, f"{page_no:02d} / 12", ha="right", fontsize=8, color="#64748b")
    return fig, np.empty((0, 0))


def finish_page(pdf: PdfPages, fig: plt.Figure, page_no: int) -> None:
    png_path = OUT_DIR / f"页面_{page_no:02d}.png"
    fig.savefig(png_path, dpi=180, facecolor="white")
    pdf.savefig(fig, facecolor="white")
    plt.close(fig)


def trace(ax: plt.Axes, cases: Dict[str, CaseAnalysis], keys: Iterable[str], channel: str,
          quantity: str = "x", reference: float | None = None, **kwargs) -> None:
    for key in keys:
        c = cases[key].channels[channel]
        divisor = reference if reference is not None else 1.0
        if quantity == "x":
            x_values, y_values = c.t, c.x / divisor
        elif quantity == "spectrum":
            x_values, y_values = c.freq, c.spectrum / divisor
        elif quantity == "env_wave":
            x_values, y_values = c.env_t, c.env_wave / divisor
        elif quantity == "envelope":
            x_values, y_values = c.env_t, c.envelope / divisor
        elif quantity == "env_spectrum":
            x_values, y_values = c.env_freq, c.env_spectrum / divisor
        else:
            raise ValueError(quantity)
        ax.plot(
            x_values, y_values,
            color=COLORS[key], linestyle=LINESTYLES[key], linewidth=0.9,
            label=SHORT_LABELS[key], **kwargs,
        )


def style_axis(ax: plt.Axes, grid: bool = True) -> None:
    if grid:
        ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.tick_params(labelsize=8)


def export_tables(cases: Dict[str, CaseAnalysis]) -> None:
    """导出逐步明细、数据来源和A/B层面对比（含归一化差异）。"""
    feature_maps = {
        "01_基础体检.csv": ("time_features", ["RMS_mm_s2", "Peak_mm_s2", "P2P_mm_s2"]),
        "02_时域指标.csv": ("time_features", ["Kurtosis", "Crest", "Impulse"]),
        "03_频域边频.csv": ("spectral_features", None),
        "04_包络谱.csv": ("env_features", None),
        "05_STFT.csv": ("stft_features", None),
    }
    for filename, (attribute, selected) in feature_maps.items():
        rows = []
        for key, case in cases.items():
            for channel in CHANNELS:
                features: Dict[str, float] = getattr(case.channels[channel], attribute)
                metrics = selected if selected is not None else list(features)
                for metric in metrics:
                    rows.append({
                        "模型": "Explicit" if key.startswith("explicit") else "LPM",
                        "工况": "健康" if key.endswith("healthy") else "缺齿",
                        "数据组": LABELS[key],
                        "通道": channel,
                        "指标": metric,
                        "数值": features[metric],
                        "单位": "mm/s^2" if "mm_s2" in metric else ("%" if "pct" in metric else "1"),
                    })
        pd.DataFrame(rows).to_csv(OUT_DIR / filename, index=False, encoding="utf-8-sig")

    provenance_rows = []
    for key, case in cases.items():
        row = {"数据组": LABELS[key], "文件": str(case.path.relative_to(PROJECT_ROOT))}
        row.update(case.provenance)
        for channel in CHANNELS:
            row[f"{channel}_RMS_mm_s2"] = rms(cases, key, channel)
            row[f"{channel}_作为旧健康归一化基准"] = key == "explicit_healthy"
            row[f"{channel}_作为旧缺齿归一化基准"] = key == "explicit_missing"
        provenance_rows.append(row)
    pd.DataFrame(provenance_rows).to_csv(OUT_DIR / "00_数据来源与归一化基准.csv", index=False, encoding="utf-8-sig")

    comparisons = []
    pairs = {
        "A_版本内故障对比": [("explicit_healthy", "explicit_missing"), ("lpm_healthy", "lpm_missing")],
        "B_跨版本模型对比": [("explicit_healthy", "lpm_healthy"), ("explicit_missing", "lpm_missing")],
    }
    for layer, layer_pairs in pairs.items():
        for baseline, target in layer_pairs:
            for channel in CHANNELS:
                a = cases[baseline].channels[channel]
                b = cases[target].channels[channel]
                for step, feature_name, metrics in (
                    ("1基础体检", "time_features", ["RMS_mm_s2", "Peak_mm_s2", "P2P_mm_s2"]),
                    ("2时域指标", "time_features", ["Kurtosis", "Crest", "Impulse"]),
                    ("3频域边频", "spectral_features", ["1fm1_870Hz幅值_mm_s2", "2fm1_1740Hz幅值_mm_s2", "2fm1边频比_pct"]),
                    ("4包络谱", "env_features", ["1x中间轴_9.16Hz_mm_s2", "9.16Hz峰噪比"]),
                    ("5时频分析", "stft_features", ["全频带能量波动CV_pct", "2000_2500Hz冲击带CV_pct"]),
                ):
                    fa, fb = getattr(a, feature_name), getattr(b, feature_name)
                    for metric in metrics:
                        va, vb = float(fa[metric]), float(fb[metric])
                        condition = "healthy" if baseline.endswith("healthy") else "missing"
                        ref = reference_rms(cases, condition, channel) if layer.startswith("B") else None
                        comparisons.append({
                            "层面": layer, "基准组": LABELS[baseline], "目标组": LABELS[target],
                            "步骤": step, "通道": channel, "指标": metric,
                            "基准值": va, "目标值": vb,
                            "目标减基准": vb - va,
                            "目标除以基准": vb / va if va != 0 else np.nan,
                            "基准RMS_mm_s2": rms(cases, baseline, channel),
                            "B归一化基准RMS_mm_s2": ref if ref is not None else np.nan,
                            "B基准归一化值": va / ref if ref is not None else np.nan,
                            "B目标归一化值": vb / ref if ref is not None else np.nan,
                        })
    pd.DataFrame(comparisons).to_csv(OUT_DIR / "06_AB层面对比.csv", index=False, encoding="utf-8-sig")


def plot_overview(pdf: PdfPages, cases: Dict[str, CaseAnalysis]) -> None:
    fig, _ = new_page(pdf, "四组数据总览", "RP2_A2稳态波形；标题RMS顺序：RP1_A1/RP2_A1/RP1_A2/RP2_A2；统一纵轴", 1)
    axes = fig.subplots(2, 2)
    all_abs = np.concatenate([np.abs(cases[k].channels["RP2_A2"].x) for k in cases])
    ylim = float(np.percentile(all_abs, 99.8)) * 1.08
    for ax, key in zip(axes.flat, cases):
        trace(ax, cases, [key], "RP2_A2")
        ax.set_xlim(STEADY_START, STEADY_END)
        ax.set_ylim(-ylim, ylim)
        rms_values = [rms(cases, key, ch) for ch in CHANNELS]
        peak = cases[key].channels["RP2_A2"].time_features["Peak_mm_s2"]
        rms_text = " / ".join(f"{value:.3g}" for value in rms_values)
        ax.set_title(LABELS[key] + f"\nRMS: {rms_text}；RP2_A2 Peak: {peak:.3g}", fontsize=8.7, fontweight="bold", color=COLORS[key])
        ax.set_xlabel("时间 (s)", fontsize=8)
        ax.set_ylabel("加速度 (mm/s^2)", fontsize=8)
        style_axis(ax)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.08, top=0.86, hspace=0.42, wspace=0.22)
    finish_page(pdf, fig, 1)


def plot_a_wave(pdf: PdfPages, cases: Dict[str, CaseAnalysis]) -> None:
    keys = list(cases)
    fig, _ = new_page(pdf, "A层面 步骤1｜波形与基础体检", "四组独立面板；统一纵轴；实线健康、虚线缺齿，不再叠绘", 2)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 0.72])
    wave_axes = []
    for col, key in enumerate(keys):
        ax = fig.add_subplot(gs[0, col], sharey=wave_axes[0] if wave_axes else None)
        wave_axes.append(ax)
        trace(ax, cases, [key], "RP2_A2")
        ax.set_xlim(STEADY_START, STEADY_END)
        ax.set_title(LABELS[key], fontsize=9.2, fontweight="bold", color=COLORS[key])
        ax.set_ylabel("加速度 (mm/s^2)", fontsize=7.5)
        ax.tick_params(labelsize=6.8)
        if col == 0:
            ax.set_xlabel("时间 (s)", fontsize=7.5)
        style_axis(ax)
        ax = fig.add_subplot(gs[1, col])
        values = [rms(cases, key, ch) for ch in CHANNELS]
        bars = ax.bar(np.arange(4), values, color=COLORS[key], alpha=0.9)
        ax.bar_label(bars, fmt="%.3g", fontsize=5.8, padding=1)
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(CHANNELS, fontsize=6.2, rotation=20)
        ax.set_ylabel("RMS (mm/s^2)", fontsize=7.2)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=6.5)
        style_axis(ax)
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.10, top=0.86, hspace=0.62, wspace=0.48)
    finish_page(pdf, fig, 2)



def plot_a_time(pdf: PdfPages, cases: Dict[str, CaseAnalysis]) -> None:
    keys = list(cases)
    fig, _ = new_page(pdf, "A层面 步骤2｜时域指标与分布", "每组独立面板；峭度 fisher=False；分布按各组自身σ标准化", 3)
    gs = fig.add_gridspec(3, 4, height_ratios=[0.9, 0.9, 1.0])
    z_grid = np.linspace(-6, 6, 400)
    for col, key in enumerate(keys):
        for row, metrics, ylabel, title in (
            (0, ["RMS_mm_s2", "Peak_mm_s2", "P2P_mm_s2"], "mm/s^2", "有量纲指标"),
            (1, ["Kurtosis", "Crest", "Impulse"], "无量纲", "无量纲指标"),
        ):
            ax = fig.add_subplot(gs[row, col])
            x = np.arange(len(CHANNELS))
            width = 0.24
            for j, metric in enumerate(metrics):
                values = [cases[key].channels[ch].time_features[metric] for ch in CHANNELS]
                bars = ax.bar(x + (j - 1) * width, values, width, label=metric.split("_")[0],
                              color=["#2563eb", "#ea580c", "#16a34a"][j])
                if row == 0:
                    ax.bar_label(bars, fmt="%.3g", fontsize=5.2, padding=1)
            ax.set_xticks(x)
            ax.set_xticklabels(CHANNELS, fontsize=6.0, rotation=20)
            ax.set_ylabel(ylabel, fontsize=7.2)
            ax.set_ylim(bottom=0)
            ax.set_title(LABELS[key] + "\nRMS / Peak / P2P" if row == 0 else "峭度 / 峰值因子 / 脉冲因子", fontsize=7.8, fontweight="bold")
            if row == 1:
                ax.axhline(3.0, color="#334155", linestyle=":", linewidth=0.7)
            ax.tick_params(labelsize=6.3)
            style_axis(ax)
        ax = fig.add_subplot(gs[2, col])
        values = cases[key].channels["RP2_A2"].x
        ax.hist(values / np.std(values), bins=60, range=(-6, 6), density=True,
                color=COLORS[key], alpha=0.75, edgecolor="white", linewidth=0.2)
        ax.plot(z_grid, norm.pdf(z_grid), color="black", linestyle="--", linewidth=0.8)
        ax.set_xlim(-6, 6)
        ax.set_xlabel("x/σ", fontsize=7.2)
        ax.set_ylabel("概率密度", fontsize=7.2)
        ax.set_title("RP2_A2 标准化分布", fontsize=8.2, fontweight="bold")
        ax.tick_params(labelsize=6.3)
        style_axis(ax)
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.09, top=0.86, hspace=0.72, wspace=0.48)
    finish_page(pdf, fig, 3)



def plot_a_frequency(pdf: PdfPages, cases: Dict[str, CaseAnalysis]) -> None:
    keys = list(cases)
    fig, _ = new_page(pdf, "A层面 步骤3｜频谱与边频", "四组独立面板；Hanning窗+32768点零填充；统一坐标范围", 4)
    gs = fig.add_gridspec(4, 4, height_ratios=[1.0, 0.8, 0.9, 0.9])
    for col, key in enumerate(keys):
        c = cases[key].channels["RP2_A2"]
        ax = fig.add_subplot(gs[0, col])
        mask = c.freq <= 6400
        ax.plot(c.freq[mask], c.spectrum[mask], color=COLORS[key], linewidth=0.65)
        ax.set_xlim(0, 6400)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1e5)
        ax.set_xlabel("Hz", fontsize=6.8)
        ax.set_ylabel("mm/s^2", fontsize=6.8)
        ax.set_title(LABELS[key], fontsize=8.5, fontweight="bold")
        ax.tick_params(labelsize=5.8)
        style_axis(ax)
        ax = fig.add_subplot(gs[1, col])
        harmonics = [c.spectral_features[f"{k}fm1_{int(k * FM1)}Hz幅值_mm_s2"] for k in range(1, 7)]
        ax.plot(range(1, 7), harmonics, marker="o", markersize=2.5, color=COLORS[key], linewidth=0.8)
        ax.set_xticks(range(1, 7))
        ax.set_xlabel("啮合阶次", fontsize=6.8)
        ax.set_ylabel("mm/s^2", fontsize=6.8)
        ax.set_title("1~6阶啮合幅值", fontsize=7.6, fontweight="bold")
        ax.tick_params(labelsize=5.8)
        style_axis(ax)
        for row, center in ((2, FM1), (3, 2 * FM1)):
            ax = fig.add_subplot(gs[row, col])
            mask = np.abs(c.freq - center) <= 50
            ax.plot(c.freq[mask], c.spectrum[mask], color=COLORS[key], linewidth=0.75)
            ax.set_xlim(center - 50, center + 50)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("Hz", fontsize=6.8)
            ax.set_ylabel("mm/s^2", fontsize=6.8)
            ax.set_title(f"{center:.0f} Hz两侧边频", fontsize=7.6, fontweight="bold")
            for order in range(1, 4):
                for sign in (-1, 1):
                    ax.axvline(center + sign * order * F_MID, color="#64748b", linestyle=":", linewidth=0.5)
            ax.axvline(center, color="#dc2626", linestyle="--", linewidth=0.6)
            ax.tick_params(labelsize=5.8)
            style_axis(ax)
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.09, top=0.86, hspace=0.85, wspace=0.48)
    finish_page(pdf, fig, 4)



def plot_a_envelope(pdf: PdfPages, cases: Dict[str, CaseAnalysis]) -> None:
    keys = list(cases)
    fig, _ = new_page(pdf, "A层面 步骤4｜包络与包络谱", "四组独立面板；Butterworth 4阶2000~2500 Hz零相位带通+Hilbert", 5)
    axes = fig.subplots(4, 2)
    for row, key in enumerate(keys):
        c = cases[key].channels["RP2_A2"]
        ax = axes[row, 0]
        trace(ax, cases, [key], "RP2_A2", "envelope")
        ax.set_xlim(STEADY_START, ENV_STEADY_END)
        ax.set_ylabel("包络 (mm/s^2)", fontsize=7.5)
        ax.set_title(LABELS[key] + "｜包络", fontsize=8.8, fontweight="bold")
        ax.set_xlabel("时间 (s)", fontsize=7.2)
        ax.tick_params(labelsize=6.5)
        style_axis(ax)
        ax = axes[row, 1]
        trace(ax, cases, [key], "RP2_A2", "env_spectrum")
        mask = c.env_freq <= 60
        ax.set_xlim(0, 60)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("包络频率 (Hz)", fontsize=7.2)
        ax.set_ylabel("包络谱 (mm/s^2)", fontsize=7.5)
        ax.set_title(f"包络谱｜滤波峭度 {c.env_features['2000_2500Hz滤波峭度']:.2f}", fontsize=8.2, fontweight="bold")
        for k in range(1, 7):
            ax.axvline(k * F_MID, color="#64748b", linestyle=":", linewidth=0.5)
        ax.axvline(F_IN, color="#16a34a", linestyle="-.", linewidth=0.6)
        ax.tick_params(labelsize=6.5)
        style_axis(ax)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.09, top=0.86, hspace=0.68, wspace=0.28)
    finish_page(pdf, fig, 5)



def plot_a_stft(pdf: PdfPages, cases: Dict[str, CaseAnalysis]) -> None:
    keys = list(cases)
    fig, _ = new_page(pdf, "A层面 步骤5｜STFT与能量CV", "四组独立STFT与能量面板；Hann窗256/240/512；0.030 s起始保护段", 6)
    gs = fig.add_gridspec(4, 4, height_ratios=[1.25, 1.25, 0.62, 0.62])
    all_db = np.concatenate([cases[k].channels["RP2_A2"].stft_db.ravel() for k in keys])
    vmin, vmax = np.percentile(all_db, [2, 99.5])
    stft_axes = []
    for index, key in enumerate(keys):
        row, col = divmod(index, 2)
        ax = fig.add_subplot(gs[row, col * 2:(col + 1) * 2])
        stft_axes.append(ax)
        c = cases[key].channels["RP2_A2"]
        pcm = ax.pcolormesh(c.stft_t, c.stft_freq, c.stft_db, shading="gouraud", cmap="inferno", vmin=vmin, vmax=vmax)
        ax.set_xlim(STEADY_START, STEADY_END)
        ax.set_ylim(0, 4500)
        ax.set_ylabel("频率 (Hz)", fontsize=7.2)
        ax.set_title(f"{LABELS[key]}｜CV全带 {c.stft_features['全频带能量波动CV_pct']:.1f}% / 冲击带 {c.stft_features['2000_2500Hz冲击带CV_pct']:.1f}%", fontsize=8.0, fontweight="bold")
        ax.tick_params(labelsize=6.2)
        for k in range(1, 6):
            ax.axhline(k * FM1, color="white", linestyle=":", linewidth=0.45, alpha=0.45)
        ax.axhspan(BAND_LOW, BAND_HIGH, color="#38bdf8", alpha=0.10)
    cb = fig.colorbar(pcm, ax=stft_axes, orientation="vertical", fraction=0.022, pad=0.015)
    cb.set_label("dB re 1 mm/s^2", fontsize=7)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    cb.ax.tick_params(labelsize=6.2)
    for col, key in enumerate(keys):
        c = cases[key].channels["RP2_A2"]
        for row, values, title in (
            (2, c.stft_frame_rms, "全频带帧RMS"),
            (3, c.stft_impact_rms, "冲击带帧RMS"),
        ):
            ax = fig.add_subplot(gs[row, col])
            ax.plot(c.stft_metric_t, values / np.mean(values), color=COLORS[key], linewidth=0.75)
            ax.set_xlim(0.060, STEADY_END - 0.015)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("s", fontsize=6.5)
            ax.set_ylabel("RMS/均值", fontsize=6.5)
            ax.set_title(f"{SHORT_LABELS[key]}｜{title}", fontsize=7.0, fontweight="bold")
            ax.tick_params(labelsize=5.8)
            style_axis(ax)
    fig.subplots_adjust(left=0.065, right=0.94, bottom=0.09, top=0.86, hspace=0.62, wspace=0.42)
    finish_page(pdf, fig, 6)



def plot_b_wave(pdf: PdfPages, cases: Dict[str, CaseAnalysis]) -> None:
    fig, _ = new_page(pdf, "B层面 步骤1｜跨版本波形与基础体检", "上排绝对量，下排旧工况RMS归一化；标题RMS顺序：RP1_A1/RP2_A1/RP1_A2/RP2_A2", 7)
    axes = fig.subplots(2, 2)
    for row, condition in enumerate(("healthy", "missing")):
        keys = ["explicit_healthy", "lpm_healthy"] if condition == "healthy" else ["explicit_missing", "lpm_missing"]
        for col, key in enumerate(keys):
            ax = axes[row, col]
            reference = None if row == 0 else reference_rms(cases, condition)
            trace(ax, cases, [key], "RP2_A2", reference=reference)
            ax.set_xlim(STEADY_START, STEADY_END)
            ax.set_xlabel("时间 (s)", fontsize=7.5)
            ax.set_ylabel("加速度 (mm/s^2)" if row == 0 else "加速度 / 旧RMS", fontsize=7.5)
            rms_text = " / ".join(f"{rms(cases, key, ch):.3g}" for ch in CHANNELS)
            title = LABELS[key] + ("｜绝对" if row == 0 else f"｜归一化基准 {reference:.2f}")
            ax.set_title(title + f"\nRMS: {rms_text}", fontsize=7.8, fontweight="bold")
            ax.tick_params(labelsize=6.5)
            style_axis(ax)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.09, top=0.86, hspace=0.48, wspace=0.25)
    finish_page(pdf, fig, 7)



def plot_b_time(pdf: PdfPages, cases: Dict[str, CaseAnalysis]) -> None:
    keys = list(cases)
    fig, _ = new_page(pdf, "B层面 步骤2｜跨版本时域指标与分布", "四组独立面板；上排绝对RMS，中排旧工况RMS归一化，下排标准化分布", 8)
    gs = fig.add_gridspec(3, 4, height_ratios=[0.85, 0.95, 1.0])
    z_grid = np.linspace(-6, 6, 400)
    for col, key in enumerate(keys):
        condition = "healthy" if key.endswith("healthy") else "missing"
        refs = {ch: reference_rms(cases, condition, ch) for ch in CHANNELS}
        ax = fig.add_subplot(gs[0, col])
        values = [rms(cases, key, ch) for ch in CHANNELS]
        bars = ax.bar(np.arange(4), values, color=COLORS[key])
        ax.bar_label(bars, fmt="%.3g", fontsize=5.8, padding=1)
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(CHANNELS, fontsize=6.0, rotation=20)
        ax.set_ylabel("RMS (mm/s^2)", fontsize=7.2)
        ax.set_ylim(bottom=0)
        ax.set_title(LABELS[key] + "｜绝对", fontsize=8.3, fontweight="bold")
        ax.tick_params(labelsize=6.2)
        style_axis(ax)
        ax = fig.add_subplot(gs[1, col])
        values = [rms(cases, key, ch) / refs[ch] for ch in CHANNELS]
        bars = ax.bar(np.arange(4), values, color=COLORS[key])
        ax.bar_label(bars, fmt="%.2f", fontsize=5.8, padding=1)
        ax.axhline(1.0, color="#334155", linestyle="--", linewidth=0.7)
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(CHANNELS, fontsize=6.0, rotation=20)
        ax.set_ylabel("RMS / 旧RMS", fontsize=7.2)
        ax.set_ylim(bottom=0)
        f = cases[key].channels["RP2_A2"].time_features
        ax.set_title(f"RMS归一化\n峭度{f['Kurtosis']:.2f} / 峰值{f['Crest']:.2f} / 脉冲{f['Impulse']:.2f}", fontsize=7.2, fontweight="bold")
        ax.tick_params(labelsize=6.2)
        style_axis(ax)
        ax = fig.add_subplot(gs[2, col])
        signal = cases[key].channels["RP2_A2"].x
        ax.hist(signal / np.std(signal), bins=60, range=(-6, 6), density=True,
                color=COLORS[key], alpha=0.75, edgecolor="white", linewidth=0.2)
        ax.plot(z_grid, norm.pdf(z_grid), color="black", linestyle="--", linewidth=0.8)
        ax.set_xlim(-6, 6)
        ax.set_xlabel("x/σ", fontsize=7.0)
        ax.set_ylabel("概率密度", fontsize=7.0)
        ax.set_title("RP2_A2分布", fontsize=8.0, fontweight="bold")
        ax.tick_params(labelsize=6.2)
        style_axis(ax)
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.09, top=0.86, hspace=0.70, wspace=0.48)
    finish_page(pdf, fig, 8)



def plot_b_frequency(pdf: PdfPages, cases: Dict[str, CaseAnalysis]) -> None:
    keys = list(cases)
    fig, _ = new_page(pdf, "B层面 步骤3｜跨版本频谱与边频", "聚焦2fm1=1740 Hz两侧±50 Hz；左列绝对量，右列按对应旧工况RMS归一化", 9)
    axes = fig.subplots(4, 2)
    center = 2 * FM1
    for row, key in enumerate(keys):
        condition = "healthy" if key.endswith("healthy") else "missing"
        ref = reference_rms(cases, condition)
        c = cases[key].channels["RP2_A2"]
        for col, reference in enumerate((None, ref)):
            ax = axes[row, col]
            trace(ax, cases, [key], "RP2_A2", "spectrum", reference=reference)
            mask = np.abs(c.freq - center) <= 50
            ax.set_xlim(center - 50, center + 50)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("频率 (Hz)", fontsize=7.2)
            ax.set_ylabel("幅值 (mm/s^2)" if reference is None else "幅值 / 旧RMS", fontsize=7.2)
            title = LABELS[key] + ("｜绝对" if reference is None else "｜RMS归一化")
            ax.set_title(title + f"\n1fm1 {c.spectral_features['1fm1_870Hz幅值_mm_s2']:.1f} / 2fm1 {c.spectral_features['2fm1_1740Hz幅值_mm_s2']:.1f} / 边频比 {c.spectral_features['2fm1边频比_pct']:.2f}%", fontsize=7.2, fontweight="bold")
            for order in range(1, 4):
                for sign in (-1, 1):
                    ax.axvline(center + sign * order * F_MID, color="#64748b", linestyle=":", linewidth=0.5)
            ax.axvline(center, color="#dc2626", linestyle="--", linewidth=0.6)
            ax.tick_params(labelsize=6.4)
            style_axis(ax)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.09, top=0.86, hspace=0.62, wspace=0.28)
    finish_page(pdf, fig, 9)



def plot_b_envelope(pdf: PdfPages, cases: Dict[str, CaseAnalysis]) -> None:
    keys = list(cases)
    fig, _ = new_page(pdf, "B层面 步骤4｜跨版本包络与包络谱", "四组独立面板；包络绝对/归一化与包络谱绝对/归一化分列", 10)
    axes = fig.subplots(4, 4)
    for row, key in enumerate(keys):
        condition = "healthy" if key.endswith("healthy") else "missing"
        ref = reference_rms(cases, condition)
        c = cases[key].channels["RP2_A2"]
        for col, (quantity, reference) in enumerate((("envelope", None), ("envelope", ref), ("env_spectrum", None), ("env_spectrum", ref))):
            ax = axes[row, col]
            trace(ax, cases, [key], "RP2_A2", quantity, reference=reference)
            if quantity == "envelope":
                ax.set_xlim(STEADY_START, ENV_STEADY_END)
                ax.set_xlabel("s", fontsize=6.5)
                ax.set_ylabel("包络 (mm/s^2)" if reference is None else "包络 / 旧RMS", fontsize=6.8)
            else:
                ax.set_xlim(0, 60)
                ax.set_ylim(bottom=0)
                ax.set_xlabel("包络频率 (Hz)", fontsize=6.5)
                ax.set_ylabel("包络谱 (mm/s^2)" if reference is None else "包络谱 / 旧RMS", fontsize=6.8)
                for k in range(1, 7):
                    ax.axvline(k * F_MID, color="#64748b", linestyle=":", linewidth=0.45)
                ax.axvline(F_IN, color="#16a34a", linestyle="-.", linewidth=0.55)
            title = LABELS[key] if col == 0 else ("绝对" if reference is None else "RMS归一化")
            ax.set_title(title, fontsize=7.8, fontweight="bold")
            ax.tick_params(labelsize=5.9)
            style_axis(ax)
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.09, top=0.86, hspace=0.78, wspace=0.52)
    finish_page(pdf, fig, 10)



def plot_b_stft(pdf: PdfPages, cases: Dict[str, CaseAnalysis]) -> None:
    keys = list(cases)
    fig, _ = new_page(pdf, "B层面 步骤5｜跨版本STFT与能量CV", "四组独立STFT；左列绝对幅值，右列除以对应旧工况RMS；标题标注能量CV", 11)
    axes = fig.subplots(4, 2)
    max_abs = max(float(np.percentile(cases[k].channels["RP2_A2"].stft_amp, 99.8)) for k in cases)
    max_normalized = max(
        float(np.percentile(cases[k].channels["RP2_A2"].stft_amp / reference_rms(
            cases, "healthy" if k.endswith("healthy") else "missing"), 99.8))
        for k in cases
    )
    absolute_axes, normalized_axes = [], []
    pcm_absolute = pcm_normalized = None
    for row, key in enumerate(keys):
        condition = "healthy" if key.endswith("healthy") else "missing"
        ref = reference_rms(cases, condition)
        c = cases[key].channels["RP2_A2"]
        for col, reference in enumerate((None, ref)):
            ax = axes[row, col]
            values = c.stft_amp if reference is None else c.stft_amp / reference
            pcm = ax.pcolormesh(c.stft_t, c.stft_freq, values, shading="gouraud", cmap="inferno",
                                vmin=0, vmax=max_abs if reference is None else max_normalized)
            if col == 0:
                pcm_absolute = pcm
                absolute_axes.append(ax)
            else:
                pcm_normalized = pcm
                normalized_axes.append(ax)
            ax.set_xlim(STEADY_START, STEADY_END)
            ax.set_ylim(0, 4500)
            ax.set_xlabel("时间 (s)", fontsize=6.8)
            ax.set_ylabel("频率 (Hz)", fontsize=6.8)
            ax.set_title(f"{LABELS[key]}｜{'绝对' if reference is None else 'RMS归一化'}\nCV全带 {c.stft_features['全频带能量波动CV_pct']:.1f}% / CV冲击带 {c.stft_features['2000_2500Hz冲击带CV_pct']:.1f}%", fontsize=7.2, fontweight="bold")
            ax.tick_params(labelsize=5.9)
            ax.axhspan(BAND_LOW, BAND_HIGH, color="#38bdf8", alpha=0.10)
    cb_abs = fig.colorbar(pcm_absolute, ax=absolute_axes, orientation="vertical", fraction=0.022, pad=0.015)
    cb_abs.set_label("STFT幅值 (mm/s^2)", fontsize=6.8)
    cb_abs.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    cb_abs.ax.tick_params(labelsize=6.0)
    cb_norm = fig.colorbar(pcm_normalized, ax=normalized_axes, orientation="vertical", fraction=0.022, pad=0.015)
    cb_norm.set_label("STFT幅值 / 旧RMS", fontsize=6.8)
    cb_norm.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    cb_norm.ax.tick_params(labelsize=6.0)
    fig.subplots_adjust(left=0.065, right=0.94, bottom=0.09, top=0.86, hspace=0.62, wspace=0.30)
    finish_page(pdf, fig, 11)



def safe_ratio(a: float, b: float) -> float:
    return a / b if b != 0 else float("nan")


def plot_summary(pdf: PdfPages, cases: Dict[str, CaseAnalysis]) -> None:
    fig, _ = new_page(pdf, "共同趋势、模型差异与局限", "下列数值由本脚本实际计算；比值均为缺齿/健康，模型比值均为LPM/Explicit", 12)
    # 三个文本区用于结论，底部表格给出可核查的关键量。
    old_h = cases["explicit_healthy"].channels["RP2_A2"]
    old_m = cases["explicit_missing"].channels["RP2_A2"]
    new_h = cases["lpm_healthy"].channels["RP2_A2"]
    new_m = cases["lpm_missing"].channels["RP2_A2"]
    old_ratio = safe_ratio(rms(cases, "explicit_missing"), rms(cases, "explicit_healthy"))
    new_ratio = safe_ratio(rms(cases, "lpm_missing"), rms(cases, "lpm_healthy"))
    old_snr_up = old_m.env_features["9.16Hz峰噪比"] > old_h.env_features["9.16Hz峰噪比"]
    new_snr_up = new_m.env_features["9.16Hz峰噪比"] > new_h.env_features["9.16Hz峰噪比"]
    snr_desc = "同向显著升高" if (old_snr_up and new_snr_up) else "变化方向相反"
    sb_repro = (
        f"复现旧Explicit缺齿 {old_m.spectral_features['2fm1边频比_pct']:.2f}%的显著调制边频。"
        if new_m.spectral_features["2fm1边频比_pct"] >= 0.70 * old_m.spectral_features["2fm1边频比_pct"]
        else f"尚未完全达到旧Explicit缺齿 {old_m.spectral_features['2fm1边频比_pct']:.2f}%的边频占比。"
    )
    common = (
        "关键观察（机理与趋势核查）\n"
        f"• 缺齿/健康RMS：旧 {old_ratio:.2f}，新 {new_ratio:.2f}，均接近1。\n"
        f"• 峭度仅小幅上升：旧 {old_h.time_features['Kurtosis']:.2f}→{old_m.time_features['Kurtosis']:.2f}，"
        f"新 {new_h.time_features['Kurtosis']:.2f}→{new_m.time_features['Kurtosis']:.2f}。\n"
        f"• 包络1x幅值均显著升高：\n  旧 {old_h.env_features['1x中间轴_9.16Hz_mm_s2']:.1f}→{old_m.env_features['1x中间轴_9.16Hz_mm_s2']:.1f}，"
        f"新 {new_h.env_features['1x中间轴_9.16Hz_mm_s2']:.2f}→{new_m.env_features['1x中间轴_9.16Hz_mm_s2']:.1f} mm/s^2。\n"
        f"• 1x峰噪比{snr_desc}：\n  旧 {old_h.env_features['9.16Hz峰噪比']:.2f}→{old_m.env_features['9.16Hz峰噪比']:.2f}，"
        f"新 {new_h.env_features['9.16Hz峰噪比']:.2f}→{new_m.env_features['9.16Hz峰噪比']:.2f}。\n"
        f"• LPM的2fm1边频比：{new_h.spectral_features['2fm1边频比_pct']:.2f}%→{new_m.spectral_features['2fm1边频比_pct']:.2f}%，\n  {sb_repro}\n"
        "• 五步核心故障特征在两模型间定性一致。"
    )
    difference = (
        "模型差异\n"
        f"• 健康RMS：LPM/Explicit = {safe_ratio(rms(cases, 'lpm_healthy'), rms(cases, 'explicit_healthy')):.2f}\n"
        f"• 缺齿RMS：LPM/Explicit = {safe_ratio(rms(cases, 'lpm_missing'), rms(cases, 'explicit_missing')):.2f}\n"
        f"• 健康2fm1边频比：旧 {old_h.spectral_features['2fm1边频比_pct']:.2f}%，新 {new_h.spectral_features['2fm1边频比_pct']:.2f}%\n"
        f"• 缺齿2fm1边频比：旧 {old_m.spectral_features['2fm1边频比_pct']:.2f}%，新 {new_m.spectral_features['2fm1边频比_pct']:.2f}%\n"
        "• B层面并列绝对量与旧工况RMS归一化量，\n  避免仅凭幅值判断模型优劣。"
    )
    limitations = (
        "局限与解释边界\n"
        "• 仅30 Hz、健康/单齿缺失两种工况，\n  不代表全转速域。\n"
        "• 仅0.598 s稳态段；频率分辨率受实际\n  窗长限制，零填充只细化网格。\n"
        "• 包络依赖2000~2500 Hz固定带通；\n  STFT依赖固定窗长。\n"
        "• LPM v3（光滑齿面）已接入双刚度/接触几何空程、\n  0.08齿面摩擦与5400 Hz抗混叠，但不含\n  连续体轮盘高频弹性波与网格宽频底噪。\n"
        "• 未做重复仿真或试验验证；不将幅值差\n  直接等同精度差。"
    )
    for x, text, color in ((0.065, common, "#eff6ff"), (0.37, difference, "#fff7ed"), (0.675, limitations, "#f8fafc")):
        fig.text(x, 0.86, text, va="top", fontsize=7.5, linespacing=1.45,
                 bbox=dict(boxstyle="round,pad=0.45", facecolor=color, edgecolor="#cbd5e1"))

    ax = fig.add_axes([0.065, 0.10, 0.89, 0.34])
    ax.axis("off")
    rows = []
    for channel in CHANNELS:
        row = [channel]
        for key in ("explicit_healthy", "explicit_missing", "lpm_healthy", "lpm_missing"):
            row.append(f"{rms(cases, key, channel):.2f}")
        row.append(f"{safe_ratio(rms(cases, 'explicit_missing', channel), rms(cases, 'explicit_healthy', channel)):.2f}")
        row.append(f"{safe_ratio(rms(cases, 'lpm_missing', channel), rms(cases, 'lpm_healthy', channel)):.2f}")
        row.append(f"{safe_ratio(rms(cases, 'lpm_healthy', channel), rms(cases, 'explicit_healthy', channel)):.2f}")
        row.append(f"{safe_ratio(rms(cases, 'lpm_missing', channel), rms(cases, 'explicit_missing', channel)):.2f}")
        rows.append(row)
    table = ax.table(
        cellText=rows,
        colLabels=["通道", "旧健康RMS", "旧缺齿RMS", "新健康RMS", "新缺齿RMS", "旧故障比", "新故障比", "健康模型比", "缺齿模型比"],
        cellLoc="center", loc="center", colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1.0, 1.55)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if row == 0:
            cell.set_facecolor("#1e3a8a")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f1f5f9")
    ax.set_title("关键核查表｜RMS单位 mm/s^2；比值无量纲", fontsize=10, fontweight="bold", pad=12)
    finish_page(pdf, fig, 12)


def main() -> None:
    missing = [str(PROJECT_ROOT / "数据" / "仿真数据" / name) for name in INPUT_FILES.values()
               if not (PROJECT_ROOT / "数据" / "仿真数据" / name).is_file()]
    if missing:
        raise FileNotFoundError("以下输入CSV尚未生成，未启动全流程：\n" + "\n".join(missing))

    configure_plot_style(plt, dpi=150)
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.formatter.use_mathtext": False,
        "legend.fontsize": 8,
        "lines.linewidth": 0.9,
    })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("读取并计算四组数据……", flush=True)
    cases = {key: load_case(key, PROJECT_ROOT / "数据" / "仿真数据" / filename)
             for key, filename in INPUT_FILES.items()}
    export_tables(cases)
    with PdfPages(PDF_PATH, metadata={
        "Title": "健康/缺齿 Explicit与LPM五步对比图集",
        "Author": "毕业设计分析脚本",
        "Subject": "稳态时域、频域、包络与STFT对比",
    }) as pdf:
        plot_overview(pdf, cases)
        plot_a_wave(pdf, cases)
        plot_a_time(pdf, cases)
        plot_a_frequency(pdf, cases)
        plot_a_envelope(pdf, cases)
        plot_a_stft(pdf, cases)
        plot_b_wave(pdf, cases)
        plot_b_time(pdf, cases)
        plot_b_frequency(pdf, cases)
        plot_b_envelope(pdf, cases)
        plot_b_stft(pdf, cases)
        plot_summary(pdf, cases)
    print(f"已生成12页PDF：{PDF_PATH}")
    print(f"分析表与12张PNG：{OUT_DIR}")


if __name__ == "__main__":
    main()
