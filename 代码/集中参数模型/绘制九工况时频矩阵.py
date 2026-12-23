# -*- coding: utf-8 -*-
"""
第一级直齿轮副（29/95）多转速 × 多负载（10/20/30 Hz × 10/20/30 N·m，共 9 组运行工况）
三健康状态（健康 / 50% 齿根裂纹 / 15 号单齿缺失）STFT 时频矩阵仿真与绘图脚本。

物理口径：
1. 直接从第一阶段高分辨率 2D（0.05 mm 固定网格旋转，120 点/齿距）735 个相位的原始 M-θ 曲线，
   按目标负载 T = 10 / 20 / 30 N·m 精确提取局部切线刚度 km_tan(T)、弹性割线刚度 km_el_sec(T)、
   纯弹性 STE 与统一零点标定的独立几何脱啮空程 gap_loa（11400 点全周期零插值拼接）。
2. 在各转速（10 / 20 / 30 Hz）与各负载（10 / 20 / 30 N·m）下驱动 6 自由度弯扭耦合集中参数动力学模型，
   统一对齐第 1 次故障齿啮合时刻（t = 0.1432 s），截取 0.05 ~ 1.05 s（1.00 s 稳态窗口：
   10 Hz 含 3 次冲击、20 Hz 含 6 次冲击、30 Hz 含 9 次冲击）计算从动大齿轮竖向振动加速度 STFT。
3. 输出：
   - 三套 3×3 转速-负载 STFT 时频总览大图（健康 / 50% 齿根裂纹 / 单齿缺失，全局统一 dB 色标）
   - 27 组工况定量特征与时频指标汇总表 CSV

用法：
  .venv/bin/python 代码/集中参数模型/绘制九工况时频矩阵.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt, stft

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
STAGE1_DIR = PROJECT_ROOT / "代码" / "准静态2D"
for p in (SCRIPT_DIR, STAGE1_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from 参数配置 import Stage1Config  # noqa: E402
from 啮合激励 import FaultCase, PeriodicStiffnessTable  # noqa: E402
from 动力学模型 import Stage1LPM  # noqa: E402
from 汇总正式全周期 import (  # noqa: E402
    FULL_CYCLE_PTS,
    PTS_PER_PITCH,
    RB1_MM,
    TOOTH15_BASE_IDX,
    Z1,
    Z2,
    extract_at_torque,
    load_case_raw,
)

SPEEDS_HZ: Tuple[float, ...] = (10.0, 20.0, 30.0)
TORQUES_NM: Tuple[float, ...] = (10.0, 20.0, 30.0)
CASES: Tuple[Tuple[FaultCase, str], ...] = (
    ("healthy", "健康"),
    ("crack", "50%齿根裂纹"),
    ("missing", "单齿缺失"),
)

FS = 12800.0
SIM_DURATION_S = 1.12
WARMUP_S = 0.20
PAD_START_S = 0.02
PAD_END_S = 1.08
VIEW_START_S = 0.05
VIEW_END_S = 1.05
RK4_SUBSTEPS = 16

TABLE_PERIOD_RAD = float(Z2) * (2.0 * math.pi / float(Z1))
SLOT_CENTER_IDX = 1825
SLOT_PHASE_RAD = SLOT_CENTER_IDX * (TABLE_PERIOD_RAD / float(FULL_CYCLE_PTS))
TARGET_FIRST_IMPACT_S = 0.1432

CACHE_NPZ = PROJECT_ROOT / "数据" / "集中参数_正式" / "LPM_三状态九工况_10_20_30Hz_10_20_30Nm.npz"
OUT_DIR = PROJECT_ROOT / "数据" / "成果" / "第二阶段LPM正式" / "九工况时频矩阵"


def setup_style() -> None:
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Hiragino Sans GB",
        "STHeiti",
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["mathtext.fontset"] = "stixsans"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 180


def build_multiload_tables() -> Dict[Tuple[str, int], PeriodicStiffnessTable]:
    """从 735 条第一阶段高分辨率 2D 原始 M-θ 曲线构建 3 状态 × 3 负载（10/20/30 N·m）的 11400 点全周期激励表。"""
    raw_by_case = {
        "healthy": load_case_raw("healthy"),
        "crack": load_case_raw("crack"),
        "missing": load_case_raw("missing"),
    }
    h_core_onsets = [
        it["theta_onset_rad"]
        for it in raw_by_case["healthy"]
        if 0 <= it["phase_idx"] < PTS_PER_PITCH
    ]
    theta_zero_ref = float(np.mean(h_core_onsets))

    period_rad = TABLE_PERIOD_RAD
    phase_rad = np.arange(FULL_CYCLE_PTS, dtype=np.float64) * (period_rad / float(FULL_CYCLE_PTS))
    dphase = period_rad / float(FULL_CYCLE_PTS)

    tables: Dict[Tuple[str, int], PeriodicStiffnessTable] = {}

    for T_nm in TORQUES_NM:
        t_int = int(round(T_nm))
        h_items = [
            it for it in raw_by_case["healthy"] if 0 <= it["phase_idx"] < PTS_PER_PITCH
        ]
        h_items.sort(key=lambda x: x["phase_idx"])
        assert len(h_items) == PTS_PER_PITCH

        h_km = np.empty(PTS_PER_PITCH, dtype=np.float64)
        h_ka = np.empty(PTS_PER_PITCH, dtype=np.float64)
        h_ste = np.empty(PTS_PER_PITCH, dtype=np.float64)
        h_gap = np.empty(PTS_PER_PITCH, dtype=np.float64)

        for idx, it in enumerate(h_items):
            onset = float(it["theta_onset_rad"])
            gap_rad = max(0.0, onset - theta_zero_ref)
            res = extract_at_torque(it["th"], it["m_fwd"], T_nm, theta_zero_ref, onset)
            if not (res["reached"] and np.isfinite(res["km_tan_N_m"]) and np.isfinite(res["km_el_sec_N_m"])):
                raise RuntimeError(f"健康相位 {idx} 在 {T_nm} N·m 提取失败")
            h_km[idx] = res["km_tan_N_m"]
            h_ka[idx] = res["km_el_sec_N_m"]
            h_ste[idx] = res["ste_elastic_rad"] * RB1_MM * 1.0e-3
            h_gap[idx] = gap_rad * RB1_MM * 1.0e-3

        for case, case_cn in CASES:
            km_full = np.tile(h_km, Z2)
            ka_full = np.tile(h_ka, Z2)
            ste_full = np.tile(h_ste, Z2)
            gap_full = np.tile(h_gap, Z2)

            if case != "healthy":
                for it in raw_by_case[case]:
                    k = int(it["phase_idx"])
                    fidx = (TOOTH15_BASE_IDX + k) % FULL_CYCLE_PTS
                    onset = float(it["theta_onset_rad"])
                    gap_rad = max(0.0, onset - theta_zero_ref)
                    res = extract_at_torque(it["th"], it["m_fwd"], T_nm, theta_zero_ref, onset)
                    if not (res["reached"] and np.isfinite(res["km_tan_N_m"]) and np.isfinite(res["km_el_sec_N_m"])):
                        raise RuntimeError(f"{case} 相位 {k} 在 {T_nm} N·m 提取失败")
                    km_full[fidx] = res["km_tan_N_m"]
                    ka_full[fidx] = res["km_el_sec_N_m"]
                    ste_full[fidx] = res["ste_elastic_rad"] * RB1_MM * 1.0e-3
                    gap_full[fidx] = gap_rad * RB1_MM * 1.0e-3

            degap_dphi = (np.roll(gap_full, -1) - np.roll(gap_full, 1)) / (2.0 * dphase)
            a1 = np.maximum(2.0 * ka_full - km_full, 0.25 * ka_full)
            a2 = (ka_full - a1) / np.maximum(ste_full, 1.0e-9)
            max_gap_m = float(np.max(gap_full))
            sig = hashlib.sha256(km_full.tobytes() + gap_full.tobytes()).hexdigest()

            tables[(case, t_int)] = PeriodicStiffnessTable(
                name=f"Stage1_FE2Dv2_{case}_{t_int}Nm",
                period_rad=period_rad,
                phase_rad=phase_rad.copy(),
                km_n_m=km_full,
                ka_n_m=ka_full,
                ste_m=ste_full,
                egap_m=gap_full,
                degap_dphi_m_rad=degap_dphi,
                a1_n_m=a1,
                a2_n_m2=a2,
                km_mean=float(np.mean(km_full)),
                ka_mean=float(np.mean(ka_full)),
                max_fault_gap_m=max_gap_m,
                mesh_profile_scale=1.0,
                dphase=dphase,
                n_pts=FULL_CYCLE_PTS,
                source_desc=f"Abaqus 2D 0.05mm 原始曲线直提 {case_cn} ({t_int} N·m, 11400点)",
                backend="2d_fe_v2_multiload",
                model_dimension="2d",
                source_path=str((PROJECT_ROOT / "数据" / "准静态2D_正式" / case / "原始曲线").resolve()),
                source_sha256=sig,
                n_pts_per_pitch=PTS_PER_PITCH,
                data_semantics=f"2d_v2_fixed_mesh_{t_int}Nm_11400pt",
            )
    return tables


def predicted_impact_times(f_in_hz: float) -> np.ndarray:
    omega_in = 2.0 * math.pi * f_in_hz
    period_s = TABLE_PERIOD_RAD / omega_in
    times = TARGET_FIRST_IMPACT_S + np.arange(15, dtype=np.float64) * period_s
    return times[(times >= VIEW_START_S) & (times <= VIEW_END_S)]


def _simulate_single_job(
    args: Tuple[str, float, float, PeriodicStiffnessTable]
) -> Tuple[str, int, int, np.ndarray, np.ndarray, np.ndarray, float]:
    case, f_hz, t_nm, tbl = args
    s_int = int(round(f_hz))
    t_int = int(round(t_nm))

    cfg = Stage1Config(
        input_freq_hz=f_hz,
        output_load_torque_nm=t_nm,
        warmup_s=WARMUP_S,
    )
    omega_in = cfg.omega_in
    init_phase = (SLOT_PHASE_RAD - omega_in * TARGET_FIRST_IMPACT_S) % TABLE_PERIOD_RAD

    model = Stage1LPM(cfg=cfg, case=case, stage1_table=tbl)
    res = model.simulate(
        duration_s=SIM_DURATION_S,
        fs_out_hz=FS,
        solver="rk4",
        rk4_substeps=RK4_SUBSTEPS,
        initial_phase_rad=init_phase,
    )
    modal = model.compute_modal_frequencies(fix_pinion_rotation=True)
    fn3_hz = float(modal.frequencies_hz[2])
    return (
        case,
        s_int,
        t_int,
        res["t"].astype(np.float64),
        res["RP2_A2"].astype(np.float64),
        res["Fm"].astype(np.float64),
        fn3_hz,
    )


def run_or_load_simulations(force_rerun: bool = False) -> dict:
    if CACHE_NPZ.is_file() and not force_rerun:
        npz = np.load(CACHE_NPZ)
        return {k: npz[k] for k in npz.files}

    print("1) 正在从 735 条第一阶段原始 M-θ 曲线提取 10 / 20 / 30 N·m 全周期激励表...", flush=True)
    t0 = time.perf_counter()
    tables = build_multiload_tables()
    print(f"   激励表构建完成 ({time.perf_counter() - t0:.2f} s)", flush=True)

    jobs = []
    for case, _ in CASES:
        for f_hz in SPEEDS_HZ:
            for t_nm in TORQUES_NM:
                jobs.append((case, f_hz, t_nm, tables[(case, int(round(t_nm)))]))

    workers = min(len(jobs), max(1, (os.cpu_count() or 4) - 1))
    print(f"2) 正在计算 27 组集中参数动力学仿真 (substeps={RK4_SUBSTEPS})...", flush=True)
    t1 = time.perf_counter()
    payload: Dict[str, np.ndarray] = {}
    t_ref = None

    def _record_result(idx: int, item: tuple) -> None:
        nonlocal t_ref
        case, s_int, t_int, t_arr, rp2_a2, fm, fn3_hz = item
        if t_ref is None:
            t_ref = t_arr
            payload["t"] = t_ref
        key = f"{case}_{s_int}Hz_{t_int}Nm"
        payload[f"{key}_RP2_A2"] = rp2_a2
        payload[f"{key}_Fm"] = fm
        payload[f"{key}_fn3_hz"] = np.array([fn3_hz], dtype=np.float64)
        if idx % 3 == 0 or idx == len(jobs):
            print(f"   已完成 {idx}/{len(jobs)} 组 ({time.perf_counter() - t1:.1f} s)", flush=True)

    try:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, item in enumerate(ex.map(_simulate_single_job, jobs), start=1):
                _record_result(idx, item)
    except PermissionError:
        for idx, job in enumerate(jobs, start=1):
            _record_result(idx, _simulate_single_job(job))

    CACHE_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_NPZ, **payload)
    print(f"   仿真缓存已保存至: {CACHE_NPZ.relative_to(PROJECT_ROOT)}", flush=True)
    return payload


def compute_stft_and_metrics(payload: dict) -> Tuple[dict, pd.DataFrame, float, float]:
    t = payload["t"]
    mpad = (t >= PAD_START_S) & (t <= PAD_END_S)
    mview = (t >= VIEW_START_S) & (t <= VIEW_END_S)
    t_pad = t[mpad]
    st_local = (t_pad >= VIEW_START_S) & (t_pad <= VIEW_END_S)

    nperseg, noverlap, nfft = 256, 240, 512
    stft_map: dict = {}
    rows: List[dict] = []
    global_max_db = -200.0

    sos_hi = butter(4, [2000.0 / (0.5 * FS), 2500.0 / (0.5 * FS)], btype="bandpass", output="sos")

    for case, case_cn in CASES:
        for f_hz in SPEEDS_HZ:
            s_int = int(round(f_hz))
            fm1 = Z1 * f_hz
            f_mid = f_hz * Z1 / float(Z2)
            t_period = 1.0 / f_mid
            for t_nm in TORQUES_NM:
                t_int = int(round(t_nm))
                key = f"{case}_{s_int}Hz_{t_int}Nm"
                h_key = f"healthy_{s_int}Hz_{t_int}Nm"
                sig_full = payload[f"{key}_RP2_A2"]
                h_sig_full = payload[f"{h_key}_RP2_A2"]
                fm_full = payload[f"{key}_Fm"]
                fn3_hz = float(payload[f"{key}_fn3_hz"][0])

                x_st = sig_full[mview] - float(np.mean(sig_full[mview]))
                xh_st = h_sig_full[mview] - float(np.mean(h_sig_full[mview]))
                res_peak = float(np.max(np.abs(x_st - xh_st)))
                rms = float(np.sqrt(np.mean(x_st ** 2)))
                peak = float(np.max(np.abs(x_st)))
                kurt = float(np.mean(x_st ** 4) / max(np.mean(x_st ** 2) ** 2, 1e-24))

                fm_st = fm_full[mview]
                fm_min = float(np.min(fm_st))
                fm_max = float(np.max(fm_st))
                disengaged_pct = float(100.0 * np.mean(fm_st <= 1e-6))

                xf_hi = sosfiltfilt(sos_hi, sig_full - float(np.mean(sig_full[mview])))
                env_hi = np.abs(hilbert(xf_hi))[mview]
                env_hi_peak = float(np.max(env_hi))

                x_pad = sig_full[mpad].copy()
                x_pad -= float(np.mean(x_pad[st_local]))
                f_s, ts, zxx = stft(
                    x_pad,
                    fs=FS,
                    window="hann",
                    nperseg=nperseg,
                    noverlap=noverlap,
                    nfft=nfft,
                    boundary=None,
                )
                ts = float(t_pad[0]) + ts
                mk = (ts >= VIEW_START_S) & (ts <= VIEW_END_S)
                ts = ts[mk]
                amp = np.abs(zxx[:, mk]) * 2.0
                amp_db = 20.0 * np.log10(np.maximum(amp, 1.0e-6))
                m_4k5 = f_s <= 4500.0

                m_inter = (f_s >= 2000.0) & (f_s <= 2500.0)
                stft_hi_peak = float(np.max(amp[m_inter]))
                max_db_cur = float(np.max(amp_db[m_4k5]))
                global_max_db = max(global_max_db, max_db_cur)

                stft_map[(case, s_int, t_int)] = {
                    "f_s": f_s[m_4k5],
                    "ts": ts,
                    "amp_db": amp_db[m_4k5],
                    "max_db": max_db_cur,
                    "rms": rms,
                    "peak": peak,
                    "res_peak": res_peak,
                    "kurt": kurt,
                    "fm_min": fm_min,
                    "fm_max": fm_max,
                    "stft_hi_peak": stft_hi_peak,
                    "fn3_hz": fn3_hz,
                    "fm1": fm1,
                    "f_mid": f_mid,
                    "t_period": t_period,
                }

                rows.append(
                    {
                        "状态": case_cn,
                        "case": case,
                        "输入转速_Hz": s_int,
                        "负载力矩_Nm": t_int,
                        "啮合基频_Hz": round(fm1, 1),
                        "大轮故障转频_Hz": round(f_mid, 3),
                        "故障冲击周期_s": round(t_period, 4),
                        "第3阶固有频率_Hz": round(fn3_hz, 2),
                        "加速度RMS_m_s2": round(rms, 3),
                        "加速度峰值_m_s2": round(peak, 3),
                        "故障残差冲击峰值_m_s2": round(res_peak, 3),
                        "峭度_Kurtosis": round(kurt, 3),
                        "STFT峰值_dB": round(max_db_cur, 2),
                        "STFT_2000_2500Hz幅值峰_m_s2": round(stft_hi_peak, 3),
                        "包络_2000_2500Hz峰值_m_s2": round(env_hi_peak, 3),
                        "最小啮合力_N": round(fm_min, 2),
                        "最大啮合力_N": round(fm_max, 2),
                        "脱啮时间占比_%": round(disengaged_pct, 3),
                    }
                )

    df = pd.DataFrame(rows)
    vmax = float(math.ceil((global_max_db + 0.5) * 2.0) / 2.0)
    vmin = vmax - 58.0
    return stft_map, df, vmin, vmax


def plot_3x3_stft_matrix(
    case: FaultCase,
    case_cn: str,
    stft_map: dict,
    vmin: float,
    vmax: float,
    out_path: Path,
) -> Path:
    fig = plt.figure(figsize=(15.8, 10.6))
    gs = fig.add_gridspec(
        3,
        4,
        width_ratios=[1.0, 1.0, 1.0, 0.032],
        hspace=0.28,
        wspace=0.14,
        left=0.075,
        right=0.935,
        top=0.892,
        bottom=0.070,
    )

    pcm_ref = None
    for r_idx, f_hz in enumerate(SPEEDS_HZ):
        s_int = int(round(f_hz))
        rpm = int(round(f_hz * 60.0))
        fm1 = Z1 * f_hz
        impacts = predicted_impact_times(f_hz)
        t_period = 95.0 / (29.0 * f_hz)

        if s_int == 10:
            harm_orders = (1, 2, 3, 6)
        else:
            harm_orders = (1, 2, 3, 4, 5)

        for c_idx, t_nm in enumerate(TORQUES_NM):
            t_int = int(round(t_nm))
            info = stft_map[(case, s_int, t_int)]
            ax = fig.add_subplot(gs[r_idx, c_idx])

            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#cbd5e1")
                sp.set_linewidth(0.8)
            ax.grid(False)

            pcm_ref = ax.pcolormesh(
                info["ts"],
                info["f_s"],
                info["amp_db"],
                shading="gouraud",
                cmap="inferno",
                vmin=vmin,
                vmax=vmax,
            )

            # 仅在 30 Hz 行标注 2000~2500 Hz 谐波间无载波纯冲击监测带
            if s_int == 30:
                ax.axhspan(2000.0, 2500.0, color="#38bdf8", alpha=0.13)
                if c_idx == 0:
                    ax.text(
                        0.072,
                        2250.0,
                        "2000~2500 Hz 谐波间冲击带",
                        color="#bae6fd",
                        fontsize=7.5,
                        va="center",
                    )

            # 水平啮合倍频参考线（顶部 4350 Hz 标签置于虚线下方，零裁切）
            for k in harm_orders:
                fk = k * fm1
                if fk <= 4400.0:
                    ax.axhline(fk, color="white", linestyle=":", linewidth=0.72, alpha=0.55)
                    if c_idx == 2:
                        y_txt = fk - 165.0 if fk >= 4200.0 else fk + 55.0
                        ax.text(
                            1.036,
                            y_txt,
                            f"{k}倍啮合 ({int(fk)} Hz)",
                            color="white",
                            fontsize=7.1,
                            ha="right",
                            alpha=0.90,
                        )

            if case in ("crack", "missing"):
                ls_imp = "-." if case == "missing" else ":"
                alp_imp = 0.58 if case == "missing" else 0.42
                for tc in impacts:
                    ax.axvline(tc, color="#fde047", linestyle=ls_imp, linewidth=0.78, alpha=alp_imp)

            if case == "healthy":
                badge = f"RMS = {info['rms']:.1f} m/s$^2$\n峰值 = {info['peak']:.1f} m/s$^2$"
            elif case == "crack":
                badge = (
                    f"RMS = {info['rms']:.1f} m/s$^2$ | 峭度 = {info['kurt']:.2f}\n"
                    f"裂纹微冲击增量 = ±{info['res_peak']:.1f} m/s$^2$"
                )
            else:
                dis_tag = "完全脱啮踏空" if info["fm_min"] <= 1e-3 else f"角外接触最小力 {info['fm_min']:.0f} N"
                badge = (
                    f"峰值 = {info['peak']:.0f} m/s$^2$ | 峭度 = {info['kurt']:.2f}\n"
                    f"最大撞击力 = {info['fm_max']:.0f} N（{dis_tag}）"
                )
            ax.text(
                0.070,
                4330.0,
                badge,
                color="#f8fafc",
                fontsize=7.5,
                va="top",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.26", facecolor="#0f172a", alpha=0.72, edgecolor="#475569", lw=0.6),
            )

            ax.set_xlim(VIEW_START_S, VIEW_END_S)
            ax.set_ylim(0, 4500)
            ax.set_xticks(np.arange(0.05, 1.051, 0.20))
            ax.set_yticks(np.arange(0, 4501, 1000))
            ax.tick_params(labelsize=8.5)

            if r_idx < 2:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("仿真时间 (s)（统一 1.00 s 稳态窗）", fontsize=9.3)

            if c_idx > 0:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(
                    f"输入 {s_int} Hz ({rpm} r/min)\n频率 (Hz)",
                    fontsize=9.3,
                    fontweight="bold",
                )

            sub_title = f"{s_int} Hz · {t_int} N·m（啮合基频 {int(fm1)} Hz，每 {t_period:.3f} s 一转）"
            if r_idx == 0:
                fn_mean = int(round(t_nm / (RB1_MM * 1e-3 * Z2 / Z1)))
                col_hdr = f"负载力矩 {t_int} N·m（理论平均啮合力 {fn_mean} N）\n"
                ax.set_title(col_hdr + sub_title, fontsize=9.5, fontweight="bold", pad=7)
            else:
                ax.set_title(sub_title, fontsize=9.1, fontweight="bold", loc="left", pad=4)

    cax = fig.add_subplot(gs[:, 3])
    cbar = fig.colorbar(pcm_ref, cax=cax)
    cbar.set_label(f"振动加速度短时傅里叶幅值 (dB，三状态 27 工况统一色标 {vmin:.1f} ~ {vmax:.1f} dB)", fontsize=9.8)

    subtitle_map = {
        "healthy": "仅呈现平稳的水平啮合倍频亮带；随转速升高倍频线性上移并激发近共振带（825 / 1724 Hz），随负载增大稳态幅值成比例抬升",
        "crack": "15 号齿根 50% 裂纹：水平啮合带占主导，黄虚线处出现随转速变密（3→6→9 次/秒）、随负载单调增强的周期微冲击",
        "missing": "15 号齿单齿缺失：重啮合触发贯穿全频带的竖向冲击条纹（3→6→9 次/秒）；10 N·m 轻载完全脱啮踏空，20~30 N·m 重载由变形提前角外接续但最大撞击力升至 588~819 N",
    }
    fig.suptitle(
        f"从动大齿轮竖向振动加速度 STFT 时频矩阵 —— 【{case_cn}】（10/20/30 Hz × 10/20/30 N·m，共 9 组）\n"
        f"{subtitle_map[case]}",
        fontsize=11.8,
        fontweight="bold",
        y=0.968,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    payload = run_or_load_simulations(force_rerun=False)
    stft_map, df, vmin, vmax = compute_stft_and_metrics(payload)

    csv_path = OUT_DIR / "表_三状态九工况振动特征与时频指标汇总.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n已保存 27 组工况定量特征汇总表: {csv_path.relative_to(PROJECT_ROOT)}")
    print(f"全局统一 STFT 色标范围: [{vmin:.1f}, {vmax:.1f}] dB\n")

    print("=== 三状态九工况核心指标检查 ===")
    print(
        df[
            [
                "状态",
                "输入转速_Hz",
                "负载力矩_Nm",
                "加速度RMS_m_s2",
                "加速度峰值_m_s2",
                "故障残差冲击峰值_m_s2",
                "峭度_Kurtosis",
                "最小啮合力_N",
                "最大啮合力_N",
            ]
        ].to_string(index=False)
    )

    file_names = {
        "healthy": "图A_九工况STFT时频矩阵_健康_10_20_30Hz_10_20_30Nm.png",
        "crack": "图B_九工况STFT时频矩阵_50%齿根裂纹_10_20_30Hz_10_20_30Nm.png",
        "missing": "图C_九工况STFT时频矩阵_单齿缺失_10_20_30Hz_10_20_30Nm.png",
    }
    for case, case_cn in CASES:
        out_p = plot_3x3_stft_matrix(case, case_cn, stft_map, vmin, vmax, OUT_DIR / file_names[case])
        print(f"已生成 3×3 时频矩阵图: {out_p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
