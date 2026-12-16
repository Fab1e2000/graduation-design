# -*- coding: utf-8 -*-
"""导出第一级 LPM 健康/缺齿四通道波形，并执行步长收敛与缺齿相位检查。"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from 参数配置 import Stage1Config  # noqa: E402
from 动力学模型 import Stage1LPM  # noqa: E402

DATA_DIR = PROJECT_ROOT / "数据" / "仿真数据"
META_PATH = DATA_DIR / "LPM_相位对齐与计算元数据.json"
FS = 12800.0
DURATION_S = 0.65
TRIM_START_S = 0.05
TRIM_END_S = 0.648
CHANNELS = ["RP1_A1", "RP2_A1", "RP1_A2", "RP2_A2"]
SLOT_PHASE_RAD = 15.5 * 2.0 * math.pi / 29.0
TABLE_PERIOD_RAD = 95.0 * 2.0 * math.pi / 29.0
OLD_IMPACTS_S = np.array([0.1432, 0.2521, 0.3613, 0.4708, 0.5800])
BASE_INITIAL_PHASE_RAD = (SLOT_PHASE_RAD - 2.0 * math.pi * 30.0 * OLD_IMPACTS_S[0]) % TABLE_PERIOD_RAD


def steady_rms(result: dict, case: str, substeps: int) -> dict[str, float]:
    model = Stage1LPM(cfg=Stage1Config(), case=case)
    res = model.simulate(
        duration_s=DURATION_S,
        fs_out_hz=FS,
        solver="rk4",
        rk4_substeps=substeps,
        initial_phase_rad=current_phase(case),
    )
    mask = (res["t"] >= TRIM_START_S) & (res["t"] <= TRIM_END_S)
    return {ch: float(np.sqrt(np.mean(res[ch][mask] ** 2))) for ch in CHANNELS}


def current_phase(case: str) -> float:
    return FINAL_PHASE if case == "missing" else 0.0


def simulate(case: str, substeps: int) -> dict:
    return Stage1LPM(cfg=Stage1Config(), case=case).simulate(
        duration_s=DURATION_S,
        fs_out_hz=FS,
        solver="rk4",
        rk4_substeps=substeps,
        initial_phase_rad=current_phase(case),
    )


def slot_event_times(phase_rad: float) -> np.ndarray:
    omega = 2.0 * math.pi * 30.0
    first = ((SLOT_PHASE_RAD - phase_rad) % TABLE_PERIOD_RAD) / omega
    return first + np.arange(7) * TABLE_PERIOD_RAD / omega


def envelope_impact_times(res: dict, phase_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """在预测槽中心附近提取 2–2.5 kHz 包络峰值，避免把其他啮合峰当作缺齿事件。"""
    x = res["RP2_A2"]
    b, a = butter(4, [2000.0 / (FS / 2.0), 2500.0 / (FS / 2.0)], btype="bandpass")
    xf = filtfilt(b, a, x)
    env = np.abs(hilbert(xf - np.mean(xf)))
    predicted = slot_event_times(phase_rad)
    predicted = predicted[(predicted >= TRIM_START_S) & (predicted <= TRIM_END_S)]
    selected = []
    amplitudes = []
    for target in predicted:
        # 只在预测事件 ±8 ms 内取局部包络最大值；不能用全时段 find_peaks，
        # 否则一次事件附近的高低旁瓣会被误选为不同次冲击。
        local = np.abs(res["t"] - target) <= 0.008
        if not np.any(local):
            raise RuntimeError(f"预测缺齿事件 {target:.6f} s 附近无有效样本")
        local_idx = np.flatnonzero(local)
        best = local_idx[np.argmax(env[local])]
        selected.append(float(res["t"][best]))
        amplitudes.append(float(env[best]))
    return np.array(selected), np.array(amplitudes)


def convergence_check(case: str) -> dict:
    values = {n: steady_rms({}, case, n) for n in (16, 32, 64)}
    reference = values[64]
    comparisons = {}
    for n in (16, 32):
        rel = {ch: abs(values[n][ch] - reference[ch]) / reference[ch] * 100.0 for ch in CHANNELS}
        comparisons[str(n)] = {"rms_m_s2": values[n], "relative_to_64_percent": rel}
    max_rel = max(v for item in comparisons.values() for v in item["relative_to_64_percent"].values())
    passed = bool(max_rel < 1.0)
    print(f"[{case}] 步长收敛最大 RMS 相对差: {max_rel:.4f}% -> {'通过' if passed else '未通过'}")
    if not passed:
        raise RuntimeError(f"{case} 未通过 1% 步长收敛判据")
    return {
        "passed": passed,
        "max_relative_rms_difference_percent": max_rel,
        "substeps_64_rms_m_s2": reference,
        "comparisons": comparisons,
    }


def write_waveform(result: dict, case_cn: str) -> Path:
    path = DATA_DIR / f"LPM_{case_cn}_30Hz_12800Hz.csv"
    header = (
        "\n"
        "                              A1 PI: LPM      A1 PI: LPM      A2 PI: LPM      A2 PI: LPM\n"
        "                              ly N: 1         ly N: 2         ly N: 1         ly N: 2\n"
        "                   X                G1-1              G2-1              G1-1              G2-1\n"
        "                                       (mm/s^2)         (mm/s^2)         (mm/s^2)         (mm/s^2)"
    )
    data = np.column_stack([result["t"]] + [result[ch] * 1000.0 for ch in CHANNELS])
    # 不 strip：保留开头空行，确保严格为 5 行说明、第 6 行开始数据，
    # 与旧 Explicit CSV 的 skiprows=5 读取约定完全一致。
    np.savetxt(path, data, fmt="%.8E", header=header, comments="")
    return path


def main() -> None:
    global FINAL_PHASE
    FINAL_PHASE = BASE_INITIAL_PHASE_RAD
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("缺齿几何槽中心相位:", SLOT_PHASE_RAD, "rad")
    print("初始对齐相位:", FINAL_PHASE, "rad")

    # 先用 16 子步做一次相位诊断；如实际包络峰有固定偏移，仅做一次全局平移。
    diagnostic = simulate("missing", 16)
    peaks, amplitudes = envelope_impact_times(diagnostic, FINAL_PHASE)
    if len(peaks) != 5:
        raise RuntimeError(f"稳态窗口内应提取5次缺齿事件，实际{len(peaks)}次")
    delta = peaks - OLD_IMPACTS_S
    median_delta = float(np.median(delta))
    correction_rad = 0.0
    phase_passed = bool(np.max(np.abs(delta)) <= 0.001)
    if not phase_passed:
        # 初相增大使事件提前；新峰晚于旧峰 delta>0，因此加 omega*delta。
        correction_rad = 2.0 * math.pi * 30.0 * median_delta
        FINAL_PHASE = (FINAL_PHASE + correction_rad) % TABLE_PERIOD_RAD
        diagnostic = simulate("missing", 16)
        peaks, amplitudes = envelope_impact_times(diagnostic, FINAL_PHASE)
        delta = peaks - OLD_IMPACTS_S
        phase_passed = bool(np.max(np.abs(delta)) <= 0.001)
    print("缺齿包络峰时刻:", peaks)
    print("相对旧标注偏差(ms):", delta * 1000.0)
    print("相位对齐:", "通过" if phase_passed else "未通过", "最终初相:", FINAL_PHASE)
    if not phase_passed:
        raise RuntimeError("一次全局相位修正后，缺齿峰值仍超过 1 ms 容差")

    checks = {case: convergence_check(case) for case in ("healthy", "missing")}
    paths = {}
    for case, case_cn in (("healthy", "健康"), ("missing", "缺齿")):
        result = simulate(case, 64)
        if not all(np.all(np.isfinite(result[ch])) for ch in CHANNELS):
            raise RuntimeError(f"{case} 输出含非有限值")
        paths[case] = str(write_waveform(result, case_cn).relative_to(PROJECT_ROOT))

    cfg_meta = Stage1Config()
    profile_scale = Stage1LPM(cfg=cfg_meta, case="healthy").stage1_tbl.mesh_profile_scale
    metadata = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "model": "Stage1LPM v3 smooth-flank (Abruzzo Dual-Stiffness + Contact-Gap/STE + Sliding Friction + 5400Hz AA)",
        "profile_target_mesh_mm": cfg_meta.profile_target_mesh_mm,
        "tvms_tooth_mesh_mm": cfg_meta.tvms_tooth_mesh_mm,
        "mesh_profile_scale": profile_scale,
        "solver": "RK4",
        "final_substeps_per_output": 64,
        "aa_oversample": cfg_meta.aa_oversample,
        "aa_cutoff_hz": cfg_meta.aa_cutoff_hz,
        "warmup_s": cfg_meta.warmup_s,
        "friction_coeff": cfg_meta.friction_coeff,
        "zeta_mesh": cfg_meta.zeta_mesh,
        "sample_rate_hz": FS,
        "duration_s": DURATION_S,
        "steady_interval_s": [TRIM_START_S, TRIM_END_S],
        "channels": CHANNELS,
        "waveform_unit": "mm/s^2",
        "input_frequency_hz": cfg_meta.input_freq_hz,
        "output_load_torque_nm": cfg_meta.output_load_torque_nm,
        "input_torque_nm": round(cfg_meta.input_torque_nm, 6),
        "nominal_mesh_force_n": round(cfg_meta.nominal_mesh_force_n, 4),
        "slot_center_phase_rad": SLOT_PHASE_RAD,
        "table_period_rad": TABLE_PERIOD_RAD,
        "base_initial_phase_rad": BASE_INITIAL_PHASE_RAD,
        "global_phase_correction_rad": correction_rad,
        "final_missing_initial_phase_rad": FINAL_PHASE,
        "healthy_initial_phase_rad": 0.0,
        "predicted_slot_events_s": slot_event_times(FINAL_PHASE).tolist(),
        "old_impact_annotations_s": OLD_IMPACTS_S.tolist(),
        "detected_lpm_impact_times_s": peaks.tolist(),
        "impact_deviation_ms": (delta * 1000.0).tolist(),
        "impact_alignment_passed": phase_passed,
        "convergence": checks,
        "outputs": paths,
    }
    META_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已输出:", *paths.values(), META_PATH, sep="\n - ")


if __name__ == "__main__":
    main()
