# -*- coding: utf-8 -*-
"""
第二阶段正式导出脚本：第一级直齿轮副（29/95）三工况（健康 / 齿根裂纹 / 单齿缺失）
集中参数动力学仿真（30 Hz、10 N·m、12800 Hz、1.20 s），含：
1. 三工况 16 / 32 / 64 子步时间步长收敛验收（RMS 相对误差 < 1%）；
2. 故障齿（15 号齿）冲击相位统一对齐，确保三工况在同一时间轴上逐齿同步；
3. 输出三套四通道加速度 CSV（兼容 Abaqus 读入格式）+ 内部物理量 NPZ（Fm / DTE / km / 接触状态）
   + 计算与收敛审计 JSON 报告。

用法：
  .venv/bin/python 代码/集中参数模型/导出三工况波形.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from 参数配置 import Stage1Config  # noqa: E402
from 动力学模型 import Stage1LPM  # noqa: E402

OUT_DIR = PROJECT_ROOT / "数据" / "集中参数_正式"
META_PATH = OUT_DIR / "LPM_计算与收敛审计报告.json"
NPZ_PATH = OUT_DIR / "LPM_三工况内部动力学量_30Hz_10Nm.npz"

FS = 12800.0
DURATION_S = 1.20
TRIM_START_S = 0.05
TRIM_END_S = 1.198
CHANNELS = ["RP1_A1", "RP2_A1", "RP1_A2", "RP2_A2"]
CASES = (("healthy", "健康"), ("crack", "裂纹"), ("missing", "缺齿"))

# 11400 点全周期中 15 号故障齿脱啮谷中心（idx = 1825, phase = 188.7931 deg）
TABLE_PERIOD_RAD = 95.0 * (2.0 * math.pi / 29.0)
SLOT_CENTER_IDX = 1825
SLOT_PHASE_RAD = SLOT_CENTER_IDX * (TABLE_PERIOD_RAD / 11400.0)
# 统一让第 1 次稳态 15 号故障齿通过时刻落在 0.1432 s（与历史基准完全对齐）
TARGET_FIRST_IMPACT_S = 0.1432


def predicted_fault_times(initial_phase_rad: float, omega_in: float) -> np.ndarray:
    """计算稳态窗口内 15 号故障齿通过啮合区的理论时刻序列。"""
    period_s = TABLE_PERIOD_RAD / omega_in
    first = ((SLOT_PHASE_RAD - initial_phase_rad) % TABLE_PERIOD_RAD) / omega_in
    times = first + np.arange(15, dtype=np.float64) * period_s
    return times[(times >= TRIM_START_S) & (times <= TRIM_END_S)]


def detect_impact_times(res: dict, initial_phase_rad: float, omega_in: float) -> tuple[np.ndarray, np.ndarray]:
    """在 2000–2500 Hz 带通包络上于预测故障时刻 ±8 ms 内提取实际冲击峰值时刻。"""
    x = res["RP2_A2"]
    sos = butter(4, [2000.0 / (FS / 2.0), 2500.0 / (FS / 2.0)], btype="bandpass", output="sos")
    xf = sosfiltfilt(sos, x - float(np.mean(x)))
    env = np.abs(hilbert(xf))
    targets = predicted_fault_times(initial_phase_rad, omega_in)
    peaks = []
    amps = []
    for t_ref in targets:
        local = np.abs(res["t"] - t_ref) <= 0.008
        idx = np.flatnonzero(local)
        best = idx[int(np.argmax(env[idx]))]
        peaks.append(float(res["t"][best]))
        amps.append(float(env[best]))
    return np.asarray(peaks, dtype=np.float64), np.asarray(amps, dtype=np.float64)


def run_case(cfg: Stage1Config, case: str, substeps: int, initial_phase_rad: float) -> dict:
    model = Stage1LPM(cfg=cfg, case=case)
    return model.simulate(
        duration_s=DURATION_S,
        fs_out_hz=FS,
        solver="rk4",
        rk4_substeps=substeps,
        initial_phase_rad=initial_phase_rad,
    )


def steady_rms(res: dict) -> dict[str, float]:
    mask = (res["t"] >= TRIM_START_S) & (res["t"] <= TRIM_END_S)
    out: dict[str, float] = {}
    for ch in CHANNELS:
        x = res[ch][mask]
        x = x - float(np.mean(x))
        out[ch] = float(np.sqrt(np.mean(x**2)))
    return out


def check_convergence(cfg: Stage1Config, case: str, initial_phase_rad: float) -> tuple[dict, dict]:
    """对单工况执行 16 / 32 / 64 子步收敛验证，并返回 64 子步正式结果。"""
    res_by_sub: dict[int, dict] = {}
    rms_by_sub: dict[int, dict[str, float]] = {}
    for sub in (16, 32, 64):
        t0 = time.perf_counter()
        res = run_case(cfg, case, sub, initial_phase_rad)
        dt = time.perf_counter() - t0
        res_by_sub[sub] = res
        rms_by_sub[sub] = steady_rms(res)
        print(f"  [{case:7s}] substeps={sub:2d} 完成 ({dt:.2f}s) | RP2_A2 RMS={rms_by_sub[sub]['RP2_A2']:.3f} m/s^2")

    ref = rms_by_sub[64]
    comparisons = {}
    for sub in (16, 32):
        rel = {
            ch: abs(rms_by_sub[sub][ch] - ref[ch]) / max(ref[ch], 1e-12) * 100.0
            for ch in CHANNELS
        }
        comparisons[str(sub)] = {"rms_m_s2": rms_by_sub[sub], "relative_to_64_percent": rel}

    max_rel = max(v for item in comparisons.values() for v in item["relative_to_64_percent"].values())
    passed = bool(max_rel < 1.0)
    print(f"  [{case:7s}] 步长收敛最大 RMS 偏差 = {max_rel:.4f}% -> {'通过' if passed else '未通过'}")
    if not passed:
        raise RuntimeError(f"{case} 未通过 1% 时间步长收敛判据（max_rel={max_rel:.4f}%）")

    summary = {
        "passed": passed,
        "max_relative_rms_difference_percent": max_rel,
        "substeps_64_rms_m_s2": ref,
        "comparisons": comparisons,
    }
    return summary, res_by_sub[64]


def write_waveform_csv(result: dict, case_cn: str) -> Path:
    path = OUT_DIR / f"LPM_{case_cn}_30Hz_10Nm_12800Hz.csv"
    header = (
        "\n"
        "                              A1 PI: LPM      A1 PI: LPM      A2 PI: LPM      A2 PI: LPM\n"
        "                              ly N: 1         ly N: 2         ly N: 1         ly N: 2\n"
        "                   X                G1-1              G2-1              G1-1              G2-1\n"
        "                                       (mm/s^2)         (mm/s^2)         (mm/s^2)         (mm/s^2)"
    )
    data = np.column_stack([result["t"]] + [result[ch] * 1000.0 for ch in CHANNELS])
    np.savetxt(path, data, fmt="%.8E", header=header, comments="")
    return path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = Stage1Config()
    omega_in = cfg.omega_in

    # 1. 统一初相：先按理论缺齿谷中心对齐至 0.1432 s，再用 16 子步微调使实际包络峰与 0.1432 s 对齐
    base_phase = (SLOT_PHASE_RAD - omega_in * TARGET_FIRST_IMPACT_S) % TABLE_PERIOD_RAD
    diag = run_case(cfg, "missing", 16, base_phase)
    peaks, _ = detect_impact_times(diag, base_phase, omega_in)
    period_s = TABLE_PERIOD_RAD / omega_in
    targets = TARGET_FIRST_IMPACT_S + np.arange(len(peaks), dtype=np.float64) * period_s
    median_shift = float(np.median(peaks - targets))
    final_phase = (base_phase + omega_in * median_shift) % TABLE_PERIOD_RAD

    print(f"统一初始相位 = {final_phase:.6f} rad（一次全局微调 {median_shift*1e3:+.3f} ms）")

    # 2. 三工况（健康 / 裂纹 / 缺齿）在完全相同的初相下做步长收敛验收并导出 64 子步正式波形
    convergence_report = {}
    formal_results: dict[str, dict] = {}
    csv_paths: dict[str, str] = {}
    physics_summary: dict[str, dict] = {}

    for case, case_cn in CASES:
        print(f"\n>>> 开始工况: {case_cn} ({case})")
        conv, res64 = check_convergence(cfg, case, final_phase)
        for ch in CHANNELS:
            if not np.all(np.isfinite(res64[ch])):
                raise RuntimeError(f"{case} 通道 {ch} 含非有限值")
        csv_path = write_waveform_csv(res64, case_cn)
        convergence_report[case] = conv
        formal_results[case] = res64
        csv_paths[case] = str(csv_path.relative_to(PROJECT_ROOT))

        mask = (res64["t"] >= TRIM_START_S) & (res64["t"] <= TRIM_END_S)
        fm = res64["Fm"][mask]
        dte = res64["DTE"][mask]
        cs = res64["contact_state"][mask]
        a = res64["RP2_A2"][mask]
        a0 = a - float(np.mean(a))
        rms = float(np.sqrt(np.mean(a0**2)))
        peak = float(np.max(np.abs(a0)))
        kurt = float(np.mean(a0**4) / (np.mean(a0**2) ** 2))
        physics_summary[case] = {
            "RP2_A2_rms_m_s2": round(rms, 4),
            "RP2_A2_peak_m_s2": round(peak, 4),
            "RP2_A2_kurtosis": round(kurt, 4),
            "RP2_A2_crest_factor": round(peak / rms, 4),
            "Fm_min_N": round(float(np.min(fm)), 3),
            "Fm_mean_N": round(float(np.mean(fm)), 3),
            "Fm_max_N": round(float(np.max(fm)), 3),
            "DTE_max_um": round(float(np.max(dte) * 1e6), 4),
            "disengaged_ratio_pct": round(float(100.0 * np.mean(cs == 0)), 4),
        }

    # 3. 缺齿 64 子步冲击时刻最终校验
    final_peaks, final_amps = detect_impact_times(formal_results["missing"], final_phase, omega_in)
    final_targets = TARGET_FIRST_IMPACT_S + np.arange(len(final_peaks), dtype=np.float64) * period_s
    impact_dev_ms = (final_peaks - final_targets) * 1000.0
    print(f"\n缺齿稳态窗口检测到 {len(final_peaks)} 次周期冲击，相对理论间隔最大偏差 = {np.max(np.abs(impact_dev_ms)):.3f} ms")

    # 4. 保存内部动力学量 NPZ（便于快速绘图与多通道特征分析）
    npz_payload: dict[str, np.ndarray] = {
        "t": formal_results["healthy"]["t"],
        "impact_times_s": final_peaks,
        "initial_phase_rad": np.array([final_phase], dtype=np.float64),
    }
    for case, _ in CASES:
        res = formal_results[case]
        for key in ("RP1_A1", "RP1_A2", "RP2_A1", "RP2_A2", "Fm", "DTE", "km", "contact_state"):
            npz_payload[f"{case}_{key}"] = res[key]
    np.savez_compressed(NPZ_PATH, **npz_payload)

    # 5. 输出审计报告
    modal = Stage1LPM(cfg=cfg, case="healthy").compute_modal_frequencies(fix_pinion_rotation=True)
    metadata = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "model": "Stage1LPM v4 (0.05 mm 固定网格 11400 点高分辨率解耦激励 + Abruzzo 双刚度二次曲面 + 节点变向库仑摩擦 + 5400 Hz 零相位抗混叠)",
        "fe_backend": cfg.fe_backend,
        "operating_point": {
            "input_freq_hz": cfg.input_freq_hz,
            "f_mid_hz": round(cfg.f_mid_hz, 6),
            "fm1_hz": round(cfg.fm1_hz, 4),
            "output_load_torque_nm": cfg.output_load_torque_nm,
            "input_torque_nm": round(cfg.input_torque_nm, 6),
            "nominal_mesh_force_n": round(cfg.nominal_mesh_force_n, 4),
        },
        "numerical_settings": {
            "solver": "RK4",
            "final_substeps_per_output": 64,
            "sample_rate_hz": FS,
            "duration_s": DURATION_S,
            "steady_window_s": [TRIM_START_S, TRIM_END_S],
            "warmup_s": cfg.warmup_s,
            "aa_oversample": cfg.aa_oversample,
            "aa_cutoff_hz": cfg.aa_cutoff_hz,
            "initial_phase_rad": final_phase,
            "slot_center_phase_rad": SLOT_PHASE_RAD,
        },
        "linearized_modal_hz_fixed_pinion": [
            {"mode": idx + 1, "freq_hz": round(float(f), 2), "dominant_dof": dof}
            for idx, (f, dof) in enumerate(zip(modal.frequencies_hz, modal.dominant_dofs))
        ],
        "missing_impact_times_s": [round(float(x), 6) for x in final_peaks],
        "missing_impact_deviation_ms": [round(float(x), 4) for x in impact_dev_ms],
        "convergence": convergence_report,
        "physics_summary": physics_summary,
        "outputs": {
            "csv": csv_paths,
            "npz": str(NPZ_PATH.relative_to(PROJECT_ROOT)),
        },
    }
    META_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n全部导出完成：\n  - {NPZ_PATH.relative_to(PROJECT_ROOT)}\n  - {META_PATH.relative_to(PROJECT_ROOT)}")
    for k, v in csv_paths.items():
        print(f"  - [{k}] {v}")


if __name__ == "__main__":
    main()
