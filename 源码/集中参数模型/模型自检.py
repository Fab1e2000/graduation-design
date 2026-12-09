# -*- coding: utf-8 -*-
"""
第一级直齿轮副（29/95）6 自由度集中参数动力学模型（Stage1LPM）基础自检脚本
"""

from __future__ import annotations

import math
import time

import numpy as np

from 参数配置 import Stage1Config
from 动力学模型 import Stage1LPM


def main() -> None:
    cfg = Stage1Config()

    print("========== 1. 第一级 29/95 齿轮副物理参数 ==========")
    for g in (cfg.g1, cfg.g2):
        print(
            f"  {g.name:12s} | Z={g.teeth:2d}, r={g.pitch_radius*1e3:6.2f} mm, "
            f"rb={g.base_radius*1e3:6.2f} mm, m={g.mass:.4f} kg, I={g.inertia:.4e} kg*m^2"
        )
    print(f"  重合度 eps = {cfg.contact_ratio:.4f} (参考 1.746)")
    print(f"  啮合线倾角 phi_m = {math.degrees(cfg.mesh_line_angle):.1f}°")
    print(f"  30 Hz 特征频率: f_mid={cfg.f_mid_hz:.3f} Hz, f_m1={cfg.fm1_hz:.1f} Hz")

    print("\n========== 2. 6-DOF 线性化模态 vs Abaqus 预载 Lanczos 模态 ==========")
    m0 = Stage1LPM(cfg=cfg, case="healthy")
    m_fixed = m0.compute_modal_frequencies(fix_pinion_rotation=True)
    print("  [固定小齿轮转动 theta1，对齐 Abaqus 预载 Lanczos 边界]")
    for idx, (f_lpm, dom) in enumerate(zip(m_fixed.frequencies_hz, m_fixed.dominant_dofs), start=1):
        print(f"    阶次 {idx}: LPM = {f_lpm:8.2f} Hz  (主导自由度: {dom})")
    print("    Abaqus 2D 预载耦合参考模态前 4 阶: 846.46 / 1522.8 / 1751.4 / 7689.2 Hz")

    print("\n========== 3. 三工况短时冒烟测试 (0.15 s, 30 Hz, 10 N·m) ==========")
    fm_theory = cfg.input_torque_nm / cfg.g1.base_radius
    res_h = None
    for case in ("healthy", "crack", "missing"):
        t0 = time.perf_counter()
        model = Stage1LPM(cfg=cfg, case=case)
        res = model.simulate(duration_s=0.15, fs_out_hz=12800.0, solver="rk4", rk4_substeps=16)
        elapsed = time.perf_counter() - t0
        if res_h is None:
            res_h = res
        mask = res["t"] >= 0.02
        rp2_a2 = res["RP2_A2"][mask]
        fm = res["Fm"][mask]
        dte = res["DTE"][mask]
        assert np.all(np.isfinite(res["qdd"])), f"{case} 存在非有限值!"
        rms = float(np.sqrt(np.mean(rp2_a2**2)))
        diff_peak = float(np.max(np.abs(rp2_a2 - res_h["RP2_A2"][mask])))
        print(
            f"  [{case:7s}] 耗时 {elapsed:.2f}s | RP2_A2 RMS={rms:6.2f} m/s^2, "
            f"相对健康最大扰动={diff_peak:5.2f} m/s^2 | DTE_max={dte.max()*1e6:.3f} um | "
            f"Fm_mean={np.mean(fm):.1f} N (理论 {fm_theory:.1f} N)"
        )

    print("\n自检全部通过。")


if __name__ == "__main__":
    main()
