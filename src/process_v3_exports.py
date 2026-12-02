# -*- coding: utf-8 -*-
"""
将 Abaqus v3 导出的 128000 Hz 原始历程 .npz 零相位抗混叠降采样至 12800 Hz，
并写入 graduation-design/data/仿真数据/ 下的标准 CSV 文件：
  1. sim_{tag}_30Hz_12800Hz_v2.csv       （四通道加速度，保持与现有五步脚本 100% 兼容）
  2. bearing_force_{tag}_12800Hz.csv     （轴承动态支反力 CTF1/CTF2）
  3. energy_{tag}.csv                    （能量守恒曲线）
  4. contact_force_{tag}_12800Hz.csv     （总啮合接触力 + 局部单齿 #12~#18 法向/切向接触力）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

SIM_DATA_DIR = Path(r"D:\Dev\abaSimu\graduation-design\data\仿真数据")
FS_TARGET = 12800.0
AA_CUTOFF_HZ = 5400.0  # 12800 Hz 奈奎斯特 6400 Hz 前的零相位抗混叠低通截止频率


def resample_aa(t_raw: np.ndarray, y_raw: np.ndarray, t_target: np.ndarray, nonneg: bool = False) -> np.ndarray:
    """将 128000 Hz 信号先插值到严格均匀 128000 Hz 网格，做零相位抗混叠滤波，再降采样到 t_target。"""
    fs_hi = FS_TARGET * 10.0
    t_hi = np.arange(0.0, float(t_raw[-1]) + 1e-12, 1.0 / fs_hi)
    y_hi = np.interp(t_hi, t_raw, y_raw)
    if len(y_hi) > 30:
        sos = butter(8, AA_CUTOFF_HZ / (0.5 * fs_hi), btype="low", output="sos")
        y_hi = sosfiltfilt(sos, y_hi)
    y_out = np.interp(t_target, t_hi, y_hi)
    if nonneg:
        y_out = np.maximum(y_out, 0.0)
    return y_out


def write_sim_acc_csv(out_path: Path, t: np.ndarray, rp1_a1: np.ndarray, rp2_a1: np.ndarray,
                      rp1_a2: np.ndarray, rp2_a2: np.ndarray) -> None:
    """保持与现有 sim_*_v2.csv 完全一致的 5 行表头空格对齐格式（单位 mm/s^2）。"""
    header = (
        "\n"
        "                             A1 PI: rootAssemb  A1 PI: rootAssemb  A2 PI: rootAssemb  A2 PI: rootAssemb\n"
        "                             ly N: 1 NSET SET_  ly N: 2 NSET SET_  ly N: 1 NSET SET_  ly N: 2 NSET SET_\n"
        "                  X                RP1-1              RP2-1              RP1-1              RP2-1      \n"
        "\n"
    )
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(header)
        for ti, a11, a21, a12, a22 in zip(t, rp1_a1, rp2_a1, rp1_a2, rp2_a2):
            f.write(f"  {ti:14.8E}  {a11:14.8E}  {a21:14.8E}  {a12:14.8E}  {a22:14.8E}\n")


def process_one(npz_path: Path, tag: str) -> None:
    data = np.load(npz_path)
    t_rp = data["t_rp"]
    t_end = float(t_rp[-1])
    n_pts = int(np.floor(t_end * FS_TARGET)) + 1
    t_out = np.arange(n_pts, dtype=np.float64) / FS_TARGET
    t_out = t_out[t_out <= t_end + 1e-12]

    # 1. 四通道加速度（mm/s^2）
    rp1_a1 = resample_aa(t_rp, data["RP1_A1"], t_out)
    rp2_a1 = resample_aa(t_rp, data["RP2_A1"], t_out)
    rp1_a2 = resample_aa(t_rp, data["RP1_A2"], t_out)
    rp2_a2 = resample_aa(t_rp, data["RP2_A2"], t_out)
    acc_csv = SIM_DATA_DIR / f"sim_{tag}_30Hz_12800Hz_v2.csv"
    write_sim_acc_csv(acc_csv, t_out, rp1_a1, rp2_a1, rp1_a2, rp2_a2)
    print(f"[{tag}] 写入四通道振动 CSV: {acc_csv} (n={len(t_out)}, t_end={t_out[-1]:.4f} s)")

    # 2. 轴承动态支反力
    if "t_bearing" in data:
        t_b = data["t_bearing"]
        df_b = pd.DataFrame({
            "Time_s": t_out,
            "RP1_CTF1_N": resample_aa(t_b, data["RP1_CTF1"], t_out),
            "RP1_CTF2_N": resample_aa(t_b, data["RP1_CTF2"], t_out),
            "RP2_CTF1_N": resample_aa(t_b, data["RP2_CTF1"], t_out),
            "RP2_CTF2_N": resample_aa(t_b, data["RP2_CTF2"], t_out),
        })
        b_csv = SIM_DATA_DIR / f"bearing_force_{tag}_12800Hz.csv"
        df_b.to_csv(b_csv, index=False)
        print(f"[{tag}] 写入轴承支反力 CSV: {b_csv}")

    # 3. 能量曲线
    if "t_energy" in data:
        df_e = pd.DataFrame({
            "Time_s": data["t_energy"],
            "ALLIE": data["ENERGY_ALLIE"],
            "ALLKE": data["ENERGY_ALLKE"],
            "ALLWK": data["ENERGY_ALLWK"],
            "ETOTAL": data["ENERGY_ETOTAL"],
        })
        e_csv = SIM_DATA_DIR / f"energy_{tag}.csv"
        df_e.to_csv(e_csv, index=False)
        print(f"[{tag}] 写入能量平衡 CSV: {e_csv}")

    # 4. 齿面接触力（总接触力 + 局部单齿 #12~#18）
    if "t_cf" in data:
        t_cf = data["t_cf"]
        cf_cols = {"Time_s": t_out}
        # 先放总接触力 TEETH，再按齿号排序
        cf_keys = sorted([k for k in data.files if k.startswith("CF_")])
        # 自定义排序：TEETH 在最前，其余按数字齿号排
        def _sort_key(k: str):
            parts = k.split("_")
            surf = parts[1]
            var = parts[2]
            if surf == "TEETH":
                return (0, 0, var)
            if surf.startswith("T") and surf[1:].isdigit():
                return (1, int(surf[1:]), var)
            return (2, 0, k)

        for k in sorted(cf_keys, key=_sort_key):
            _, surf, var = k.split("_", 2)
            col_name = f"{surf}_{var}_N"
            is_mag = var in ("CFNM", "CFTM")
            cf_cols[col_name] = resample_aa(t_cf, data[k], t_out, nonneg=is_mag)

        df_cf = pd.DataFrame(cf_cols)
        cf_csv = SIM_DATA_DIR / f"contact_force_{tag}_12800Hz.csv"
        df_cf.to_csv(cf_csv, index=False)
        # 打印稳态均值校核
        st = t_out >= 0.05
        if np.any(st) and "TEETH_CFNM_N" in df_cf.columns:
            fn_mean = float(np.mean(df_cf.loc[st, "TEETH_CFNM_N"]))
            fn_max = float(np.max(df_cf.loc[st, "TEETH_CFNM_N"]))
            print(f"[{tag}] 写入接触力 CSV: {cf_csv} | 稳态总法向力均值={fn_mean:.2f} N (理论 149.36 N), 峰值={fn_max:.2f} N")
        else:
            print(f"[{tag}] 写入接触力 CSV: {cf_csv} (列数={len(df_cf.columns)})")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python process_v3_exports.py <npz_path> <healthy|missing>")
        sys.exit(1)
    process_one(Path(sys.argv[1]), sys.argv[2])
