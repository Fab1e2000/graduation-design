# -*- coding: utf-8 -*-
"""
第一级直齿轮副（29/95）双刚度、静态传动误差与接触建立空程激励模块（v2）

直接加载本项目 Abaqus 2D 准静态有限元计算并验证通过的正式数据：
- healthy：单齿距 60 点周期延拓（并结合 0.15 mm / 0.20 mm 网格收敛率标定齿面离散轮廓激励）；
- crack  ：15 号齿根 50% 深度贯穿裂纹，5700 点全周期重建数据；
- missing：15 号单齿缺失，5700 点全周期重建数据（显式提取缺齿单齿区 +9.53 μm 几何脱啮空程与角外重啮合跳变）。

理论参考：
- Abruzzo M., Beghini M., Santus C., Presicce F., MMT 180 (2023) 105139（平均割线刚度 ka 与局部切线刚度 kl 联合模型）
- Mark W.D., Isaacson A.C., Wagner M.E., MSSP 115 (2019) 102–119（故障齿廓缺失导致的传递误差跳变与频域调制机理）
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np
import pandas as pd

from 参数配置 import DATA_DIR, Stage1Config

FaultCase = Literal["healthy", "crack", "missing"]


def _bandlimit_periodic(arr: np.ndarray, k_max: int) -> np.ndarray:
    """对单周期均匀采样序列做傅里叶低通截断，滤除逐相位独立重网格引入的超奈奎斯特数值毛刺。"""
    n = len(arr)
    spec = np.fft.rfft(arr)
    if k_max + 1 < len(spec):
        spec[k_max + 1 :] = 0.0
    return np.fft.irfft(spec, n=n)


def _estimate_mesh_profile_scale(
    explicit_mesh_mm: float = 0.40,
    tvms_mesh_mm: float = 0.20,
) -> Tuple[float, float]:
    """
    由项目正式 0.20 mm 与 0.15 mm 网格验证数据直接测定无载接触建立轮廓随齿面网格尺寸的幂律收敛指数 p，
    并将 0.20 mm 准静态齿廓离散度无自由参数地折算至 Explicit v3 实际采用的 0.40 mm 齿面网格尺度。
    """
    if explicit_mesh_mm <= 0.0 or tvms_mesh_mm <= 0.0:
        return 1.0, 0.0
    if abs(explicit_mesh_mm - tvms_mesh_mm) < 1e-9:
        return 1.0, 1.0

    p_20 = DATA_DIR / "准静态" / "TVMS_S1_健康_10Nm_0.20mm.csv"
    p_15 = DATA_DIR / "准静态" / "TVMS_S1_健康_10Nm_0.15mm_验证.csv"
    if p_20.is_file() and p_15.is_file():
        d20 = pd.read_csv(p_20).iloc[:60]
        d15 = pd.read_csv(p_15).iloc[:60]
        s20 = float(np.std(d20["theta_contact_rad"].to_numpy(dtype=np.float64)))
        s15 = float(np.std(d15["theta_contact_rad"].to_numpy(dtype=np.float64)))
        if s20 > 0.0 and s15 > 0.0 and s20 > s15:
            exponent = math.log(s20 / s15) / math.log(0.20 / 0.15)
            scale = (explicit_mesh_mm / tvms_mesh_mm) ** exponent
            return float(scale), float(exponent)
    return float(explicit_mesh_mm / tvms_mesh_mm), 1.0


@dataclass
class PeriodicStiffnessTable:
    """周期查表插值器（输入为主动轮转角 theta1，单位 rad）。"""

    name: str
    period_rad: float           # 完整周期对应主动轮转角 (rad)
    phase_rad: np.ndarray       # 均匀网格 [0, period_rad) 长度 N
    km_n_m: np.ndarray          # 局部切线线啮合刚度 kl (N/m)
    ka_n_m: np.ndarray          # 平均割线线啮合刚度 ka (N/m)
    ste_m: np.ndarray           # 接触建立后的弹性静态传动误差沿啮合线位移 (m)
    egap_m: np.ndarray          # 无载接触建立几何位移/故障脱啮空程 e_gap(psi) (m)
    degap_dphi_m_rad: np.ndarray  # de_gap / d(theta1) (m/rad)
    a1_n_m: np.ndarray          # Abruzzo 二次力-位移曲面一次项系数 (N/m)
    a2_n_m2: np.ndarray         # Abruzzo 二次力-位移曲面二次项系数 (N/m^2)
    km_mean: float              # 周期平均切线线啮合刚度 (N/m)
    ka_mean: float              # 周期平均割线线啮合刚度 (N/m)
    max_fault_gap_m: float      # 故障引入的最大附加几何脱啮空程 (m)
    mesh_profile_scale: float   # 齿面网格轮廓离散折算系数
    dphase: float               # 相位步长 (rad)
    n_pts: int                  # 点数 N
    source_desc: str = ""

    def eval_scalar(self, theta1_rad: float) -> Tuple[float, float]:
        """兼容旧接口：标量快速线性周期插值，返回 (km [N/m], ste [m])。"""
        phi = theta1_rad % self.period_rad
        pos = phi / self.dphase
        idx0 = int(pos) % self.n_pts
        frac = pos - int(pos)
        idx1 = (idx0 + 1) % self.n_pts
        km = self.km_n_m[idx0] + frac * (self.km_n_m[idx1] - self.km_n_m[idx0])
        ste = self.ste_m[idx0] + frac * (self.ste_m[idx1] - self.ste_m[idx0])
        return float(km), float(ste)

    def eval_array(self, theta1_rad: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """兼容旧接口：向量化周期插值，返回 (km_array [N/m], ste_array [m])。"""
        phi = np.mod(theta1_rad, self.period_rad)
        pos = phi / self.dphase
        idx0 = np.floor(pos).astype(np.int64) % self.n_pts
        frac = pos - np.floor(pos)
        idx1 = (idx0 + 1) % self.n_pts
        km = self.km_n_m[idx0] + frac * (self.km_n_m[idx1] - self.km_n_m[idx0])
        ste = self.ste_m[idx0] + frac * (self.ste_m[idx1] - self.ste_m[idx0])
        return km, ste


def load_stage1_fe_table(
    case: FaultCase = "healthy",
    cfg: Stage1Config | None = None,
) -> PeriodicStiffnessTable:
    """
    加载第一级（29/95）Abaqus 准静态有限元 TVMS/STE/接触建立角正式数据，
    构建 Abruzzo (2023) 双刚度二次响应曲面及无载接触几何空程激励表。
    """
    cfg = cfg if cfg is not None else Stage1Config()
    rb1_m = cfg.g1.base_radius

    healthy_path = DATA_DIR / "准静态" / "TVMS_S1_健康_10Nm_0.20mm.csv"
    df_h = pd.read_csv(healthy_path).iloc[:-1].reset_index(drop=True)  # 60 点严格单齿距

    km_60_raw = df_h["km_N_m"].to_numpy(dtype=np.float64)
    ka_60_raw = df_h["km_secant_N_m"].to_numpy(dtype=np.float64)
    ste_60_raw = df_h["ste_mm"].to_numpy(dtype=np.float64) * 1.0e-3
    thc_60_raw = df_h["theta_contact_rad"].to_numpy(dtype=np.float64)

    scale, exponent = _estimate_mesh_profile_scale(
        explicit_mesh_mm=cfg.explicit_tooth_mesh_mm,
        tvms_mesh_mm=cfg.tvms_tooth_mesh_mm,
    )
    thc_60_clean = _bandlimit_periodic(
        thc_60_raw - float(np.mean(thc_60_raw)),
        k_max=cfg.profile_harmonic_max,
    ) * scale
    km_60_clean = _bandlimit_periodic(km_60_raw, k_max=12)
    ka_60_clean = _bandlimit_periodic(ka_60_raw, k_max=12)
    ste_60_clean = _bandlimit_periodic(ste_60_raw, k_max=12)

    if case == "healthy":
        period_rad = 2.0 * math.pi / 29.0
        phase_rad = df_h["phase_rad"].to_numpy(dtype=np.float64)
        km = km_60_clean
        ka = ka_60_clean
        ste_m = np.maximum(1.0e-7, ste_60_clean)
        egap_m = thc_60_clean * rb1_m
        max_fault_gap_m = 0.0
        desc = (
            f"Abaqus 2D 准静态健康正式数据 ({healthy_path.name}, 60点/齿距, "
            f"网格离散折算 x{scale:.3f} [p={exponent:.3f}])"
        )
    elif case in ("crack", "missing"):
        if case == "crack":
            csv_path = DATA_DIR / "准静态裂纹" / "正式" / "TVMS_S1_裂纹_10Nm_全周期.csv"
            tag_desc = "齿根裂纹"
        else:
            csv_path = DATA_DIR / "准静态缺齿" / "正式" / "TVMS_S1_缺齿_10Nm_全周期.csv"
            tag_desc = "单齿缺失"

        df = pd.read_csv(csv_path)
        period_rad = 95.0 * (2.0 * math.pi / 29.0)
        phase_rad = df["phase_rad"].to_numpy(dtype=np.float64)

        km_h_full = np.tile(km_60_clean, 95)
        ka_h_full = np.tile(ka_60_clean, 95)
        ste_h_full = np.tile(ste_60_clean, 95)
        egap_h_full = np.tile(thc_60_clean * rb1_m, 95)

        km_h_raw_full = np.tile(km_60_raw, 95)
        ka_h_raw_full = np.tile(ka_60_raw, 95)
        ste_h_raw_full = np.tile(ste_60_raw, 95)
        thc_h_raw_full = np.tile(thc_60_raw, 95)

        delta_km = df["km_N_m"].to_numpy(dtype=np.float64) - km_h_raw_full
        delta_ka = df["km_secant_N_m"].to_numpy(dtype=np.float64) - ka_h_raw_full
        delta_ste = df["ste_mm"].to_numpy(dtype=np.float64) * 1.0e-3 - ste_h_raw_full
        delta_thc = df["theta_contact_rad"].to_numpy(dtype=np.float64) - thc_h_raw_full

        km = np.maximum(1.0e7, km_h_full + delta_km)
        ka = np.maximum(1.0e7, ka_h_full + delta_ka)
        ste_m = np.maximum(1.0e-7, ste_h_full + delta_ste)
        fault_gap_m = delta_thc * rb1_m
        egap_m = egap_h_full + fault_gap_m
        max_fault_gap_m = float(np.max(fault_gap_m))
        desc = (
            f"Abaqus 2D 准静态{tag_desc}全周期重建数据 ({csv_path.name}, 5700点/95齿, "
            f"最大故障几何空程 {max_fault_gap_m*1e6:.2f} μm)"
        )
    else:
        raise ValueError(f"不支持的工况类型: {case}，应为 'healthy' / 'crack' / 'missing'")

    n_pts = len(phase_rad)
    dphase = period_rad / float(n_pts)
    degap_dphi = (np.roll(egap_m, -1) - np.roll(egap_m, 1)) / (2.0 * dphase)

    # Abruzzo et al. (MMT 2023) 二次力-位移插值：
    # 在准静态标定挠度 ste_m 处割线刚度为 ka = a1 + a2 * ste_m，
    # 在 5%~50% 负载中点 (~0.275 * ste_m) 处切线斜率为 km = a1 + 0.55 * a2 * ste_m
    a2 = (ka - km) / np.maximum(0.45 * ste_m, 1.0e-9)
    a1 = np.maximum(ka - a2 * ste_m, 0.25 * ka)

    return PeriodicStiffnessTable(
        name=f"Stage1_FE_{case}",
        period_rad=period_rad,
        phase_rad=phase_rad,
        km_n_m=km,
        ka_n_m=ka,
        ste_m=ste_m,
        egap_m=egap_m,
        degap_dphi_m_rad=degap_dphi,
        a1_n_m=a1,
        a2_n_m2=a2,
        km_mean=float(np.mean(km)),
        ka_mean=float(np.mean(ka)),
        max_fault_gap_m=max_fault_gap_m,
        mesh_profile_scale=scale,
        dphase=dphase,
        n_pts=n_pts,
        source_desc=desc,
    )
