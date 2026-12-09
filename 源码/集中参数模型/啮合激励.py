# -*- coding: utf-8 -*-
"""
第一级直齿轮副（29/95）时变啮合刚度（TVMS）与静态传动误差（STE）激励模块

直接加载本项目 Abaqus 2D 准静态有限元计算并验证通过的三套正式数据：
- healthy：单齿距 60 点周期延拓（平均线刚度 186.40 MN/m）；
- crack  ：15 号齿根 50% 深度贯穿裂纹，5700 点全周期重建数据；
- missing：15 号单齿缺失，5700 点全周期重建数据。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np
import pandas as pd

from 参数配置 import DATA_DIR

FaultCase = Literal["healthy", "crack", "missing"]


@dataclass
class PeriodicStiffnessTable:
    """周期查表插值器（输入为主动轮转角 theta1，单位 rad）。"""

    name: str
    period_rad: float           # 完整周期对应主动轮转角 (rad)
    phase_rad: np.ndarray       # 均匀网格 [0, period_rad) 长度 N
    km_n_m: np.ndarray          # 线啮合刚度 (N/m)
    ste_m: np.ndarray           # 静态传动误差沿啮合线线位移 (m)
    km_mean: float              # 周期平均线啮合刚度 (N/m)
    dphase: float               # 相位步长 (rad)
    n_pts: int                  # 点数 N
    source_desc: str = ""

    def eval_scalar(self, theta1_rad: float) -> Tuple[float, float]:
        """标量快速线性周期插值，返回 (km [N/m], ste [m])。"""
        phi = theta1_rad % self.period_rad
        pos = phi / self.dphase
        idx0 = int(pos) % self.n_pts
        frac = pos - int(pos)
        idx1 = (idx0 + 1) % self.n_pts
        km = self.km_n_m[idx0] + frac * (self.km_n_m[idx1] - self.km_n_m[idx0])
        ste = self.ste_m[idx0] + frac * (self.ste_m[idx1] - self.ste_m[idx0])
        return float(km), float(ste)

    def eval_array(self, theta1_rad: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """向量化周期插值，返回 (km_array [N/m], ste_array [m])。"""
        phi = np.mod(theta1_rad, self.period_rad)
        pos = phi / self.dphase
        idx0 = np.floor(pos).astype(np.int64) % self.n_pts
        frac = pos - np.floor(pos)
        idx1 = (idx0 + 1) % self.n_pts
        km = self.km_n_m[idx0] + frac * (self.km_n_m[idx1] - self.km_n_m[idx0])
        ste = self.ste_m[idx0] + frac * (self.ste_m[idx1] - self.ste_m[idx0])
        return km, ste


def load_stage1_fe_table(case: FaultCase = "healthy") -> PeriodicStiffnessTable:
    """
    加载第一级（29/95）Abaqus 准静态有限元 TVMS/STE 正式数据。

    - healthy: 读取 61 点单齿距数据（0 ~ 360/29 deg），去掉末点闭合重复点后得到 60 点严格周期表；
    - crack / missing: 读取 5700 点全周期重建数据（对应大齿轮 95 齿完整 1 转，小齿轮 95*360/29 deg）。
    """
    if case == "healthy":
        csv_path = DATA_DIR / "准静态" / "TVMS_S1_健康_10Nm_0.20mm.csv"
        df = pd.read_csv(csv_path).iloc[:-1].reset_index(drop=True)
        period_rad = 2.0 * math.pi / 29.0
        desc = f"Abaqus 2D 准静态健康正式数据 ({csv_path.name}, 60点/齿距)"
    elif case == "crack":
        csv_path = DATA_DIR / "准静态裂纹" / "正式" / "TVMS_S1_裂纹_10Nm_全周期.csv"
        df = pd.read_csv(csv_path)
        period_rad = 95.0 * (2.0 * math.pi / 29.0)
        desc = f"Abaqus 2D 准静态齿根裂纹全周期重建数据 ({csv_path.name}, 5700点/95齿)"
    elif case == "missing":
        csv_path = DATA_DIR / "准静态缺齿" / "正式" / "TVMS_S1_缺齿_10Nm_全周期.csv"
        df = pd.read_csv(csv_path)
        period_rad = 95.0 * (2.0 * math.pi / 29.0)
        desc = f"Abaqus 2D 准静态缺齿全周期重建数据 ({csv_path.name}, 5700点/95齿)"
    else:
        raise ValueError(f"不支持的工况类型: {case}，应为 'healthy' / 'crack' / 'missing'")

    phase_rad = df["phase_rad"].to_numpy(dtype=np.float64)
    km = df["km_N_m"].to_numpy(dtype=np.float64)
    ste_m = df["ste_mm"].to_numpy(dtype=np.float64) * 1.0e-3  # mm -> m

    n_pts = len(phase_rad)
    dphase = period_rad / float(n_pts)

    return PeriodicStiffnessTable(
        name=f"Stage1_FE_{case}",
        period_rad=period_rad,
        phase_rad=phase_rad,
        km_n_m=km,
        ste_m=ste_m,
        km_mean=float(np.mean(km)),
        dphase=dphase,
        n_pts=n_pts,
        source_desc=desc,
    )
