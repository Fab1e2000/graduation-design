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
import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path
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
    # 后端溯源元数据；新增字段均有默认值，保持旧构造调用兼容。
    backend: str = "2d_fe"
    model_dimension: str = "2d"
    source_path: str = ""
    source_sha256: str = ""
    n_pts_per_pitch: int = 60
    data_semantics: str = "2d_mesh_scaled_periodic"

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

    默认 2d_fe 保持原处理逐元素不变。显式 3d_fe_120 / 3d_fe_60 直接读取
    绝对物理量，不做 FFT、轮廓折算或无效位填补；任何输入不合格均立即报错。
    """
    cfg = cfg if cfg is not None else Stage1Config()
    rb1_m = cfg.g1.base_radius

    if cfg.fe_backend == "2d_fe_v2":
        return _load_stage1_2d_v2_table(case, cfg, rb1_m=rb1_m)
    if cfg.fe_backend != "2d_fe":
        return _load_stage1_3d_fe_table(case, cfg, rb1_m=rb1_m)
    if cfg.fe_3d_path is not None or cfg.fe_3d_paths:
        raise ValueError("提供 3D CSV 路径时必须显式选择 3d_fe_120 或 3d_fe_60 后端")

    healthy_path = DATA_DIR / "准静态" / "TVMS_S1_健康_10Nm_0.20mm.csv"
    df_h = pd.read_csv(healthy_path).iloc[:-1].reset_index(drop=True)  # 60 点严格单齿距

    km_60_raw = df_h["km_N_m"].to_numpy(dtype=np.float64)
    ka_60_raw = df_h["km_secant_N_m"].to_numpy(dtype=np.float64)
    ste_60_raw = df_h["ste_mm"].to_numpy(dtype=np.float64) * 1.0e-3
    thc_60_raw = df_h["theta_contact_rad"].to_numpy(dtype=np.float64)

    scale, exponent = _estimate_mesh_profile_scale(
        explicit_mesh_mm=cfg.profile_target_mesh_mm,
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
        source_path=str(healthy_path if case == "healthy" else csv_path),
        n_pts_per_pitch=n_pts if case == "healthy" else n_pts // 95,
    )


def _load_stage1_2d_v2_table(
    case: FaultCase,
    cfg: Stage1Config,
    *,
    rb1_m: float,
) -> PeriodicStiffnessTable:
    """
    加载第一阶段重构后的高分辨率 2D（0.05 mm 固定网格旋转，120 点/齿距，11400 点全周期）正式数据。
    直接读取严格解耦的局部切线刚度、弹性割线刚度、弹性 STE 与几何脱啮空程，不做任何人工 FFT 平滑或缩放。
    """
    del rb1_m  # 正式表已直接提供沿啮合线位移 gap_loa_mm 与 ste_elastic_mm
    if case not in ("healthy", "crack", "missing"):
        raise ValueError(f"不支持的工况类型: {case}，应为 healthy / crack / missing")

    tag = {"healthy": "健康", "crack": "裂纹", "missing": "缺齿"}[case]
    path = (
        DATA_DIR
        / "准静态2D_正式"
        / case
        / f"TVMS_S1_{tag}_10Nm_0.05mm_全周期11400点.csv"
    )
    if not path.is_file():
        raise FileNotFoundError(f"新版第一阶段正式 2D 数据不存在: {path}")

    df = pd.read_csv(path)
    n_per_pitch = 120
    pitches = cfg.g2.teeth  # 95
    expected_n = n_per_pitch * pitches  # 11400
    period_rad = pitches * (2.0 * math.pi / cfg.g1.teeth)

    required = (
        "phase_deg",
        "phase_rad",
        "km_tan_N_m",
        "km_el_sec_N_m",
        "ste_elastic_mm",
        "gap_loa_mm",
        "valid",
    )
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"新版 2D CSV 缺少列 {missing_cols}: {path}")
    if len(df) != expected_n:
        raise ValueError(f"新版 2D CSV 点数错误: 期望 {expected_n}，实际 {len(df)}: {path}")

    valid = _read_bool_column(df, "valid", path)
    if not np.all(valid):
        bad = np.flatnonzero(~valid)[:10].tolist()
        raise ValueError(f"新版 2D CSV 含无效行 {bad}: {path}")

    phase = pd.to_numeric(df["phase_rad"], errors="raise").to_numpy(dtype=np.float64)
    expected_phase = np.arange(expected_n, dtype=np.float64) * (period_rad / expected_n)
    if not np.allclose(phase, expected_phase, rtol=1.0e-8, atol=1.0e-10):
        raise ValueError(f"新版 2D CSV 相位非均匀半开全周期: {path}")

    km = pd.to_numeric(df["km_tan_N_m"], errors="raise").to_numpy(dtype=np.float64)
    ka = pd.to_numeric(df["km_el_sec_N_m"], errors="raise").to_numpy(dtype=np.float64)
    ste_m = pd.to_numeric(df["ste_elastic_mm"], errors="raise").to_numpy(dtype=np.float64) * 1.0e-3
    egap_m = pd.to_numeric(df["gap_loa_mm"], errors="raise").to_numpy(dtype=np.float64) * 1.0e-3

    for col_name, arr in (("km_tan_N_m", km), ("km_el_sec_N_m", ka), ("ste_elastic_mm", ste_m), ("gap_loa_mm", egap_m)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"新版 2D CSV 列 {col_name} 含非有限值: {path}")

    dphase = period_rad / float(expected_n)
    degap_dphi = (np.roll(egap_m, -1) - np.roll(egap_m, 1)) / (2.0 * dphase)

    # 目标负载 T (10 N·m) 处的二次弹性响应曲面 F(delta) = (a1 + a2*delta)*delta：
    #   割线刚度 F(ste)/ste = a1 + a2*ste = ka
    #   局部切线 F'(ste)    = a1 + 2*a2*ste = km
    # 联立得 a1 = 2*ka - km, a2 = (ka - a1) / ste，确保在额定挠度 ste 处同时严格满足割线与切线条件。
    a1 = np.maximum(2.0 * ka - km, 0.25 * ka)
    a2 = (ka - a1) / np.maximum(ste_m, 1.0e-9)

    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    max_gap_m = float(np.max(egap_m))
    desc = (
        f"Abaqus 2D 高分辨率正式{tag}数据 ({path.name}, 11400点/95齿, "
        f"0.05 mm 固定网格, 最大脱啮空程 {max_gap_m*1e6:.2f} μm)"
    )

    return PeriodicStiffnessTable(
        name=f"Stage1_FE2Dv2_{case}",
        period_rad=period_rad,
        phase_rad=phase,
        km_n_m=km,
        ka_n_m=ka,
        ste_m=ste_m,
        egap_m=egap_m,
        degap_dphi_m_rad=degap_dphi,
        a1_n_m=a1,
        a2_n_m2=a2,
        km_mean=float(np.mean(km)),
        ka_mean=float(np.mean(ka)),
        max_fault_gap_m=max_gap_m,
        mesh_profile_scale=1.0,
        dphase=dphase,
        n_pts=expected_n,
        source_desc=desc,
        backend="2d_fe_v2",
        model_dimension="2d",
        source_path=str(path.resolve()),
        source_sha256=source_hash,
        n_pts_per_pitch=n_per_pitch,
        data_semantics="2d_v2_fixed_mesh_decoupled_11400pt",
    )


def _read_bool_column(df: pd.DataFrame, column: str, path: Path) -> np.ndarray:
    """严格解析 CSV 布尔列，拒绝缺失、未知字符串和非 0/1 数值。"""
    def parse(value: object) -> bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        text = str(value).strip().lower()
        if text in ("true", "1"):
            return True
        if text in ("false", "0"):
            return False
        raise ValueError(f"3D 表布尔列 {column!r} 含非法值 {value!r}: {path}")

    try:
        return df[column].map(parse).to_numpy(dtype=bool)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"3D 表布尔列 {column!r} 无效: {path}: {exc}") from exc


def _load_stage1_3d_fe_table(
    case: FaultCase,
    cfg: Stage1Config,
    *,
    rb1_m: float,
) -> PeriodicStiffnessTable:
    """严格加载 3D 半开单周期 CSV；所有物理量均为绝对量，直接使用。"""
    if case not in ("healthy", "crack", "missing"):
        raise ValueError(f"不支持的工况类型: {case}，应为 healthy / crack / missing")
    if cfg.fe_backend not in ("3d_fe_120", "3d_fe_60"):
        raise ValueError(
            f"不支持的准静态后端: {cfg.fe_backend!r}，"
            "应为 2d_fe / 3d_fe_120 / 3d_fe_60"
        )
    n_per_pitch = 120 if cfg.fe_backend == "3d_fe_120" else 60
    pitches = 1 if case == "healthy" else 95
    expected_n = n_per_pitch * pitches
    period_rad = pitches * (2.0 * math.pi / cfg.g1.teeth)

    tag = {"healthy": "健康", "crack": "裂纹", "missing": "缺齿"}[case]
    default_name = (
        f"TVMS_S1_3D_健康_10Nm_{n_per_pitch}pt.csv"
        if case == "healthy"
        else f"TVMS_S1_3D_{tag}_10Nm_全周期.csv"
    )
    default_path = DATA_DIR / "准静态3D" / default_name
    explicit_path = cfg.fe_3d_path if cfg.fe_3d_path is not None else cfg.fe_3d_paths.get(case)
    path = Path(explicit_path).expanduser() if explicit_path is not None else default_path
    if not path.is_file():
        raise FileNotFoundError(f"显式 3D 后端所需 CSV 不存在，未回退 2D: {path}")

    required = (
        "phase_deg", "phase_rad", "km_N_m", "km_secant_N_m",
        "theta_contact_rad", "ste_mm", "valid", "contact_active",
    )
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"无法读取 3D CSV: {path}: {exc}") from exc
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"3D CSV 缺少列 {missing}: {path}")
    if len(df) != expected_n:
        raise ValueError(
            f"3D CSV 点数错误: {path}，得到 {len(df)}，"
            f"应为 {expected_n}（{n_per_pitch} 点/齿距 × {pitches} 齿距）"
        )

    numeric: dict[str, np.ndarray] = {}
    for column in required[:6]:
        try:
            values = pd.to_numeric(df[column], errors="raise").to_numpy(dtype=np.float64)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"3D CSV 数值列 {column!r} 非法: {path}: {exc}") from exc
        if not np.all(np.isfinite(values)):
            raise ValueError(f"3D CSV 数值列 {column!r} 含非有限值: {path}")
        numeric[column] = values
    valid = _read_bool_column(df, "valid", path)
    _read_bool_column(df, "contact_active", path)  # False 表示真实脱啮，不填补。
    invalid = np.flatnonzero(~valid)
    if len(invalid):
        raise ValueError(f"3D CSV 含 valid=False 行 {invalid[:10].tolist()}（共 {len(invalid)} 行）: {path}")

    phase = numeric["phase_rad"]
    phase_deg = numeric["phase_deg"]
    expected_phase = np.arange(expected_n, dtype=np.float64) * (period_rad / expected_n)
    expected_deg = np.degrees(expected_phase)
    if not np.allclose(phase, expected_phase, rtol=1.0e-8, atol=1.0e-10):
        raise ValueError(f"3D CSV phase_rad 必须为从 0 开始的均匀严格半开周期: {path}")
    if not np.allclose(phase_deg, expected_deg, rtol=1.0e-8, atol=1.0e-8):
        raise ValueError(f"3D CSV phase_deg 必须为从 0 开始的均匀严格半开周期: {path}")
    if not np.allclose(phase_deg, np.degrees(phase), rtol=1.0e-8, atol=1.0e-8):
        raise ValueError(f"3D CSV phase_deg 与 phase_rad 不一致: {path}")
    if phase[-1] >= period_rad or np.any(np.diff(phase) <= 0.0):
        raise ValueError(f"3D CSV 相位必须严格递增且不含周期终点: {path}")

    km = numeric["km_N_m"]
    ka = numeric["km_secant_N_m"]
    ste_m = numeric["ste_mm"] * 1.0e-3
    egap_m = numeric["theta_contact_rad"] * rb1_m
    dphase = period_rad / float(expected_n)
    degap_dphi = (np.roll(egap_m, -1) - np.roll(egap_m, 1)) / (2.0 * dphase)

    # 与 2D 完全相同的 Abruzzo a1/a2 公式；3D 的 km/ka/ste/egap 不裁剪、不平滑。
    a2 = (ka - km) / np.maximum(0.45 * ste_m, 1.0e-9)
    a1 = np.maximum(ka - a2 * ste_m, 0.25 * ka)
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    max_fault_gap_m = 0.0
    if case != "healthy":
        healthy_cfg = copy.copy(cfg)
        healthy_cfg.fe_3d_path = cfg.fe_3d_paths.get("healthy")
        healthy_cfg.fe_3d_paths = {}
        try:
            healthy = _load_stage1_3d_fe_table("healthy", healthy_cfg, rb1_m=rb1_m)
        except FileNotFoundError:
            # 故障表可独立加载；仅附加空程溯源指标在健康表缺失时标记为NaN。
            max_fault_gap_m = float("nan")
        else:
            healthy_gap = np.interp(phase, healthy.phase_rad, healthy.egap_m, period=healthy.period_rad)
            max_fault_gap_m = float(np.max(egap_m - healthy_gap))
    return PeriodicStiffnessTable(
        name=f"Stage1_FE_{case}",
        period_rad=period_rad,
        phase_rad=phase,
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
        mesh_profile_scale=1.0,
        dphase=dphase,
        n_pts=expected_n,
        source_desc=(
            f"Abaqus 3D 准静态{tag}绝对物理量 ({path.name}, {expected_n}点, "
            f"{n_per_pitch}点/齿距, SHA256={source_hash[:12]})"
        ),
        backend=cfg.fe_backend,
        model_dimension="3d",
        source_path=str(path.resolve()),
        source_sha256=source_hash,
        n_pts_per_pitch=n_per_pitch,
        data_semantics="3d_absolute_half_open_periodic",
    )
