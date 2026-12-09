# -*- coding: utf-8 -*-
"""
第一级直齿轮副（SS1.5-29 ↔ SS1.5-95）集中参数动力学模型（6-DOF LPM）参数配置

参数来源：
1. 资料/定轴齿轮箱技术参数说明书.docx（KHK SS1.5 标准直齿轮，MB ER-16K 轴承）
2. 源码/显式仿真/构建第一级齿轮健康与缺齿模型.py（S45C 材料、内孔半径、轴承刚度与阻尼）
3. 附录/公式与模态.md（第一级 29/95 预载耦合模态与质量基准）
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

# 项目根目录：毕业设计/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "数据"


@dataclass(frozen=True)
class GearSpec:
    """单个标准渐开线直齿轮物理与几何参数（SI 单位制：m, kg, rad）。"""

    name: str
    teeth: int
    module: float = 0.0015          # 模数 m (m)
    pressure_angle_deg: float = 20.0
    face_width: float = 0.015       # 齿宽 b (m)
    bore_radius: float = 0.0127     # 内孔半径 (m, 1 英寸轴径 -> 25.4 mm / 2)
    density: float = 7850.0         # S45C 密度 (kg/m^3)
    youngs_modulus: float = 206e9   # S45C 弹性模量 (Pa)
    poissons_ratio: float = 0.30    # 泊松比
    ha_star: float = 1.0            # 齿顶高系数
    c_star: float = 0.25            # 顶隙系数

    @property
    def alpha(self) -> float:
        return math.radians(self.pressure_angle_deg)

    @property
    def pitch_radius(self) -> float:
        return 0.5 * self.module * self.teeth

    @property
    def base_radius(self) -> float:
        return self.pitch_radius * math.cos(self.alpha)

    @property
    def addendum_radius(self) -> float:
        return self.pitch_radius + self.ha_star * self.module

    @property
    def dedendum_radius(self) -> float:
        return self.pitch_radius - (self.ha_star + self.c_star) * self.module

    @property
    def mass(self) -> float:
        """基于分度圆等效圆环面积计算齿轮质量（与 Abaqus 2D 平面模型误差 < 0.8%）。"""
        area = math.pi * (self.pitch_radius**2 - self.bore_radius**2)
        return self.density * self.face_width * area

    @property
    def inertia(self) -> float:
        """极转动惯量 I = 0.5 * rho * b * pi * (r^4 - r_bore^4) (kg*m^2)。"""
        return 0.5 * self.density * self.face_width * math.pi * (
            self.pitch_radius**4 - self.bore_radius**4
        )


@dataclass(frozen=True)
class BearingSpec:
    """ER-16K 轴承等效线性支承刚度与阻尼（沿用 Abaqus v3 标定口径）。"""

    kx: float = 1.0e8   # N/m (1e5 N/mm)
    ky: float = 1.0e8   # N/m
    cx: float = 700.0   # N*s/m
    cy: float = 700.0   # N*s/m


@dataclass
class Stage1Config:
    """第一级 29/95 直齿轮副 6-DOF 集中参数模型配置（SI 单位制）。"""

    g1: GearSpec = field(default_factory=lambda: GearSpec("G1_SS1.5-29", teeth=29))
    g2: GearSpec = field(default_factory=lambda: GearSpec("G2_SS1.5-95", teeth=95))

    center_distance: float = 0.0930  # 中心距 a1 = 93.0 mm

    # ER-16K 轴承支承参数（与 Abaqus Explicit v3 严格一致：RP1 700 N·s/m, RP2 1500 N·s/m）
    bearing1: BearingSpec = field(default_factory=lambda: BearingSpec(1.0e8, 1.0e8, 700.0, 700.0))
    bearing2: BearingSpec = field(default_factory=lambda: BearingSpec(1.0e8, 1.0e8, 1500.0, 1500.0))

    # 啮合阻尼比（文献常用 0.03~0.08，Abaqus v3 接触临界阻尼比为 0.03）
    zeta_mesh: float = 0.05

    # 齿侧半间隙 b_half (m)，总齿侧间隙为 2*b_half（默认 0.06 mm）
    backlash_half: float = 3.0e-5

    # 电机恒速驱动等效扭转刚度与阻尼（抑制刚体转角漂移；也可切为 "torque_balanced"）
    motor_drive_mode: str = "speed_controlled"
    k_motor: float = 2.0e4     # N*m/rad
    c_motor: float = 15.0      # N*m*s/rad

    # 运行工况参数
    input_freq_hz: float = 30.0     # 输入轴转频 (Hz)
    input_torque_nm: float = 10.0   # 输入扭矩 (N*m)，与准静态 10 N·m 标定一致

    @property
    def gear_ratio(self) -> float:
        return self.g2.teeth / self.g1.teeth

    @property
    def omega_in(self) -> float:
        return 2.0 * math.pi * self.input_freq_hz

    @property
    def omega_out(self) -> float:
        return self.omega_in / self.gear_ratio

    @property
    def f_mid_hz(self) -> float:
        """大齿轮（中间轴）转频，即 15 号故障齿冲击基频 (Hz)。"""
        return self.input_freq_hz / self.gear_ratio

    @property
    def fm1_hz(self) -> float:
        """第一级啮合基频 (Hz)。"""
        return self.g1.teeth * self.input_freq_hz

    @property
    def output_torque_nm(self) -> float:
        """理想稳态平衡下的从动轮阻力矩 (N*m)。"""
        return self.input_torque_nm * self.gear_ratio

    @property
    def contact_ratio(self) -> float:
        """端面重合度 epsilon_alpha。"""
        alpha = self.g1.alpha
        pb = math.pi * self.g1.module * math.cos(alpha)
        la = (
            math.sqrt(self.g1.addendum_radius**2 - self.g1.base_radius**2)
            + math.sqrt(self.g2.addendum_radius**2 - self.g2.base_radius**2)
            - self.center_distance * math.sin(alpha)
        )
        return la / pb

    @property
    def mesh_line_angle(self) -> float:
        """
        水平布置（G1 在原点，G2 在 +x 处，与 Abaqus 2D 显式模型完全一致）下的啮合线方向角 (rad)。
        phi_m = -(pi/2 - alpha) = -70°：
        cos(phi_m) = +sin(20°) > 0（径向分离力沿 +x 推开 G2），
        sin(phi_m) = -cos(20°) < 0（切向驱动力沿 -y，|Fy/Fx| = cot(20°) ≈ 2.747）。
        """
        return -(0.5 * math.pi - self.g1.alpha)
