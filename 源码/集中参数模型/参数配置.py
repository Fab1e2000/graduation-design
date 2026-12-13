# -*- coding: utf-8 -*-
"""
第一级直齿轮副（SS1.5-29 ↔ SS1.5-95）精细化集中参数动力学模型（Stage1LPM v2）参数配置

参数与物理口径来源：
1. 资料/定轴齿轮箱技术参数说明书.docx（KHK SS1.5 标准直齿轮，MB ER-16K 轴承）
2. 源码/显式仿真/构建第一级齿轮健康与缺齿模型.py（S45C 材料、精确渐开线轮廓、0.40 mm 齿面网格、
   0.08 齿面摩擦系数、RP1 恒角速度驱动 + RP2 10 N·m 负载力矩、轴承刚度与阻尼）
3. 源码/显式仿真/处理第一级仿真数据.py（5400 Hz 8 阶零相位抗混叠低通降采样至 12800 Hz，理论法向啮合力均值 149.36 N）
4. Abruzzo et al., MMT 180 (2023) 105139 & Liang et al., MSSP 98 (2018) 852–876
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Tuple

# 项目根目录：毕业设计/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "数据"


def _exact_involute_mass_and_inertia(
    teeth: int,
    module: float,
    pressure_angle_deg: float,
    face_width: float,
    bore_radius: float,
    density: float,
    ha_star: float = 1.0,
    c_star: float = 0.25,
    n_flank: int = 40,
    n_arc: int = 20,
) -> Tuple[float, float]:
    """按与 Abaqus 2D 显式模型完全一致的闭环渐开线齿廓（格林公式）计算精确质量与极转动惯量。"""
    alpha = math.radians(pressure_angle_deg)
    r = 0.5 * module * teeth
    rb = r * math.cos(alpha)
    ra = r + ha_star * module
    rf = r - (ha_star + c_star) * module
    step = 2.0 * math.pi / teeth

    inv_a = math.tan(alpha) - alpha
    psi_b = math.pi / (2.0 * teeth) + inv_a

    def inv_theta(rk: float) -> float:
        ak = math.acos(min(1.0, rb / rk))
        return psi_b - (math.tan(ak) - ak)

    r_start = max(rb, rf + 0.05e-3)
    th_start = inv_theta(r_start)
    th_root = min(th_start + 0.08 * step, 0.40 * step)

    pts = [(rf * math.cos(-th_root), rf * math.sin(-th_root))]
    for k in range(n_flank + 1):
        rk = r_start + (ra - r_start) * k / float(n_flank)
        th = -inv_theta(rk)
        pts.append((rk * math.cos(th), rk * math.sin(th)))
    th_tip = inv_theta(ra)
    for k in range(1, n_arc):
        th = -th_tip + (2.0 * th_tip) * k / float(n_arc)
        pts.append((ra * math.cos(th), ra * math.sin(th)))
    for k in range(n_flank, -1, -1):
        rk = r_start + (ra - r_start) * k / float(n_flank)
        th = inv_theta(rk)
        pts.append((rk * math.cos(th), rk * math.sin(th)))
    pts.append((rf * math.cos(th_root), rf * math.sin(th_root)))
    next_root = step - th_root
    for k in range(1, n_arc + 1):
        th = th_root + (next_root - th_root) * k / float(n_arc)
        pts.append((rf * math.cos(th), rf * math.sin(th)))

    area_outer = 0.0
    polar_j_outer = 0.0
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        cross = x0 * y1 - x1 * y0
        area_outer += 0.5 * cross
        polar_j_outer += (1.0 / 12.0) * cross * (
            (x0 * x0 + x0 * x1 + x1 * x1) + (y0 * y0 + y0 * y1 + y1 * y1)
        )

    area_outer *= teeth
    polar_j_outer *= teeth
    area_bore = math.pi * (bore_radius ** 2)
    polar_j_bore = 0.5 * math.pi * (bore_radius ** 4)
    mass = density * face_width * (area_outer - area_bore)
    inertia = density * face_width * (polar_j_outer - polar_j_bore)
    return mass, inertia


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

    @cached_property
    def _exact_mi(self) -> Tuple[float, float]:
        return _exact_involute_mass_and_inertia(
            teeth=self.teeth,
            module=self.module,
            pressure_angle_deg=self.pressure_angle_deg,
            face_width=self.face_width,
            bore_radius=self.bore_radius,
            density=self.density,
            ha_star=self.ha_star,
            c_star=self.c_star,
        )

    @property
    def mass(self) -> float:
        """精确渐开线齿廓平面质量（kg）。"""
        return self._exact_mi[0]

    @property
    def inertia(self) -> float:
        """精确渐开线齿廓极转动惯量（kg·m²）。"""
        return self._exact_mi[1]


@dataclass(frozen=True)
class BearingSpec:
    """ER-16K 轴承等效线性支承刚度与阻尼（沿用 Abaqus v3 标定口径）。"""

    kx: float = 1.0e8   # N/m (1e5 N/mm)
    ky: float = 1.0e8   # N/m
    cx: float = 700.0   # N*s/m
    cy: float = 700.0   # N*s/m


@dataclass
class Stage1Config:
    """第一级 29/95 直齿轮副精细化集中参数动力学模型配置（SI 单位制）。"""

    g1: GearSpec = field(default_factory=lambda: GearSpec("G1_SS1.5-29", teeth=29))
    g2: GearSpec = field(default_factory=lambda: GearSpec("G2_SS1.5-95", teeth=95))

    center_distance: float = 0.0930  # 中心距 a1 = 93.0 mm

    # ER-16K 轴承支承参数（与 Abaqus Explicit v3 严格一致：RP1 700 N·s/m, RP2 1500 N·s/m）
    bearing1: BearingSpec = field(default_factory=lambda: BearingSpec(1.0e8, 1.0e8, 700.0, 700.0))
    bearing2: BearingSpec = field(default_factory=lambda: BearingSpec(1.0e8, 1.0e8, 1500.0, 1500.0))

    # 齿面局部碰撞/材料波耗散阻尼比（参考 Abruzzo et al., MMT 2023 Sec. 6.2 标定值 0.01）
    zeta_mesh: float = 0.010

    # 齿面滑动库仑摩擦系数（与 Abaqus Explicit v3 TangentialBehavior table=((0.08,)) 严格一致）
    friction_coeff: float = 0.08
    friction_v_reg: float = 0.03    # 节点处相对滑动速度平滑正则化阈值 (m/s)

    # 齿侧半间隙 b_half (m)，总齿侧间隙为 2*b_half（默认 0.06 mm）
    backlash_half: float = 3.0e-5

    # 驱动边界模式：
    # - "prescribed_speed": 与 Abaqus Explicit v3 VelocityBC(vr3=188.5) 严格一致，锁死主动轮转角扰动
    # - "speed_controlled": 柔性电机扭转弹簧阻尼近似
    # - "torque_balanced" : 双端纯力矩平衡自由系统
    motor_drive_mode: str = "prescribed_speed"
    k_motor: float = 2.0e4     # N*m/rad（仅 speed_controlled 模式使用）
    c_motor: float = 15.0      # N*m*s/rad

    # 运行工况参数（与 Abaqus Explicit v3 Load-Torque on Set_RP2 = 10000 N·mm = 10 N·m 严格对齐）
    input_freq_hz: float = 30.0          # 输入轴转频 (Hz)
    output_load_torque_nm: float = 10.0  # 从动大齿轮 RP2 负载阻力矩 (N*m)，理论平均啮合力 = 149.36 N

    # 齿面离散几何轮廓（无载接触建立角起伏）的目标网格尺度：
    # - v3 光滑齿面版（当前正式）：0.20 mm，即直接采用准静态正式网格数据，折算系数 = 1；
    # - v2 网格对齐版（已归档）  ：0.40 mm，按 0.20/0.15 mm 收敛规律放大约 2.50 倍以模仿 Explicit v3 的粗齿面网格。
    profile_target_mesh_mm: float = 0.20
    tvms_tooth_mesh_mm: float = 0.20
    profile_harmonic_max: int = 6        # 单齿距周期接触轮廓保留至 6*fm1 = 5220 Hz (< 5400 Hz 抗混叠截止)

    # 第一级准静态表后端：默认 2d_fe 完全沿用原 2D 处理链路；
    # 3d_fe_120 / 3d_fe_60 显式读取 3D 绝对物理量（每齿距 120 / 60 点）。
    # 3D 后端必须显式选择，缺文件或数据不合格会报错，绝不回退 2D。
    fe_backend: str = "2d_fe"
    # 可选显式 3D CSV 路径（healthy / crack / missing），优先于默认文件名。
    # 使用显式路径时仍需选择 3d_fe_120 / 3d_fe_60 后端。
    fe_3d_paths: dict[str, str | Path] = field(default_factory=dict)
    # 便捷的单文件显式路径（仅单工况加载时使用）。
    fe_3d_path: str | Path | None = None

    # 稳态预热与零相位抗混叠降采样（严格对齐 处理第一级仿真数据.py）
    warmup_s: float = 0.15               # 负时间段稳态预热时长 (s)，消除启动瞬态对低频包络谱的污染
    aa_oversample: int = 8               # 内部抗混叠采样倍率（8 * 12800 = 102400 Hz）
    aa_cutoff_hz: float = 5400.0         # 8 阶零相位 Butterworth 低通截止频率 (Hz)

    @property
    def gear_ratio(self) -> float:
        return self.g2.teeth / self.g1.teeth

    @property
    def input_torque_nm(self) -> float:
        """稳态平衡下的主动小齿轮驱动力矩 (N*m)。"""
        return self.output_load_torque_nm / self.gear_ratio

    @property
    def output_torque_nm(self) -> float:
        """从动大齿轮阻力矩 (N*m)。"""
        return self.output_load_torque_nm

    @property
    def nominal_mesh_force_n(self) -> float:
        """理论稳态平均法向啮合力 F_m = T_out / r_b2 (N)。"""
        return self.output_load_torque_nm / self.g2.base_radius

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
