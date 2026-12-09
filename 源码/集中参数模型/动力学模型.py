# -*- coding: utf-8 -*-
"""
第一级直齿轮副（29/95）6 自由度弯扭耦合集中参数动力学模型（Stage1LPM）

自由度顺序：[x1, y1, θ1, x2, y2, θ2]（振动扰动坐标）：
- G1（29 齿输入小齿轮）：径向水平 x1、径向竖直 y1、扭转 θ1
- G2（95 齿中间大齿轮，含 15 号故障齿）：径向水平 x2、径向竖直 y2、扭转 θ2

物理特性：
- 直接读取本项目 Abaqus 2D 准静态有限元 TVMS/STE 正式数据（健康 / 齿根裂纹 / 单齿缺失）；
- 分段非线性齿侧间隙与单边接触（可捕捉脱啮与重啮合冲击）；
- ER-16K 轴承径向弹性与阻尼支承（与 Abaqus Explicit v3 完全一致）；
- 线性化广义特征值模态分析（可直接与 Abaqus 预载 Lanczos 模态逐阶对标）；
- 高性能时域数值积分（定步长 RK4 或 SciPy solve_ivp）。

主要参考文献：
- Abruzzo M., Beghini M., Santus C., Presicce F., MMT 180 (2023) 105139.
- Liang X., Zuo M.J., Feng Z., MSSP 98 (2018) 852–876.
- Kahraman A., Singh R., J. Sound Vib. 142(1) (1990) 49–75.
- Özgüven H.N., Houser D.R., J. Sound Vib. 121(3) (1988) 383–411.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh

from 参数配置 import Stage1Config
from 啮合激励 import FaultCase, PeriodicStiffnessTable, load_stage1_fe_table

SolverType = Literal["rk4", "Radau", "DOP853", "RK45"]


def _mesh_contact_force(
    delta: float,
    delta_dot: float,
    km: float,
    cm: float,
    backlash_total: float,
) -> Tuple[float, int]:
    """
    分段非线性单边齿面接触力（含齿侧间隙与接触阻尼）。

    返回 (F_m [N], contact_state)：
    contact_state = +1 (工作面压紧), 0 (脱啮/间隙内), -1 (齿背碰撞)
    """
    if delta > 0.0:
        f = km * delta + cm * delta_dot
        if f > 0.0:
            return f, 1
        return 0.0, 0
    if delta < -backlash_total:
        f = km * (delta + backlash_total) + cm * delta_dot
        if f < 0.0:
            return f, -1
        return 0.0, 0
    return 0.0, 0


@dataclass
class ModalSummary:
    """线性化模态分析结果。"""

    frequencies_hz: np.ndarray
    mode_shapes: np.ndarray
    dof_names: List[str]
    dominant_dofs: List[str]


class Stage1LPM:
    """第一级（29/95）6 自由度弯扭耦合集中参数模型。"""

    DOF_NAMES = ["x1", "y1", "theta1", "x2", "y2", "theta2"]

    def __init__(
        self,
        cfg: Optional[Stage1Config] = None,
        case: FaultCase = "healthy",
        stage1_table: Optional[PeriodicStiffnessTable] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else Stage1Config()
        self.case = case
        self.stage1_tbl = stage1_table if stage1_table is not None else load_stage1_fe_table(case)

        g1, g2 = self.cfg.g1, self.cfg.g2
        b1, b2 = self.cfg.bearing1, self.cfg.bearing2

        self.M_diag = np.array(
            [g1.mass, g1.mass, g1.inertia, g2.mass, g2.mass, g2.inertia],
            dtype=np.float64,
        )
        self.inv_M_diag = 1.0 / self.M_diag

        self.phi_m = self.cfg.mesh_line_angle
        c1, s1 = math.cos(self.phi_m), math.sin(self.phi_m)
        self.v1 = np.array(
            [c1, s1, g1.base_radius, -c1, -s1, -g2.base_radius],
            dtype=np.float64,
        )

        # 等效啮合质量（用于计算比例啮合阻尼 c_m = 2*zeta*sqrt(k_m * m_e)）
        self.me = (g1.inertia * g2.inertia) / (
            g1.inertia * g2.base_radius**2 + g2.inertia * g1.base_radius**2
        )

        # 轴承支承刚度与阻尼对角项
        self.kb_diag = np.array([b1.kx, b1.ky, 0.0, b2.kx, b2.ky, 0.0], dtype=np.float64)
        self.cb_diag = np.array([b1.cx, b1.cy, 0.0, b2.cx, b2.cy, 0.0], dtype=np.float64)
        if self.cfg.motor_drive_mode == "speed_controlled":
            self.kb_diag[2] = self.cfg.k_motor
            self.cb_diag[2] = self.cfg.c_motor

        # 静态外载向量 [0, 0, T_in, 0, 0, -T_out]
        self.F_ext = np.array(
            [0.0, 0.0, self.cfg.input_torque_nm, 0.0, 0.0, -self.cfg.output_torque_nm],
            dtype=np.float64,
        )

    def linearized_matrices(
        self,
        km_val: Optional[float] = None,
        fix_pinion_rotation: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        构造线性化质量矩阵 M 和刚度矩阵 K。
        fix_pinion_rotation=True 时固定小齿轮转动 theta1（对齐 Abaqus 预载 Lanczos 模态边界条件）。
        """
        km = self.stage1_tbl.km_mean if km_val is None else float(km_val)
        M = np.diag(self.M_diag)
        K = np.diag(self.kb_diag) + km * np.outer(self.v1, self.v1)
        if fix_pinion_rotation:
            keep = [0, 1, 3, 4, 5]
            return M[np.ix_(keep, keep)], K[np.ix_(keep, keep)]
        return M, K

    def compute_modal_frequencies(
        self,
        km_val: Optional[float] = None,
        fix_pinion_rotation: bool = False,
    ) -> ModalSummary:
        """求解广义特征值问题 (K - omega^2 M) phi = 0。"""
        M, K = self.linearized_matrices(km_val=km_val, fix_pinion_rotation=fix_pinion_rotation)
        eigvals, eigvecs = eigh(K, M)
        eigvals = np.maximum(eigvals, 0.0)
        freqs = np.sqrt(eigvals) / (2.0 * math.pi)
        dof_names = (
            ["x1", "y1", "x2", "y2", "theta2"] if fix_pinion_rotation else list(self.DOF_NAMES)
        )
        m_sqrt = np.sqrt(np.diag(M))
        dom = [dof_names[int(np.argmax(np.abs(eigvecs[:, j]) * m_sqrt))] for j in range(len(freqs))]
        return ModalSummary(freqs, eigvecs, dof_names, dom)

    def static_equilibrium(self) -> np.ndarray:
        """基于平均啮合刚度求静态初始位移 q0（确保从工作平衡点平稳起算）。"""
        _, K = self.linearized_matrices()
        if self.cfg.motor_drive_mode == "speed_controlled":
            return np.linalg.solve(K, self.F_ext)
        return np.linalg.lstsq(K, self.F_ext, rcond=None)[0]

    def _rhs_and_forces(
        self, t: float, y: np.ndarray, initial_phase_rad: float
    ) -> Tuple[np.ndarray, float, float, float, int]:
        q = y[:6]
        qd = y[6:]
        km, _ = self.stage1_tbl.eval_scalar(initial_phase_rad + self.cfg.omega_in * t)
        cm = 2.0 * self.cfg.zeta_mesh * math.sqrt(km * self.me)

        delta = float(np.dot(self.v1, q))
        delta_dot = float(np.dot(self.v1, qd))
        fm, cstate = _mesh_contact_force(
            delta, delta_dot, km, cm, 2.0 * self.cfg.backlash_half
        )

        f_total = self.F_ext - self.kb_diag * q - self.cb_diag * qd - fm * self.v1
        qdd = f_total * self.inv_M_diag
        return qdd, fm, delta, km, cstate

    def simulate(
        self,
        duration_s: float = 0.65,
        fs_out_hz: float = 12800.0,
        solver: SolverType = "rk4",
        rk4_substeps: int = 16,
        initial_phase_rad: float = 0.0,
    ) -> Dict[str, np.ndarray]:
        """
        时域数值积分，输出列名与 Abaqus Explicit v3 对齐：
        RP1_A1 (x1), RP1_A2 (y1), RP2_A1 (x2), RP2_A2 (y2), Fm, DTE, km, contact_state。
        """
        n_out = int(round(duration_s * fs_out_hz)) + 1
        t_out = np.arange(n_out, dtype=np.float64) / fs_out_hz

        q0 = self.static_equilibrium()
        y0 = np.concatenate([q0, np.zeros(6, dtype=np.float64)])

        omega_in = self.cfg.omega_in
        zeta = self.cfg.zeta_mesh
        me = self.me
        v1 = self.v1
        kb = self.kb_diag
        cb = self.cb_diag
        f_ext = self.F_ext
        inv_m = self.inv_M_diag
        b_tot = 2.0 * self.cfg.backlash_half
        km_arr = self.stage1_tbl.km_n_m
        per = self.stage1_tbl.period_rad
        dphi = self.stage1_tbl.dphase
        n_pts = self.stage1_tbl.n_pts

        def deriv(t_cur: float, state: np.ndarray) -> np.ndarray:
            q = state[:6]
            qd = state[6:]
            phi = (initial_phase_rad + omega_in * t_cur) % per
            pos = phi / dphi
            i0 = int(pos) % n_pts
            km = km_arr[i0] + (pos - int(pos)) * (km_arr[(i0 + 1) % n_pts] - km_arr[i0])
            cm = 2.0 * zeta * math.sqrt(km * me)
            d1 = (
                v1[0] * q[0] + v1[1] * q[1] + v1[2] * q[2]
                + v1[3] * q[3] + v1[4] * q[4] + v1[5] * q[5]
            )
            dd1 = (
                v1[0] * qd[0] + v1[1] * qd[1] + v1[2] * qd[2]
                + v1[3] * qd[3] + v1[4] * qd[4] + v1[5] * qd[5]
            )
            fm, _ = _mesh_contact_force(d1, dd1, km, cm, b_tot)
            qdd = (f_ext - kb * q - cb * qd - fm * v1) * inv_m
            out = np.empty(12, dtype=np.float64)
            out[:6] = qd
            out[6:] = qdd
            return out

        q_hist = np.empty((n_out, 6), dtype=np.float64)
        qd_hist = np.empty((n_out, 6), dtype=np.float64)
        qdd_hist = np.empty((n_out, 6), dtype=np.float64)
        fm_hist = np.empty(n_out, dtype=np.float64)
        dte_hist = np.empty(n_out, dtype=np.float64)
        km_hist = np.empty(n_out, dtype=np.float64)
        cs_hist = np.empty(n_out, dtype=np.int8)

        if solver == "rk4":
            dt = 1.0 / (fs_out_hz * rk4_substeps)
            half_dt = 0.5 * dt
            sixth_dt = dt / 6.0
            state = y0.copy()
            t_cur = 0.0
            for k in range(n_out):
                q_hist[k] = state[:6]
                qd_hist[k] = state[6:]
                qdd_k, fm_k, d_k, km_k, cs_k = self._rhs_and_forces(t_cur, state, initial_phase_rad)
                qdd_hist[k] = qdd_k
                fm_hist[k] = fm_k
                dte_hist[k] = d_k
                km_hist[k] = km_k
                cs_hist[k] = cs_k
                if k == n_out - 1:
                    break
                for _ in range(rk4_substeps):
                    k1 = deriv(t_cur, state)
                    k2 = deriv(t_cur + half_dt, state + half_dt * k1)
                    k3 = deriv(t_cur + half_dt, state + half_dt * k2)
                    k4 = deriv(t_cur + dt, state + dt * k3)
                    state = state + sixth_dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                    t_cur += dt
        else:
            sol = solve_ivp(
                deriv, (0.0, t_out[-1]), y0, method=solver, t_eval=t_out, rtol=1e-6, atol=1e-9
            )
            if not sol.success:
                raise RuntimeError(f"solve_ivp 求解失败: {sol.message}")
            Y = sol.y.T
            q_hist = Y[:, :6]
            qd_hist = Y[:, 6:]
            for k in range(n_out):
                qdd_k, fm_k, d_k, km_k, cs_k = self._rhs_and_forces(t_out[k], Y[k], initial_phase_rad)
                qdd_hist[k] = qdd_k
                fm_hist[k] = fm_k
                dte_hist[k] = d_k
                km_hist[k] = km_k
                cs_hist[k] = cs_k

        return {
            "t": t_out,
            "q": q_hist,
            "qd": qd_hist,
            "qdd": qdd_hist,
            "RP1_A1": qdd_hist[:, 0],
            "RP1_A2": qdd_hist[:, 1],
            "RP2_A1": qdd_hist[:, 3],
            "RP2_A2": qdd_hist[:, 4],
            "Fm": fm_hist,
            "DTE": dte_hist,
            "km": km_hist,
            "contact_state": cs_hist,
        }
