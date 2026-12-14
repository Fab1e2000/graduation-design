# -*- coding: utf-8 -*-
"""
第一级直齿轮副（29/95）精细化集中参数动力学模型（Stage1LPM v2）

自由度顺序：[x1, y1, θ1, x2, y2, θ2]（振动扰动坐标）：
- G1（29 齿输入小齿轮）：径向水平 x1、径向竖直 y1、扭转 θ1
- G2（95 齿中间大齿轮，含 15 号故障齿）：径向水平 x2、径向竖直 y2、扭转 θ2

v2 精细化物理特性（对标顶刊文献与 Abaqus Explicit v3）：
1. Abruzzo et al. (MMT 2023) 平均割线刚度 ka 与局部切线刚度 kl 联合二次非线性接触力曲面；
2. 准静态有限元提取的无载接触建立轮廓与缺齿几何脱啮空程 e_gap(ψ)（还原缺齿单齿区完全脱啮与角外重啮合速度碰撞冲击，Mark et al., MSSP 2019）；
3. 多齿对交替载荷分配与节点变向齿面滑动库仑摩擦力（μ = 0.08，激发垂直啮合线方向独立弯扭耦合，Howard et al., MSSP 2001; He et al., JSV 2007; Liang et al., MSSP 2018）；
4. 严格对齐 Explicit v3 的驱动/负载边界（RP1 恒角速度驱动 + RP2 10 N·m 阻力矩，平均啮合力 149.36 N）、负时间稳态预热与 5400 Hz 8 阶零相位 Butterworth 抗混叠降采样。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt

from 参数配置 import Stage1Config
from 啮合激励 import FaultCase, PeriodicStiffnessTable, load_stage1_fe_table

SolverType = Literal["rk4", "Radau", "DOP853", "RK45"]


def _abruzzo_contact_force(
    delta: float,
    delta_dot: float,
    a1: float,
    a2: float,
    km_loc: float,
    cm: float,
    backlash_total: float,
) -> Tuple[float, int]:
    """
    Abruzzo (2023) 双刚度二次弹性力 + 穿透深度正则化非对称碰撞阻尼 + 单边齿侧间隙接触律。

    返回 (F_m [N], contact_state)：
    contact_state = +1 (工作面压紧), 0 (脱啮/空程间隙内), -1 (齿背碰撞)
    """
    if delta > 0.0:
        f_el = (a1 + a2 * delta) * delta
        min_el = 0.10 * km_loc * delta
        if f_el < min_el:
            f_el = min_el
        # 接触浅层阻尼平滑过渡（Hunt-Crossley 型），避免脱啮分离瞬间产生非物理粘附拉力
        damp_scale = 1.0 if delta >= 2.0e-7 else (delta * 5.0e6)
        f = f_el + cm * damp_scale * delta_dot
        if f > 0.0:
            return f, 1
        return 0.0, 0
    if delta < -backlash_total:
        u_b = delta + backlash_total
        f = a1 * u_b + cm * delta_dot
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
    """第一级（29/95）精细化弯扭耦合集中参数动力学模型（v2）。"""

    DOF_NAMES = ["x1", "y1", "theta1", "x2", "y2", "theta2"]

    def __init__(
        self,
        cfg: Optional[Stage1Config] = None,
        case: FaultCase = "healthy",
        stage1_table: Optional[PeriodicStiffnessTable] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else Stage1Config()
        self.case = case
        self.stage1_tbl = (
            stage1_table
            if stage1_table is not None
            else load_stage1_fe_table(case, cfg=self.cfg)
        )

        g1, g2 = self.cfg.g1, self.cfg.g2
        b1, b2 = self.cfg.bearing1, self.cfg.bearing2

        self.M_diag = np.array(
            [g1.mass, g1.mass, g1.inertia, g2.mass, g2.mass, g2.inertia],
            dtype=np.float64,
        )
        self.inv_M_diag = 1.0 / self.M_diag

        self.phi_m = self.cfg.mesh_line_angle
        c1, s1 = math.cos(self.phi_m), math.sin(self.phi_m)
        # 垂直啮合线切向滑动单位向量（由接触几何确定）
        self.tx, self.ty = -s1, c1

        self.prescribed_pinion = self.cfg.motor_drive_mode == "prescribed_speed"
        self.v1_full = np.array(
            [c1, s1, g1.base_radius, -c1, -s1, -g2.base_radius],
            dtype=np.float64,
        )
        self.v1 = self.v1_full.copy()
        if self.prescribed_pinion:
            self.v1[2] = 0.0

        # 等效啮合质量（用于计算碰撞阻尼 c_m = 2*zeta*sqrt(k_m * m_e)）
        if self.prescribed_pinion:
            self.me = g2.inertia / (g2.base_radius ** 2)
        else:
            self.me = (g1.inertia * g2.inertia) / (
                g1.inertia * g2.base_radius ** 2 + g2.inertia * g1.base_radius ** 2
            )

        # 轴承支承刚度与阻尼对角项
        self.kb_diag = np.array([b1.kx, b1.ky, 0.0, b2.kx, b2.ky, 0.0], dtype=np.float64)
        self.cb_diag = np.array([b1.cx, b1.cy, 0.0, b2.cx, b2.cy, 0.0], dtype=np.float64)
        if self.cfg.motor_drive_mode == "speed_controlled":
            self.kb_diag[2] = self.cfg.k_motor
            self.cb_diag[2] = self.cfg.c_motor

        # 静态外载向量
        t_in = 0.0 if self.prescribed_pinion else self.cfg.input_torque_nm
        self.F_ext = np.array(
            [0.0, 0.0, t_in, 0.0, 0.0, -self.cfg.output_torque_nm],
            dtype=np.float64,
        )

        # 预计算单齿距内多齿对交替滑动摩擦系数及力臂查表（Howard 2001 / He & Singh 2007）
        self._n_fric = 600
        self._pitch_rad = 2.0 * math.pi / float(g1.teeth)
        self._fric_f, self._fric_m1, self._fric_m2 = self._build_friction_table()

    def _build_friction_table(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """预计算单齿距 600 点多齿对滑动摩擦等效切向系数与两轮摩擦力矩臂。"""
        n_ft = self._n_fric
        ft_f = np.zeros(n_ft, dtype=np.float64)
        ft_m1 = np.zeros(n_ft, dtype=np.float64)
        ft_m2 = np.zeros(n_ft, dtype=np.float64)
        mu = self.cfg.friction_coeff
        if mu <= 0.0:
            return ft_f, ft_m1, ft_m2

        g1, g2 = self.cfg.g1, self.cfg.g2
        alpha = g1.alpha
        rb1, rb2 = g1.base_radius, g2.base_radius
        rho1_p = rb1 * math.tan(alpha)
        rho2_p = rb2 * math.tan(alpha)
        pb = math.pi * g1.module * math.cos(alpha)
        xi_start = -(math.sqrt(g2.addendum_radius ** 2 - rb2 ** 2) - rho2_p)
        xi_end = math.sqrt(g1.addendum_radius ** 2 - rb1 ** 2) - rho1_p
        omega_sum = self.cfg.omega_in + self.cfg.omega_out
        v_reg = max(self.cfg.friction_v_reg, 1.0e-4)

        for idx in range(n_ft):
            u_p = idx / float(n_ft)
            w_tot = 0.0
            f_s = 0.0
            m1_s = 0.0
            m2_s = 0.0
            for kp in (-1, 0, 1, 2):
                xi = xi_start + (u_p + kp) * pb
                if xi_start <= xi <= xi_end:
                    edge = min(xi - xi_start, xi_end - xi) / (0.26 * pb)
                    w = min(1.0, max(0.05, edge))
                    sgn = math.tanh((omega_sum * xi) / v_reg)
                    w_tot += w
                    f_s += w * mu * sgn
                    m1_s += w * mu * sgn * (rho1_p + xi)
                    m2_s += w * mu * sgn * (rho2_p - xi)
            if w_tot > 0.0:
                ft_f[idx] = f_s / w_tot
                ft_m1[idx] = m1_s / w_tot
                ft_m2[idx] = m2_s / w_tot
        return ft_f, ft_m1, ft_m2

    def linearized_matrices(
        self,
        km_val: Optional[float] = None,
        fix_pinion_rotation: Optional[bool] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        构造线性化质量矩阵 M 和刚度矩阵 K。
        fix_pinion_rotation 默认与当前驱动边界一致（prescribed_speed 下自动固定主动轮转角 θ1）。
        """
        if fix_pinion_rotation is None:
            fix_pinion_rotation = self.prescribed_pinion
        km = self.stage1_tbl.km_mean if km_val is None else float(km_val)
        M = np.diag(self.M_diag)
        K = np.diag(self.kb_diag) + km * np.outer(self.v1_full, self.v1_full)
        if fix_pinion_rotation:
            keep = [0, 1, 3, 4, 5]
            return M[np.ix_(keep, keep)], K[np.ix_(keep, keep)]
        return M, K

    def compute_modal_frequencies(
        self,
        km_val: Optional[float] = None,
        fix_pinion_rotation: Optional[bool] = None,
    ) -> ModalSummary:
        """求解广义特征值问题 (K - omega^2 M) phi = 0。"""
        if fix_pinion_rotation is None:
            fix_pinion_rotation = self.prescribed_pinion
        M, K = self.linearized_matrices(
            km_val=km_val, fix_pinion_rotation=fix_pinion_rotation
        )
        eigvals, eigvecs = eigh(K, M)
        eigvals = np.maximum(eigvals, 0.0)
        freqs = np.sqrt(eigvals) / (2.0 * math.pi)
        dof_names = (
            ["x1", "y1", "x2", "y2", "theta2"]
            if fix_pinion_rotation
            else list(self.DOF_NAMES)
        )
        m_sqrt = np.sqrt(np.diag(M))
        dom = [
            dof_names[int(np.argmax(np.abs(eigvecs[:, j]) * m_sqrt))]
            for j in range(len(freqs))
        ]
        return ModalSummary(freqs, eigvecs, dof_names, dom)

    def static_equilibrium(self) -> np.ndarray:
        """基于平均割线啮合刚度求静态初始位移 q0（确保从工作平衡点平稳起算）。"""
        if self.prescribed_pinion:
            M_sub, K_sub = self.linearized_matrices(
                km_val=self.stage1_tbl.ka_mean, fix_pinion_rotation=True
            )
            del M_sub
            keep = [0, 1, 3, 4, 5]
            q0 = np.zeros(6, dtype=np.float64)
            q0[keep] = np.linalg.solve(K_sub, self.F_ext[keep])
            return q0
        _, K = self.linearized_matrices(
            km_val=self.stage1_tbl.ka_mean, fix_pinion_rotation=False
        )
        if self.cfg.motor_drive_mode == "speed_controlled":
            return np.linalg.solve(K, self.F_ext)
        return np.linalg.lstsq(K, self.F_ext, rcond=None)[0]

    def _rhs_and_forces(
        self, t: float, y: np.ndarray, initial_phase_rad: float
    ) -> Tuple[np.ndarray, float, float, float, int]:
        tbl = self.stage1_tbl
        q = y[:6]
        qd = y[6:]
        phi = (initial_phase_rad + self.cfg.omega_in * t) % tbl.period_rad
        pos = phi / tbl.dphase
        i0 = int(pos) % tbl.n_pts
        i1 = (i0 + 1) % tbl.n_pts
        fr = pos - int(pos)

        a1 = tbl.a1_n_m[i0] + fr * (tbl.a1_n_m[i1] - tbl.a1_n_m[i0])
        a2 = tbl.a2_n_m2[i0] + fr * (tbl.a2_n_m2[i1] - tbl.a2_n_m2[i0])
        km = tbl.km_n_m[i0] + fr * (tbl.km_n_m[i1] - tbl.km_n_m[i0])
        egap = tbl.egap_m[i0] + fr * (tbl.egap_m[i1] - tbl.egap_m[i0])
        egap_dot = (
            tbl.degap_dphi_m_rad[i0]
            + fr * (tbl.degap_dphi_m_rad[i1] - tbl.degap_dphi_m_rad[i0])
        ) * self.cfg.omega_in

        cm = 2.0 * self.cfg.zeta_mesh * math.sqrt(km * self.me)
        delta = float(np.dot(self.v1, q)) - egap
        delta_dot = float(np.dot(self.v1, qd)) - egap_dot
        fm, cstate = _abruzzo_contact_force(
            delta, delta_dot, a1, a2, km, cm, 2.0 * self.cfg.backlash_half
        )

        f_total = self.F_ext - self.kb_diag * q - self.cb_diag * qd - fm * self.v1
        if fm != 0.0 and self.cfg.friction_coeff > 0.0:
            fi = int(((phi % self._pitch_rad) / self._pitch_rad) * self._n_fric) % self._n_fric
            afm = abs(fm)
            ff = afm * self._fric_f[fi]
            f_total[0] -= ff * self.tx
            f_total[1] -= ff * self.ty
            f_total[2] -= afm * self._fric_m1[fi]
            f_total[3] += ff * self.tx
            f_total[4] += ff * self.ty
            f_total[5] += afm * self._fric_m2[fi]

        qdd = f_total * self.inv_M_diag
        if self.prescribed_pinion:
            qdd[2] = 0.0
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
        时域数值积分（含负时间稳态预热与 5400 Hz 零相位抗混叠降采样），
        输出列名与 Abaqus Explicit v3 对齐：
        RP1_A1 (x1), RP1_A2 (y1), RP2_A1 (x2), RP2_A2 (y2), Fm, DTE, km, contact_state。
        """
        n_out = int(round(duration_s * fs_out_hz)) + 1
        t_out = np.arange(n_out, dtype=np.float64) / fs_out_hz

        q0 = self.static_equilibrium()
        y0 = np.concatenate([q0, np.zeros(6, dtype=np.float64)])

        if solver != "rk4":
            def deriv_ivp(tc: float, st: np.ndarray) -> np.ndarray:
                qdd_i, _, _, _, _ = self._rhs_and_forces(tc, st, initial_phase_rad)
                qd_i = st[6:].copy()
                if self.prescribed_pinion:
                    qd_i[2] = 0.0
                return np.concatenate([qd_i, qdd_i])

            t_start = -max(0.0, self.cfg.warmup_s)
            sol = solve_ivp(
                deriv_ivp,
                (t_start, t_out[-1]),
                y0,
                method=solver,
                t_eval=t_out,
                rtol=1e-6,
                atol=1e-9,
            )
            if not sol.success:
                raise RuntimeError(f"solve_ivp 求解失败: {sol.message}")
            Y = sol.y.T
            q_hist = Y[:, :6]
            qd_hist = Y[:, 6:]
            qdd_hist = np.empty((n_out, 6), dtype=np.float64)
            fm_hist = np.empty(n_out, dtype=np.float64)
            dte_hist = np.empty(n_out, dtype=np.float64)
            km_hist = np.empty(n_out, dtype=np.float64)
            cs_hist = np.empty(n_out, dtype=np.int8)
            for k in range(n_out):
                qdd_k, fm_k, d_k, km_k, cs_k = self._rhs_and_forces(
                    t_out[k], Y[k], initial_phase_rad
                )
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

        # 高速标量化定步长 RK4 + 内部高采样抗混叠降采样
        aa_factor = min(max(1, int(self.cfg.aa_oversample)), max(1, int(rk4_substeps)))
        if rk4_substeps % aa_factor != 0:
            aa_factor = 1
        inner_steps = max(1, rk4_substeps // aa_factor)
        fs_hi = fs_out_hz * aa_factor

        n_warm_hi = int(round(max(0.0, self.cfg.warmup_s) * fs_hi))
        n_main_hi = (n_out - 1) * aa_factor + 1

        tbl = self.stage1_tbl
        omega_in = self.cfg.omega_in
        zeta = self.cfg.zeta_mesh
        me = self.me
        two_zeta_sqrt_me = 2.0 * zeta * math.sqrt(me)

        v0, v1_y, v2_th, v3, v4_y, v5_th = (
            float(self.v1[0]),
            float(self.v1[1]),
            float(self.v1[2]),
            float(self.v1[3]),
            float(self.v1[4]),
            float(self.v1[5]),
        )
        tx, ty = float(self.tx), float(self.ty)
        kb0, kb1, kb2, kb3, kb4, kb5 = [float(x) for x in self.kb_diag]
        cb0, cb1, cb2, cb3, cb4, cb5 = [float(x) for x in self.cb_diag]
        fe2, fe5 = float(self.F_ext[2]), float(self.F_ext[5])
        im0, im1, im2, im3, im4, im5 = [float(x) for x in self.inv_M_diag]
        if self.prescribed_pinion:
            im2 = 0.0

        b_tot = 2.0 * self.cfg.backlash_half
        use_fric = self.cfg.friction_coeff > 0.0
        n_ft = self._n_fric
        inv_pitch_nft = float(n_ft) / self._pitch_rad
        pitch_rad = self._pitch_rad
        ft_f = self._fric_f
        ft_m1 = self._fric_m1
        ft_m2 = self._fric_m2

        km_arr = tbl.km_n_m
        a1_arr = tbl.a1_n_m
        a2_arr = tbl.a2_n_m2
        eg_arr = tbl.egap_m
        deg_arr = tbl.degap_dphi_m_rad
        per = tbl.period_rad
        inv_dphi = 1.0 / tbl.dphase
        n_pts = tbl.n_pts

        def accel_scalar(
            tc: float,
            x1: float, y1: float, th1: float, x2: float, y2: float, th2: float,
            vx1: float, vy1: float, w1: float, vx2: float, vy2: float, w2: float,
        ) -> Tuple[float, float, float, float, float, float, float, float, float, int]:
            phi = (initial_phase_rad + omega_in * tc) % per
            pos = phi * inv_dphi
            i0 = int(pos)
            fr = pos - i0
            i0 %= n_pts
            i1 = i0 + 1
            if i1 == n_pts:
                i1 = 0

            a1 = a1_arr[i0] + fr * (a1_arr[i1] - a1_arr[i0])
            a2 = a2_arr[i0] + fr * (a2_arr[i1] - a2_arr[i0])
            km = km_arr[i0] + fr * (km_arr[i1] - km_arr[i0])
            eg = eg_arr[i0] + fr * (eg_arr[i1] - eg_arr[i0])
            egd = (deg_arr[i0] + fr * (deg_arr[i1] - deg_arr[i0])) * omega_in

            dlt = (v0 * x1 + v1_y * y1 + v2_th * th1 + v3 * x2 + v4_y * y2 + v5_th * th2) - eg
            dltd = (v0 * vx1 + v1_y * vy1 + v2_th * w1 + v3 * vx2 + v4_y * vy2 + v5_th * w2) - egd

            cm = two_zeta_sqrt_me * math.sqrt(km)
            if dlt > 0.0:
                fel = (a1 + a2 * dlt) * dlt
                min_el = 0.10 * km * dlt
                if fel < min_el:
                    fel = min_el
                dscale = 1.0 if dlt >= 2.0e-7 else (dlt * 5.0e6)
                fm = fel + cm * dscale * dltd
                if fm > 0.0:
                    cs = 1
                else:
                    fm = 0.0
                    cs = 0
            elif dlt < -b_tot:
                fm = a1 * (dlt + b_tot) + cm * dltd
                if fm < 0.0:
                    cs = -1
                else:
                    fm = 0.0
                    cs = 0
            else:
                fm = 0.0
                cs = 0

            fx1 = -kb0 * x1 - cb0 * vx1 - fm * v0
            fy1 = -kb1 * y1 - cb1 * vy1 - fm * v1_y
            mt1 = fe2 - kb2 * th1 - cb2 * w1 - fm * v2_th
            fx2 = -kb3 * x2 - cb3 * vx2 - fm * v3
            fy2 = -kb4 * y2 - cb4 * vy2 - fm * v4_y
            mt2 = fe5 - kb5 * th2 - cb5 * w2 - fm * v5_th

            if fm != 0.0 and use_fric:
                fi = int((phi % pitch_rad) * inv_pitch_nft) % n_ft
                afm = fm if fm > 0.0 else -fm
                ff = afm * ft_f[fi]
                fx1 -= ff * tx
                fy1 -= ff * ty
                mt1 -= afm * ft_m1[fi]
                fx2 += ff * tx
                fy2 += ff * ty
                mt2 += afm * ft_m2[fi]

            return (
                fx1 * im0,
                fy1 * im1,
                mt1 * im2,
                fx2 * im3,
                fy2 * im4,
                mt2 * im5,
                fm,
                dlt,
                km,
                cs,
            )

        dt = 1.0 / (fs_hi * inner_steps)
        hdt = 0.5 * dt
        sdt = dt / 6.0

        x1, y1, th1, x2, y2, th2 = [float(v) for v in y0[:6]]
        vx1, vy1, w1, vx2, vy2, w2 = [float(v) for v in y0[6:]]
        t_cur = -float(n_warm_hi) / fs_hi

        # 1. 负时间段稳态预热（消除启动瞬态）
        for _ in range(n_warm_hi * inner_steps):
            ax1_1, ay1_1, ath1_1, ax2_1, ay2_1, ath2_1, _, _, _, _ = accel_scalar(
                t_cur, x1, y1, th1, x2, y2, th2, vx1, vy1, w1, vx2, vy2, w2
            )
            ax1_2, ay1_2, ath1_2, ax2_2, ay2_2, ath2_2, _, _, _, _ = accel_scalar(
                t_cur + hdt,
                x1 + hdt * vx1, y1 + hdt * vy1, th1 + hdt * w1,
                x2 + hdt * vx2, y2 + hdt * vy2, th2 + hdt * w2,
                vx1 + hdt * ax1_1, vy1 + hdt * ay1_1, w1 + hdt * ath1_1,
                vx2 + hdt * ax2_1, vy2 + hdt * ay2_1, w2 + hdt * ath2_1,
            )
            ax1_3, ay1_3, ath1_3, ax2_3, ay2_3, ath2_3, _, _, _, _ = accel_scalar(
                t_cur + hdt,
                x1 + hdt * (vx1 + hdt * ax1_1), y1 + hdt * (vy1 + hdt * ay1_1), th1 + hdt * (w1 + hdt * ath1_1),
                x2 + hdt * (vx2 + hdt * ax2_1), y2 + hdt * (vy2 + hdt * ay2_1), th2 + hdt * (w2 + hdt * ath2_1),
                vx1 + hdt * ax1_2, vy1 + hdt * ay1_2, w1 + hdt * ath1_2,
                vx2 + hdt * ax2_2, vy2 + hdt * ay2_2, w2 + hdt * ath2_2,
            )
            vx1_3 = vx1 + hdt * ax1_2
            vy1_3 = vy1 + hdt * ay1_2
            w1_3 = w1 + hdt * ath1_2
            vx2_3 = vx2 + hdt * ax2_2
            vy2_3 = vy2 + hdt * ay2_2
            w2_3 = w2 + hdt * ath2_2
            ax1_4, ay1_4, ath1_4, ax2_4, ay2_4, ath2_4, _, _, _, _ = accel_scalar(
                t_cur + dt,
                x1 + dt * vx1_3, y1 + dt * vy1_3, th1 + dt * w1_3,
                x2 + dt * vx2_3, y2 + dt * vy2_3, th2 + dt * w2_3,
                vx1 + dt * ax1_3, vy1 + dt * ay1_3, w1 + dt * ath1_3,
                vx2 + dt * ax2_3, vy2 + dt * ay2_3, w2 + dt * ath2_3,
            )
            vx1_2 = vx1 + hdt * ax1_1
            vy1_2 = vy1 + hdt * ay1_1
            w1_2 = w1 + hdt * ath1_1
            vx2_2 = vx2 + hdt * ax2_1
            vy2_2 = vy2 + hdt * ay2_1
            w2_2 = w2 + hdt * ath2_1

            x1 += sdt * (vx1 + 2.0 * (vx1_2 + vx1_3) + (vx1 + dt * ax1_3))
            y1 += sdt * (vy1 + 2.0 * (vy1_2 + vy1_3) + (vy1 + dt * ay1_3))
            th1 += sdt * (w1 + 2.0 * (w1_2 + w1_3) + (w1 + dt * ath1_3))
            x2 += sdt * (vx2 + 2.0 * (vx2_2 + vx2_3) + (vx2 + dt * ax2_3))
            y2 += sdt * (vy2 + 2.0 * (vy2_2 + vy2_3) + (vy2 + dt * ay2_3))
            th2 += sdt * (w2 + 2.0 * (w2_2 + w2_3) + (w2 + dt * ath2_3))

            vx1 += sdt * (ax1_1 + 2.0 * (ax1_2 + ax1_3) + ax1_4)
            vy1 += sdt * (ay1_1 + 2.0 * (ay1_2 + ay1_3) + ay1_4)
            w1 += sdt * (ath1_1 + 2.0 * (ath1_2 + ath1_3) + ath1_4)
            vx2 += sdt * (ax2_1 + 2.0 * (ax2_2 + ax2_3) + ax2_4)
            vy2 += sdt * (ay2_1 + 2.0 * (ay2_2 + ay2_3) + ay2_4)
            w2 += sdt * (ath2_1 + 2.0 * (ath2_2 + ath2_3) + ath2_4)
            t_cur += dt

        # 精确归零正式采样起点时间
        t_cur = 0.0

        # 2. 正式高采样段记录
        q_hist = np.empty((n_out, 6), dtype=np.float64)
        qd_hist = np.empty((n_out, 6), dtype=np.float64)
        qdd_hi = np.empty((n_main_hi, 6), dtype=np.float64)
        fm_hi = np.empty(n_main_hi, dtype=np.float64)
        dte_hist = np.empty(n_out, dtype=np.float64)
        km_hist = np.empty(n_out, dtype=np.float64)
        cs_hist = np.empty(n_out, dtype=np.int8)

        out_idx = 0
        for k in range(n_main_hi):
            ax1, ay1, ath1, ax2, ay2, ath2, fm_k, d_k, km_k, cs_k = accel_scalar(
                t_cur, x1, y1, th1, x2, y2, th2, vx1, vy1, w1, vx2, vy2, w2
            )
            qdd_hi[k, 0] = ax1
            qdd_hi[k, 1] = ay1
            qdd_hi[k, 2] = ath1
            qdd_hi[k, 3] = ax2
            qdd_hi[k, 4] = ay2
            qdd_hi[k, 5] = ath2
            fm_hi[k] = fm_k

            if k % aa_factor == 0:
                q_hist[out_idx] = (x1, y1, th1, x2, y2, th2)
                qd_hist[out_idx] = (vx1, vy1, w1, vx2, vy2, w2)
                dte_hist[out_idx] = d_k
                km_hist[out_idx] = km_k
                cs_hist[out_idx] = cs_k
                out_idx += 1

            if k == n_main_hi - 1:
                break

            for _ in range(inner_steps):
                ax1_1, ay1_1, ath1_1, ax2_1, ay2_1, ath2_1, _, _, _, _ = accel_scalar(
                    t_cur, x1, y1, th1, x2, y2, th2, vx1, vy1, w1, vx2, vy2, w2
                )
                vx1_2 = vx1 + hdt * ax1_1
                vy1_2 = vy1 + hdt * ay1_1
                w1_2 = w1 + hdt * ath1_1
                vx2_2 = vx2 + hdt * ax2_1
                vy2_2 = vy2 + hdt * ay2_1
                w2_2 = w2 + hdt * ath2_1
                ax1_2, ay1_2, ath1_2, ax2_2, ay2_2, ath2_2, _, _, _, _ = accel_scalar(
                    t_cur + hdt,
                    x1 + hdt * vx1, y1 + hdt * vy1, th1 + hdt * w1,
                    x2 + hdt * vx2, y2 + hdt * vy2, th2 + hdt * w2,
                    vx1_2, vy1_2, w1_2, vx2_2, vy2_2, w2_2,
                )
                vx1_3 = vx1 + hdt * ax1_2
                vy1_3 = vy1 + hdt * ay1_2
                w1_3 = w1 + hdt * ath1_2
                vx2_3 = vx2 + hdt * ax2_2
                vy2_3 = vy2 + hdt * ay2_2
                w2_3 = w2 + hdt * ath2_2
                ax1_3, ay1_3, ath1_3, ax2_3, ay2_3, ath2_3, _, _, _, _ = accel_scalar(
                    t_cur + hdt,
                    x1 + hdt * vx1_2, y1 + hdt * vy1_2, th1 + hdt * w1_2,
                    x2 + hdt * vx2_2, y2 + hdt * vy2_2, th2 + hdt * w2_2,
                    vx1_3, vy1_3, w1_3, vx2_3, vy2_3, w2_3,
                )
                vx1_4 = vx1 + dt * ax1_3
                vy1_4 = vy1 + dt * ay1_3
                w1_4 = w1 + dt * ath1_3
                vx2_4 = vx2 + dt * ax2_3
                vy2_4 = vy2 + dt * ay2_3
                w2_4 = w2 + dt * ath2_3
                ax1_4, ay1_4, ath1_4, ax2_4, ay2_4, ath2_4, _, _, _, _ = accel_scalar(
                    t_cur + dt,
                    x1 + dt * vx1_3, y1 + dt * vy1_3, th1 + dt * w1_3,
                    x2 + dt * vx2_3, y2 + dt * vy2_3, th2 + dt * w2_3,
                    vx1_4, vy1_4, w1_4, vx2_4, vy2_4, w2_4,
                )

                x1 += sdt * (vx1 + 2.0 * (vx1_2 + vx1_3) + vx1_4)
                y1 += sdt * (vy1 + 2.0 * (vy1_2 + vy1_3) + vy1_4)
                th1 += sdt * (w1 + 2.0 * (w1_2 + w1_3) + w1_4)
                x2 += sdt * (vx2 + 2.0 * (vx2_2 + vx2_3) + vx2_4)
                y2 += sdt * (vy2 + 2.0 * (vy2_2 + vy2_3) + vy2_4)
                th2 += sdt * (w2 + 2.0 * (w2_2 + w2_3) + w2_4)

                vx1 += sdt * (ax1_1 + 2.0 * (ax1_2 + ax1_3) + ax1_4)
                vy1 += sdt * (ay1_1 + 2.0 * (ay1_2 + ay1_3) + ay1_4)
                w1 += sdt * (ath1_1 + 2.0 * (ath1_2 + ath1_3) + ath1_4)
                vx2 += sdt * (ax2_1 + 2.0 * (ax2_2 + ax2_3) + ax2_4)
                vy2 += sdt * (ay2_1 + 2.0 * (ay2_2 + ay2_3) + ay2_4)
                w2 += sdt * (ath2_1 + 2.0 * (ath2_2 + ath2_3) + ath2_4)
                t_cur += dt

        # 3. 严格对齐 处理第一级仿真数据.py 的 5400 Hz 8 阶零相位抗混叠低通与降采样
        if aa_factor > 1 and self.cfg.aa_cutoff_hz > 0.0 and n_main_hi > 30:
            sos = butter(
                8, self.cfg.aa_cutoff_hz / (0.5 * fs_hi), btype="low", output="sos"
            )
            qdd_hist = sosfiltfilt(sos, qdd_hi, axis=0)[::aa_factor]
            fm_hist = np.maximum(0.0, sosfiltfilt(sos, fm_hi)[::aa_factor])
        else:
            qdd_hist = qdd_hi[::aa_factor].copy()
            fm_hist = fm_hi[::aa_factor].copy()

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
