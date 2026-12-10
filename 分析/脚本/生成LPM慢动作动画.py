# -*- coding: utf-8 -*-
"""
生成集中参数动力学模型（Stage1LPM v3 光滑齿面）缺齿过啮合慢动作机理动画：
  - 左：真实渐开线双齿轮慢动作旋转（#15 缺齿挖空 + 虚线原齿廓对照 + #13~#17 跟随齿号标签）
        + 啮合线动态非线性弹簧与接触点高亮（正常啮合显蓝、踏空脱啮弹簧断开显黄、#16 猛撞压缩显红）
  - 右：四轨物理因果链同步轮询（均附浅蓝虚线健康基线对照）
        ① 时变切线啮合刚度 k_l (MN/m)
        ② 有效啮合穿透变形 δ (μm，<0 为完全脱啮空档)
        ③ 总法向啮合接触力 F_m (N，脱啮跌至 0 N → 追赶猛撞尖峰)
        ④ 中间轴切向振动加速度 RP2_A2 (m/s²)

支持：
  - --preview-grid <out_png> : 输出 4 个关键阶段（正常交替 / #15 踏空 0 N / #16 猛撞峰值 / #17 衰减）四宫格质检图
  - 默认正式模式             : 输出高清 30 fps MP4（分析/结果/视频/LPM缺齿过啮合慢动作_因果联动版.mp4）
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Circle, Polygon
from scipy.signal import butter, sosfiltfilt

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
LPM_SRC_DIR = PROJECT_ROOT / "源码" / "集中参数模型"
for p in (SCRIPT_DIR, LPM_SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from 参数配置 import Stage1Config  # noqa: E402
from 动力学模型 import Stage1LPM  # noqa: E402
from 数据读取 import configure_plot_style  # noqa: E402

configure_plot_style(plt, dpi=135)

META_JSON = PROJECT_ROOT / "数据" / "仿真数据" / "LPM_相位对齐与计算元数据.json"
DEFAULT_MP4 = PROJECT_ROOT / "分析" / "结果" / "视频" / "LPM缺齿过啮合慢动作_简化标签.mp4"

TOOTH_COLORS = {
    13: "#475569",  # 深灰蓝
    14: "#0284C7",  # 亮天蓝
    16: "#EA580C",  # 鲜橙红（缺齿后猛撞主齿）
    17: "#9333EA",  # 亮紫
}

X_VIEW = (14.2, 31.2)
Y_VIEW = (-10.8, 10.8)

# 慢动作时间窗口：覆盖第 1 次缺齿过啮合前后 11.0 ms（与原版视频 11.0 ms 跨度、240 帧 30 fps 完全一致）
T_WIN_START_S = 0.1382
T_WIN_END_S = 0.1492
N_FRAMES = 240
FPS = 30


# ==============================================================================
# 1. 精确 2D 渐开线齿轮多边形生成与旋转变换（与 Abaqus 建模几何严格一致）
# ==============================================================================
def build_gear_local_geometry(
    Z: int,
    m: float = 1.5,
    alpha_deg: float = 20.0,
    missing_idx: int = -1,
    n_flank: int = 18,
    n_arc: int = 10,
) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """
    在齿轮局部坐标系（中心 (0,0)，angle_offset=0）下生成：
      - body_poly: 完整外齿廓闭环多边形顶点 (N, 2) [mm]
      - single_tooth_polys: 单颗轮齿扇区多边形（用于 #16 受撞高亮及 #15 缺齿原轮廓虚线示意）
      - tip_centers: 各齿齿顶中心局部坐标 {tooth_idx: np.array([x, y])}
    """
    alpha = math.radians(alpha_deg)
    r = 0.5 * m * Z
    rb = r * math.cos(alpha)
    ra = r + m
    rf = r - 1.25 * m
    step = 2.0 * math.pi / Z

    inv_a = math.tan(alpha) - alpha
    psi_b = math.pi / (2.0 * Z) + inv_a

    def inv_theta(rk: float) -> float:
        ak = math.acos(min(1.0, rb / rk))
        return psi_b - (math.tan(ak) - ak)

    r_start = max(rb, rf + 0.05)
    th_start = inv_theta(r_start)
    th_root = min(th_start + 0.08 * step, 0.40 * step)
    th_tip = inv_theta(ra)

    def single_tooth_pts(i: int) -> np.ndarray:
        a0 = i * step
        t_pts = [(rf * math.cos(a0 - th_root), rf * math.sin(a0 - th_root))]
        for k in range(n_flank + 1):
            rk = r_start + (ra - r_start) * k / float(n_flank)
            th = a0 - inv_theta(rk)
            t_pts.append((rk * math.cos(th), rk * math.sin(th)))
        for k in range(1, n_arc):
            th = a0 - th_tip + 2.0 * th_tip * k / float(n_arc)
            t_pts.append((ra * math.cos(th), ra * math.sin(th)))
        for k in range(n_flank, -1, -1):
            rk = r_start + (ra - r_start) * k / float(n_flank)
            th = a0 + inv_theta(rk)
            t_pts.append((rk * math.cos(th), rk * math.sin(th)))
        t_pts.append((rf * math.cos(a0 + th_root), rf * math.sin(a0 + th_root)))
        return np.array(t_pts, dtype=np.float64)

    tip_centers = {i: np.array([ra * math.cos(i * step), ra * math.sin(i * step)], dtype=np.float64) for i in range(Z)}
    single_tooth_polys = {i: single_tooth_pts(i) for i in range(Z)}

    pts = []
    active_teeth = [i for i in range(Z) if i != missing_idx]
    for pos_idx, i in enumerate(active_teeth):
        t_poly = single_tooth_polys[i]
        pts.extend(t_poly.tolist())
        p_rr_ang = i * step + th_root
        next_i = active_teeth[(pos_idx + 1) % len(active_teeth)]
        next_a0 = next_i * step
        if next_i < i:
            next_a0 += 2.0 * math.pi
        next_lr_ang = next_a0 - th_root
        n_root_seg = n_arc * 2 if (next_i - i) % Z > 1 else n_arc
        for k in range(1, n_root_seg):
            th = p_rr_ang + (next_lr_ang - p_rr_ang) * k / float(n_root_seg)
            pts.append((rf * math.cos(th), rf * math.sin(th)))

    return np.array(pts, dtype=np.float64), single_tooth_polys, tip_centers


def transform_pts(pts: np.ndarray, angle_rad: float, cx_mm: float, cy_mm: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    x = pts[:, 0] * c - pts[:, 1] * s + cx_mm
    y = pts[:, 0] * s + pts[:, 1] * c + cy_mm
    return np.column_stack([x, y])


def transform_pt(pt: np.ndarray, angle_rad: float, cx_mm: float, cy_mm: float) -> Tuple[float, float]:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return (float(pt[0] * c - pt[1] * s + cx_mm), float(pt[0] * s + pt[1] * c + cy_mm))


# 单齿多边形中两侧齿廓的顶点下标（与 build_gear_local_geometry 默认 n_flank=18, n_arc=10 对应）
# 本动画中主动小轮逆时针转动，驱动侧为每颗齿的 "+角度侧" 齿廓（B 侧），大齿轮对应的也是其 B 侧齿廓。
_N_FLANK, _N_ARC = 18, 10
DRIVE_FLANK = slice(1 + (_N_FLANK + 1) + (_N_ARC - 1), 1 + 2 * (_N_FLANK + 1) + (_N_ARC - 1))
MAX_SPRINGS = 3


def flank_line_crossings(flank_pts: np.ndarray, p0: np.ndarray, d: np.ndarray) -> List[Tuple[float, np.ndarray]]:
    """求齿廓折线与啮合线（过 p0、方向 d）的交点，返回 [(沿啮合线坐标 s, 交点坐标)]。"""
    nrm = np.array([-d[1], d[0]])
    f = (flank_pts - p0) @ nrm
    out = []
    for k in range(len(flank_pts) - 1):
        if f[k] == 0.0 or f[k] * f[k + 1] < 0.0:
            a = f[k] / (f[k] - f[k + 1])
            pt = flank_pts[k] + a * (flank_pts[k + 1] - flank_pts[k])
            out.append((float((pt - p0) @ d), pt))
    return out


def make_spring_polyline(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    coils: int = 6,
    amp: float = 0.62,
    broken: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """生成连接 p1 -> p2 的 2D 弹簧折线；当 broken=True 时在中间断开留出踏空缺口。"""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy)
    if L < 1e-6:
        p = np.array([[x1, y1]])
        return p, p
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux

    if not broken:
        n_pts = coils * 2 + 4
        xs, ys = [], []
        for idx in range(n_pts):
            if idx == 0:
                t_adj, off = 0.0, 0.0
            elif idx == 1:
                t_adj, off = 0.14, 0.0
            elif idx == n_pts - 2:
                t_adj, off = 0.86, 0.0
            elif idx == n_pts - 1:
                t_adj, off = 1.0, 0.0
            else:
                t_adj = 0.14 + 0.72 * (idx - 1) / float(n_pts - 3)
                off = amp if (idx % 2 == 0) else -amp
            xs.append(x1 + t_adj * dx + off * nx)
            ys.append(y1 + t_adj * dy + off * ny)
        full = np.column_stack([xs, ys])
        return full, np.empty((0, 2))

    # 断开为上下两半截悬空弹簧（中间 0.36 ~ 0.64 留白表示脱啮踏空）
    seg1_t = [0.0, 0.10, 0.17, 0.24, 0.31, 0.36]
    seg1_o = [0.0, 0.0, amp * 0.85, -amp * 0.85, amp * 0.85, 0.0]
    seg2_t = [0.64, 0.69, 0.76, 0.83, 0.90, 1.0]
    seg2_o = [0.0, -amp * 0.85, amp * 0.85, -amp * 0.85, 0.0, 0.0]
    s1 = np.column_stack([x1 + np.array(seg1_t) * dx + np.array(seg1_o) * nx, y1 + np.array(seg1_t) * dy + np.array(seg1_o) * ny])
    s2 = np.column_stack([x1 + np.array(seg2_t) * dx + np.array(seg2_o) * nx, y1 + np.array(seg2_t) * dy + np.array(seg2_o) * ny])
    return s1, s2


# ==============================================================================
# 2. 高采样 (102.4 kHz) LPM v3 轨迹求解
# ==============================================================================
def compute_high_res_trajectories() -> dict:
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    phi0_m = float(meta["final_missing_initial_phase_rad"])
    fs_hi = 102400.0

    # 与正式 12800 Hz × 64 子步具有完全一致的 RK4 内部积分步长 (dt = 1 / 819200 s)
    cfg_hi = Stage1Config(aa_oversample=1)
    sim_end_s = T_WIN_END_S + 0.018

    model_m = Stage1LPM(cfg=cfg_hi, case="missing")
    model_h = Stage1LPM(cfg=cfg_hi, case="healthy")

    res_m = model_m.simulate(duration_s=sim_end_s, fs_out_hz=fs_hi, solver="rk4", rk4_substeps=8, initial_phase_rad=phi0_m)
    res_h = model_h.simulate(duration_s=sim_end_s, fs_out_hz=fs_hi, solver="rk4", rk4_substeps=8, initial_phase_rad=phi0_m)

    # 振动加速度采用与正式导出一致的 5400 Hz 8 阶零相位抗混叠低通滤波
    sos = butter(8, 5400.0 / (0.5 * fs_hi), btype="low", output="sos")
    rp2_m = sosfiltfilt(sos, res_m["RP2_A2"])
    rp2_h = sosfiltfilt(sos, res_h["RP2_A2"])
    st_mask = res_m["t"] >= 0.05
    rp2_m = rp2_m - float(np.mean(rp2_m[st_mask]))
    rp2_h = rp2_h - float(np.mean(rp2_h[st_mask]))

    return {
        "cfg": cfg_hi,
        "phi0": phi0_m,
        "t": res_m["t"],
        "q_m": res_m["q"],
        "km_m": res_m["km"] * 1e-6,
        "km_h": res_h["km"] * 1e-6,
        "dte_m": res_m["DTE"] * 1e6,
        "dte_h": res_h["DTE"] * 1e6,
        "fm_m": res_m["Fm"],
        "fm_h": res_h["Fm"],
        "rp2_m": rp2_m,
        "rp2_h": rp2_h,
    }


# ==============================================================================
# 3. 动画画布构建与渲染
# ==============================================================================
def render_lpm_animation(out_mp4: Path | None, preview_grid_png: Path | None = None) -> None:
    traj = compute_high_res_trajectories()
    cfg: Stage1Config = traj["cfg"]
    phi0 = traj["phi0"]
    t_all = traj["t"]

    ftimes = np.linspace(T_WIN_START_S, T_WIN_END_S, N_FRAMES)
    mw = (t_all >= T_WIN_START_S - 0.0002) & (t_all <= T_WIN_END_S + 0.0002)
    t_ms_w = t_all[mw] * 1000.0

    km_m_w, km_h_w = traj["km_m"][mw], traj["km_h"][mw]
    dte_m_w, dte_h_w = traj["dte_m"][mw], traj["dte_h"][mw]
    fm_m_w, fm_h_w = traj["fm_m"][mw], traj["fm_h"][mw]
    rp2_m_w, rp2_h_w = traj["rp2_m"][mw], traj["rp2_h"][mw]

    # 识别主脱啮踏空时间区间（高亮黄带）
    zero_mask_main = (t_ms_w >= 142.6) & (t_ms_w <= 144.4) & (fm_m_w <= 1.0)
    if np.any(zero_mask_main):
        # 取包含最深脱啮（δ 最小）的那一段连续区间作为 #15 主踏空；前后短暂的轻微脱开（追赶碰撞反弹）不计入黄带
        zi = np.flatnonzero(zero_mask_main)
        runs = np.split(zi, np.flatnonzero(np.diff(zi) > 1) + 1)
        zi = min(runs, key=lambda r: float(np.min(dte_m_w[r])))
        gap_t1_ms = float(t_ms_w[zi[0]])
        gap_t2_ms = float(t_ms_w[zi[-1]])
    else:
        gap_t1_ms, gap_t2_ms = 143.28, 143.52
    dte_min_gap = float(np.min(dte_m_w))

    def _auto_ylim(*arrs, pad=0.12, lo_floor=None):
        lo = min(float(np.min(a)) for a in arrs)
        hi = max(float(np.max(a)) for a in arrs)
        span = hi - lo
        lo, hi = lo - pad * span, hi + pad * span
        if lo_floor is not None:
            lo = min(lo, lo_floor)
        return (lo, hi)

    # 构建精确渐开线局部多边形
    poly29_loc, teeth29_loc, _ = build_gear_local_geometry(29, missing_idx=-1)
    poly95_loc, teeth95_loc, tips95_loc = build_gear_local_geometry(95, missing_idx=15)

    # 理论啮合线几何参数：过节点 P(21.75, 0)，方向 n = (sin 20°, cos 20°)
    alpha = math.radians(20.0)
    nx_loa, ny_loa = math.sin(alpha), math.cos(alpha)
    px_pitch, py_pitch = 21.75, 0.0
    rb1_mm, ra1_mm = 21.75 * math.cos(alpha), 23.25
    rb2_mm, ra2_mm = 71.25 * math.cos(alpha), 72.75
    s_loa_start = -(math.sqrt(ra2_mm**2 - rb2_mm**2) - rb2_mm * math.tan(alpha))  # -4.089 mm
    s_loa_end = +(math.sqrt(ra1_mm**2 - rb1_mm**2) - rb1_mm * math.tan(alpha))    # +3.644 mm

    # ==================== 构建画布布局 ====================
    fig = plt.figure(figsize=(15.2, 8.6), dpi=135, facecolor="white")
    outer_gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.05, 1.25],
        left=0.048,
        right=0.978,
        bottom=0.080,
        top=0.885,
        wspace=0.13,
    )
    ax_gear = fig.add_subplot(outer_gs[0, 0])
    right_gs = outer_gs[0, 1].subgridspec(4, 1, height_ratios=[1.0, 1.05, 1.12, 1.22], hspace=0.18)

    fig.suptitle(
        "第一级齿轮副 LPM 缺齿过啮合慢动作机理（左：渐开线啮合与动态弹簧  |  右：刚度—脱啮变形—总接触力—轴心振动）",
        fontsize=14.6,
        fontweight="bold",
        y=0.962,
        color="#0F2942",
    )

    # --- 左图：双齿轮渐开线慢动作视窗 ---
    ax_gear.set_facecolor("#F8FAFC")
    ax_gear.set_aspect("equal")
    ax_gear.set_xlim(*X_VIEW)
    ax_gear.set_ylim(*Y_VIEW)
    ax_gear.set_xlabel("X 坐标 (mm)", fontsize=11.0)
    ax_gear.set_ylabel("Y 坐标 (mm)", fontsize=11.0)
    ax_gear.set_title("主动小轮（左，逆时针） /  从动大轮（右，顺时针）", fontsize=12.5, fontweight="bold", pad=10)
    ax_gear.grid(True, color="#E2E8F0", linewidth=0.6, alpha=0.7, zorder=0)

    # 节圆参考虚线与理论啮合线轨迹
    th_arc1 = np.linspace(-0.55, 0.55, 120)
    th_arc2 = np.linspace(math.pi - 0.20, math.pi + 0.20, 120)
    ax_gear.plot(21.75 * np.cos(th_arc1), 21.75 * np.sin(th_arc1), color="#93C5FD", ls=":", lw=1.0, zorder=1)
    ax_gear.plot(93.0 + 71.25 * np.cos(th_arc2), 71.25 * np.sin(th_arc2), color="#94A3B8", ls=":", lw=1.0, zorder=1)

    loa_s = np.linspace(-6.8, 6.5, 50)
    ax_gear.plot(
        px_pitch + loa_s * nx_loa,
        py_pitch + loa_s * ny_loa,
        color="#64748B",
        ls="--",
        lw=1.05,
        alpha=0.65,
        zorder=2,
        label="理论啮合线 (α=20°)",
    )
    # 实际啮合线段端点标记 A -> B
    ax_gear.scatter(
        [px_pitch + s_loa_start * nx_loa, px_pitch + s_loa_end * nx_loa],
        [py_pitch + s_loa_start * ny_loa, py_pitch + s_loa_end * ny_loa],
        color="#64748B",
        s=18,
        zorder=3,
    )

    patch_g1 = Polygon(np.zeros((3, 2)), closed=True, facecolor="#DBEAFE", edgecolor="#1E3A8A", linewidth=1.6, zorder=4)
    patch_g2 = Polygon(np.zeros((3, 2)), closed=True, facecolor="#E2E8F0", edgecolor="#0F172A", linewidth=1.6, zorder=4)
    patch_t16_glow = Polygon(np.zeros((3, 2)), closed=True, facecolor="#FB923C", edgecolor="#EA580C", linewidth=1.8, alpha=0.0, zorder=5)
    patch_t15_ghost = Polygon(
        np.zeros((3, 2)),
        closed=True,
        facecolor="#FEF08A",
        edgecolor="#DC2626",
        linestyle="--",
        linewidth=1.35,
        alpha=0.35,
        zorder=3,
    )
    ax_gear.add_patch(patch_t15_ghost)
    ax_gear.add_patch(patch_g1)
    ax_gear.add_patch(patch_g2)
    ax_gear.add_patch(patch_t16_glow)

    # 动态啮合弹簧折线（每对啮合齿一根，双齿啮合时同时显示两根）+ 接触发光圆环
    springs_a, springs_b, contact_dots = [], [], []
    for _ in range(MAX_SPRINGS):
        (sa,) = ax_gear.plot([], [], color="#2563EB", lw=2.2, solid_capstyle="round", zorder=8)
        (sb,) = ax_gear.plot([], [], color="#D97706", lw=2.2, ls="--", solid_capstyle="round", zorder=8)
        (cd,) = ax_gear.plot([], [], "o", color="#2563EB", markersize=7.0, markeredgecolor="white", markeredgewidth=1.1, zorder=10)
        springs_a.append(sa)
        springs_b.append(sb)
        contact_dots.append(cd)
    (spring_anchors,) = ax_gear.plot([], [], "o", color="#1E293B", markersize=4.2, ls="none", zorder=9)
    contact_halo = Circle((21.75, 0.0), radius=1.15, facecolor="#EF4444", edgecolor="#DC2626", lw=1.6, alpha=0.0, zorder=7)
    ax_gear.add_patch(contact_halo)
    loa_dir = np.array([nx_loa, ny_loa])
    loa_p0 = np.array([px_pitch, py_pitch])

    # 左上角时间与接触状态徽章 + 左下角阶段解说徽章
    time_badge = ax_gear.text(
        0.03,
        0.965,
        "",
        transform=ax_gear.transAxes,
        va="top",
        ha="left",
        fontsize=10.8,
        fontweight="bold",
        color="#0F2942",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#94A3B8", alpha=0.94),
        zorder=12,
    )
    spring_legend_badge = ax_gear.text(
        0.97,
        0.965,
        "",
        transform=ax_gear.transAxes,
        va="top",
        ha="right",
        fontsize=10.0,
        fontweight="bold",
        color="#1D4ED8",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor="#93C5FD", alpha=0.94),
        zorder=12,
    )
    state_badge = ax_gear.text(
        0.03,
        0.035,
        "",
        transform=ax_gear.transAxes,
        va="bottom",
        ha="left",
        fontsize=10.6,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FEF2F2", edgecolor="#FCA5A5", alpha=0.94),
        zorder=12,
    )

    tooth_texts = {}
    for ti in (13, 14, 16, 17):
        tooth_texts[ti] = ax_gear.text(
            0,
            0,
            f"#{ti}",
            fontsize=11.0,
            fontweight="bold",
            color="white",
            ha="center",
            va="center",
            visible=False,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=TOOTH_COLORS[ti], edgecolor="white", lw=1.0, alpha=0.93),
            zorder=11,
        )
    gap_text = ax_gear.text(
        0,
        0,
        "#15 缺齿",
        fontsize=10.6,
        fontweight="bold",
        color="#B91C1C",
        ha="center",
        va="center",
        visible=False,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF08A", edgecolor="#DC2626", lw=1.2, ls="--", alpha=0.95),
        zorder=11,
    )

    # --- 右图：四轨物理因果链独立实时轮询 ---
    track_defs = [
        {
            "key": "KM",
            "title": "① 时变切线啮合刚度 $k_l$",
            "y_m": km_m_w,
            "y_h": km_h_w,
            "color": "#0284C7",
            "ylabel": "刚度 (MN/m)",
            "ylim": _auto_ylim(km_m_w, km_h_w),
            "yticks": [100, 150, 200],
            "unit_fmt": "{:5.1f} MN/m",
        },
        {
            "key": "DTE",
            "title": "② 有效啮合穿透变形 $\\delta$（<0 为踏空脱啮）",
            "y_m": dte_m_w,
            "y_h": dte_h_w,
            "color": "#7C3AED",
            "ylabel": "变形 δ (μm)",
            "ylim": _auto_ylim(dte_m_w, dte_h_w),
            "yticks": [-6, 0, 4],
            "unit_fmt": "{:+5.2f} μm",
        },
        {
            "key": "FM",
            "title": "③ 总法向啮合接触力 $F_m$（均值 149.4 N）",
            "y_m": fm_m_w,
            "y_h": fm_h_w,
            "color": "#0F172A",
            "ylabel": "接触力 (N)",
            "ylim": _auto_ylim(fm_m_w, fm_h_w, pad=0.06),
            "yticks": [0, 150, 300, 420],
            "unit_fmt": "{:5.1f} N",
        },
        {
            "key": "VIB",
            "title": "④ 中间轴切向振动加速度 RP2_A2",
            "y_m": rp2_m_w,
            "y_h": rp2_h_w,
            "color": "#DC2626",
            "ylabel": r"加速度 ($\mathrm{m/s^2}$)",
            "ylim": (-1.12 * float(np.max(np.abs(rp2_m_w))), 1.12 * float(np.max(np.abs(rp2_m_w)))),
            "yticks": [-180, 0, 180],
            "unit_fmt": "{:+6.1f} m/s^2",
        },
    ]

    r_axes = []
    r_lines = {}
    r_dots = {}
    r_cursors = []
    r_val_texts = {}

    for idx_r, spec in enumerate(track_defs):
        ax_r = fig.add_subplot(right_gs[idx_r, 0], sharex=r_axes[0] if r_axes else None)
        r_axes.append(ax_r)
        if idx_r == 0:
            ax_r.set_title("集中参数模型四轨动力学因果链实时轮询（浅蓝虚线：健康基线）", fontsize=12.2, fontweight="bold", pad=8)

        col = spec["color"]
        # 高亮主踏空脱啮黄带
        ax_r.axvspan(gap_t1_ms, gap_t2_ms, color="#FEF08A", alpha=0.55, zorder=0)
        # 健康基线浅蓝虚线 + 缺齿全轨迹浅色底纹
        ax_r.plot(t_ms_w, spec["y_h"], color="#3B82F6", lw=0.95, ls="--", alpha=0.35, zorder=1)
        ax_r.plot(t_ms_w, spec["y_m"], color=col, lw=1.0, alpha=0.18, zorder=1)

        if spec["key"] == "DTE":
            ax_r.axhspan(spec["ylim"][0], 0.0, color="#FFFBEB", alpha=0.65, zorder=0)
            ax_r.axhline(0.0, color="#D97706", lw=0.95, ls="--", alpha=0.8)
        elif spec["key"] == "FM":
            ax_r.axhline(149.36, color="#64748B", lw=0.9, ls=":", alpha=0.8)
        elif spec["key"] == "VIB":
            ax_r.axhline(0.0, color="#94A3B8", lw=0.85, ls="--")

        (ln,) = ax_r.plot([], [], color=col, lw=2.05, zorder=4)
        (dt,) = ax_r.plot([], [], "o", color=col, markersize=5.8, zorder=6)
        cur = ax_r.axvline(T_WIN_START_S * 1000.0, color="#DC2626", lw=1.15, ls=":", alpha=0.85, zorder=5)

        r_lines[spec["key"]] = (ln, spec["y_m"])
        r_dots[spec["key"]] = dt
        r_cursors.append(cur)

        ax_r.set_xlim(T_WIN_START_S * 1000.0, T_WIN_END_S * 1000.0)
        ax_r.set_ylim(*spec["ylim"])
        ax_r.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4))
        ax_r.set_ylabel(spec["ylabel"], fontsize=9.8)
        ax_r.tick_params(axis="both", labelsize=9.2)
        ax_r.grid(True, alpha=0.22)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        if idx_r < len(track_defs) - 1:
            plt.setp(ax_r.get_xticklabels(), visible=False)
        else:
            ax_r.set_xlabel("仿真时间 (ms)（第 1 次缺齿过啮合窗口 138.2 ~ 149.2 ms）", fontsize=10.8)

        ax_r.text(
            0.014,
            0.86,
            spec["title"],
            transform=ax_r.transAxes,
            va="top",
            ha="left",
            fontsize=9.8,
            fontweight="bold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.86),
            zorder=7,
        )
        r_val_texts[spec["key"]] = ax_r.text(
            0.986,
            0.86,
            "",
            transform=ax_r.transAxes,
            va="top",
            ha="right",
            fontsize=9.8,
            fontweight="bold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#E2E8F0", alpha=0.92),
            zorder=7,
        )

    def update(frame_idx: int):
        tk = float(ftimes[frame_idx])
        tk_ms = tk * 1000.0

        # 精确插值当前时刻的刚体角度与振动微位移（物理振动位移为微米级，叠加进坐标保持动力学严谨）
        k_hi = int(np.clip(round(tk * 102400.0), 0, len(t_all) - 1))
        q_now = traj["q_m"][k_hi]
        x1_mm, y1_mm, th1_vib = float(q_now[0] * 1e3), float(q_now[1] * 1e3), float(q_now[2])
        x2_mm, y2_mm, th2_vib = float(q_now[3] * 1e3), float(q_now[4] * 1e3), float(q_now[5])

        phi_now = phi0 + cfg.omega_in * tk
        ang1 = phi_now + th1_vib
        ang2 = math.pi + math.pi / 95.0 - (29.0 / 95.0) * phi_now - th2_vib

        p1_world = transform_pts(poly29_loc, ang1, x1_mm, y1_mm)
        p2_world = transform_pts(poly95_loc, ang2, 93.0 + x2_mm, y2_mm)
        t16_world = transform_pts(teeth95_loc[16], ang2, 93.0 + x2_mm, y2_mm)
        t15_world = transform_pts(teeth95_loc[15], ang2, 93.0 + x2_mm, y2_mm)

        patch_g1.set_xy(p1_world)
        patch_g2.set_xy(p2_world)
        patch_t16_glow.set_xy(t16_world)
        patch_t15_ghost.set_xy(t15_world)

        # 更新跟随旋转的齿号标签（沿大齿轮径向向内偏移 3.8 mm，上下留出顶部/底部徽章避让区）
        for ti in (13, 14, 16, 17):
            tx, ty = transform_pt(tips95_loc[ti], ang2, 93.0 + x2_mm, y2_mm)
            vx, vy = (93.0 - tx), (0.0 - ty)
            vlen = max(1e-6, math.hypot(vx, vy))
            lx = tx + 3.8 * vx / vlen
            ly = ty + 3.8 * vy / vlen
            in_box = (X_VIEW[0] + 0.8 <= lx <= X_VIEW[1] - 0.8) and (Y_VIEW[0] + 2.1 <= ly <= Y_VIEW[1] - 2.1)
            tooth_texts[ti].set_position((lx, ly))
            tooth_texts[ti].set_visible(in_box)

        # #15 缺齿标签定位在缺齿槽口处
        t15_x, t15_y = transform_pt(tips95_loc[15], ang2, 93.0 + x2_mm, y2_mm)
        vx15, vy15 = (93.0 - t15_x), (0.0 - t15_y)
        vl15 = max(1e-6, math.hypot(vx15, vy15))
        gx = t15_x + 2.1 * vx15 / vl15
        gy = t15_y + 2.1 * vy15 / vl15
        in_gap = (X_VIEW[0] + 1.0 <= gx <= X_VIEW[1] - 1.0) and (Y_VIEW[0] + 2.1 <= gy <= Y_VIEW[1] - 2.1)
        gap_text.set_position((gx, gy))
        gap_text.set_visible(in_gap)

        # 先截取右侧同步时刻精确值，保证左右数值徽章逐帧完全一致
        mc = t_ms_w <= tk_ms + 1e-5
        t_sub = t_ms_w[mc]
        fm_now = float(fm_m_w[mc][-1]) if np.any(mc) else float(traj["fm_m"][k_hi])
        dte_now = float(dte_m_w[mc][-1]) if np.any(mc) else float(traj["dte_m"][k_hi])

        # ---- 啮合点：按两齿轮当前转角，求每对驱动侧齿廓与啮合线的交点（沿啮合线连续滑动，不再跳变）----
        gear_x = []
        for gi in range(95):
            tip_x, tip_y = transform_pt(tips95_loc[gi], ang2, 93.0 + x2_mm, y2_mm)
            if tip_x > 30.0 or abs(tip_y) > 9.0:
                continue
            gfl = transform_pts(teeth95_loc[gi][DRIVE_FLANK], ang2, 93.0 + x2_mm, y2_mm)  # 含 #15 原齿廓，用于定位踏空位置
            for s_g, _ in flank_line_crossings(gfl, loa_p0, loa_dir):
                gear_x.append((s_g, gi))
        slots = []  # [(s, 接触点, 大轮齿号)]
        for pi_ in range(29):
            pfl = transform_pts(teeth29_loc[pi_][DRIVE_FLANK], ang1, x1_mm, y1_mm)
            for s_p, pt in flank_line_crossings(pfl, loa_p0, loa_dir):
                if not (s_loa_start - 1e-3 <= s_p <= s_loa_end + 1e-3) or not gear_x:
                    continue
                s_g, gi = min(gear_x, key=lambda it: abs(it[0] - s_p))
                if abs(s_g - s_p) < 0.3:
                    slots.append((s_p, pt, gi))
        slots.sort(key=lambda it: it[0])
        slots = slots[:MAX_SPRINGS]

        is_post_gap_impact = (tk_ms >= gap_t1_ms) and (fm_now >= 225.0)
        overload = min(1.0, max(0.0, (fm_now - 200.0) / 215.0))
        half_span = 1.55 - np.clip(fm_now / 420.0, 0.0, 1.0) * 0.30
        n_real = sum(1 for sl in slots if sl[2] != 15)
        anchors_x, anchors_y = [], []
        halo_xy, halo_mode = None, None

        for k in range(MAX_SPRINGS):
            sa, sb, cd = springs_a[k], springs_b[k], contact_dots[k]
            if k >= len(slots):
                sa.set_visible(False)
                sb.set_visible(False)
                cd.set_visible(False)
                continue
            s_c, pt, gi = slots[k]
            cx_c, cy_c = float(pt[0]), float(pt[1])
            p_a = (cx_c - half_span * nx_loa, cy_c - half_span * ny_loa)
            p_b = (cx_c + half_span * nx_loa, cy_c + half_span * ny_loa)
            anchors_x += [p_a[0], p_b[0]]
            anchors_y += [p_a[1], p_b[1]]
            sa.set_visible(True)
            cd.set_visible(True)
            cd.set_data([cx_c], [cy_c])

            if gi == 15 or fm_now <= 1.0:
                # 缺齿位置 / 整体脱啮：弹簧从中间断开，琥珀黄虚线
                s1, s2 = make_spring_polyline(p_a, p_b, coils=4, amp=0.46, broken=True)
                sa.set_data(s1[:, 0], s1[:, 1])
                sa.set_color("#D97706")
                sa.set_linestyle("--")
                sa.set_linewidth(2.0)
                sb.set_data(s2[:, 0], s2[:, 1])
                sb.set_visible(True)
                cd.set_color("#F59E0B")
                if gi == 15 and fm_now <= 1.0:
                    halo_xy, halo_mode = (cx_c, cy_c), "gap"
            elif is_post_gap_impact and gi == 16:
                # #16 追赶猛撞：红色强压缩弹簧
                s_full, _ = make_spring_polyline(p_a, p_b, coils=4, amp=0.52 + 0.12 * overload, broken=False)
                sa.set_data(s_full[:, 0], s_full[:, 1])
                sa.set_color("#DC2626")
                sa.set_linestyle("-")
                sa.set_linewidth(2.6 + 0.9 * overload)
                sb.set_visible(False)
                cd.set_color("#DC2626")
                halo_xy, halo_mode = (cx_c, cy_c), "impact"
            else:
                # 常规弹性啮合：蓝色弹簧
                s_full, _ = make_spring_polyline(p_a, p_b, coils=4, amp=0.46, broken=False)
                sa.set_data(s_full[:, 0], s_full[:, 1])
                sa.set_color("#2563EB")
                sa.set_linestyle("-")
                sa.set_linewidth(2.2)
                sb.set_visible(False)
                cd.set_color("#2563EB")
        spring_anchors.set_data(anchors_x, anchors_y)

        if halo_mode == "gap":
            contact_halo.center = halo_xy
            contact_halo.set_radius(1.30)
            contact_halo.set_facecolor("#FEF08A")
            contact_halo.set_edgecolor("#D97706")
            contact_halo.set_alpha(0.55)
        elif halo_mode == "impact":
            contact_halo.center = halo_xy
            contact_halo.set_radius(0.95 + 0.80 * overload)
            contact_halo.set_facecolor("#EF4444")
            contact_halo.set_edgecolor("#B91C1C")
            contact_halo.set_alpha(0.32 + 0.35 * overload)
        else:
            contact_halo.set_alpha(0.0)
        patch_t16_glow.set_alpha(0.28 + 0.42 * overload if halo_mode == "impact" else 0.0)

        if fm_now <= 1.0:
            spring_legend_badge.set_text("啮合弹簧：踏空断开 (Fm = 0 N)")
            spring_legend_badge.set_color("#B45309")
            spring_legend_badge.get_bbox_patch().set_facecolor("#FFFBEB")
            spring_legend_badge.get_bbox_patch().set_edgecolor("#F59E0B")
        elif halo_mode == "impact":
            spring_legend_badge.set_text(f"啮合弹簧：#16 猛撞压缩 ({fm_now:.0f} N)")
            spring_legend_badge.set_color("#991B1B")
            spring_legend_badge.get_bbox_patch().set_facecolor("#FEF2F2")
            spring_legend_badge.get_bbox_patch().set_edgecolor("#FCA5A5")
        else:
            pair_txt = "双齿啮合" if n_real >= 2 else "单齿啮合"
            spring_legend_badge.set_text(f"啮合弹簧：{pair_txt} ({fm_now:.0f} N)")
            spring_legend_badge.set_color("#1D4ED8")
            spring_legend_badge.get_bbox_patch().set_facecolor("#EFF6FF")
            spring_legend_badge.get_bbox_patch().set_edgecolor("#93C5FD")

        # 更新右侧 4 条因果轨迹
        for cur in r_cursors:
            cur.set_xdata([tk_ms, tk_ms])

        for spec in track_defs:
            key = spec["key"]
            ln, y_arr = r_lines[key]
            ys = y_arr[mc]
            ln.set_data(t_sub, ys)
            val_now = float(ys[-1]) if len(ys) > 0 else 0.0
            if len(ys) > 0:
                r_dots[key].set_data([t_sub[-1]], [val_now])
            if key == "VIB":
                r_val_texts[key].set_text(rf"{val_now:+6.1f} $\mathrm{{m/s^2}}$")
            else:
                r_val_texts[key].set_text(spec["unit_fmt"].format(val_now))

        # 更新左上角时间与左下角阶段解说
        time_badge.set_text(f"t = {tk_ms:.2f} ms")
        if gap_t1_ms - 0.03 <= tk_ms <= gap_t2_ms + 0.02 and fm_now <= 5.0:
            state_badge.set_text(f"阶段：#15 缺齿悬空踏空（δ 跌至 {dte_min_gap:.1f} μm，总接触力归 0 N！）")
        elif gap_t2_ms < tk_ms <= 144.85:
            state_badge.set_text("阶段：#16 齿追赶猛撞（弹簧剧烈压缩 + 激发轴心剧烈冲击！）")
        elif 141.60 <= tk_ms < gap_t1_ms:
            state_badge.set_text("阶段：#14 齿独自承载 → 刚度跌落、即将退出啮合")
        elif tk_ms > 144.85:
            state_badge.set_text("阶段：#17 齿平稳接班，轴心冲击振动阻尼衰减")
        else:
            state_badge.set_text("阶段：#13 → #14 齿正常渐开线交替啮合")

        return [
            patch_g1,
            patch_g2,
            patch_t16_glow,
            patch_t15_ghost,
            *springs_a,
            *springs_b,
            *contact_dots,
            spring_anchors,
            contact_halo,
            time_badge,
            spring_legend_badge,
            state_badge,
        ]

    if preview_grid_png is not None:
        # 选取 4 个最具代表性的关键时刻输出 2x2 拼图质检
        target_times_ms = [140.40, 143.40, 143.67, 146.80]
        tmp_imgs = []
        preview_grid_png.parent.mkdir(parents=True, exist_ok=True)
        for idx_p, t_target in enumerate(target_times_ms):
            f_idx = int(np.argmin(np.abs(ftimes * 1000.0 - t_target)))
            update(f_idx)
            p_tmp = preview_grid_png.parent / f"_tmp_frame_{idx_p}.png"
            fig.savefig(p_tmp, dpi=135)
            tmp_imgs.append(p_tmp)
        plt.close(fig)

        gfig, gaxes = plt.subplots(2, 2, figsize=(18.0, 10.2), dpi=130, facecolor="#F1F5F9")
        for ax_g, p_tmp in zip(gaxes.ravel(), tmp_imgs):
            ax_g.imshow(mpimg.imread(str(p_tmp)))
            ax_g.axis("off")
            p_tmp.unlink(missing_ok=True)
        gfig.tight_layout(pad=0.6)
        gfig.savefig(preview_grid_png, dpi=130)
        plt.close(gfig)
        print("[PREVIEW_GRID_OK]", preview_grid_png)
        return

    if out_mp4 is not None:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        anim = FuncAnimation(fig, update, frames=len(ftimes), interval=int(round(1000.0 / FPS)), blit=False)
        writer = FFMpegWriter(fps=FPS, bitrate=5000, extra_args=["-pix_fmt", "yuv420p"])
        anim.save(str(out_mp4), writer=writer)
        print("[MP4_OK]", out_mp4)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mp4", default=str(DEFAULT_MP4))
    ap.add_argument("--preview-grid", default="")
    args = ap.parse_args()

    if args.preview_grid:
        render_lpm_animation(out_mp4=None, preview_grid_png=Path(args.preview_grid))
    else:
        render_lpm_animation(out_mp4=Path(args.mp4), preview_grid_png=None)


if __name__ == "__main__":
    main()
