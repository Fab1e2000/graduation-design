# -*- coding: utf-8 -*-
"""
绘制第二阶段集中参数动力学模型极简无字原理示意图（专供导入 macOS 无边记 Freeform 手写批注）：
- 左图：两齿轮渐开线淡影 + 基圆轮盘 + 外置清爽轴承 x/y 弹簧阻尼 + 内公切线（非线性弹簧 + 阻尼 + 几何空程/间隙）
- 右图：单个转角相位下的“非线性弹簧说明书”（空程 e_gap + Abruzzo 双刚度上凹二次力-变形曲线，对标 Abruzzo 2023 Fig. 3）

输出路径：分析/结果/集中参数对比/两阶段法_集中参数原理示意.png
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Polygon
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_CURVE_CSV = (
    PROJECT_ROOT
    / "数据"
    / "准静态裂纹"
    / "逐相位结果"
    / "TVMS_S1_Crack_T15_020mm_P052_曲线.csv"
)
OUT_PATH = PROJECT_ROOT / "分析" / "结果" / "集中参数对比" / "两阶段法_集中参数原理示意.png"


def configure_style() -> None:
    plt.rcParams["font.sans-serif"] = [
        "PingFang HK",
        "Hiragino Sans GB",
        "STHeiti",
        "Arial Unicode MS",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 220


def build_gear_outline(
    z: int,
    m: float = 1.5,
    alpha_deg: float = 20.0,
    angle_offset: float = 0.0,
    center: tuple[float, float] = (0.0, 0.0),
    n_flank: int = 24,
    n_arc: int = 8,
) -> tuple[np.ndarray, float]:
    """生成齿轮外轮廓多边形与基圆半径 rb。"""
    cx, cy = center
    alpha = math.radians(alpha_deg)
    r = 0.5 * m * z
    rb = r * math.cos(alpha)
    ra = r + m
    rf = r - 1.25 * m
    step = 2.0 * math.pi / z

    inv_a = math.tan(alpha) - alpha
    psi_b = math.pi / (2.0 * z) + inv_a

    def inv_theta(rk: float) -> float:
        ak = math.acos(min(1.0, rb / rk))
        return psi_b - (math.tan(ak) - ak)

    r_start = max(rb, rf + 0.05)
    th_start = inv_theta(r_start)
    th_root = min(th_start + 0.08 * step, 0.40 * step)

    def polar(rad: float, ang: float) -> tuple[float, float]:
        return (cx + rad * math.cos(ang), cy + rad * math.sin(ang))

    pts: list[tuple[float, float]] = []
    for i in range(z):
        a0 = i * step + angle_offset
        pts.append(polar(rf, a0 - th_root))
        for k in range(n_flank + 1):
            rk = r_start + (ra - r_start) * k / float(n_flank)
            pts.append(polar(rk, a0 - inv_theta(rk)))
        th_tip = inv_theta(ra)
        for k in range(1, n_arc):
            th = (a0 - th_tip) + (2.0 * th_tip) * k / float(n_arc)
            pts.append(polar(ra, th))
        for k in range(n_flank, -1, -1):
            rk = r_start + (ra - r_start) * k / float(n_flank)
            pts.append(polar(rk, a0 + inv_theta(rk)))
        pts.append(polar(rf, a0 + th_root))
        next_lr = (i + 1) * step + angle_offset - th_root
        cur_rr = a0 + th_root
        for k in range(1, n_arc):
            th = cur_rr + (next_lr - cur_rr) * k / float(n_arc)
            pts.append(polar(rf, th))
    pts.append(pts[0])
    return np.asarray(pts, dtype=float), rb


def draw_spring(
    ax: plt.Axes,
    p1: np.ndarray,
    p2: np.ndarray,
    n_coils: int = 5,
    amp: float = 2.4,
    lead_frac: float = 0.14,
    color: str = "#1E293B",
    lw: float = 1.5,
    zorder: int = 6,
) -> None:
    """在两点 p1 -> p2 之间绘制标准锯齿折线弹簧。"""
    vec = p2 - p1
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return
    u = vec / length
    n = np.array([-u[1], u[0]])

    s_a = p1 + lead_frac * length * u
    s_b = p2 - lead_frac * length * u
    coil_len = (1.0 - 2.0 * lead_frac) * length

    pts = [p1, s_a]
    n_verts = 2 * n_coils
    for k in range(n_verts):
        frac = (k + 0.5) / float(n_verts)
        sign = 1.0 if (k % 2 == 0) else -1.0
        pts.append(s_a + frac * coil_len * u + sign * amp * n)
    pts.extend([s_b, p2])
    arr = np.asarray(pts)
    ax.plot(arr[:, 0], arr[:, 1], color=color, lw=lw, solid_capstyle="round", zorder=zorder)


def draw_damper(
    ax: plt.Axes,
    p1: np.ndarray,
    p2: np.ndarray,
    width: float = 3.2,
    color: str = "#475569",
    lw: float = 1.45,
    zorder: int = 6,
) -> None:
    """在两点 p1 -> p2 之间绘制标准阻尼器（缸筒 + 活塞杆）。"""
    vec = p2 - p1
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return
    u = vec / length
    n = np.array([-u[1], u[0]])
    hw = 0.5 * width

    c_start = p1 + 0.28 * length * u
    c_end = p1 + 0.68 * length * u
    piston = p1 + 0.49 * length * u

    ax.plot([p1[0], c_start[0]], [p1[1], c_start[1]], color=color, lw=lw, zorder=zorder)
    u_pts = np.array([
        c_end + hw * n,
        c_start + hw * n,
        c_start - hw * n,
        c_end - hw * n,
    ])
    ax.plot(u_pts[:, 0], u_pts[:, 1], color=color, lw=lw, zorder=zorder)
    p_top = piston + 0.72 * hw * n
    p_bot = piston - 0.72 * hw * n
    ax.plot([p_top[0], p_bot[0]], [p_top[1], p_bot[1]], color=color, lw=lw + 0.3, zorder=zorder)
    ax.plot([piston[0], p2[0]], [piston[1], p2[1]], color=color, lw=lw, zorder=zorder)


def draw_ground_wall(
    ax: plt.Axes,
    center: np.ndarray,
    normal_into_wall: np.ndarray,
    half_len: float = 7.5,
    color: str = "#334155",
    lw: float = 1.4,
    zorder: int = 5,
) -> None:
    """绘制固定端刚性墙壁及斜剖面线。"""
    u_in = normal_into_wall / float(np.linalg.norm(normal_into_wall))
    t = np.array([-u_in[1], u_in[0]])
    a = center - half_len * t
    b = center + half_len * t
    ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=zorder)
    for s in np.linspace(-half_len + 1.2, half_len - 0.8, 6):
        p0 = center + s * t
        p1 = p0 + 2.4 * u_in - 1.5 * t
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=0.95, zorder=zorder)


def draw_bearing_support_outside(
    ax: plt.Axes,
    anchor: np.ndarray,
    wall_dir: np.ndarray,
    clear_radius: float,
    elem_len: float = 19.0,
    offset: float = 3.5,
    spring_color: str = "#1D4ED8",
    damper_color: str = "#475569",
) -> None:
    """从轴心引出细长轴线穿出轮盘外缘，在轮盘外侧干净放置并联弹簧+阻尼支承（Liang 2018 Fig. 5 风格）。"""
    u = wall_dir / float(np.linalg.norm(wall_dir))
    n = np.array([-u[1], u[0]])

    p_neck = anchor + clear_radius * u
    wall_c = p_neck + elem_len * u
    # 轮盘内部用清爽细虚实引出轴心延长杆
    ax.plot([anchor[0], p_neck[0]], [anchor[1], p_neck[1]], color="#64748B", lw=1.15, ls="-", zorder=5)
    bar_a = p_neck + offset * n
    bar_b = p_neck - offset * n
    ax.plot([bar_a[0], bar_b[0]], [bar_a[1], bar_b[1]], color="#334155", lw=1.35, zorder=6)

    draw_spring(ax, bar_a, wall_c + offset * n, n_coils=4, amp=1.65, lead_frac=0.14, color=spring_color, lw=1.45)
    draw_damper(ax, bar_b, wall_c - offset * n, width=2.7, color=damper_color, lw=1.35)
    draw_ground_wall(ax, wall_c, u, half_len=6.8)


def plot_lpm_schematic(ax: plt.Axes) -> None:
    """左图：双基圆盘 + 轮外清爽轴承 x/y 弹簧阻尼 + 内公切线非线性弹簧阻尼间隙元件。"""
    rb1 = 20.44
    rb2 = 42.0
    a_schem = 104.0
    alpha_eff = math.asin((rb1 + rb2) / a_schem)

    o1 = np.array([0.0, 0.0])
    o2 = np.array([a_schem, 0.0])

    poly1, _ = build_gear_outline(29, m=1.5, alpha_deg=20.0, angle_offset=0.15, center=(0.0, 0.0))
    poly2_raw, rb2_real = build_gear_outline(58, m=1.55, alpha_deg=20.0, angle_offset=0.08, center=(0.0, 0.0))
    poly2 = poly2_raw * (rb2 / rb2_real) + o2

    ax.add_patch(Polygon(poly1, closed=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75, zorder=1))
    ax.add_patch(Polygon(poly2, closed=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75, zorder=1))

    ax.add_patch(
        Circle(tuple(o1), rb1, facecolor="#EFF6FF", edgecolor="#1D4ED8", lw=2.0, ls="--", alpha=0.90, zorder=2)
    )
    ax.add_patch(
        Circle(tuple(o2), rb2, facecolor="#FEF2F2", edgecolor="#DC2626", lw=2.0, ls="--", alpha=0.90, zorder=2)
    )

    ax.plot([o1[0], o2[0]], [o1[1], o2[1]], ls=":", lw=1.0, color="#94A3B8", zorder=2)

    n_vec = np.array([math.sin(alpha_eff), -math.cos(alpha_eff)])
    e_loa = np.array([math.cos(alpha_eff), math.sin(alpha_eff)])
    N1 = o1 + rb1 * n_vec
    N2 = o2 - rb2 * n_vec

    p_ext1 = N1 - 7.5 * e_loa
    p_ext2 = N2 + 7.5 * e_loa
    ax.plot([p_ext1[0], p_ext2[0]], [p_ext1[1], p_ext2[1]], ls="-.", lw=1.1, color="#94A3B8", zorder=3)

    ax.plot([o1[0], N1[0]], [o1[1], N1[1]], color="#1E3A8A", lw=2.0, zorder=4)
    ax.plot([o2[0], N2[0]], [o2[1], N2[1]], color="#991B1B", lw=2.0, zorder=4)

    sq = 2.6
    sq1 = np.array([N1 - sq * n_vec, N1 - sq * n_vec + sq * e_loa, N1 + sq * e_loa])
    sq2 = np.array([N2 + sq * n_vec, N2 + sq * n_vec - sq * e_loa, N2 - sq * e_loa])
    ax.plot(sq1[:, 0], sq1[:, 1], color="#1E3A8A", lw=1.2, zorder=5)
    ax.plot(sq2[:, 0], sq2[:, 1], color="#991B1B", lw=1.2, zorder=5)

    L_loa = float(np.linalg.norm(N2 - N1))
    n_perp = np.array([-e_loa[1], e_loa[0]])
    off_p = 4.2

    p_split1 = N1 + 0.12 * L_loa * e_loa
    p_merge = N1 + 0.74 * L_loa * e_loa
    p_gap_l = N1 + 0.81 * L_loa * e_loa
    p_gap_r = N1 + 0.87 * L_loa * e_loa

    ax.plot([N1[0], p_split1[0]], [N1[1], p_split1[1]], color="#0F172A", lw=1.6, zorder=6)
    ax.plot(
        [p_split1[0] - off_p * n_perp[0], p_split1[0] + off_p * n_perp[0]],
        [p_split1[1] - off_p * n_perp[1], p_split1[1] + off_p * n_perp[1]],
        color="#0F172A", lw=1.5, zorder=6,
    )

    sp_a = p_split1 + off_p * n_perp
    sp_b = p_merge + off_p * n_perp
    draw_spring(ax, sp_a, sp_b, n_coils=6, amp=2.5, lead_frac=0.12, color="#D97706", lw=1.85, zorder=7)
    sp_mid = 0.5 * (sp_a + sp_b)
    arr_tail = sp_mid - 6.0 * e_loa - 4.2 * n_perp
    arr_head = sp_mid + 6.0 * e_loa + 4.8 * n_perp
    ax.annotate(
        "",
        xy=(float(arr_head[0]), float(arr_head[1])),
        xytext=(float(arr_tail[0]), float(arr_tail[1])),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.35),
        zorder=8,
    )

    dm_a = p_split1 - off_p * n_perp
    dm_b = p_merge - off_p * n_perp
    draw_damper(ax, dm_a, dm_b, width=3.4, color="#475569", lw=1.5, zorder=7)

    ax.plot(
        [p_merge[0] - off_p * n_perp[0], p_merge[0] + off_p * n_perp[0]],
        [p_merge[1] - off_p * n_perp[1], p_merge[1] + off_p * n_perp[1]],
        color="#0F172A", lw=1.5, zorder=6,
    )
    ax.plot([p_merge[0], p_gap_l[0]], [p_merge[1], p_gap_l[1]], color="#0F172A", lw=1.6, zorder=6)

    g_h = 3.6
    ax.plot(
        [p_gap_l[0] - 0.65 * g_h * n_perp[0], p_gap_l[0] + 0.65 * g_h * n_perp[0]],
        [p_gap_l[1] - 0.65 * g_h * n_perp[1], p_gap_l[1] + 0.65 * g_h * n_perp[1]],
        color="#DC2626", lw=2.0, zorder=7,
    )
    c_jaw = np.array([
        p_gap_l - 1.5 * e_loa + g_h * n_perp,
        p_gap_r + g_h * n_perp,
        p_gap_r - g_h * n_perp,
        p_gap_l - 1.5 * e_loa - g_h * n_perp,
    ])
    ax.plot(c_jaw[:, 0], c_jaw[:, 1], color="#DC2626", lw=1.8, zorder=7)
    ax.plot([p_gap_r[0], N2[0]], [p_gap_r[1], N2[1]], color="#0F172A", lw=1.6, zorder=6)

    # 轴承支承全部干净置于齿顶圆外侧（Liang 2018 Fig. 5 布局）
    draw_bearing_support_outside(ax, o1, np.array([-1.0, 0.0]), clear_radius=25.5, elem_len=19.0, spring_color="#2563EB")
    draw_bearing_support_outside(ax, o1, np.array([0.0, -1.0]), clear_radius=25.5, elem_len=19.0, spring_color="#2563EB")
    draw_bearing_support_outside(ax, o2, np.array([1.0, 0.0]), clear_radius=48.0, elem_len=19.0, spring_color="#DC2626")
    draw_bearing_support_outside(ax, o2, np.array([0.0, -1.0]), clear_radius=48.0, elem_len=19.0, spring_color="#DC2626")

    # 转向弧线箭头（左轮逆时针主动，右轮顺时针从动）
    arc1 = Arc(tuple(o1), 22.0, 22.0, angle=0, theta1=35, theta2=145, color="#1D4ED8", lw=2.0, zorder=8)
    ax.add_patch(arc1)
    th1 = math.radians(145)
    ax.annotate(
        "",
        xy=(11.0 * math.cos(th1) - 1.2, 11.0 * math.sin(th1) - 1.6),
        xytext=(11.0 * math.cos(th1 - 0.14), 11.0 * math.sin(th1 - 0.14)),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=2.0),
        zorder=8,
    )

    arc2 = Arc(tuple(o2), 38.0, 38.0, angle=0, theta1=42, theta2=138, color="#DC2626", lw=2.0, zorder=8)
    ax.add_patch(arc2)
    th2_cw = math.radians(42)
    ax.annotate(
        "",
        xy=(o2[0] + 19.0 * math.cos(th2_cw) + 1.5, o2[1] + 19.0 * math.sin(th2_cw) - 1.8),
        xytext=(o2[0] + 19.0 * math.cos(th2_cw + 0.14), o2[1] + 19.0 * math.sin(th2_cw + 0.14)),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=2.0),
        zorder=8,
    )

    ax.plot(o1[0], o1[1], "o", color="#1D4ED8", ms=6.8, zorder=9)
    ax.plot(o2[0], o2[1], "o", color="#DC2626", ms=6.8, zorder=9)
    ax.plot(N1[0], N1[1], "o", color="#0F172A", ms=5.5, zorder=9)
    ax.plot(N2[0], N2[1], "o", color="#0F172A", ms=5.5, zorder=9)

    ax.set_aspect("equal")
    ax.set_xlim(-50.0, 178.0)
    ax.set_ylim(-73.0, 56.0)
    ax.axis("off")


def plot_spring_law_clean(ax: plt.Axes) -> None:
    """右图：单相位下“空程 e_gap + 上凹二次弹簧曲线”（严格对标 Abruzzo 2023 Fig. 3）。"""
    rb1_mm = 21.75 * math.cos(math.radians(20.0))
    df_curve = pd.read_csv(RAW_CURVE_CSV)
    theta_rad = df_curve["theta1_rad"].to_numpy(dtype=float)
    torque_nm = df_curve["reaction_abs_Nmm"].to_numpy(dtype=float) / 1000.0

    s_um = theta_rad * rb1_mm * 1000.0
    fn_n = torque_nm / (rb1_mm * 1e-3)

    f_max = float(np.max(fn_n))
    fit_mask = (fn_n >= 0.05 * f_max) & (fn_n <= 0.50 * f_max)
    km_n_um, intercept_n = np.polyfit(s_um[fit_mask], fn_n[fit_mask], 1)
    egap_um = float(-intercept_n / km_n_um)

    f_cal = 10.0 / (rb1_mm * 1e-3)
    s_cal_um = float(np.interp(f_cal, np.maximum.accumulate(fn_n), s_um))
    ste_um = s_cal_um - egap_um

    eg_vis = egap_um
    ste_vis = ste_um
    f_vis = f_cal
    ka_vis = f_vis / ste_vis
    kl_vis = 1.38 * ka_vis  # 工作点局部切线斜率 > 平均割线斜率 -> a2 > 0 上凹渐硬抛物线
    a2_vis = (kl_vis - ka_vis) / ste_vis
    a1_vis = ka_vis - a2_vis * ste_vis

    s_grid = np.linspace(0.0, eg_vis + 1.25 * ste_vis, 300)
    delta_grid = np.maximum(0.0, s_grid - eg_vis)
    f_quad = np.where(s_grid <= eg_vis, 0.0, (a1_vis + a2_vis * delta_grid) * delta_grid)

    ax.axvspan(0.0, eg_vis, color="#FEE2E2", alpha=0.35)
    ax.plot([0.0, eg_vis], [0.0, 0.0], color="#DC2626", lw=2.6, zorder=6)

    mask_pos = s_grid >= eg_vis
    ax.plot(s_grid[mask_pos], f_quad[mask_pos], color="#1D4ED8", lw=2.6, zorder=7)

    # 绿虚线：平均割线刚度 ka（连接接触起点与静态工作点）
    ax.plot(
        [eg_vis, eg_vis + ste_vis],
        [0.0, f_vis],
        ls="--",
        color="#16A34A",
        lw=1.9,
        zorder=5,
    )

    # 橙虚线：工作点局部切线刚度 kl（在该点与蓝抛物线相切）
    s_b = eg_vis + ste_vis
    ds_line = np.linspace(-0.55 * ste_vis, 0.22 * ste_vis, 60)
    ax.plot(
        s_b + ds_line,
        f_vis + kl_vis * ds_line,
        ls="--",
        color="#D97706",
        lw=1.9,
        zorder=5,
    )

    ax.plot(eg_vis, 0.0, "D", color="#DC2626", ms=7.2, zorder=8)
    ax.plot(s_b, f_vis, "o", color="#1D4ED8", ms=7.5, zorder=9)

    ax.plot([s_b, s_b], [0.0, f_vis], ls=":", color="#64748B", lw=1.2)
    ax.plot([0.0, s_b], [f_vis, f_vis], ls=":", color="#64748B", lw=1.2)

    ax.annotate(
        "",
        xy=(eg_vis, -45.0),
        xytext=(0.0, -45.0),
        arrowprops=dict(arrowstyle="<->", color="#DC2626", lw=1.5),
        annotation_clip=False,
    )
    ax.annotate(
        "",
        xy=(s_b, -45.0),
        xytext=(eg_vis, -45.0),
        arrowprops=dict(arrowstyle="<->", color="#1D4ED8", lw=1.5),
        annotation_clip=False,
    )

    ax.axhline(0.0, color="#64748B", lw=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("$\\Delta s\\ (\\mu\\mathrm{m})$", fontsize=11)
    ax.set_ylabel("$F_m\\ (\\mathrm{N})$", fontsize=11)
    ax.set_xlim(-0.15, eg_vis + 1.25 * ste_vis)
    ax.set_ylim(-80.0, f_vis * 1.42)
    ax.grid(True, alpha=0.22, ls=":")


def main() -> None:
    configure_style()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )
    fig.patch.set_facecolor("white")

    plot_lpm_schematic(ax_l)
    plot_spring_law_clean(ax_r)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_PATH, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)
    print("saved:", OUT_PATH)


if __name__ == "__main__":
    main()
