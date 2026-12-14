# -*- coding: utf-8 -*-
"""
绘制第一级健康齿轮准静态单相位（第 43 组 P043，phase = 8.90° 单齿啮合区）极简无字版示意图，
专供导入无边记（Freeform）自行手写/打字批注：
1. 单相位示例_P043_啮合几何与约束示意.png（纯几何线条，无任何文字标注）
2. 单相位示例_P043_转角反力矩与参数提取.png（纯实测曲线、拟合线与特征点，仅保留坐标刻度数值，无文字批注框）

输出目录：分析/结果/准静态/正式/
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Polygon
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
HEALTHY_CSV = PROJECT_ROOT / "数据" / "准静态" / "TVMS_S1_健康_10Nm_0.20mm.csv"
RAW_CURVE_CSV = (
    PROJECT_ROOT
    / "数据"
    / "准静态裂纹"
    / "逐相位结果"
    / "TVMS_S1_Crack_T15_020mm_P052_曲线.csv"
)
OUT_DIR = PROJECT_ROOT / "分析" / "结果" / "准静态" / "正式"


def configure_style() -> None:
    plt.rcParams["font.sans-serif"] = [
        "PingFang HK",
        "Hiragino Sans GB",
        "STHeiti",
        "Arial Unicode MS",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 220


def build_gear_polygon_and_teeth(
    z: int,
    m: float = 1.5,
    alpha_deg: float = 20.0,
    angle_offset: float = 0.0,
    center: tuple[float, float] = (0.0, 0.0),
    n_flank: int = 48,
    n_arc: int = 14,
) -> tuple[np.ndarray, list[np.ndarray], dict[str, float]]:
    """严格按 Abaqus 建模脚本生成渐开线齿轮闭合轮廓与单齿多边形。"""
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

    full_pts: list[tuple[float, float]] = []
    tooth_polys: list[np.ndarray] = []

    for i in range(z):
        a0 = i * step + angle_offset
        tooth_pts: list[tuple[float, float]] = []

        tooth_pts.append(polar(rf, a0 - th_root))
        for k in range(n_flank + 1):
            rk = r_start + (ra - r_start) * k / float(n_flank)
            tooth_pts.append(polar(rk, a0 - inv_theta(rk)))

        th_tip = inv_theta(ra)
        for k in range(1, n_arc):
            th = (a0 - th_tip) + (2.0 * th_tip) * k / float(n_arc)
            tooth_pts.append(polar(ra, th))

        for k in range(n_flank, -1, -1):
            rk = r_start + (ra - r_start) * k / float(n_flank)
            tooth_pts.append(polar(rk, a0 + inv_theta(rk)))
        tooth_pts.append(polar(rf, a0 + th_root))

        full_pts.extend(tooth_pts)

        single_poly = list(tooth_pts)
        for k in range(n_arc, -1, -1):
            th = (a0 - th_root) + (2.0 * th_root) * k / float(n_arc)
            single_poly.append(polar(rf - 0.55, th))
        tooth_polys.append(np.asarray(single_poly, dtype=float))

        next_lr = (i + 1) * step + angle_offset - th_root
        cur_rr = a0 + th_root
        for k in range(1, n_arc):
            th = cur_rr + (next_lr - cur_rr) * k / float(n_arc)
            full_pts.append(polar(rf, th))

    full_pts.append(full_pts[0])
    info = {"r": r, "rb": rb, "ra": ra, "rf": rf}
    return np.asarray(full_pts, dtype=float), tooth_polys, info


def find_contacting_pair(
    teeth1: list[np.ndarray],
    teeth2: list[np.ndarray],
    n1_pt: np.ndarray,
    e_loa: np.ndarray,
    s_min: float,
    s_max: float,
    n_flank: int = 48,
    n_arc: int = 14,
) -> tuple[int, int, np.ndarray]:
    """
    定位主动轮逆时针旋转（+UR3）时的真正单齿承载齿对：
    1. 主动小齿轮轮齿【上沿】（right_flank）向上顶住从动大齿轮轮齿【下沿】（right_flank）；
    2. 接触点严格位于有效实际啮合线段 (s_min, s_max) 内部（避开齿顶圆外未真正进入啮合的临界齿尖）。
    """
    best_score = 1e9
    best_i, best_j = 0, 0
    best_pt = np.array([21.75, 0.0])

    rf_start = (n_flank + 2) + (n_arc - 1)
    rf_end = rf_start + (n_flank + 2)

    for i, poly1 in enumerate(teeth1):
        c1 = poly1.mean(axis=0)
        if not (14.0 <= c1[0] <= 26.0 and -12.0 <= c1[1] <= 12.0):
            continue
        # 避开齿顶棱角端点
        flank1 = poly1[rf_start + 2 : rf_end - 1]
        for j, poly2 in enumerate(teeth2):
            c2 = poly2.mean(axis=0)
            if not (18.0 <= c2[0] <= 30.0 and -12.0 <= c2[1] <= 12.0):
                continue
            if c2[1] <= c1[1]:
                continue
            flank2 = poly2[rf_start + 2 : rf_end - 1]
            diff = flank1[:, None, :] - flank2[None, :, :]
            dist2 = np.sum(diff * diff, axis=-1)
            idx_flat = int(np.argmin(dist2))
            d = math.sqrt(float(dist2.flat[idx_flat]))
            i1, i2 = divmod(idx_flat, len(flank2))
            pt = 0.5 * (flank1[i1] + flank2[i2])

            rel = pt - n1_pt
            s_along = float(np.dot(rel, e_loa))
            if not (s_min + 0.25 <= s_along <= s_max - 0.25):
                continue
            perp_err = abs(float(rel[0] * e_loa[1] - rel[1] * e_loa[0]))
            score = d + 0.5 * perp_err
            if score < best_score:
                best_score = score
                best_i, best_j = i, j
                best_pt = pt

    return best_i, best_j, best_pt


def plot_meshing_geometry_clean(row_p43: pd.Series, out_path: Path) -> None:
    """图 1：纯几何无字版（左：两轮全景与约束符号；右：啮合区渐开线、基圆、啮合线与垂直力臂）。"""
    z1, z2, m, alpha_deg = 29, 95, 1.5, 20.0
    a_dist = 93.0
    bore_r = 12.7
    phase_rad = math.radians(float(row_p43["phase_deg"]))

    offset1 = phase_rad
    offset2 = math.pi + math.pi / z2 - (z1 / z2) * phase_rad

    poly1, teeth1, info1 = build_gear_polygon_and_teeth(
        z1, m, alpha_deg, offset1, center=(0.0, 0.0)
    )
    poly2, teeth2, info2 = build_gear_polygon_and_teeth(
        z2, m, alpha_deg, offset2, center=(a_dist, 0.0)
    )

    alpha = math.radians(alpha_deg)
    rb1, rb2 = info1["rb"], info2["rb"]
    ra1, ra2 = info1["ra"], info2["ra"]
    n_vec = np.array([math.cos(alpha), -math.sin(alpha)])
    e_loa = np.array([math.sin(alpha), math.cos(alpha)])
    N1 = rb1 * n_vec
    N2 = np.array([a_dist, 0.0]) - rb2 * n_vec
    loa_total = float(np.linalg.norm(N2 - N1))
    s_min = loa_total - math.sqrt(ra2 * ra2 - rb2 * rb2)
    s_max = math.sqrt(ra1 * ra1 - rb1 * rb1)

    idx1, idx2, pt_c = find_contacting_pair(
        teeth1, teeth2, N1, e_loa, s_min=s_min, s_max=s_max
    )

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # ---------------- 左：两轮全景（无字留白，方便手写批注） ----------------
    ax_l.add_patch(
        Polygon(poly1, closed=True, facecolor="#EDF2F7", edgecolor="#334155", lw=0.85)
    )
    ax_l.add_patch(
        Polygon(poly2, closed=True, facecolor="#F8FAFC", edgecolor="#334155", lw=0.85)
    )
    ax_l.add_patch(Circle((0.0, 0.0), bore_r, facecolor="white", edgecolor="#475569", lw=1.0))
    ax_l.add_patch(Circle((a_dist, 0.0), bore_r, facecolor="white", edgecolor="#475569", lw=1.0))

    for ang_d in range(0, 360, 45):
        ang = math.radians(ang_d)
        ax_l.plot(
            [0.0, bore_r * math.cos(ang)],
            [0.0, bore_r * math.sin(ang)],
            ls=":",
            lw=0.85,
            color="#64748B",
        )
        ax_l.plot(
            [a_dist, a_dist + bore_r * math.cos(ang)],
            [0.0, bore_r * math.sin(ang)],
            ls=":",
            lw=0.85,
            color="#64748B",
        )

    ax_l.plot([0.0, a_dist], [0.0, 0.0], ls=":", lw=0.9, color="#94A3B8")
    ax_l.plot([0.0, 0.0], [0.0, -79.0], ls="--", lw=0.85, color="#94A3B8")
    ax_l.plot([a_dist, a_dist], [0.0, -79.0], ls="--", lw=0.85, color="#94A3B8")
    ax_l.annotate(
        "",
        xy=(a_dist, -76.5),
        xytext=(0.0, -76.5),
        arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.2),
    )

    ax_l.plot(0.0, 0.0, "o", color="#1D4ED8", ms=6.5, zorder=6)
    arc = Arc((0.0, 0.0), 34.0, 34.0, angle=0, theta1=35, theta2=145, color="#1D4ED8", lw=2.0)
    ax_l.add_patch(arc)
    th_end = math.radians(145)
    ax_l.annotate(
        "",
        xy=(17.0 * math.cos(th_end) - 1.5, 17.0 * math.sin(th_end) - 2.0),
        xytext=(17.0 * math.cos(th_end - 0.12), 17.0 * math.sin(th_end - 0.12)),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=2.0),
    )

    ax_l.plot(a_dist, 0.0, "s", color="#DC2626", ms=6.5, zorder=6)
    tri = np.array([[a_dist, -1.5], [a_dist - 4.8, -9.2], [a_dist + 4.8, -9.2]])
    ax_l.add_patch(Polygon(tri, closed=True, facecolor="none", edgecolor="#DC2626", lw=1.4, zorder=6))
    ax_l.plot([a_dist - 6.8, a_dist + 6.8], [-9.2, -9.2], color="#DC2626", lw=1.4, zorder=6)

    zoom_box = plt.Rectangle(
        (8.0, -15.0), 26.0, 32.0, fill=False, edgecolor="#2563EB", lw=1.25, ls="--"
    )
    ax_l.add_patch(zoom_box)

    ax_l.set_aspect("equal")
    ax_l.set_xlim(-34.0, 174.0)
    ax_l.set_ylim(-88.0, 84.0)
    ax_l.axis("off")

    # ---------------- 右：啮合区局部放大（纯几何无字版） ----------------
    ax_r.add_patch(
        Polygon(poly1, closed=True, facecolor="#EDF2F7", edgecolor="#475569", lw=1.15)
    )
    ax_r.add_patch(
        Polygon(poly2, closed=True, facecolor="#F8FAFC", edgecolor="#475569", lw=1.15)
    )
    ax_r.add_patch(
        Polygon(
            teeth1[idx1],
            closed=True,
            facecolor="#BFDBFE",
            edgecolor="#1D4ED8",
            lw=1.6,
            zorder=3,
        )
    )
    ax_r.add_patch(
        Polygon(
            teeth2[idx2],
            closed=True,
            facecolor="#DBEAFE",
            edgecolor="#1D4ED8",
            lw=1.6,
            zorder=3,
        )
    )

    th_grid = np.linspace(-0.85, 0.85, 300)
    ax_r.plot(
        rb1 * np.cos(th_grid),
        rb1 * np.sin(th_grid),
        ls="--",
        lw=1.45,
        color="#0F172A",
        zorder=4,
    )
    th_grid2 = np.linspace(math.pi - 0.35, math.pi + 0.35, 300)
    ax_r.plot(
        a_dist + rb2 * np.cos(th_grid2),
        rb2 * np.sin(th_grid2),
        ls="--",
        lw=1.35,
        color="#64748B",
        zorder=4,
    )

    # 补上两轮水平连心线 y = 0，一眼看出高亮承载齿对正好位于连心线节点处
    ax_r.plot([0.0, 34.5], [0.0, 0.0], ls=":", lw=1.0, color="#94A3B8", zorder=2)

    p_start = N1 - 3.5 * e_loa
    p_end = N1 + 25.5 * e_loa
    ax_r.plot(
        [p_start[0], p_end[0]],
        [p_start[1], p_end[1]],
        color="#2563EB",
        lw=1.85,
        ls="-.",
        zorder=5,
    )

    ax_r.plot([0.0, N1[0]], [0.0, N1[1]], color="#0F172A", lw=2.1, zorder=5)
    sq_len = 1.25
    p_sq1 = N1 - sq_len * n_vec
    p_sq2 = N1 - sq_len * n_vec + sq_len * e_loa
    p_sq3 = N1 + sq_len * e_loa
    ax_r.plot(
        [p_sq1[0], p_sq2[0], p_sq3[0]],
        [p_sq1[1], p_sq2[1], p_sq3[1]],
        color="#0F172A",
        lw=1.35,
        zorder=6,
    )

    ax_r.plot(0.0, 0.0, "o", color="#1D4ED8", ms=6.5, zorder=7)
    ax_r.plot(N1[0], N1[1], "o", color="#0F172A", ms=5.8, zorder=7)
    ax_r.plot(pt_c[0], pt_c[1], "o", color="#DC2626", ms=6.8, zorder=8)

    fn_tip = pt_c + 7.2 * e_loa
    ax_r.add_patch(
        FancyArrowPatch(
            posA=(float(pt_c[0]), float(pt_c[1])),
            posB=(float(fn_tip[0]), float(fn_tip[1])),
            arrowstyle="->,head_length=7.5,head_width=4.8",
            color="#DC2626",
            lw=2.4,
            zorder=8,
        )
    )

    ax_r.set_aspect("equal")
    ax_r.set_xlim(-2.5, 34.5)
    ax_r.set_ylim(-15.0, 18.0)
    ax_r.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def plot_torque_angle_clean(
    df_curve: pd.DataFrame, out_path: Path
) -> None:
    """图 2：转角—反力矩极简无字批注版（仅保留坐标轴刻度与特征点/辅助线，留足空白供手写批注）。"""
    theta_rad = df_curve["theta1_rad"].to_numpy(dtype=float)
    torque_nm = df_curve["reaction_abs_Nmm"].to_numpy(dtype=float) / 1000.0
    m_max = float(np.max(torque_nm))

    fit_mask = (torque_nm >= 0.05 * m_max) & (torque_nm <= 0.50 * m_max)
    k_theta, intercept_nm = np.polyfit(theta_rad[fit_mask], torque_nm[fit_mask], 1)
    theta_contact = float(-intercept_nm / k_theta)
    theta_10nm = float(np.interp(10.0, np.maximum.accumulate(torque_nm), theta_rad))

    th_x = theta_rad * 1e4
    thc_x = theta_contact * 1e4
    th10_x = theta_10nm * 1e4

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))
    fig.patch.set_facecolor("white")

    fit_th_x = th_x[fit_mask]
    ax1.axvspan(fit_th_x[0], fit_th_x[-1], color="#DBEAFE", alpha=0.38)
    ax1.plot(th_x, torque_nm, "-o", color="#1D4ED8", ms=3.5, lw=1.8)

    th_line_rad = np.linspace(theta_contact, 0.001, 200)
    ax1.plot(
        th_line_rad * 1e4,
        k_theta * th_line_rad + intercept_nm,
        "--",
        color="#D97706",
        lw=1.8,
    )

    ax1.plot(thc_x, 0.0, "D", color="#D97706", ms=6.2, zorder=7)
    ax1.plot(th10_x, 10.0, "o", color="#DC2626", ms=6.8, zorder=7)
    ax1.plot([0.0, th10_x], [10.0, 10.0], ls=":", color="#DC2626", lw=1.2)
    ax1.plot([th10_x, th10_x], [0.0, 10.0], ls=":", color="#DC2626", lw=1.2)

    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlabel("$\\theta_1\\ (\\times 10^{-4}\\ \\mathrm{rad})$", fontsize=10.5)
    ax1.set_ylabel("$M\\ (\\mathrm{N\\cdot m})$", fontsize=10.5)
    ax1.set_xlim(-0.2, 10.4)
    ax1.set_ylim(-2.0, 62.0)
    ax1.grid(True, alpha=0.22, ls=":")

    sub = th_x <= 3.3
    ax2.plot(th_x[sub], torque_nm[sub], "-o", color="#1D4ED8", ms=4.8, lw=1.9)

    th_zoom_rad = np.linspace(0.5e-4, 3.25e-4, 150)
    ax2.plot(
        th_zoom_rad * 1e4,
        k_theta * th_zoom_rad + intercept_nm,
        "--",
        color="#D97706",
        lw=1.8,
    )

    ax2.axhline(0.0, color="#64748B", lw=0.9)
    ax2.plot(thc_x, 0.0, "D", color="#D97706", ms=6.8, zorder=7)
    ax2.plot(th10_x, 10.0, "o", color="#DC2626", ms=7.2, zorder=7)

    ax2.plot([th10_x, th10_x], [0.0, 10.0], ls=":", color="#DC2626", lw=1.25)
    ax2.plot([0.0, th10_x], [10.0, 10.0], ls=":", color="#DC2626", lw=1.25)
    ax2.plot([thc_x, thc_x], [0.0, 4.8], ls=":", color="#D97706", lw=1.25)

    ax2.annotate(
        "",
        xy=(th10_x, 4.2),
        xytext=(thc_x, 4.2),
        arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=1.5),
    )

    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlabel("$\\theta_1\\ (\\times 10^{-4}\\ \\mathrm{rad})$", fontsize=10.5)
    ax2.set_ylabel("$M\\ (\\mathrm{N\\cdot m})$", fontsize=10.5)
    ax2.set_xlim(-0.08, 3.3)
    ax2.set_ylim(-2.5, 15.5)
    ax2.grid(True, alpha=0.22, ls=":")

    fig.tight_layout(w_pad=2.5)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def main() -> None:
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_healthy = pd.read_csv(HEALTHY_CSV)
    row_p43 = df_healthy.iloc[43]
    df_curve = pd.read_csv(RAW_CURVE_CSV)

    out_geom = OUT_DIR / "单相位示例_P043_啮合几何与约束示意.png"
    out_curve = OUT_DIR / "单相位示例_P043_转角反力矩与参数提取.png"

    plot_meshing_geometry_clean(row_p43, out_geom)
    plot_torque_angle_clean(df_curve, out_curve)

    print("saved:", out_geom)
    print("saved:", out_curve)


if __name__ == "__main__":
    main()
