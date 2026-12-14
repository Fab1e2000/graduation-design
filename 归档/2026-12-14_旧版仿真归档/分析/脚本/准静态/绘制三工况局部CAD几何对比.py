# -*- coding: utf-8 -*-
"""
绘制第一级大齿轮（95 齿）第 15 号目标齿局部区域的三种工况 CAD 实体几何对比图（极简无字版）：
- 左：健康（标准渐开线 14/15/16 号齿）
- 中：齿根裂纹（15 号齿受拉侧齿根 45°、50% 齿根弦厚、宽 0.20 mm、底圆角 R0.05 mm 贯穿直槽）
- 右：单齿缺失（15 号齿整颗切除，14 与 16 号齿根圆弧平滑过渡 + 原齿廓虚线参考）

几何定义直接调用《源码/准静态TVMS裂纹/裂纹几何函数.py》与《源码/准静态TVMS缺齿/构建缺齿准静态齿轮几何.py》的真实建模参数。
输出：分析/结果/准静态/正式/三工况局部CAD几何对比_15号齿.png
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.path import Path as MplPath
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "源码" / "准静态TVMS裂纹"))
import 裂纹几何函数 as crack_mod  # noqa: E402

OUT_PATH = (
    PROJECT_ROOT
    / "分析"
    / "结果"
    / "准静态"
    / "正式"
    / "三工况局部CAD几何对比_15号齿.png"
)


def segment_intersection(
    a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray
) -> tuple[bool, float, float, np.ndarray]:
    """求两条二维线段 a1->a2 与 b1->b2 的精确交点。"""
    r = a2 - a1
    s = b2 - b1
    rxs = float(r[0] * s[1] - r[1] * s[0])
    if abs(rxs) < 1e-12:
        return False, 0.0, 0.0, np.zeros(2)
    qp = b1 - a1
    t = float(qp[0] * s[1] - qp[1] * s[0]) / rxs
    u = float(qp[0] * r[1] - qp[1] * r[0]) / rxs
    if -1e-8 <= t <= 1.0 + 1e-8 and -1e-8 <= u <= 1.0 + 1e-8:
        return True, t, u, a1 + t * r
    return False, 0.0, 0.0, np.zeros(2)


def boolean_cut_slot(gear_poly: np.ndarray, slot_poly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    精确计算闭合齿轮多边形 gear_poly 减去开口槽多边形 slot_poly 的二维布尔差集（等价于 Abaqus part.Cut）。
    返回 (cut_gear_poly, slot_interior_polyline)。
    """
    gear_path = MplPath(gear_poly)
    n_slot = len(slot_poly)
    inside = gear_path.contains_points(slot_poly)

    # 找到 slot_poly 全部边与 gear_poly 边界的两个交点
    hits: list[tuple[int, float, int, float, np.ndarray]] = []
    for si in range(n_slot):
        sb1 = slot_poly[si]
        sb2 = slot_poly[(si + 1) % n_slot]
        for gi in range(len(gear_poly) - 1):
            ga1 = gear_poly[gi]
            ga2 = gear_poly[gi + 1]
            ok, tg, ts, pint = segment_intersection(ga1, ga2, sb1, sb2)
            if ok:
                hits.append((gi, tg, si, ts, pint))

    if len(hits) < 2:
        raise RuntimeError(f"裂纹槽与齿轮边界交点数不足: {len(hits)}")

    # 按齿轮外轮廓顺序排序两个交点 h1 -> h2
    hits.sort(key=lambda x: (x[0], x[1]))
    h1 = hits[0]
    h2 = hits[-1]
    gi1, _, si1, _, p_int1 = h1
    gi2, _, si2, _, p_int2 = h2

    # 在 slot_poly 上构造从 p_int1 经过齿轮内部顶点到达 p_int2 的路径
    # 尝试正向与反向两条链，选全部中间顶点均在 gear 内部（inside == True）的那一条
    fwd_pts: list[np.ndarray] = [p_int1]
    k = (si1 + 1) % n_slot
    fwd_ok = True
    for _ in range(n_slot):
        if k == (si2 + 1) % n_slot:
            break
        if not inside[k]:
            fwd_ok = False
        fwd_pts.append(slot_poly[k])
        if k == si2:
            break
        k = (k + 1) % n_slot
    fwd_pts.append(p_int2)

    bwd_pts: list[np.ndarray] = [p_int1]
    k = si1
    bwd_ok = True
    for _ in range(n_slot):
        if not inside[k]:
            bwd_ok = False
        bwd_pts.append(slot_poly[k])
        if k == (si2 + 1) % n_slot:
            break
        k = (k - 1) % n_slot
    bwd_pts.append(p_int2)

    slot_chain = np.asarray(fwd_pts if (fwd_ok and len(fwd_pts) > 2) else bwd_pts, dtype=float)
    cut_gear = np.vstack([gear_poly[: gi1 + 1], slot_chain, gear_poly[gi2 + 1 :]])
    return cut_gear, slot_chain


def build_gear95_local_contours(
    z: int = 95,
    m: float = 1.5,
    alpha_deg: float = 20.0,
    target_idx: int = 15,
    center_x: float = 93.0,
    n_flank: int = 90,
    n_arc: int = 40,
) -> dict[str, np.ndarray]:
    """严格按 Abaqus 建模脚本构造大齿轮第 14~16 号齿的三套精确 CAD 轮廓。"""
    alpha = math.radians(alpha_deg)
    r = 0.5 * m * z
    rb = r * math.cos(alpha)
    ra = r + m
    rf = r - 1.25 * m
    step = 2.0 * math.pi / z
    angle_offset = math.pi - target_idx * step

    inv_a = math.tan(alpha) - alpha
    psi_b = math.pi / (2.0 * z) + inv_a

    def inv_theta(rk: float) -> float:
        ak = math.acos(min(1.0, rb / rk))
        return psi_b - (math.tan(ak) - ak)

    r_start = max(rb, rf + 0.05)
    th_start = inv_theta(r_start)
    th_root = min(th_start + 0.08 * step, 0.40 * step)
    th_tip = inv_theta(ra)

    def local_polar(rad: float, ang: float) -> tuple[float, float]:
        return (rad * math.cos(ang), rad * math.sin(ang))

    def single_tooth_pts(idx: int) -> list[tuple[float, float]]:
        a0 = idx * step + angle_offset
        pts: list[tuple[float, float]] = [local_polar(rf, a0 - th_root)]
        for k in range(n_flank + 1):
            rk = r_start + (ra - r_start) * k / float(n_flank)
            pts.append(local_polar(rk, a0 - inv_theta(rk)))
        for k in range(1, n_arc):
            th = (a0 - th_tip) + (2.0 * th_tip) * k / float(n_arc)
            pts.append(local_polar(ra, th))
        for k in range(n_flank, -1, -1):
            rk = r_start + (ra - r_start) * k / float(n_flank)
            pts.append(local_polar(rk, a0 + inv_theta(rk)))
        pts.append(local_polar(rf, a0 + th_root))
        return pts

    tooth_indices = [13, 14, 15, 16, 17]

    def assemble_sector(skip_target: bool = False) -> list[tuple[float, float]]:
        active = [i for i in tooth_indices if not (skip_target and i == target_idx)]
        pts: list[tuple[float, float]] = []
        for pos, tid in enumerate(active):
            t_pts = single_tooth_pts(tid)
            pts.extend(t_pts)
            if pos < len(active) - 1:
                next_tid = active[pos + 1]
                ang_cur = tid * step + angle_offset + th_root
                ang_nxt = next_tid * step + angle_offset - th_root
                n_seg = n_arc * (3 if (skip_target and tid == 14) else 1)
                for k in range(1, n_seg):
                    th = ang_cur + (ang_nxt - ang_cur) * k / float(n_seg)
                    pts.append(local_polar(rf, th))
        ang_end = active[-1] * step + angle_offset + th_root
        ang_beg = active[0] * step + angle_offset - th_root
        r_inner = rf - 12.0
        pts.append(local_polar(r_inner, ang_end))
        pts.append(local_polar(r_inner, ang_beg))
        pts.append(pts[0])
        return pts

    healthy_local = np.asarray(assemble_sector(skip_target=False), dtype=float)
    missing_local = np.asarray(assemble_sector(skip_target=True), dtype=float)
    t15_pts = np.asarray(single_tooth_pts(target_idx), dtype=float)

    ang_14_rr = 14 * step + angle_offset + th_root
    ang_16_lr = 16 * step + angle_offset - th_root
    arc_ths = np.linspace(ang_14_rr, ang_16_lr, 90)
    missing_arc_local = np.column_stack([rf * np.cos(arc_ths), rf * np.sin(arc_ths)])

    slot_res = crack_mod.crack_slot_geometry(Z=z, angle_offset=angle_offset)
    slot_poly = np.asarray(slot_res["polygon"], dtype=float)
    crack_local, slot_wall_local = boolean_cut_slot(healthy_local, slot_poly)

    shift = np.array([center_x, 0.0])
    return {
        "healthy": healthy_local + shift,
        "crack": crack_local + shift,
        "missing": missing_local + shift,
        "t15": t15_pts + shift,
        "slot_wall": slot_wall_local + shift,
        "missing_arc": missing_arc_local + shift,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    geoms = build_gear95_local_contours()

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 4.0))
    fig.patch.set_facecolor("white")

    xlim = (19.6, 26.8)
    ylim = (-6.5, 6.5)
    t15 = geoms["t15"]

    configs = [
        ("healthy", geoms["healthy"]),
        ("crack", geoms["crack"]),
        ("missing", geoms["missing"]),
    ]

    for ax, (kind, poly) in zip(axes, configs):
        bg = FancyBboxPatch(
            (xlim[0] + 0.06, ylim[0] + 0.06),
            (xlim[1] - xlim[0]) - 0.12,
            (ylim[1] - ylim[0]) - 0.12,
            boxstyle="round,pad=0.0,rounding_size=0.30",
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            lw=1.0,
            zorder=0,
        )
        ax.add_patch(bg)

        ax.add_patch(
            Polygon(
                poly,
                closed=True,
                facecolor="#E2E8F0",
                edgecolor="#334155",
                lw=1.35,
                zorder=2,
            )
        )

        # 15 号目标齿对称中心细点线 (y = 0)
        ax.plot(
            [xlim[0] + 0.25, xlim[1] - 0.25],
            [0.0, 0.0],
            ls=":",
            lw=0.85,
            color="#94A3B8",
            zorder=1,
        )

        if kind == "healthy":
            ax.plot(t15[:, 0], t15[:, 1], color="#1D4ED8", lw=1.6, zorder=4)
        elif kind == "crack":
            sw = geoms["slot_wall"]
            ax.plot(sw[:, 0], sw[:, 1], color="#DC2626", lw=1.7, zorder=5)
        elif kind == "missing":
            ax.plot(
                t15[:, 0],
                t15[:, 1],
                ls="--",
                lw=1.15,
                color="#94A3B8",
                zorder=3,
            )
            ma = geoms["missing_arc"]
            ax.plot(ma[:, 0], ma[:, 1], color="#DC2626", lw=1.8, zorder=5)

        ax.set_aspect("equal")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.axis("off")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02, wspace=0.05)
    fig.savefig(OUT_PATH, dpi=240, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print("saved:", OUT_PATH)


if __name__ == "__main__":
    main()
