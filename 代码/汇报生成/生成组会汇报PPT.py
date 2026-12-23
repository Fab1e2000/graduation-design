# -*- coding: utf-8 -*-
"""
生成 2026-12-16 组会汇报正式 PPTX（7 页 5 分钟自包含清晰版，面向无前置上下文的听众）。

结构：
  1/7 封面（保留用户精简后的左对齐深蓝封面版式）
  2/7 第一阶段建模：有限元静力学提取啮合刚度、传递误差与脱啮间隙（含完整中文标注原理图）
  3/7 第一阶段结果：三种工况的时变啮合刚度、静态传递误差与几何脱啮间隙（无内部调试黑话）
  4/7 第二阶段建模：六自由度弯扭耦合集中参数动力学模型（含完整中文标注模型图与特征频率基准）
  5/7 第二阶段结果（一）：从动轮时域振动加速度与齿面脱啮—撞击过程
  6/7 第二阶段结果（二）：频谱调制边频带与高频带通包络解调
  7/7 第二阶段结果（三）：短时傅里叶（STFT）时频谱与双频带瞬时幅值演化

输出：
  数据/成果/汇报/2026-12-16_两阶段齿轮故障仿真进展_组会汇报.pptx

用法：
  .venv/bin/python 代码/汇报生成/生成组会汇报PPT.py
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Polygon
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

# 路径配置
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
ARCHIVE_S1 = PROJECT_ROOT / "归档" / "2026-12-14_旧版仿真归档" / "分析" / "结果" / "准静态" / "正式"
ARCHIVE_OLD_DATA = PROJECT_ROOT / "归档" / "2026-12-14_旧版仿真归档" / "数据"
NEW_S1_DATA = PROJECT_ROOT / "数据" / "准静态2D_正式"
LPM_NPZ_PATH = PROJECT_ROOT / "数据" / "集中参数_正式" / "LPM_三工况内部动力学量_30Hz_10Nm.npz"
S2_FIG_DIR = PROJECT_ROOT / "数据" / "成果" / "第二阶段LPM正式"
OUT_DIR = PROJECT_ROOT / "数据" / "成果" / "汇报"
OUT_PPTX = OUT_DIR / "2026-12-16_两阶段齿轮故障仿真进展_组会汇报.pptx"

TOTAL_PAGES = 7

# 模板配色体系
C_NAVY = RGBColor(0x1F, 0x3B, 0x73)      # 主深蓝
C_BLUE = RGBColor(0x2E, 0x75, 0xB6)      # 强调亮蓝
C_RED = RGBColor(0xC0, 0x00, 0x00)       # 学术警示红
C_ICE = RGBColor(0xEA, 0xF1, 0xFB)       # 浅冰蓝底
C_STEEL = RGBColor(0x9D, 0xB3, 0xD6)     # 灰蓝边框/页眉细线
C_BORDER = RGBColor(0xC9, 0xCE, 0xD6)    # 浅灰描边
C_TEXT = RGBColor(0x22, 0x22, 0x22)      # 正文深炭灰
C_MUTED = RGBColor(0x6B, 0x72, 0x80)     # 页码/角注灰
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_GOLD = RGBColor(0xF5, 0xD0, 0x61)      # 深蓝底上金色高亮字

FONT_CN = "微软雅黑"
FONT_EN = "Arial"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.500)


def setup_mpl_cn() -> None:
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC", "Hiragino Sans GB", "STHeiti",
        "Microsoft YaHei", "SimHei", "Arial Unicode MS",
    ]
    plt.rcParams["axes.unicode_minus"] = False


# -------------------- 底层排版工具 --------------------

def set_run_font(
    run,
    size_pt: float,
    color: RGBColor = C_TEXT,
    bold: bool = False,
    italic: bool = False,
    font_en: str = FONT_EN,
    font_cn: str = FONT_CN,
) -> None:
    run.font.size = Pt(size_pt)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = font_en
    rPr = run._r.get_or_add_rPr()
    for tag, face in (("a:latin", font_en), ("a:ea", font_cn), ("a:cs", font_cn)):
        el = rPr.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            rPr.append(el)
        el.set("typeface", face)


def set_centered_multiline(
    shape,
    lines: list[str],
    size_pt: float,
    color: RGBColor,
    bold: bool = True,
    line_spacing: float = 1.12,
) -> None:
    tf = shape.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = line_spacing
        p.space_after = Pt(0.0)
        r = p.add_run()
        r.text = line
        set_run_font(r, size_pt=size_pt, color=color, bold=bold)


def add_rich_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    paragraphs: list[list[Tuple[str, float, RGBColor, bool]]],
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.20,
    space_after_pt: float = 4.0,
    margin_lr: float = 0.04,
    margin_tb: float = 0.03,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)

    for p_idx, spans in enumerate(paragraphs):
        p = tf.paragraphs[0] if p_idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after_pt if p_idx < len(paragraphs) - 1 else 0.0)
        for text, size_pt, color, bold in spans:
            r = p.add_run()
            r.text = text
            set_run_font(r, size_pt=size_pt, color=color, bold=bold)
    return tb


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill: RGBColor | None = None,
    border: RGBColor | None = None,
    border_pt: float = 1.0,
    shape_type=MSO_SHAPE.RECTANGLE,
    radius: float | None = None,
):
    sh = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if fill is not None:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    else:
        sh.fill.background()
    if border is not None:
        sh.line.color.rgb = border
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    if radius is not None and shape_type == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    sh.shadow.inherit = False
    sp = sh._element
    style = sp.find(qn("p:style"))
    if style is not None:
        eff_ref = style.find(qn("a:effectRef"))
        if eff_ref is not None:
            eff_ref.set("idx", "0")
    return sh


def add_card_with_header(
    slide,
    left: float,
    top: float,
    width: float,
    header_h: float,
    body_h: float,
    header_text: str,
    body_paragraphs: list[list[Tuple[str, float, RGBColor, bool]]],
    header_fill: RGBColor = C_NAVY,
    body_fill: RGBColor = C_ICE,
    border: RGBColor = C_STEEL,
    header_pt: float = 13.0,
    line_spacing: float = 1.18,
    space_after_pt: float = 3.5,
):
    hdr = add_rect(slide, left, top, width, header_h, fill=header_fill, border=header_fill, border_pt=0.75)
    tf = hdr.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.14)
    tf.margin_right = Inches(0.10)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = header_text
    set_run_font(r, size_pt=header_pt, color=C_WHITE, bold=True)

    body = add_rect(slide, left, top + header_h, width, body_h, fill=body_fill, border=border, border_pt=0.9)
    btf = body.text_frame
    btf.word_wrap = True
    btf.vertical_anchor = MSO_ANCHOR.MIDDLE
    btf.margin_left = Inches(0.13)
    btf.margin_right = Inches(0.11)
    btf.margin_top = Inches(0.05)
    btf.margin_bottom = Inches(0.05)
    for idx, spans in enumerate(body_paragraphs):
        bp = btf.paragraphs[0] if idx == 0 else btf.add_paragraph()
        bp.alignment = PP_ALIGN.LEFT
        bp.line_spacing = line_spacing
        bp.space_after = Pt(space_after_pt if idx < len(body_paragraphs) - 1 else 0.0)
        for text, sz, clr, bld in spans:
            br = bp.add_run()
            br.text = text
            set_run_font(br, size_pt=sz, color=clr, bold=bld)
    return hdr, body


def add_bottom_banner(
    slide,
    spans: list[Tuple[str, float, RGBColor, bool]],
    top: float = 6.40,
    height: float = 0.52,
    left: float = 0.55,
    width: float = 12.23,
    fill: RGBColor = C_NAVY,
):
    sh = add_rect(slide, left, top, width, height, fill=fill)
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.16)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    for text, sz, clr, bld in spans:
        r = p.add_run()
        r.text = text
        set_run_font(r, size_pt=sz, color=clr, bold=bld)
    return sh


def add_picture_fit(
    slide,
    img_path: Path,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
    draw_frame: bool = False,
    frame_fill: RGBColor = C_WHITE,
    frame_border: RGBColor = C_BORDER,
    pad: float = 0.04,
):
    if not img_path.is_file():
        raise FileNotFoundError(f"配图不存在: {img_path}")
    if draw_frame:
        add_rect(slide, left, top, max_w, max_h, fill=frame_fill, border=frame_border, border_pt=0.8)
    inner_w = max_w - 2 * pad
    inner_h = max_h - 2 * pad
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / float(ih)
    if inner_w / inner_h > ratio:
        h = inner_h
        w = h * ratio
    else:
        w = inner_w
        h = w / ratio
    x = left + (max_w - w) * 0.5
    y = top + (max_h - h) * 0.5
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_slide_chrome(slide, title: str, page_num: int, total_pages: int = TOTAL_PAGES, footnote: str = "") -> None:
    add_rich_textbox(
        slide,
        left=0.55,
        top=0.22,
        width=12.20,
        height=0.62,
        paragraphs=[[(title, 23.5, C_NAVY, True)]],
        valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    add_rect(slide, 0.55, 0.88, 8.58, 0.055, fill=C_NAVY)
    add_rect(slide, 9.13, 0.90, 3.65, 0.025, fill=C_STEEL)

    if footnote:
        add_rich_textbox(
            slide,
            left=0.55,
            top=7.06,
            width=11.15,
            height=0.30,
            paragraphs=[[(footnote, 9.3, C_MUTED, False)]],
            valign=MSO_ANCHOR.MIDDLE,
            margin_lr=0.0,
            margin_tb=0.0,
        )

    add_rich_textbox(
        slide,
        left=11.80,
        top=7.06,
        width=0.98,
        height=0.30,
        paragraphs=[[(f"{page_num} / {total_pages}", 10.5, C_MUTED, False)]],
        align=PP_ALIGN.RIGHT,
        valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.0,
        margin_tb=0.0,
    )


def render_formula_png(tex: str, out_path: Path, fontsize: float = 22.0, color: str = "#1F3B73") -> Path:
    plt.rcParams["mathtext.fontset"] = "stixsans"
    fig = plt.figure(figsize=(8.0, 0.85), dpi=360)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.5, 0.5, tex, fontsize=fontsize, color=color, ha="center", va="center")
    fig.savefig(out_path, dpi=360, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out_path


# -------------------- 几何与带完整中文标注的原理图生成 --------------------

def _build_gear_poly(
    z: int,
    m: float = 1.5,
    alpha_deg: float = 20.0,
    angle_offset: float = 0.0,
    center: tuple[float, float] = (0.0, 0.0),
    n_flank: int = 40,
    n_arc: int = 12,
) -> tuple[np.ndarray, list[np.ndarray], dict[str, float]]:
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
        tooth_pts: list[tuple[float, float]] = [polar(rf, a0 - th_root)]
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
    return np.asarray(full_pts, dtype=float), tooth_polys, {"r": r, "rb": rb, "ra": ra, "rf": rf}


def render_stage1_geom_annotated(out_path: Path) -> Path:
    """绘制带完整中文标注的第 2 页上图：单角度静力加载约束与啮合传力几何。"""
    setup_mpl_cn()
    df_h = pd.read_csv(ARCHIVE_OLD_DATA / "准静态" / "TVMS_S1_健康_10Nm_0.20mm.csv")
    phase_rad = math.radians(float(df_h.iloc[43]["phase_deg"]))

    z1, z2, m, alpha_deg = 29, 95, 1.5, 20.0
    a_dist, bore_r = 93.0, 12.7
    offset1 = phase_rad
    offset2 = math.pi + math.pi / z2 - (z1 / z2) * phase_rad

    poly1, teeth1, info1 = _build_gear_poly(z1, m, alpha_deg, offset1, (0.0, 0.0))
    poly2, teeth2, info2 = _build_gear_poly(z2, m, alpha_deg, offset2, (a_dist, 0.0))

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

    # 定位当前单齿接触齿对
    rf_start = 42 + 11
    rf_end = rf_start + 42
    best_score, idx1, idx2, pt_c = 1e9, 0, 0, np.array([21.75, 0.0])
    for i, p1 in enumerate(teeth1):
        c1 = p1.mean(axis=0)
        if not (14.0 <= c1[0] <= 26.0 and -12.0 <= c1[1] <= 12.0):
            continue
        f1 = p1[rf_start + 2 : rf_end - 1]
        for j, p2 in enumerate(teeth2):
            c2 = p2.mean(axis=0)
            if not (18.0 <= c2[0] <= 30.0 and -12.0 <= c2[1] <= 12.0) or c2[1] <= c1[1]:
                continue
            f2 = p2[rf_start + 2 : rf_end - 1]
            diff = f1[:, None, :] - f2[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            k_flat = int(np.argmin(d2))
            i1, i2 = divmod(k_flat, len(f2))
            pt = 0.5 * (f1[i1] + f2[i2])
            rel = pt - N1
            s_along = float(np.dot(rel, e_loa))
            if not (s_min + 0.25 <= s_along <= s_max - 0.25):
                continue
            perp_err = abs(float(rel[0] * e_loa[1] - rel[1] * e_loa[0]))
            sc = math.sqrt(float(d2.flat[k_flat])) + 0.5 * perp_err
            if sc < best_score:
                best_score, idx1, idx2, pt_c = sc, i, j, pt

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.25), dpi=220, gridspec_kw={"width_ratios": [1.14, 1.0]})
    fig.patch.set_facecolor("white")

    # 左图：整体几何与边界条件标注
    ax_l.add_patch(Polygon(poly1, closed=True, facecolor="#EDF2F7", edgecolor="#334155", lw=0.85))
    ax_l.add_patch(Polygon(poly2, closed=True, facecolor="#F8FAFC", edgecolor="#334155", lw=0.85))
    ax_l.add_patch(Circle((0.0, 0.0), bore_r, facecolor="white", edgecolor="#475569", lw=1.0))
    ax_l.add_patch(Circle((a_dist, 0.0), bore_r, facecolor="white", edgecolor="#475569", lw=1.0))
    ax_l.plot([0.0, a_dist], [0.0, 0.0], ls=":", lw=0.9, color="#94A3B8")
    ax_l.plot([0.0, 0.0], [0.0, -84.0], ls="--", lw=0.85, color="#94A3B8")
    ax_l.plot([a_dist, a_dist], [0.0, -84.0], ls="--", lw=0.85, color="#94A3B8")
    ax_l.annotate("", xy=(a_dist, -81.0), xytext=(0.0, -81.0), arrowprops=dict(arrowstyle="<->", color="#334155", lw=1.3))
    ax_l.text(0.5 * a_dist, -89.5, "中心距 a = 93.0 mm", fontsize=11.0, fontweight="bold", color="#1E293B", ha="center", va="top")

    ax_l.plot(0.0, 0.0, "o", color="#1D4ED8", ms=6.5, zorder=6)
    ax_l.add_patch(Arc((0.0, 0.0), 34.0, 34.0, angle=0, theta1=35, theta2=145, color="#1D4ED8", lw=2.1))
    th_end = math.radians(145)
    ax_l.annotate(
        "",
        xy=(17.0 * math.cos(th_end) - 1.5, 17.0 * math.sin(th_end) - 2.0),
        xytext=(17.0 * math.cos(th_end - 0.12), 17.0 * math.sin(th_end - 0.12)),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=2.1),
    )
    ax_l.text(
        -2.0, 35.0, "主动小齿轮 (29 齿)\n缓慢转过微转角 $\\theta_1$ (0→0.001 rad)",
        fontsize=10.8, fontweight="bold", color="#1D4ED8", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#93C5FD", lw=0.9),
    )

    ax_l.plot(a_dist, 0.0, "s", color="#DC2626", ms=6.5, zorder=6)
    tri = np.array([[a_dist, -1.5], [a_dist - 4.8, -9.2], [a_dist + 4.8, -9.2]])
    ax_l.add_patch(Polygon(tri, closed=True, facecolor="none", edgecolor="#DC2626", lw=1.5, zorder=6))
    ax_l.plot([a_dist - 6.8, a_dist + 6.8], [-9.2, -9.2], color="#DC2626", lw=1.5, zorder=6)
    ax_l.text(
        a_dist, -23.0, "从动大齿轮 (95 齿)\n轴心完全固定，测支反力矩 M",
        fontsize=10.8, fontweight="bold", color="#B91C1C", ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#FCA5A5", lw=0.9),
    )

    zoom_box = plt.Rectangle((8.0, -15.0), 26.0, 32.0, fill=False, edgecolor="#2563EB", lw=1.3, ls="--")
    ax_l.add_patch(zoom_box)
    ax_l.text(21.0, -23.5, "右图放大区", fontsize=10.0, fontweight="bold", color="#2563EB", ha="center")

    ax_l.set_aspect("equal")
    ax_l.set_xlim(-48.0, 174.0)
    ax_l.set_ylim(-96.0, 86.0)
    ax_l.axis("off")

    # 右图：啮合区局部放大与传力标注
    ax_r.set_facecolor("#F8FAFC")
    ax_r.add_patch(Polygon(poly1, closed=True, facecolor="#EDF2F7", edgecolor="#475569", lw=1.1))
    ax_r.add_patch(Polygon(poly2, closed=True, facecolor="white", edgecolor="#475569", lw=1.1))
    ax_r.add_patch(Polygon(teeth1[idx1], closed=True, facecolor="#BFDBFE", edgecolor="#1D4ED8", lw=1.6, zorder=3))
    ax_r.add_patch(Polygon(teeth2[idx2], closed=True, facecolor="#DBEAFE", edgecolor="#1D4ED8", lw=1.6, zorder=3))

    th_grid = np.linspace(-0.85, 0.85, 240)
    ax_r.plot(rb1 * np.cos(th_grid), rb1 * np.sin(th_grid), ls="--", lw=1.4, color="#0F172A", zorder=4)
    th_grid2 = np.linspace(math.pi - 0.35, math.pi + 0.35, 240)
    ax_r.plot(a_dist + rb2 * np.cos(th_grid2), rb2 * np.sin(th_grid2), ls="--", lw=1.3, color="#64748B", zorder=4)
    ax_r.plot([0.0, 35.5], [0.0, 0.0], ls=":", lw=1.0, color="#94A3B8", zorder=2)

    p_start = N1 - 3.5 * e_loa
    p_end = N1 + 25.0 * e_loa
    ax_r.plot([p_start[0], p_end[0]], [p_start[1], p_end[1]], color="#2563EB", lw=1.85, ls="-.", zorder=5)
    ax_r.plot([0.0, N1[0]], [0.0, N1[1]], color="#0F172A", lw=2.0, zorder=5)

    sq_len = 1.25
    p_sq1 = N1 - sq_len * n_vec
    p_sq2 = N1 - sq_len * n_vec + sq_len * e_loa
    p_sq3 = N1 + sq_len * e_loa
    ax_r.plot([p_sq1[0], p_sq2[0], p_sq3[0]], [p_sq1[1], p_sq2[1], p_sq3[1]], color="#0F172A", lw=1.3, zorder=6)

    ax_r.plot(0.0, 0.0, "o", color="#1D4ED8", ms=6.0, zorder=7)
    ax_r.plot(N1[0], N1[1], "o", color="#0F172A", ms=5.5, zorder=7)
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

    ax_r.text(
        8.5, -5.8, "小轮基圆半径 $r_{b1}$\n(垂直于啮合线)",
        fontsize=10.0, fontweight="bold", color="#0F172A", ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#CBD5E1", lw=0.8, alpha=0.94),
        zorder=10,
    )
    ax_r.annotate(
        "理论啮合线\n(两基圆内公切线)",
        xy=(float((N1 + 19.5 * e_loa)[0]), float((N1 + 19.5 * e_loa)[1])),
        xytext=(6.5, 13.5),
        fontsize=10.2, fontweight="bold", color="#1D4ED8",
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#93C5FD", lw=0.85, alpha=0.95),
        zorder=10,
    )
    ax_r.text(
        float(fn_tip[0]) + 1.2, float(fn_tip[1]) + 0.6,
        "齿面法向力 Fn\n(M = Fn · $r_{b1}$)",
        fontsize=10.2, fontweight="bold", color="#DC2626", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FEF2F2", ec="#FCA5A5", lw=0.85, alpha=0.95),
        zorder=10,
    )
    ax_r.annotate(
        "当前接触承载齿对",
        xy=(23.6, 1.0), xytext=(28.5, -10.5),
        fontsize=10.0, fontweight="bold", color="#1E40AF", ha="center",
        arrowprops=dict(arrowstyle="->", color="#1E40AF", lw=1.15),
        bbox=dict(boxstyle="round,pad=0.20", fc="#EFF6FF", ec="#93C5FD", lw=0.85, alpha=0.95),
        zorder=10,
    )

    ax_r.set_aspect("equal")
    ax_r.set_xlim(-2.5, 36.8)
    ax_r.set_ylim(-15.0, 18.2)
    ax_r.axis("off")

    fig.tight_layout(pad=0.5)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def render_stage1_curve_annotated(out_path: Path) -> Path:
    """绘制带完整中文标注的第 2 页下图：单角度 M–θ1 曲线如何同时提取脱啮间隙、传递误差与啮合刚度。"""
    setup_mpl_cn()
    df_curve = pd.read_csv(
        ARCHIVE_OLD_DATA / "准静态裂纹" / "逐相位结果" / "TVMS_S1_Crack_T15_020mm_P052_曲线.csv"
    )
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.05), dpi=220)
    fig.patch.set_facecolor("white")

    # 左图：完整加载曲线
    fit_th_x = th_x[fit_mask]
    ax1.axvspan(fit_th_x[0], fit_th_x[-1], color="#DBEAFE", alpha=0.40, label="常用负载查表区 (5～25 N·m)")
    ax1.plot(th_x, torque_nm, "-o", color="#1D4ED8", ms=3.3, lw=1.8, label="有限元实测 $M$–$\\theta_1$ 曲线")
    th_line_rad = np.linspace(theta_contact, 0.001, 160)
    ax1.plot(th_line_rad * 1e4, k_theta * th_line_rad + intercept_nm, "--", color="#D97706", lw=1.7, label="切线斜率参考线")
    ax1.plot(thc_x, 0.0, "D", color="#D97706", ms=6.2, zorder=7)
    ax1.plot(th10_x, 10.0, "o", color="#DC2626", ms=6.8, zorder=7)
    ax1.plot([0.0, th10_x], [10.0, 10.0], ls=":", color="#DC2626", lw=1.2)
    ax1.plot([th10_x, th10_x], [0.0, 10.0], ls=":", color="#DC2626", lw=1.2)
    ax1.annotate(
        "10 N·m 标定工况点", xy=(th10_x, 10.0), xytext=(4.2, 11.5),
        fontsize=10.2, fontweight="bold", color="#DC2626",
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) 完整加载曲线（保存原始曲线以支持多负载查表）", fontsize=11.3, fontweight="bold", color="#1F3B73")
    ax1.set_xlabel("主动小轮施加微转角 $\\theta_1\\ (\\times 10^{-4}\\ \\mathrm{rad})$", fontsize=10.5)
    ax1.set_ylabel("从动大轮支反力矩 $M\\ (\\mathrm{N\\cdot m})$", fontsize=10.5)
    ax1.set_xlim(-0.2, 10.4)
    ax1.set_ylim(-2.5, 62.0)
    ax1.grid(True, alpha=0.22, ls=":")
    ax1.legend(loc="upper left", fontsize=9.2, frameon=True)

    # 右图：接触起始区放大，直观定义三项物理输出
    sub = th_x <= 3.3
    ax2.plot(th_x[sub], torque_nm[sub], "-o", color="#1D4ED8", ms=4.6, lw=1.9)
    th_zoom_rad = np.linspace(0.55e-4, 3.25e-4, 150)
    ax2.plot(th_zoom_rad * 1e4, k_theta * th_zoom_rad + intercept_nm, "--", color="#D97706", lw=1.8)
    ax2.axhline(0.0, color="#64748B", lw=0.9)
    ax2.plot(thc_x, 0.0, "D", color="#D97706", ms=7.0, zorder=8)
    ax2.plot(th10_x, 10.0, "o", color="#DC2626", ms=7.2, zorder=8)
    ax2.plot([th10_x, th10_x], [0.0, 10.0], ls=":", color="#DC2626", lw=1.25)
    ax2.plot([0.0, th10_x], [10.0, 10.0], ls=":", color="#DC2626", lw=1.25)
    ax2.plot([thc_x, thc_x], [0.0, 5.2], ls=":", color="#D97706", lw=1.25)

    # ① 几何脱啮间隙
    ax2.annotate("", xy=(thc_x, -1.3), xytext=(0.0, -1.3), arrowprops=dict(arrowstyle="<->", color="#D97706", lw=1.6))
    ax2.text(
        0.5 * thc_x + 0.18, -1.65,
        "① 几何脱啮间隙\n(未接触，M = 0)",
        fontsize=9.6, fontweight="bold", color="#B45309", ha="center", va="top",
    )

    # ② 受载弹性变形角 -> STE
    ax2.annotate("", xy=(th10_x, 4.3), xytext=(thc_x, 4.3), arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=1.6))
    ax2.text(
        0.5 * (thc_x + th10_x), 4.75,
        "② 受载弹性变形角\n(折算静态传递误差 STE)",
        fontsize=9.8, fontweight="bold", color="#0F172A", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.8, alpha=0.95),
    )

    # ③ 接触后斜率 -> TVMS
    ax2.annotate(
        "③ 接触后曲线斜率\n→ 时变啮合刚度 TVMS",
        xy=(2.75, float(k_theta * 2.75e-4 + intercept_nm)),
        xytext=(1.18, 12.2),
        fontsize=10.0, fontweight="bold", color="#1D4ED8",
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.25),
        bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#93C5FD", lw=0.85),
    )

    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) 接触起始区放大：一次压测分离出三项物理参数", fontsize=11.3, fontweight="bold", color="#1F3B73")
    ax2.set_xlabel("主动小轮施加微转角 $\\theta_1\\ (\\times 10^{-4}\\ \\mathrm{rad})$", fontsize=10.5)
    ax2.set_ylabel("从动大轮支反力矩 $M\\ (\\mathrm{N\\cdot m})$", fontsize=10.5)
    ax2.set_xlim(-0.10, 3.32)
    ax2.set_ylim(-3.8, 15.8)
    ax2.grid(True, alpha=0.22, ls=":")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def render_stage1_merged_png(out_path: Path) -> Path:
    """
    绘制第 3 页四宫格结果图（彻底去除“旧版误剪空转/反凹假尖刺”等内部历史黑话，全部采用自解释物理表述）：
      (a) 网格策略验证：每角度重划网格 vs 固定网格随轮旋转（正常工况，直观说明单/双齿承载台阶与消锯齿效果）
      (b) 三工况时变啮合刚度 TVMS（10 N·m 负载）
      (c) 三工况静态传递误差 STE（10 N·m 下从动轮转角滞后量）
      (d) 三工况几何脱啮间隙 e_gap（沿啮合线无接触空转距离）
    """
    setup_mpl_cn()

    z1 = 29
    pitch_deg = 360.0 / z1
    pts_per_pitch = 120
    step_deg = pitch_deg / pts_per_pitch
    tooth15_idx = 15 * pts_per_pitch
    full_pts = 95 * pts_per_pitch

    def slice_new(csv_path: Path, half_pitches: float = 1.65) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        n_half = int(round(half_pitches * pts_per_pitch))
        ks = np.arange(-n_half, n_half + 1, dtype=int)
        sub = df.iloc[(tooth15_idx + ks) % full_pts].copy().reset_index(drop=True)
        sub["aligned_deg"] = ks * step_deg
        return sub

    new_h = slice_new(NEW_S1_DATA / "healthy" / "TVMS_S1_健康_10Nm_0.05mm_全周期11400点.csv")
    new_c = slice_new(NEW_S1_DATA / "crack" / "TVMS_S1_裂纹_10Nm_0.05mm_全周期11400点.csv")
    new_m = slice_new(NEW_S1_DATA / "missing" / "TVMS_S1_缺齿_10Nm_0.05mm_全周期11400点.csv")
    ph_n = new_m["aligned_deg"].to_numpy()
    span_deg = 1.65 * pitch_deg

    dz = new_m[new_m["nominal_disengaged"]]
    dz_min = float(dz["aligned_deg"].min())
    dz_max = float(dz["aligned_deg"].max())

    old_h = pd.read_csv(ARCHIVE_OLD_DATA / "准静态" / "TVMS_S1_健康_10Nm_0.20mm.csv")
    oh_km = np.interp(np.mod(ph_n + 0.5 * pitch_deg, pitch_deg), old_h["phase_deg"], old_h["km_N_m"]) / 1e6

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.55), dpi=220, sharex=True)

    # (a) 网格策略验证（仅对比正常工况：常规每步重划网格 vs 固定网格随轮旋转）
    ax = axes[0, 0]
    ax.plot(ph_n, oh_km, lw=1.35, color="#94a3b8", label="常规每角度重划网格 (0.20 mm：节点跳变锯齿)")
    ax.plot(ph_n, new_h["km_eff_N_m"] / 1e6, lw=2.0, color="#15803d", label="本文固定网格随轮旋转 (0.05 mm：平滑无伪影)")
    ax.annotate(
        "双齿同时承载区 (~192 MN/m)", xy=(-6.0, 192.5), xytext=(-14.5, 166.0),
        fontsize=8.9, fontweight="bold", color="#166534",
        arrowprops=dict(arrowstyle="->", color="#166534", lw=1.0),
    )
    ax.annotate(
        "单齿承载区 (~145 MN/m)", xy=(2.5, 145.0), xytext=(5.5, 112.0),
        fontsize=8.9, fontweight="bold", color="#1e3a8a",
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.0),
    )
    ax.set_ylabel("啮合刚度 (MN/m)", fontsize=10.4)
    ax.set_ylim(75, 212)
    ax.set_xlim(-span_deg, span_deg)
    ax.set_title("(a) 网格验证：固定网格旋转消除重划网格伪锯齿（正常工况）", fontsize=11.0, fontweight="bold", color="#1b6e3c")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower left", frameon=True)

    # (b) 三工况带载时变啮合刚度 TVMS
    ax = axes[0, 1]
    ax.axvspan(dz_min, dz_max, color="#ff7f0e", alpha=0.14, label=f"缺齿脱啮窗口 ({dz_min:.2f}°～{dz_max:.2f}°)")
    ax.plot(ph_n, new_h["km_eff_N_m"] / 1e6, "--", lw=1.6, color="#64748b", label="正常基准（均值 182.6 MN/m）")
    ax.plot(ph_n, new_c["km_eff_N_m"] / 1e6, lw=1.85, color="#d62728", label="50% 齿根裂纹（单齿区降 14%）")
    ax.plot(ph_n, new_m["km_eff_N_m"] / 1e6, lw=2.1, color="#1f77b4", label="单齿缺失（下探至 40.2 MN/m）")
    ax.axvline(0.0, color="black", ls=":", lw=0.9, alpha=0.55)
    ax.set_ylabel("时变啮合刚度 TVMS (MN/m)", fontsize=10.4)
    ax.set_ylim(0, 212)
    ax.set_title("(b) 三工况时变啮合刚度 TVMS（10 N·m 负载）", fontsize=11.0, fontweight="bold", color="#1F3B73")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3, loc="lower left", frameon=True)

    # (c) 三工况静态传递误差 STE
    ax = axes[1, 0]
    ax.axvspan(dz_min, dz_max, color="#ff7f0e", alpha=0.14, label="缺齿脱啮窗口")
    ax.plot(ph_n, new_h["ste_total_rad"] * 1e3, "--", lw=1.6, color="#64748b", label="正常基准（微幅周期波动）")
    ax.plot(ph_n, new_c["ste_total_rad"] * 1e3, lw=1.85, color="#d62728", label="50% 齿根裂纹（局部升至 0.194 mrad）")
    ax.plot(ph_n, new_m["ste_total_rad"] * 1e3, lw=2.1, color="#1f77b4", label="单齿缺失（滞后峰值 0.595 mrad）")
    ax.axvline(0.0, color="black", ls=":", lw=0.9, alpha=0.55)
    ax.set_xlabel("相对故障齿啮合中心的小齿轮转角 (°)", fontsize=10.3)
    ax.set_ylabel("静态传递误差 STE (mrad)", fontsize=10.4)
    ax.set_ylim(0.10, 0.64)
    ax.set_title("(c) 三工况静态传递误差 STE（受载下从动轮转角滞后）", fontsize=11.0, fontweight="bold", color="#1F3B73")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3, loc="upper right", frameon=True)

    # (d) 三工况几何脱啮间隙
    ax = axes[1, 1]
    max_gap_um = float(new_m["gap_loa_mm"].max() * 1e3)
    ax.axvspan(dz_min, dz_max, color="#ff7f0e", alpha=0.14, label="缺齿脱啮窗口")
    ax.plot(ph_n, new_h["gap_loa_mm"] * 1e3, "--", lw=1.5, color="#64748b", label="正常基准（0 μm，全程接触）")
    ax.plot(ph_n, new_c["gap_loa_mm"] * 1e3, lw=1.7, color="#d62728", label="50% 齿根裂纹（0 μm，未脱啮）")
    ax.plot(ph_n, new_m["gap_loa_mm"] * 1e3, lw=2.2, color="#e66100", label=f"单齿缺失（最大空隙 {max_gap_um:.2f} μm）")
    ax.axvline(0.0, color="black", ls=":", lw=0.9, alpha=0.55)
    ax.set_xlabel("相对故障齿啮合中心的小齿轮转角 (°)", fontsize=10.3)
    ax.set_ylabel("几何脱啮间隙 (μm)", fontsize=10.4)
    ax.set_ylim(-0.3, 9.8)
    ax.set_title("(d) 三工况几何脱啮间隙（两齿接触前需走完的空转距离）", fontsize=11.0, fontweight="bold", color="#1F3B73")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3, loc="upper right", frameon=True)

    for a in axes.ravel():
        a.tick_params(labelsize=9.6)

    fig.tight_layout(pad=0.85)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out_path


def _draw_spring(ax, p1: np.ndarray, p2: np.ndarray, n_coils: int = 5, amp: float = 2.4, color: str = "#1E293B", lw: float = 1.5) -> None:
    vec = p2 - p1
    length = float(np.linalg.norm(vec))
    u = vec / length
    n = np.array([-u[1], u[0]])
    s_a = p1 + 0.14 * length * u
    s_b = p2 - 0.14 * length * u
    coil_len = 0.72 * length
    pts = [p1, s_a]
    for k in range(2 * n_coils):
        frac = (k + 0.5) / float(2 * n_coils)
        sign = 1.0 if (k % 2 == 0) else -1.0
        pts.append(s_a + frac * coil_len * u + sign * amp * n)
    pts.extend([s_b, p2])
    arr = np.asarray(pts)
    ax.plot(arr[:, 0], arr[:, 1], color=color, lw=lw, solid_capstyle="round", zorder=6)


def _draw_damper(ax, p1: np.ndarray, p2: np.ndarray, width: float = 3.2, color: str = "#475569", lw: float = 1.4) -> None:
    vec = p2 - p1
    length = float(np.linalg.norm(vec))
    u = vec / length
    n = np.array([-u[1], u[0]])
    hw = 0.5 * width
    c_start = p1 + 0.28 * length * u
    c_end = p1 + 0.68 * length * u
    piston = p1 + 0.49 * length * u
    ax.plot([p1[0], c_start[0]], [p1[1], c_start[1]], color=color, lw=lw, zorder=6)
    u_pts = np.array([c_end + hw * n, c_start + hw * n, c_start - hw * n, c_end - hw * n])
    ax.plot(u_pts[:, 0], u_pts[:, 1], color=color, lw=lw, zorder=6)
    p_top, p_bot = piston + 0.72 * hw * n, piston - 0.72 * hw * n
    ax.plot([p_top[0], p_bot[0]], [p_top[1], p_bot[1]], color=color, lw=lw + 0.3, zorder=6)
    ax.plot([piston[0], p2[0]], [piston[1], p2[1]], color=color, lw=lw, zorder=6)


def _draw_ground_wall(ax, center: np.ndarray, normal_into_wall: np.ndarray, half_len: float = 6.8) -> None:
    u_in = normal_into_wall / float(np.linalg.norm(normal_into_wall))
    t = np.array([-u_in[1], u_in[0]])
    a, b = center - half_len * t, center + half_len * t
    ax.plot([a[0], b[0]], [a[1], b[1]], color="#334155", lw=1.4, zorder=5)
    for s in np.linspace(-half_len + 1.2, half_len - 0.8, 6):
        p0 = center + s * t
        p1 = p0 + 2.4 * u_in - 1.5 * t
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#334155", lw=0.95, zorder=5)


def _draw_bearing_support(ax, anchor: np.ndarray, wall_dir: np.ndarray, clear_radius: float, spring_color: str) -> None:
    u = wall_dir / float(np.linalg.norm(wall_dir))
    n = np.array([-u[1], u[0]])
    p_neck = anchor + clear_radius * u
    wall_c = p_neck + 18.0 * u
    ax.plot([anchor[0], p_neck[0]], [anchor[1], p_neck[1]], color="#64748B", lw=1.1, zorder=5)
    bar_a, bar_b = p_neck + 3.4 * n, p_neck - 3.4 * n
    ax.plot([bar_a[0], bar_b[0]], [bar_a[1], bar_b[1]], color="#334155", lw=1.3, zorder=6)
    _draw_spring(ax, bar_a, wall_c + 3.4 * n, n_coils=4, amp=1.6, color=spring_color, lw=1.4)
    _draw_damper(ax, bar_b, wall_c - 3.4 * n, width=2.6)
    _draw_ground_wall(ax, wall_c, u)


def render_stage2_lpm_annotated(out_path: Path) -> Path:
    """绘制带完整中文标注的第 4 页集中参数动力学原理图（左：双圆盘轴承弹簧系统；右：分段非线性弹簧力曲线）。"""
    setup_mpl_cn()
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.6, 5.75), dpi=220, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("white")

    # 左图：双圆盘与弹簧—阻尼—脱啮间隙模型
    rb1, rb2, a_schem = 20.44, 42.0, 104.0
    alpha_eff = math.asin((rb1 + rb2) / a_schem)
    o1, o2 = np.array([0.0, 0.0]), np.array([a_schem, 0.0])

    poly1, _, _ = _build_gear_poly(29, m=1.5, alpha_deg=20.0, angle_offset=0.15, center=(0.0, 0.0), n_flank=18, n_arc=6)
    poly2_raw, _, info2_raw = _build_gear_poly(58, m=1.55, alpha_deg=20.0, angle_offset=0.08, center=(0.0, 0.0), n_flank=18, n_arc=6)
    poly2 = poly2_raw * (rb2 / info2_raw["rb"]) + o2

    ax_l.add_patch(Polygon(poly1, closed=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75, zorder=1))
    ax_l.add_patch(Polygon(poly2, closed=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75, zorder=1))
    ax_l.add_patch(Circle(tuple(o1), rb1, facecolor="#EFF6FF", edgecolor="#1D4ED8", lw=2.0, ls="--", alpha=0.92, zorder=2))
    ax_l.add_patch(Circle(tuple(o2), rb2, facecolor="#FEF2F2", edgecolor="#DC2626", lw=2.0, ls="--", alpha=0.92, zorder=2))
    ax_l.plot([o1[0], o2[0]], [o1[1], o2[1]], ls=":", lw=1.0, color="#94A3B8", zorder=2)

    n_vec = np.array([math.sin(alpha_eff), -math.cos(alpha_eff)])
    e_loa = np.array([math.cos(alpha_eff), math.sin(alpha_eff)])
    N1, N2 = o1 + rb1 * n_vec, o2 - rb2 * n_vec
    ax_l.plot([o1[0], N1[0]], [o1[1], N1[1]], color="#1E3A8A", lw=2.0, zorder=4)
    ax_l.plot([o2[0], N2[0]], [o2[1], N2[1]], color="#991B1B", lw=2.0, zorder=4)

    L_loa = float(np.linalg.norm(N2 - N1))
    n_perp = np.array([-e_loa[1], e_loa[0]])
    off_p = 4.2
    p_split1 = N1 + 0.12 * L_loa * e_loa
    p_merge = N1 + 0.73 * L_loa * e_loa
    p_gap_l = N1 + 0.80 * L_loa * e_loa
    p_gap_r = N1 + 0.87 * L_loa * e_loa

    ax_l.plot([N1[0], p_split1[0]], [N1[1], p_split1[1]], color="#0F172A", lw=1.6, zorder=6)
    ax_l.plot([p_split1[0] - off_p * n_perp[0], p_split1[0] + off_p * n_perp[0]],
              [p_split1[1] - off_p * n_perp[1], p_split1[1] + off_p * n_perp[1]], color="#0F172A", lw=1.5, zorder=6)
    sp_a, sp_b = p_split1 + off_p * n_perp, p_merge + off_p * n_perp
    _draw_spring(ax_l, sp_a, sp_b, n_coils=6, amp=2.4, color="#D97706", lw=1.85)
    sp_mid = 0.5 * (sp_a + sp_b)
    arr_tail = sp_mid - 5.8 * e_loa - 4.0 * n_perp
    arr_head = sp_mid + 5.8 * e_loa + 4.5 * n_perp
    ax_l.annotate("", xy=(float(arr_head[0]), float(arr_head[1])), xytext=(float(arr_tail[0]), float(arr_tail[1])),
                  arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.35), zorder=8)
    _draw_damper(ax_l, p_split1 - off_p * n_perp, p_merge - off_p * n_perp, width=3.3)
    ax_l.plot([p_merge[0] - off_p * n_perp[0], p_merge[0] + off_p * n_perp[0]],
              [p_merge[1] - off_p * n_perp[1], p_merge[1] + off_p * n_perp[1]], color="#0F172A", lw=1.5, zorder=6)
    ax_l.plot([p_merge[0], p_gap_l[0]], [p_merge[1], p_gap_l[1]], color="#0F172A", lw=1.6, zorder=6)

    g_h = 3.5
    ax_l.plot([p_gap_l[0] - 0.65 * g_h * n_perp[0], p_gap_l[0] + 0.65 * g_h * n_perp[0]],
              [p_gap_l[1] - 0.65 * g_h * n_perp[1], p_gap_l[1] + 0.65 * g_h * n_perp[1]], color="#DC2626", lw=2.0, zorder=7)
    c_jaw = np.array([
        p_gap_l - 1.5 * e_loa + g_h * n_perp, p_gap_r + g_h * n_perp,
        p_gap_r - g_h * n_perp, p_gap_l - 1.5 * e_loa - g_h * n_perp,
    ])
    ax_l.plot(c_jaw[:, 0], c_jaw[:, 1], color="#DC2626", lw=1.8, zorder=7)
    ax_l.plot([p_gap_r[0], N2[0]], [p_gap_r[1], N2[1]], color="#0F172A", lw=1.6, zorder=6)

    _draw_bearing_support(ax_l, o1, np.array([-1.0, 0.0]), 25.5, "#2563EB")
    _draw_bearing_support(ax_l, o1, np.array([0.0, -1.0]), 25.5, "#2563EB")
    _draw_bearing_support(ax_l, o2, np.array([1.0, 0.0]), 47.5, "#DC2626")
    _draw_bearing_support(ax_l, o2, np.array([0.0, -1.0]), 47.5, "#DC2626")

    ax_l.add_patch(Arc(tuple(o1), 22.0, 22.0, angle=0, theta1=35, theta2=145, color="#1D4ED8", lw=2.0, zorder=8))
    ax_l.add_patch(Arc(tuple(o2), 38.0, 38.0, angle=0, theta1=42, theta2=138, color="#DC2626", lw=2.0, zorder=8))
    ax_l.plot(o1[0], o1[1], "o", color="#1D4ED8", ms=6.5, zorder=9)
    ax_l.plot(o2[0], o2[1], "o", color="#DC2626", ms=6.5, zorder=9)

    # 清晰中文标注
    ax_l.text(
        -17.0, 31.0, "主动小轮 (29 齿)\n恒转速 30 Hz",
        fontsize=10.5, fontweight="bold", color="#1D4ED8", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#93C5FD", lw=0.85),
    )
    ax_l.text(
        112.0, 48.0, "从动大轮 (95 齿)\n阻力矩 10 N·m (转频 9.16 Hz)",
        fontsize=10.5, fontweight="bold", color="#B91C1C", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.85),
    )
    ax_l.annotate(
        "时变非线性啮合弹簧\n+ 阻尼 + 脱啮间隙 $e_{\\mathrm{gap}}$",
        xy=(float(sp_mid[0]), float(sp_mid[1]) + 2.0), xytext=(44.0, 44.0),
        fontsize=10.0, fontweight="bold", color="#B45309", ha="center",
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec="#FCD34D", lw=0.85),
        zorder=10,
    )
    ax_l.text(
        -24.0, -56.0, "轴承弹性支承\n(x, y 弹簧与阻尼)",
        fontsize=9.8, fontweight="bold", color="#334155", ha="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="#F8FAFC", ec="#CBD5E1", lw=0.8),
    )
    ax_l.annotate(
        "输出观测点：\n从动轮竖向振动加速度",
        xy=(104.0, -48.0), xytext=(52.0, -64.0),
        fontsize=10.0, fontweight="bold", color="#991B1B", ha="center",
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.20", fc="#FEF2F2", ec="#FCA5A5", lw=0.85),
    )

    ax_l.set_aspect("equal")
    ax_l.set_xlim(-56.0, 178.0)
    ax_l.set_ylim(-75.0, 70.0)
    ax_l.axis("off")

    # 右图：单角度分段非线性弹簧本构曲线
    rb1_mm = 21.75 * math.cos(math.radians(20.0))
    df_curve = pd.read_csv(ARCHIVE_OLD_DATA / "准静态裂纹" / "逐相位结果" / "TVMS_S1_Crack_T15_020mm_P052_曲线.csv")
    theta_rad = df_curve["theta1_rad"].to_numpy(dtype=float)
    torque_nm = df_curve["reaction_abs_Nmm"].to_numpy(dtype=float) / 1000.0
    s_um = theta_rad * rb1_mm * 1000.0
    fn_n = torque_nm / (rb1_mm * 1e-3)

    f_max = float(np.max(fn_n))
    fit_mask = (fn_n >= 0.05 * f_max) & (fn_n <= 0.50 * f_max)
    km_n_um, intercept_n = np.polyfit(s_um[fit_mask], fn_n[fit_mask], 1)
    eg_vis = float(-intercept_n / km_n_um)
    f_vis = 10.0 / (rb1_mm * 1e-3)
    s_cal_um = float(np.interp(f_vis, np.maximum.accumulate(fn_n), s_um))
    ste_vis = s_cal_um - eg_vis
    ka_vis = f_vis / ste_vis
    kl_vis = 1.38 * ka_vis
    a2_vis = (kl_vis - ka_vis) / ste_vis
    a1_vis = ka_vis - a2_vis * ste_vis

    s_grid = np.linspace(0.0, eg_vis + 1.25 * ste_vis, 300)
    delta_grid = np.maximum(0.0, s_grid - eg_vis)
    f_quad = np.where(s_grid <= eg_vis, 0.0, (a1_vis + a2_vis * delta_grid) * delta_grid)

    ax_r.axvspan(0.0, eg_vis, color="#FEE2E2", alpha=0.40)
    ax_r.plot([0.0, eg_vis], [0.0, 0.0], color="#DC2626", lw=2.6, label="脱啮空隙区 (Fm = 0)")
    mask_pos = s_grid >= eg_vis
    ax_r.plot(s_grid[mask_pos], f_quad[mask_pos], color="#1D4ED8", lw=2.6, label="接触后非线性弹性力 Fm(δ)")
    ax_r.plot([eg_vis, eg_vis + ste_vis], [0.0, f_vis], ls="--", color="#16A34A", lw=1.8, label="平均割线刚度")
    s_b = eg_vis + ste_vis
    ds_line = np.linspace(-0.55 * ste_vis, 0.22 * ste_vis, 60)
    ax_r.plot(s_b + ds_line, f_vis + kl_vis * ds_line, ls="--", color="#D97706", lw=1.8, label="工作点局部切线刚度")

    ax_r.plot(eg_vis, 0.0, "D", color="#DC2626", ms=7.2, zorder=8)
    ax_r.plot(s_b, f_vis, "o", color="#1D4ED8", ms=7.5, zorder=9)
    ax_r.plot([s_b, s_b], [0.0, f_vis], ls=":", color="#64748B", lw=1.2)
    ax_r.plot([0.0, s_b], [f_vis, f_vis], ls=":", color="#64748B", lw=1.2)

    ax_r.annotate("", xy=(eg_vis, -46.0), xytext=(0.0, -46.0), arrowprops=dict(arrowstyle="<->", color="#DC2626", lw=1.5))
    ax_r.text(0.5 * eg_vis, -55.0, "脱啮间隙\n$e_{\\mathrm{gap}}$", fontsize=9.6, fontweight="bold", color="#B91C1C", ha="center", va="top")

    ax_r.annotate("", xy=(s_b, -46.0), xytext=(eg_vis, -46.0), arrowprops=dict(arrowstyle="<->", color="#1D4ED8", lw=1.5))
    ax_r.text(0.5 * (eg_vis + s_b), -55.0, "实际弹性压紧量 $\\delta = \\Delta s - e_{\\mathrm{gap}}$", fontsize=9.6, fontweight="bold", color="#1D4ED8", ha="center", va="top")

    ax_r.annotate(
        "标定平衡点", xy=(s_b, f_vis), xytext=(s_b - 1.55, f_vis + 82.0),
        fontsize=9.8, fontweight="bold", color="#1E3A8A",
        arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.15),
    )

    ax_r.axhline(0.0, color="#64748B", lw=0.9)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.set_title("单角度“虚拟弹簧”力—位移本构（由第一阶段查表生成）", fontsize=11.0, fontweight="bold", color="#1F3B73")
    ax_r.set_xlabel("沿啮合线两轮几何趋近位移 $\\Delta s\\ (\\mu\\mathrm{m})$", fontsize=10.5)
    ax_r.set_ylabel("齿面法向啮合力 $F_m\\ (\\mathrm{N})$", fontsize=10.5)
    ax_r.set_xlim(-0.15, eg_vis + 1.25 * ste_vis)
    ax_r.set_ylim(-115.0, f_vis * 1.44)
    ax_r.grid(True, alpha=0.22, ls=":")
    ax_r.legend(loc="upper left", fontsize=8.8, frameon=True)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def render_stage2_time_columns(tmp_dir: Path) -> dict[str, Path]:
    """第 5 页三工况时域三列并排图（明确物理测点名称、差值单位与脱啮物理含义）。"""
    setup_mpl_cn()
    npz = np.load(LPM_NPZ_PATH)
    data = {k: npz[k] for k in npz.files}
    t = data["t"]
    impacts = data["impact_times_s"]
    t_zoom0 = float(impacts[1])

    m_glob = (t >= 0.05) & (t <= 0.65)
    m_fm = (t >= t_zoom0 - 0.006) & (t <= t_zoom0 + 0.014)
    dt_fm = (t[m_fm] - t_zoom0) * 1000.0

    h_acc_glob = data["healthy_RP2_A2"][m_glob] - float(np.mean(data["healthy_RP2_A2"][m_glob]))
    h_fm_loc = data["healthy_Fm"][m_fm]
    h_dte_loc = data["healthy_DTE"][m_fm] * 1e6

    specs = [
        (
            "healthy", "#2563eb",
            "从动轮竖向加速度（平稳波动，峰值 39.5 m/s$^2$）",
            "齿面动态啮合力 Fm（111～187 N 周期交替）",
            "齿面弹性压紧量 δ（全程 > 0，持续接触）",
        ),
        (
            "crack", "#ea580c",
            "从动轮竖向加速度（与正常重合，下附差值×10）",
            "齿面动态啮合力 Fm（故障齿处微降，虚线为正常）",
            "齿面弹性压紧量 δ（局部微扰，仍全程接触）",
        ),
        (
            "missing", "#dc2626",
            "从动轮竖向加速度（每 0.109 s 强冲击，4.8 倍）",
            "齿面动态啮合力 Fm（脱啮归零 → 361.2 N 重撞）",
            "齿面弹性压紧量 δ（跌入 δ ≤ 0 黄色脱啮区）",
        ),
    ]

    out_paths: dict[str, Path] = {}
    for case, col, t_row1, t_row2, t_row3 in specs:
        fig, axes = plt.subplots(3, 1, figsize=(4.45, 5.42), dpi=220)

        ax = axes[0]
        acc = data[f"{case}_RP2_A2"][m_glob]
        acc = acc - float(np.mean(acc))
        ax.plot(t[m_glob], acc, color=col, lw=0.95)
        if case == "crack":
            res_glob = acc - h_acc_glob
            ax.plot(t[m_glob], res_glob * 10.0 - 135.0, color="#b45309", lw=0.9, label="裂纹减正常差值 ×10")
            ax.axhline(-135.0, color="#cbd5e1", ls=":", lw=0.7)
            ax.legend(loc="upper right", fontsize=8.0, frameon=True)
        for ti in impacts:
            if 0.05 <= ti <= 0.65:
                ax.axvline(ti, color="#94a3b8", ls=":", lw=0.8, zorder=0)
        ax.set_xlim(0.05, 0.65)
        ax.set_ylim(-205, 205)
        ax.set_ylabel("加速度 (m/s$^2$)", fontsize=9.5)
        ax.set_xlabel("仿真时间 (s)", fontsize=9.1, labelpad=1)
        ax.set_title(t_row1, fontsize=9.7, fontweight="bold", color="#1F3B73", pad=4)
        ax.grid(True, alpha=0.25, ls="--")

        ax = axes[1]
        if case != "healthy":
            ax.plot(dt_fm, h_fm_loc, "--", color="#94a3b8", lw=1.0, label="正常参考")
        ax.plot(dt_fm, data[f"{case}_Fm"][m_fm], color=col, lw=1.45, label="当前工况")
        ax.axhline(149.36, color="#64748b", ls=":", lw=0.85)
        ax.axvline(0.0, color="#64748b", ls="--", lw=0.8)
        ax.set_xlim(-6.0, 14.0)
        ax.set_ylim(-18, 388)
        ax.set_ylabel("啮合力 Fm (N)", fontsize=9.5)
        ax.set_title(t_row2, fontsize=9.7, fontweight="bold", color="#1F3B73", pad=4)
        ax.grid(True, alpha=0.25, ls="--")
        if case == "missing":
            ax.annotate(
                "追赶重撞 361.2 N", xy=(0.45, 361.2), xytext=(2.8, 322.0),
                fontsize=8.6, fontweight="bold", color=col,
                arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
            )

        ax = axes[2]
        ax.fill_between(dt_fm, -10.0, 0.0, color="#fef3c7", alpha=0.58)
        ax.axhline(0.0, color="#475569", ls="--", lw=0.9)
        if case != "healthy":
            ax.plot(dt_fm, h_dte_loc, "--", color="#94a3b8", lw=1.0)
        ax.plot(dt_fm, data[f"{case}_DTE"][m_fm] * 1e6, color=col, lw=1.45)
        ax.axvline(0.0, color="#64748b", ls="--", lw=0.8)
        ax.set_xlim(-6.0, 14.0)
        ax.set_ylim(-5.2, 3.6)
        ax.set_ylabel("压紧量 δ (μm)", fontsize=9.5)
        ax.set_xlabel("相对故障齿经过啮合区时刻 Δt (ms)", fontsize=9.2, labelpad=2)
        ax.set_title(t_row3, fontsize=9.7, fontweight="bold", color="#1F3B73", pad=4)
        ax.grid(True, alpha=0.25, ls="--")
        ax.text(13.4, -4.4, "δ ≤ 0 脱离接触区", fontsize=8.2, color="#92400e", ha="right")

        for a in axes:
            a.tick_params(labelsize=8.8)
            a.spines["top"].set_visible(False)
            a.spines["right"].set_visible(False)

        fig.tight_layout(pad=0.55, h_pad=0.65)
        p = tmp_dir / f"s2_col_{case}.png"
        fig.savefig(p, dpi=220, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        out_paths[case] = p

    return out_paths


# -------------------- 7 页内容构建 --------------------

def build_slide_1_cover(prs: Presentation) -> None:
    """严格保留用户精简后的左对齐深蓝封面风格，同时在标题点明研究物理对象。"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_rect(slide, 0.0, 0.0, 13.333, 0.18, fill=C_NAVY)
    add_rect(slide, 0.0, 7.32, 13.333, 0.18, fill=C_NAVY)

    add_rect(slide, 0.0, 1.72, 10.15, 2.55, fill=C_NAVY)
    add_rich_textbox(
        slide,
        left=0.47, top=1.88, width=9.50, height=2.20,
        paragraphs=[
            [("定轴齿轮箱直齿轮副两阶段耦合", 40.0, C_WHITE, True)],
            [("故障仿真与振动特征演化分析", 40.0, C_WHITE, True)],
        ],
        align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE,
        line_spacing=1.22, space_after_pt=6.0,
    )
    add_rich_textbox(
        slide, left=0.47, top=4.86, width=3.20, height=0.48,
        paragraphs=[[("李文朗", 19.0, C_TEXT, True)]],
        align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE,
    )
    add_rich_textbox(
        slide, left=0.47, top=5.52, width=3.60, height=0.48,
        paragraphs=[[("2026 年 12 月 16 日", 17.5, C_TEXT, False)]],
        align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE,
    )


def build_slide_2_stage1_impl(prs: Presentation, tmp_dir: Path) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_chrome(
        slide,
        "第一阶段建模：有限元静力学提取啮合刚度、传递误差与脱啮间隙",
        page_num=2,
        footnote="研究对象：二级平行轴定轴齿轮箱试验台第一级直齿轮副（S45C 钢，E = 206 GPa，ν = 0.3）；三种工况仅从动大轮单颗故障齿几何不同",
    )

    add_rect(slide, 0.55, 0.99, 12.23, 0.36, fill=C_ICE, border=C_STEEL, border_pt=0.85)
    add_rich_textbox(
        slide, 0.68, 0.99, 11.98, 0.36,
        [
            [
                ("■ 为什么分两阶段：", 11.8, C_NAVY, True),
                ("全三维瞬态动力学算 1 秒需数小时，纯解析法难算裂纹与缺齿 → ", 11.6, C_TEXT, False),
                ("先用二维有限元逐角度静力压测齿面力学表，再驱动第二阶段秒级动力学", 11.8, C_RED, True),
            ]
        ],
        valign=MSO_ANCHOR.MIDDLE, margin_lr=0.02, margin_tb=0.0,
    )

    geom_png = render_stage1_geom_annotated(tmp_dir / "s1_geom_annotated.png")
    curve_png = render_stage1_curve_annotated(tmp_dir / "s1_curve_annotated.png")

    add_rich_textbox(
        slide, 0.55, 1.42, 7.25, 0.26,
        [[("① 单角度静力压测模型：固定从动大轮，给主动小轮施加微转角测支反力矩", 12.0, C_NAVY, True)]],
        margin_lr=0.0, margin_tb=0.0,
    )
    add_picture_fit(slide, geom_png, left=0.55, top=1.70, max_w=7.25, max_h=2.48, draw_frame=True, pad=0.03)

    add_rich_textbox(
        slide, 0.55, 4.23, 7.25, 0.26,
        [[("② 单个啮合角度的“转角—反力矩”曲线：同时提取脱啮间隙、传递误差与刚度", 12.0, C_NAVY, True)]],
        margin_lr=0.0, margin_tb=0.0,
    )
    add_picture_fit(slide, curve_png, left=0.55, top=4.51, max_w=7.25, max_h=2.43, draw_frame=True, pad=0.03)

    add_rich_textbox(
        slide, 8.02, 1.42, 4.76, 0.26,
        [[("③ 从动大齿轮预设单颗故障齿的三工况局部几何", 12.0, C_NAVY, True)]],
        margin_lr=0.0, margin_tb=0.0,
    )
    add_picture_fit(
        slide,
        ARCHIVE_S1 / "三工况局部CAD几何对比_15号齿.png",
        left=8.02, top=1.70, max_w=4.76, max_h=1.92, draw_frame=True,
    )
    for idx, (lbl, clr) in enumerate([("正常（健康基准）", C_BLUE), ("50% 深度齿根裂纹", C_RED), ("单齿完全缺失", C_RED)]):
        add_rich_textbox(
            slide,
            left=8.02 + idx * 1.59, top=3.64, width=1.58, height=0.24,
            paragraphs=[[(lbl, 10.2, clr, True)]],
            align=PP_ALIGN.CENTER, margin_lr=0.0, margin_tb=0.0,
        )

    tbl_shape = slide.shapes.add_table(7, 2, Inches(8.02), Inches(3.94), Inches(4.76), Inches(3.00))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(1.56)
    tbl.columns[1].width = Inches(3.20)

    rows_data = [
        ("建模项目", "二维平面应力静力学设置"),
        ("齿轮副几何", "小轮 29 齿 / 大轮 95 齿，模数 1.5 mm，齿宽 15 mm"),
        ("端面重合度", "εα = 1.746（25% 时间单齿承载 / 75% 双齿承载）"),
        ("三种对比工况", "正常基准 / 大轮单齿 50% 裂纹 / 大轮单齿缺失"),
        ("固定网格策略", "接触齿面 0.05 mm 网格随轮旋转（不重划，消锯齿）"),
        ("角度采样拼接", "每齿距算 120 点（故障区算 735 点，周期拼成整圈 11400 点）"),
        ("多负载查表", "每角度存完整 M–θ₁ 曲线，支持 5～20 N·m 直接查表"),
    ]
    for r_idx, (k, v) in enumerate(rows_data):
        for c_idx, txt in enumerate((k, v)):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = C_NAVY
            else:
                cell.fill.fore_color.rgb = C_ICE if r_idx % 2 == 1 else C_WHITE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            run = p.add_run()
            run.text = txt
            is_hi = (r_idx in (4, 5) and c_idx == 1)
            set_run_font(
                run,
                size_pt=10.1 if r_idx > 0 else 11.0,
                color=C_WHITE if r_idx == 0 else (C_RED if is_hi else C_TEXT),
                bold=(r_idx == 0 or c_idx == 0 or is_hi),
            )


def build_slide_3_stage1_merged_results(prs: Presentation, tmp_dir: Path) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_chrome(
        slide,
        "第一阶段结果：三种工况的时变啮合刚度、传递误差与脱啮间隙",
        page_num=3,
        footnote="10 N·m 负载标定结果；0.05 mm 与 0.035 mm 加密网格结果偏差 < 1%，故障邻域与健康周期拼接边界误差 < 0.65%",
    )

    merged_png = render_stage1_merged_png(tmp_dir / "stage1_merged_2x2.png")
    add_picture_fit(
        slide,
        merged_png,
        left=0.55, top=1.02, max_w=8.18, max_h=5.26, draw_frame=True, pad=0.04,
    )

    add_card_with_header(
        slide,
        left=8.92, top=1.02, width=3.86, header_h=0.36, body_h=1.24,
        header_text="网格验证：固定网格旋转消除伪锯齿",
        header_fill=C_BLUE,
        header_pt=12.6,
        body_paragraphs=[
            [("• 同一套 0.05 mm 齿面网格随轮刚性旋转，避免常规重划网格引起的接触节点跳变", 11.0, C_TEXT, False)],
            [("• 双齿承载区数值抖动由 ", 11.0, C_TEXT, False), ("6.19 降至 2.02 MN/m", 11.2, C_RED, True)],
        ],
    )
    add_card_with_header(
        slide,
        left=8.92, top=2.78, width=3.86, header_h=0.36, body_h=1.24,
        header_text="50% 齿根裂纹：局部软化但未脱离接触",
        header_fill=C_NAVY,
        header_pt=12.6,
        body_paragraphs=[
            [("• 正常刚度均值 ", 11.0, C_TEXT, False), ("182.6 MN/m", 11.2, C_NAVY, True), ("；裂纹齿单齿受弯时刚度降至 ", 11.0, C_TEXT, False), ("123.7 MN/m (-14%)", 11.2, C_RED, True)],
            [("• 几何脱啮间隙始终为 ", 11.0, C_TEXT, False), ("0 μm", 11.2, C_NAVY, True), ("，齿面全程保持贴合", 11.0, C_TEXT, False)],
        ],
    )
    add_card_with_header(
        slide,
        left=8.92, top=4.54, width=3.86, header_h=0.36, body_h=1.38,
        header_text="单齿缺失：刚度骤降并产生脱啮几何空隙",
        header_fill=C_RED,
        header_pt=12.6,
        body_paragraphs=[
            [("• 缺齿经过单齿承载窗口时失去接力齿对，等效刚度骤降至 ", 10.9, C_TEXT, False), ("40.2 MN/m", 11.2, C_RED, True)],
            [("• 转角滞后升至 ", 10.9, C_TEXT, False), ("0.595 mrad", 11.2, C_NAVY, True), ("，并出现最大 ", 10.9, C_TEXT, False), ("8.78 μm 几何脱啮空隙", 11.2, C_RED, True)],
        ],
    )

    add_bottom_banner(
        slide,
        [
            ("第一阶段向第二阶段输出：", 13.5, C_GOLD, True),
            ("将三工况全周期 ", 13.4, C_WHITE, False),
            ("时变啮合刚度 TVMS + 静态传递误差 STE + 8.78 μm 几何脱啮间隙", 13.5, C_GOLD, True),
            (" 直接输入动力学方程", 13.4, C_WHITE, False),
        ],
        top=6.40, height=0.52,
    )


def build_slide_4_stage2_model(prs: Presentation, tmp_dir: Path) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_chrome(
        slide,
        "第二阶段建模：六自由度弯扭耦合集中参数动力学模型",
        page_num=4,
        footnote="运行工况：主动小轮恒转速 30 Hz（1800 r/min），从动大轮负载力矩 10 N·m（理论平均啮合力 149.4 N）；ER-16K 轴承支承刚度 1×10⁸ N/m",
    )

    add_rich_textbox(
        slide, 0.55, 0.98, 6.88, 0.28,
        [[("动力学等效模型：两刚性基圆盘承担惯性 + 沿啮合线非线性“虚拟弹簧”复现齿面接触与脱啮", 11.5, C_NAVY, True)]],
        margin_lr=0.0, margin_tb=0.0,
    )
    lpm_png = render_stage2_lpm_annotated(tmp_dir / "s2_lpm_annotated.png")
    add_picture_fit(
        slide,
        lpm_png,
        left=0.55, top=1.28, max_w=6.88, max_h=3.26, draw_frame=True, pad=0.03,
    )

    add_card_with_header(
        slide,
        left=0.55, top=4.64, width=6.88, header_h=0.35, body_h=1.27,
        header_text="工况特征频率基准与模型可靠性验证（算 1.2 s 响应仅需 14 秒）",
        header_fill=C_BLUE,
        header_pt=12.0,
        line_spacing=1.15,
        space_after_pt=3.0,
        body_paragraphs=[
            [
                ("• 特征频率基准：", 11.1, C_NAVY, True),
                ("啮合基频 ", 11.1, C_TEXT, False),
                ("870 Hz", 11.2, C_RED, True),
                ("（29齿×30Hz），二倍频 ", 11.1, C_TEXT, False),
                ("1740 Hz", 11.2, C_RED, True),
                ("；大轮故障冲击转频 ", 11.1, C_TEXT, False),
                ("9.16 Hz（周期 0.109 s）", 11.2, C_NAVY, True),
            ],
            [
                ("• 模态与载荷校验：", 11.1, C_NAVY, True),
                ("第 1/3 阶固有频率 ", 11.1, C_TEXT, False),
                ("824.8 / 1723.9 Hz", 11.2, C_RED, True),
                ("（紧邻 1740 Hz，与有限元模态吻合）；平均啮合力 150.2 N", 11.0, C_TEXT, False),
            ],
        ],
    )

    f1 = render_formula_png(
        r"$\mathbf{M}\ddot{\mathbf{q}} + \mathbf{C}_b\dot{\mathbf{q}} + \mathbf{K}_b\mathbf{q} = \mathbf{F}_{\mathrm{ext}} - F_m(\psi,\delta,\dot{\delta})\,\mathbf{v} + \mathbf{F}_f$",
        tmp_dir / "eq1.png", fontsize=24.0,
    )
    f2 = render_formula_png(
        r"$\delta(t) = (x_1 - x_2)\cos\varphi_m + (y_1 - y_2)\sin\varphi_m + r_{b1}\theta_1 - r_{b2}\theta_2 - e_{\mathrm{gap}}(\psi)$",
        tmp_dir / "eq2.png", fontsize=22.0,
    )
    f3 = render_formula_png(
        r"$F_m = \max(0,\,(a_1 + a_2\delta)\delta + c_m\eta\dot{\delta})\;(\delta>0);\quad F_m = 0\;(-2b\leq\delta\leq 0)$",
        tmp_dir / "eq3.png", fontsize=21.5,
    )

    rx, rw = 7.62, 5.16
    eq_cards = [
        (
            1.02, 1.62,
            "① 系统振动微分方程（平移 + 扭转耦合）",
            f1,
            "位移向量 q = [x₁, y₁, θ₁, x₂, y₂, θ₂]ᵀ 含两轮水平/竖向轴承振动与扭转角；提取从动大轮竖向加速度作为输出。",
        ),
        (
            2.80, 1.62,
            "② 齿面实际弹性压紧量 δ（接入第一阶段间隙）",
            f2,
            "两轮沿啮合线相对趋近量减去第一阶段测出的几何脱啮间隙；当 δ ≤ 0 时两齿自然分离脱啮。",
        ),
        (
            4.58, 1.68,
            "③ 分段非线性啮合力与齿面滑动摩擦",
            f3,
            "接触时（δ > 0）由查表刚度给出渐硬弹性力与阻尼力，脱啮时归零；计入齿侧间隙 60 μm 与滑动摩擦（μ = 0.08）。",
        ),
    ]
    for top_y, total_h, title_txt, eq_img, note_txt in eq_cards:
        hdr_h = 0.35
        body_h = total_h - hdr_h
        hdr = add_rect(slide, rx, top_y, rw, hdr_h, fill=C_NAVY)
        htf = hdr.text_frame
        htf.vertical_anchor = MSO_ANCHOR.MIDDLE
        htf.margin_left = Inches(0.14)
        hp = htf.paragraphs[0]
        hr = hp.add_run()
        hr.text = title_txt
        set_run_font(hr, size_pt=12.2, color=C_WHITE, bold=True)

        add_rect(slide, rx, top_y + hdr_h, rw, body_h, fill=C_ICE, border=C_STEEL, border_pt=0.9)
        add_picture_fit(
            slide, eq_img,
            left=rx + 0.08, top=top_y + hdr_h + 0.07, max_w=rw - 0.16, max_h=0.55,
            draw_frame=True, frame_fill=C_WHITE, frame_border=C_BORDER, pad=0.04,
        )
        add_rich_textbox(
            slide,
            left=rx + 0.10, top=top_y + hdr_h + 0.64, width=rw - 0.20, height=body_h - 0.68,
            paragraphs=[[(note_txt, 10.6, C_TEXT, False)]],
            valign=MSO_ANCHOR.MIDDLE, line_spacing=1.14, margin_lr=0.02, margin_tb=0.01,
        )

    add_bottom_banner(
        slide,
        [
            ("两阶段耦合优势：", 13.6, C_GOLD, True),
            ("用第一阶段精细静态特性表直接驱动动力学方程，无需经验假设即可在 14 秒内高保真复现 ", 13.4, C_WHITE, False),
            ("脱啮踏空与追赶猛撞", 13.6, C_GOLD, True),
        ],
        top=6.40, height=0.52,
    )


def build_slide_5_stage2_time(prs: Presentation, tmp_dir: Path) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_chrome(
        slide,
        "第二阶段结果（一）：从动轮时域振动加速度与脱啮—撞击过程",
        page_num=5,
        footnote="观测测点：从动大齿轮轴承座竖向（啮合切向）加速度；峭度（Kurtosis）衡量波形冲击尖锐度（平稳周期波约 1.5，冲击越强越高）",
    )

    col_imgs = render_stage2_time_columns(tmp_dir)
    cols_meta = [
        ("healthy", "① 正常基准 ｜ 有效值 24.9 m/s² · 峭度 1.59", C_BLUE),
        ("crack", "② 50% 齿根裂纹 ｜ 与正常差值 ±3.8 m/s² · 峭度 1.59", C_NAVY),
        ("missing", "③ 单齿缺失 ｜ 冲击峰值 189.9 m/s² · 峭度 6.06", C_RED),
    ]

    cw = 3.92
    cgap = 0.235
    for idx, (case, hdr_txt, hdr_clr) in enumerate(cols_meta):
        cx = 0.55 + idx * (cw + cgap)
        hdr = add_rect(slide, cx, 1.00, cw, 0.38, fill=hdr_clr, border=hdr_clr, border_pt=0.75)
        set_centered_multiline(hdr, [hdr_txt], size_pt=11.4, color=C_WHITE, bold=True)

        add_picture_fit(
            slide,
            col_imgs[case],
            left=cx, top=1.38, max_w=cw, max_h=4.90,
            draw_frame=True, frame_fill=C_WHITE, frame_border=C_STEEL, pad=0.03,
        )

    add_bottom_banner(
        slide,
        [
            ("时域结论：", 13.2, C_GOLD, True),
            ("单齿缺失复现“δ ≤ 0 脱啮归零 → 361.2 N 追赶猛撞”；早期裂纹在时域被背景波形淹没，需靠 ", 13.0, C_WHITE, False),
            ("调制边频带与高频包络解调", 13.2, C_GOLD, True),
            (" 辨识", 13.0, C_WHITE, False),
        ],
        top=6.40, height=0.52,
    )


def build_slide_6_stage2_freq_env(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_chrome(
        slide,
        "第二阶段结果（二）：频谱调制边频带与高频带通包络解调",
        page_num=6,
        footnote="物理机制：大齿轮故障齿每转一圈（9.16 Hz）调制一次啮合振动 → 在啮合倍频两侧产生间隔 9.16 Hz 的边频，并激发高频瞬态冲击脉冲",
    )

    metrics = [
        ("时域峭度（波形冲击尖锐度）", "正常 1.59 → 裂纹 1.59 → 缺齿 6.06", "缺齿升至 3.8 倍 ｜ 无法区分早期裂纹与正常"),
        ("二倍啮合频一阶边频（1740 ± 9.16 Hz）", "0.011 → 0.086 → 2.689 m/s²", "较正常基准：裂纹放大 7.7 倍 ｜ 缺齿放大 240 倍"),
        ("2000–2500 Hz 包络谱（9.16 Hz 故障峰）", "≈ 0 → 0.066 → 1.363 m/s²", "滤除强啮合载波干扰，裂纹与缺齿信噪比均超 217 倍"),
    ]
    mw = 3.92
    mgap = 0.235
    for idx, (m_title, m_val, m_note) in enumerate(metrics):
        mx = 0.55 + idx * (mw + mgap)
        add_rect(slide, mx, 1.02, mw, 0.88, fill=C_ICE, border=C_STEEL, border_pt=0.9)
        add_rect(slide, mx, 1.02, 0.10, 0.88, fill=C_BLUE if idx == 0 else C_RED)
        add_rich_textbox(
            slide, mx + 0.15, 1.04, mw - 0.20, 0.84,
            [
                [(m_title, 10.9, C_NAVY, True)],
                [(m_val, 12.6, C_RED if idx > 0 else C_TEXT, True)],
                [(m_note, 9.9, C_MUTED, False)],
            ],
            valign=MSO_ANCHOR.MIDDLE, line_spacing=1.08, space_after_pt=1.5,
            margin_lr=0.02, margin_tb=0.02,
        )

    add_picture_fit(
        slide,
        S2_FIG_DIR / "图2_三工况频谱与啮合倍频边频带演化.png",
        left=0.55, top=2.00, max_w=6.00, max_h=4.30, draw_frame=True, pad=0.03,
    )
    add_picture_fit(
        slide,
        S2_FIG_DIR / "图3_三工况包络解调时域脉冲与包络谱对比.png",
        left=6.78, top=2.00, max_w=6.00, max_h=4.30, draw_frame=True, pad=0.03,
    )

    add_bottom_banner(
        slide,
        [
            ("特征提取结论：", 13.6, C_GOLD, True),
            ("1740 Hz 两侧等距调制边频梳与避开强载波的 2000–2500 Hz 高频包络谱，实现 ", 13.4, C_WHITE, False),
            ("正常 → 早期裂纹 → 单齿缺失", 13.6, C_GOLD, True),
            (" 跨量级区分", 13.4, C_WHITE, False),
        ],
        top=6.40, height=0.52,
    )


def build_slide_7_stage2_stft(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_chrome(
        slide,
        "第二阶段结果（三）：短时傅里叶（STFT）时频谱与双频带演化",
        page_num=7,
        footnote="观测信号：从动大齿轮竖向加速度；短时傅里叶变换（20 ms 汉宁窗），三工况统一色标（-11.5～36.5 dB）与双频带纵轴刻度",
    )

    add_picture_fit(
        slide,
        S2_FIG_DIR / "图6_三工况STFT时频与双频带演化对比.png",
        left=0.55,
        top=0.99,
        max_w=12.23,
        max_h=5.32,
        draw_frame=True,
        frame_fill=C_WHITE,
        frame_border=C_STEEL,
        pad=0.03,
    )

    add_bottom_banner(
        slide,
        [
            ("时频印证：", 13.2, C_GOLD, True),
            ("正常仅见水平啮合亮带；缺齿每转打穿宽频竖向冲击条纹；避开水平载波的 ", 13.0, C_WHITE, False),
            ("2000–2500 Hz 高频监测带", 13.2, C_GOLD, True),
            (" 稳定检出早期裂纹脉冲", 13.0, C_WHITE, False),
        ],
        top=6.40, height=0.52,
    )

    notes_tf = slide.notes_slide.notes_text_frame
    notes_tf.text = (
        "【口播主线（约 40 秒）】\n"
        "• 最后从时频视角把三种工况放在统一色标和双纵轴下对比：正常基准只有平稳的水平啮合倍频横线，高频带几乎为零；"
        "50% 齿根裂纹在上方时频热力图里肉眼难辨，但在下方避开水平载波的 2000~2500 Hz 冲击监测带（红线）已经能看到每 0.109 秒一次的微弱周期脉冲；"
        "单齿缺失则在每次缺齿重啮合时打穿 500~4000 Hz 的宽频竖向冲击亮带。\n\n"
        "【防追问备忘 ①：为什么缺齿在二倍啮合频（1740 Hz）载波带呈“凸起”，而早期粗网格显式仿真呈“凹陷”？】\n"
        "• 1740±100 Hz 频带内同时包含稳态二倍啮合载波（1740 Hz）与系统第 3 阶固有频率（1724 Hz），缺齿过啮合时存在“脱啮断供（减分）”与“重啮合猛撞激振近共振模态（加分）”两股竞争。\n"
        "• 两种模型在撞击瞬间的幅值其实几乎一致（都在 52~59 m/s² 左右），差异在平时基线：粗网格（0.40 mm）显式仿真因齿面多边形棱角伪影把平时基线虚高顶至 77.6 m/s²，缺齿脱啮时“断供减分 > 撞击加分”故呈凹陷；"
        "高分辨率光滑齿面（0.05 mm）消除了多边形噪声，平时基线回归真实的 34.0 m/s²，重啮合猛撞激起 1724 Hz 模态冲至 59.7 m/s²，“撞击加分 > 脱啮减分”，故呈凸起。\n\n"
        "【防追问备忘 ②：为什么选 2000~2500 Hz 做包络解调？】\n"
        "• 从时频图 (a) 可以直观看到，2000~2500 Hz 刚好落在二倍啮合频（1740 Hz）与三倍啮合频（2610 Hz）两条水平亮带之间的安静暗区，避开了稳态载波干扰，只纯净保留故障瞬态冲击，信噪比超过 217 倍。"
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        build_slide_1_cover(prs)
        build_slide_2_stage1_impl(prs, tmp_dir)
        build_slide_3_stage1_merged_results(prs, tmp_dir)
        build_slide_4_stage2_model(prs, tmp_dir)
        build_slide_5_stage2_time(prs, tmp_dir)
        build_slide_6_stage2_freq_env(prs)
        build_slide_7_stage2_stft(prs)

        prs.save(str(OUT_PPTX))

    size_mb = OUT_PPTX.stat().st_size / (1024 * 1024)
    print(f"成功生成 {TOTAL_PAGES} 页组会汇报 PPTX: {OUT_PPTX.relative_to(PROJECT_ROOT)} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
