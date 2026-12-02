# -*- coding: utf-8 -*-
"""
保留用户精修后的第 1 页（封面），按完全一致的中文排版规范重建第 2~8 页：
  - 全部文本统一显式设置 Latin + East Asian + CS 字体为「微软雅黑」，彻底消除中英/数字字体混杂
  - 彻底删除页面副标题、冗长页脚、装饰小标签与长段落次级文字
  - 正文字号统一放大至 15~16 pt、标题 26 pt，留白清爽、一眼可读
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(r"D:\Dev\abaSimu\graduation-design")
PPT_GRAPH_DIR = PROJECT_ROOT / "analysis" / "result" / "ppt_graphs"
VIS_IMG_DIR = PROJECT_ROOT / "data" / "仿真数据" / "可视化" / "images"
PPTX_PATH = PROJECT_ROOT / "analysis" / "result" / "第一级齿轮副缺齿故障仿真与机理分析_组会汇报.pptx"

# 与第 1 页完全统一的配色体系
C_NAVY = RGBColor(0x0F, 0x29, 0x42)
C_BLUE = RGBColor(0x25, 0x63, 0xEB)
C_RED = RGBColor(0xDC, 0x26, 0x26)
C_PURPLE = RGBColor(0x7C, 0x3A, 0xED)
C_DARK = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_CARD_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)
C_RED_BG = RGBColor(0xFE, 0xF2, 0xF2)
C_PURPLE_BG = RGBColor(0xF5, 0xF3, 0xFF)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_CN = "宋体"


def _apply_font(run, size_pt: float | None, bold: bool | None = False, color: RGBColor | None = C_DARK) -> None:
    """同时设置 Latin、East Asian (a:ea) 和 CS (a:cs) 为宋体，杜绝中英文字体混杂。"""
    run.font.name = FONT_CN
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            rPr.append(el)
        el.set("typeface", FONT_CN)


def _unify_slide_fonts(slide) -> None:
    """将指定幻灯片上所有既有文本框与表格的全部文字统一替换为 FONT_CN（保留原字号/粗细/颜色）。"""
    for sh in slide.shapes:
        tfs = []
        if sh.has_text_frame:
            tfs.append(sh.text_frame)
        if sh.has_table:
            for row in sh.table.rows:
                for c in row.cells:
                    tfs.append(c.text_frame)
        for tf in tfs:
            for p in tf.paragraphs:
                pPr = p._p.find(qn("a:pPr"))
                if pPr is not None:
                    defRPr = pPr.find(qn("a:defRPr"))
                    if defRPr is not None:
                        for tag in ("a:latin", "a:ea", "a:cs"):
                            el = defRPr.find(qn(tag))
                            if el is None:
                                el = OxmlElement(tag)
                                defRPr.append(el)
                            el.set("typeface", FONT_CN)
                for r in p.runs:
                    _apply_font(r, size_pt=None, bold=None, color=None)


def _set_slide_bg(slide, color=C_WHITE) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_textbox(slide, left, top, width, height, text="", font_size=16,
                 bold=False, color=C_DARK, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = 1.25
        r = p.add_run()
        r.text = text
        _apply_font(r, font_size, bold=bold, color=color)
    return tb


def _add_card(slide, left, top, width, height, fill_color=C_CARD_BG,
              border_color=C_BORDER, accent_left_color=None):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left), Inches(top), Inches(width), Inches(height),
    )
    shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1.0)
    if accent_left_color is not None:
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(left), Inches(top + 0.06), Inches(0.07), Inches(height - 0.12),
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_left_color
        bar.line.fill.background()
    return shape


def _add_picture_fit(slide, img_path: Path, left, top, max_w, max_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / float(ih)
    box_ratio = max_w / float(max_h)
    if ratio >= box_ratio:
        w = max_w
        h = max_w / ratio
        x = left
        y = top + (max_h - h) / 2.0
    else:
        h = max_h
        w = max_h * ratio
        x = left + (max_w - w) / 2.0
        y = top
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _add_clean_header(slide, section_no: str, title: str, page_no: int, total_pages: int = 8) -> None:
    """极简中文页眉：仅保留顶部色条 + 编号徽章 + 主标题 + 分隔线，右下角极简页码。"""
    _set_slide_bg(slide, C_WHITE)

    top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = C_NAVY
    top_bar.line.fill.background()

    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.50), Inches(0.28), Inches(0.58), Inches(0.46))
    badge.adjustments[0] = 0.18
    badge.fill.solid()
    badge.fill.fore_color.rgb = C_BLUE
    badge.line.fill.background()
    tf = badge.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = section_no
    _apply_font(r, 16, bold=True, color=C_WHITE)

    _add_textbox(slide, 1.22, 0.23, 11.5, 0.56, title, font_size=26, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)

    sep = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(0.90), Inches(12.33), Inches(0.015))
    sep.fill.solid()
    sep.fill.fore_color.rgb = C_BORDER
    sep.line.fill.background()

    _add_textbox(slide, 11.8, 7.08, 1.03, 0.30, f"{page_no} / {total_pages}", font_size=12, bold=True, color=C_MUTED, align=PP_ALIGN.RIGHT)


def _add_card_text(slide, left, top, width, height, title: str, lines: list[str],
                   title_color=C_BLUE, body_size=15, title_size=16, space_after=6) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(space_after)
    r0 = p0.add_run()
    r0.text = title
    _apply_font(r0, title_size, bold=True, color=title_color)

    for line in lines:
        p = tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.25
        r = p.add_run()
        r.text = line
        _apply_font(r, body_size, bold=False, color=C_DARK)


def _delete_slides_after_first(prs: Presentation) -> None:
    """保留用户修改后的第 1 页，删除原有第 2~8 页以便重建。"""
    sldIdLst = prs.slides._sldIdLst
    sldIds = list(sldIdLst)
    for sldId in sldIds[1:]:
        rId = sldId.rId
        prs.part.drop_rel(rId)
        sldIdLst.remove(sldId)


def rebuild_slides_2_to_8() -> Path:
    prs = Presentation(str(PPTX_PATH))
    _delete_slides_after_first(prs)
    _unify_slide_fonts(prs.slides[0])
    blank = prs.slide_layouts[6]

    # ==================== P2：仿真建模与力学验真 ====================
    s2 = prs.slides.add_slide(blank)
    _add_clean_header(s2, "01", "仿真建模与力学验真", page_no=2)

    _add_card(s2, 0.50, 1.12, 6.05, 2.80, fill_color=C_WHITE, border_color=C_BORDER)
    _add_picture_fit(s2, VIS_IMG_DIR / "02_mesh_engagement_zoom.png", 0.58, 1.18, 5.89, 2.30)
    _add_textbox(s2, 0.58, 3.52, 5.89, 0.34, "啮合区渐开线局部加密网格（0.40 mm）", font_size=13, color=C_MUTED, align=PP_ALIGN.CENTER)

    _add_card(s2, 0.50, 4.08, 6.05, 2.80, fill_color=C_WHITE, border_color=C_BORDER)
    _add_picture_fit(s2, VIS_IMG_DIR / "06_missing_mises_zoom.png", 0.58, 4.14, 5.89, 2.30)
    _add_textbox(s2, 0.58, 6.48, 5.89, 0.34, "SS1.5-95 第 15 号齿单齿全缺模型", font_size=13, color=C_MUTED, align=PP_ALIGN.CENTER)

    _add_card(s2, 6.85, 1.12, 5.98, 3.52, fill_color=C_CARD_BG, border_color=C_BORDER, accent_left_color=C_NAVY)
    _add_card_text(
        s2, 7.08, 1.26, 5.60, 3.30,
        "模型与工况配置",
        [
            "• 齿轮副：Z1 = 29 / Z2 = 95，m = 1.5 mm，重合度 1.746",
            "• 工况：输入 30 Hz，从动轮阻力矩 10 N·m",
            "• 稳态段：0.05 ~ 0.648 s（含 5 个缺齿周期）",
            "• 同步监测：四通道轴心振动 + #12~#18 单齿接触力",
            "• 采样：12800 Hz 抗混叠零相位降采样",
        ],
        title_color=C_NAVY, body_size=15, title_size=17, space_after=8,
    )

    kpis = [
        ("质量缩放", "< 0.59%", "远低于 1% 阈值", C_BLUE),
        ("总法向接触力", "148.3 N", "理论 149.4 N", C_BLUE),
        ("稳态周期", "5 周期", "ΔT = 0.1092 s", C_RED),
    ]
    for i, (lbl, val, sub, col) in enumerate(kpis):
        x = 6.85 + i * 2.04
        _add_card(s2, x, 4.86, 1.90, 2.02, fill_color=C_WHITE, border_color=col)
        _add_textbox(s2, x + 0.06, 5.02, 1.78, 0.36, lbl, font_size=13.5, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
        _add_textbox(s2, x + 0.06, 5.48, 1.78, 0.56, val, font_size=24, bold=True, color=col, align=PP_ALIGN.CENTER)
        _add_textbox(s2, x + 0.06, 6.20, 1.78, 0.42, sub, font_size=13, color=C_DARK, align=PP_ALIGN.CENTER)

    # ==================== P3：稳态时域波形与四通道指标 ====================
    s3 = prs.slides.add_slide(blank)
    _add_clean_header(s3, "02", "稳态时域波形与四通道指标对比", page_no=3)

    _add_picture_fit(s3, PPT_GRAPH_DIR / "PPT_01_稳态波形与四通道时域指标.png", 0.50, 1.06, 12.33, 4.42)

    cards_p3 = [
        ("5 次等距冲击", "严格间隔 0.1092 s，吻合中间轴转频 9.16 Hz", C_BLUE, C_BLUE_BG),
        ("全局 RMS 钝化", "冲击占空比仅 ~5%，RP2_A2 仅增 +1.5%", C_NAVY, C_CARD_BG),
        ("峰值因子敏感", "故障轴 RP2 跃升 2.40~2.99×，显著高于 RP1", C_RED, C_RED_BG),
    ]
    for i, (t_c, b_c, col, bg) in enumerate(cards_p3):
        x = 0.50 + i * 4.18
        _add_card(s3, x, 5.64, 3.96, 1.30, fill_color=bg, border_color=C_BORDER, accent_left_color=col)
        _add_card_text(s3, x + 0.18, 5.74, 3.68, 1.12, t_c, [b_c], title_color=col, body_size=14.5, title_size=16, space_after=5)

    # ==================== P4：局部单齿接触力与振动时域对照 ====================
    s4 = prs.slides.add_slide(blank)
    _add_clean_header(s4, "03", "局部单齿接触力与轴心振动时域对照", page_no=4)

    _add_picture_fit(s4, PPT_GRAPH_DIR / "PPT_02_局部单齿接触力与振动对照.png", 0.45, 1.06, 8.45, 5.88)

    stages = [
        ("① #14 齿卸载退出", "失去 #15 齿接力，单双齿交替中断", C_BLUE, C_BLUE_BG),
        ("② #15 缺齿空程脱啮", "总接触力跌至 0 N，主从动轮积累速度差", C_PURPLE, C_PURPLE_BG),
        ("③ #16 滞后碰撞激振", "碰撞峰值达 361.9 N（2.42×），同步触发四通道冲击", C_RED, C_RED_BG),
    ]
    for i, (st_t, st_b, col, bg) in enumerate(stages):
        y = 1.18 + i * 1.96
        _add_card(s4, 9.10, y, 3.73, 1.76, fill_color=bg, border_color=C_BORDER, accent_left_color=col)
        _add_card_text(s4, 9.28, y + 0.14, 3.44, 1.50, st_t, [st_b], title_color=col, body_size=15, title_size=16.5, space_after=8)

    # ==================== P5：频域特征与二阶啮合调制边频带 ====================
    s5 = prs.slides.add_slide(blank)
    _add_clean_header(s5, "04", "频域特征与二阶啮合调制边频带", page_no=5)

    _add_picture_fit(s5, PPT_GRAPH_DIR / "PPT_03_频谱与2fm1边频带对比.png", 0.50, 1.08, 12.33, 4.35)

    _add_card(s5, 0.50, 5.62, 6.02, 1.32, fill_color=C_BLUE_BG, border_color=C_BORDER, accent_left_color=C_BLUE)
    _add_card_text(
        s5, 0.72, 5.72, 5.68, 1.14,
        "二阶啮合频率（1740 Hz）近共振主峰",
        ["重合度偶次谐波叠加紧邻耦合固有模态，幅值远超一阶基频"],
        title_color=C_BLUE, body_size=14.5, title_size=16.5, space_after=6,
    )

    _add_card(s5, 6.81, 5.62, 6.02, 1.32, fill_color=C_RED_BG, border_color=C_BORDER, accent_left_color=C_RED)
    _add_card_text(
        s5, 7.03, 5.72, 5.68, 1.14,
        "两侧边频比跃升 10×（左高右低、频率无偏移）",
        ["左侧 1676 Hz 动态共振带托举下边频，叠加调幅调频耦合呈左高右低"],
        title_color=C_RED, body_size=14.5, title_size=16.5, space_after=6,
    )

    # ==================== P6：谱峭度选带与希尔伯特包络解调 ====================
    s6 = prs.slides.add_slide(blank)
    _add_clean_header(s6, "05", "谱峭度选带与希尔伯特包络解调", page_no=6)

    _add_picture_fit(s6, PPT_GRAPH_DIR / "PPT_04_优选带包络滤波与包络谱.png", 0.50, 1.08, 12.33, 4.35)

    _add_card(s6, 0.50, 5.62, 6.02, 1.32, fill_color=C_CARD_BG, border_color=C_BORDER, accent_left_color=C_NAVY)
    _add_card_text(
        s6, 0.72, 5.72, 5.68, 1.14,
        "避开强稳态载波选带",
        ["改选 2000~2500 Hz 共振带，四通道滤波峭度飙至 31.0 ~ 51.9"],
        title_color=C_NAVY, body_size=15, title_size=16.5, space_after=6,
    )

    _add_card(s6, 6.81, 5.62, 6.02, 1.32, fill_color=C_RED_BG, border_color=C_BORDER, accent_left_color=C_RED)
    _add_card_text(
        s6, 7.03, 5.72, 5.68, 1.14,
        "清晰检出 1x~6x f_mid 梳状谱",
        ["四通道 9.16 Hz 峰噪比由 1.32~1.67 跃升至 15.59 ~ 20.13"],
        title_color=C_RED, body_size=15, title_size=16.5, space_after=6,
    )

    # ==================== P7：时频演化物理机理 ====================
    s7 = prs.slides.add_slide(blank)
    _add_clean_header(s7, "06", "时频演化机理：载波带凹陷与其余频带突出", page_no=7)

    _add_picture_fit(s7, PPT_GRAPH_DIR / "PPT_05_STFT时频与载波凹陷双轨图.png", 0.45, 1.08, 7.45, 5.85)

    _add_card(s7, 8.10, 1.14, 4.73, 2.50, fill_color=C_PURPLE_BG, border_color=C_PURPLE, accent_left_color=C_PURPLE)
    _add_card_text(
        s7, 8.28, 1.26, 4.44, 2.28,
        "① 二阶啮合频率的载波带凹陷",
        [
            "• #15 缺齿脱啮使单双齿周期激励中断，稳态载波失能衰减",
            "• 碰撞打乱啮合相位，凹陷谷底滞后碰撞峰值约 5 ms",
        ],
        title_color=C_PURPLE, body_size=14.5, title_size=16.5, space_after=8,
    )

    _add_card(s7, 8.10, 3.82, 4.73, 2.38, fill_color=C_RED_BG, border_color=C_RED, accent_left_color=C_RED)
    _add_card_text(
        s7, 8.28, 3.94, 4.44, 2.16,
        "② 其余非谐波频带的宽频突出",
        [
            "• 脱啮后仅隔 0.7 ms，#16 齿刚性碰撞打出 361.9 N 窄脉冲",
            "• 时域 ~1 ms 脉冲对应宽频激励谱，敲响各阶固有模态",
        ],
        title_color=C_RED, body_size=14.5, title_size=16.5, space_after=8,
    )

    _add_card(s7, 8.10, 6.36, 4.73, 0.56, fill_color=C_NAVY, border_color=C_NAVY)
    _add_textbox(
        s7, 8.18, 6.44, 4.58, 0.40,
        "注：0.7 ms 先后间隔经 20 ms 滑窗平滑，呈同步反向演化",
        font_size=14.0, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    # ==================== P8：总结与下一步工作 ====================
    s8 = prs.slides.add_slide(blank)
    _add_clean_header(s8, "07", "总结与下一步工作", page_no=8)

    rows_data = [
        ["监测通道", "RMS 变化", "峰值因子", "2fm1 边频比", "优选带峭度", "9.16 Hz SNR"],
        ["RP1_A1（输入径向）", "+1.8%", "1.31×", "10.08×", "1.88 → 30.98", "1.32 → 18.43"],
        ["RP1_A2（输入切向）", "+0.1%", "1.22×", "10.08×", "2.25 → 42.67", "1.42 → 15.59"],
        ["RP2_A1（中间径向）", "+3.6%", "2.99×", "10.37×", "2.30 → 43.47", "1.61 → 20.13"],
        ["RP2_A2（中间切向）", "+1.5%", "2.40×", "10.13×", "2.77 → 51.85", "1.67 → 18.07"],
    ]
    tbl_shape = s8.shapes.add_table(5, 6, Inches(0.50), Inches(1.18), Inches(12.33), Inches(2.75))
    tbl = tbl_shape.table
    for ci, cw in enumerate([2.85, 1.60, 1.75, 2.00, 2.08, 2.05]):
        tbl.columns[ci].width = Inches(cw)

    for ri, row in enumerate(rows_data):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = C_NAVY
            elif ri == 4:
                cell.fill.fore_color.rgb = C_BLUE_BG
            elif ri % 2 == 1:
                cell.fill.fore_color.rgb = C_WHITE
            else:
                cell.fill.fore_color.rgb = C_CARD_BG
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            _apply_font(
                r,
                size_pt=14.5 if ri > 0 else 15.0,
                bold=(ri == 0) or (ri == 4) or (ci in (3, 5) and ri > 0),
                color=C_WHITE if ri == 0 else (C_RED if ci in (3, 5) and ri > 0 else C_DARK),
            )

    _add_card(s8, 0.50, 4.22, 6.02, 2.66, fill_color=C_CARD_BG, border_color=C_BORDER, accent_left_color=C_BLUE)
    _add_card_text(
        s8, 0.72, 4.36, 5.66, 2.40,
        "核心结论",
        [
            "• 单齿接触力证实 #15 脱啮归零与 #16 碰撞尖峰（361.9 N）",
            "• 脱啮断供致 2fm1 载波凹陷，碰撞窄脉冲激振宽频固有模态",
            "• 避开强载波选带后，全四通道 9.16 Hz SNR 达 15.6 ~ 20.1",
        ],
        title_color=C_BLUE, body_size=15, title_size=17, space_after=10,
    )

    _add_card(s8, 6.81, 4.22, 6.02, 2.66, fill_color=C_CARD_BG, border_color=C_BORDER, accent_left_color=C_RED)
    _add_card_text(
        s8, 7.03, 4.36, 5.66, 2.40,
        "下一步工作",
        [
            "• 开展仿真轴心响应与试验台箱体实测信号的虚实对照",
            "• 拓展齿根裂纹、点蚀等早期微弱故障演化特征研究",
        ],
        title_color=C_RED, body_size=15, title_size=17, space_after=14,
    )

    prs.save(str(PPTX_PATH))
    print("已按第 1 页规范重建第 2~8 页并保存:", PPTX_PATH)
    return PPTX_PATH


if __name__ == "__main__":
    rebuild_slides_2_to_8()
