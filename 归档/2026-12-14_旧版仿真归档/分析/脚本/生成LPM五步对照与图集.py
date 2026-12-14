# -*- coding: utf-8 -*-
"""
第一级齿轮副集中参数模型（Stage1LPM v3）独立五步分析图集生成脚本（15 页 A4 竖版打印版）

严格对标旧显式有限元图集《仿真健康与缺齿分析图集.pdf》的 15 页版式结构，
独立展示 LPM v3 新仿真的健康基准（蓝）与第 15 号单齿缺失故障（红）对照：
  - P01：封面目录与关键参数速查
  - P02：模型对照（6-DOF 弯扭耦合动力学原理示意 + 准静态双刚度/脱啮空程激励对照）
  - P03~P12：步骤 1 ~ 步骤 5（每步 2 页，上半页健康、下半页缺齿，按 LPM 自身数据范围统一同轴/同色标）
  - P13：补充 · 冲击瞬间（第 3 次冲击四通道放大 + RP2 全部 5 次周期冲击细节对照）
  - P14：补充 · 啮合力联动（局部刚度/空程 + 总啮合接触力/动态传递误差 + 四通道振动时域锁相对照）
  - P15：五步总结总览（健康 vs 缺齿四维核心特征同轴叠绘与定量结论）

产出：
  - PDF 报告：分析/结果/报告/LPM健康与缺齿分析图集.pdf
  - 汇总表格：分析/结果/表格/LPM健康/*.csv, 分析/结果/表格/LPM缺齿/*.csv,
              分析/结果/表格/LPM五步_健康vs缺齿核心特征对比总表.csv
  - 分步高清图与逐页预览：分析/结果/图形/LPM健康/, 分析/结果/图形/LPM缺齿/,
                          分析/结果/图形/LPM图集预览/页面_01..15.png
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from scipy.signal import butter, filtfilt, hilbert, stft
from scipy.stats import kurtosis, norm

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
LPM_SRC_DIR = PROJECT_ROOT / "源码" / "集中参数模型"
for p in (SCRIPT_DIR, LPM_SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from 参数配置 import Stage1Config  # noqa: E402
from 动力学模型 import Stage1LPM  # noqa: E402
from 啮合激励 import load_stage1_fe_table  # noqa: E402
from 数据读取 import (  # noqa: E402
    RESULT_DATA_DIR,
    RESULT_GRAPH_DIR,
    RESULT_REPORT_DIR,
    SIM_DATA_DIR,
    SIM_FS_TARGET,
    SIM_TRIM_END_S,
    SIM_TRIM_START_S,
    configure_plot_style,
    load_simulation_csv,
    load_simulation_steady_uniform,
)

configure_plot_style(plt, dpi=160)
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

HEALTHY_CSV = "LPM_健康_30Hz_12800Hz.csv"
MISSING_CSV = "LPM_缺齿_30Hz_12800Hz.csv"
META_JSON = SIM_DATA_DIR / "LPM_相位对齐与计算元数据.json"

LPM_HEALTHY_DATA_DIR = RESULT_DATA_DIR / "LPM健康"
LPM_MISSING_DATA_DIR = RESULT_DATA_DIR / "LPM缺齿"
LPM_HEALTHY_GRAPH_DIR = RESULT_GRAPH_DIR / "LPM健康"
LPM_MISSING_GRAPH_DIR = RESULT_GRAPH_DIR / "LPM缺齿"
LPM_EXTRA_GRAPH_DIR = RESULT_GRAPH_DIR / "LPM补充"
LPM_PREVIEW_DIR = RESULT_GRAPH_DIR / "LPM图集预览"

FM1 = 870.0
F_IN = 30.0
F_MID = 30.0 * 29.0 / 95.0
NFFT_PADDED = 32768
BAND_LOW = 2000.0
BAND_HIGH = 2500.0

C_HEALTHY = "#2563EB"
C_MISSING = "#DC2626"

CHANNELS_STEP1 = [
    ("RP1_A1", "输入轴 RP1 · X向 (径向/中心距方向)", "#1f77b4"),
    ("RP1_A2", "输入轴 RP1 · Y向 (切向/啮合受力方向)", "#d62728"),
    ("RP2_A1", "中间轴 RP2 · X向 (径向/中心距方向)", "#2ca02c"),
    ("RP2_A2", "中间轴 RP2 · Y向 (切向/啮合受力方向)", "#9467bd"),
]

CHANNELS_STEP2 = [
    ("RP1_A1", "RP1_X\n(输入径向)", "#1f77b4"),
    ("RP1_A2", "RP1_Y\n(输入切向)", "#d62728"),
    ("RP2_A1", "RP2_X\n(中间径向)", "#2ca02c"),
    ("RP2_A2", "RP2_Y\n(中间切向)", "#9467bd"),
]

CHANNELS_SHORT = [
    ("RP1_A1", "输入轴 RP1 · X向 (径向)", "#1f77b4"),
    ("RP1_A2", "输入轴 RP1 · Y向 (切向)", "#d62728"),
    ("RP2_A1", "中间轴 RP2 · X向 (径向)", "#2ca02c"),
    ("RP2_A2", "中间轴 RP2 · Y向 (切向)", "#9467bd"),
]


def _nice_ceil(val: float, step: float) -> float:
    return float(math.ceil(val / step) * step)


def load_lpm_metadata() -> dict:
    if not META_JSON.is_file():
        raise FileNotFoundError(f"未找到 LPM 元数据文件: {META_JSON}")
    return json.loads(META_JSON.read_text(encoding="utf-8"))


def run_lpm_internal_histories(meta: dict) -> Tuple[dict, dict, List[Tuple[float, str]]]:
    """运行一次 64 子步 LPM v3 动力学积分，获取总接触力 Fm、动态变形 DTE、时变刚度 km 与模态频率。"""
    cfg = Stage1Config()
    m_h = Stage1LPM(cfg=cfg, case="healthy")
    m_m = Stage1LPM(cfg=cfg, case="missing")

    mod = m_h.compute_modal_frequencies(fix_pinion_rotation=True)
    f_hz = mod.frequencies_hz
    coupled_modes = [
        (float(f_hz[0]), rf"$f_{{n1}}$={f_hz[0]:.0f}Hz"),
        (float(f_hz[1]), rf"$f_{{n2}}$={f_hz[1]:.0f}Hz"),
        (float(f_hz[2]), rf"$f_{{n3}}$={f_hz[2]:.0f}Hz(近共振)"),
        (float(f_hz[3]), rf"小轮轴承模态 {f_hz[3]:.0f}Hz"),
    ]

    res_h = m_h.simulate(
        duration_s=0.65,
        fs_out_hz=SIM_FS_TARGET,
        solver="rk4",
        rk4_substeps=64,
        initial_phase_rad=float(meta.get("healthy_initial_phase_rad", 0.0)),
    )
    res_m = m_m.simulate(
        duration_s=0.65,
        fs_out_hz=SIM_FS_TARGET,
        solver="rk4",
        rk4_substeps=64,
        initial_phase_rad=float(meta["final_missing_initial_phase_rad"]),
    )
    return res_h, res_m, coupled_modes


def compute_contact_stats(res_h: dict, res_m: dict) -> dict:
    """从稳态段动力学结果中提取图注所需的接触变形/接触力关键数值（避免在图注中写死数字）。"""
    sh = (res_h["t"] >= SIM_TRIM_START_S) & (res_h["t"] <= SIM_TRIM_END_S)
    sm = (res_m["t"] >= SIM_TRIM_START_S) & (res_m["t"] <= SIM_TRIM_END_S)
    dte_h = res_h["DTE"][sh] * 1e6
    dte_m = res_m["DTE"][sm] * 1e6
    return {
        "h_dte_min_um": float(np.min(dte_h)),
        "h_dte_max_um": float(np.max(dte_h)),
        "h_fm_min_n": float(np.min(res_h["Fm"][sh])),
        "m_dte_min_um": float(np.min(dte_m)),
        "m_dte_max_um": float(np.max(dte_m)),
        "m_fm_max_n": float(np.max(res_m["Fm"][sm])),
    }


# ==============================================================================
# P02：模型对照页（6-DOF 集中参数模型原理示意 + 准静态双刚度/脱啮空程输入激励对照）
# ==============================================================================
def _draw_spring_2d(
    ax,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    coils: int = 5,
    amp: float = 0.045,
    color: str = "#334155",
    lw: float = 1.25,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    n_pts = coils * 2 + 4
    ts = np.linspace(0.0, 1.0, n_pts)
    xs, ys = [], []
    for idx, t in enumerate(ts):
        if idx in (0, 1, n_pts - 2, n_pts - 1):
            off = 0.0
        else:
            off = amp if (idx % 2 == 0) else -amp
        t_adj = (
            0.0
            if idx == 0
            else (0.14 if idx == 1 else (0.86 if idx == n_pts - 2 else (1.0 if idx == n_pts - 1 else 0.14 + 0.72 * (idx - 1) / (n_pts - 3))))
        )
        xs.append(x1 + t_adj * dx + off * nx)
        ys.append(y1 + t_adj * dy + off * ny)
    ax.plot(xs, ys, color=color, linewidth=lw, zorder=4)


def build_p02_model_figures(coupled_modes: List[Tuple[float, str]], stats: dict) -> Tuple[Path, Path]:
    """生成 P02 上下两张配对图：健康 LPM 原理与双刚度激励 vs 缺齿脱啮空程机理与激励突变。"""
    cfg = Stage1Config()
    tbl_h = load_stage1_fe_table("healthy", cfg=cfg)
    tbl_m = load_stage1_fe_table("missing", cfg=cfg)

    pitch_rad = 2.0 * math.pi / 29.0
    # 聚焦第 13.0 ~ 18.0 齿（中心为 15.5 缺齿槽中心）
    tooth_grid = np.linspace(13.0, 18.0, 600)
    phi_grid = tooth_grid * pitch_rad

    def interp_periodic(tbl, arr: np.ndarray, phi: np.ndarray) -> np.ndarray:
        p = np.mod(phi, tbl.period_rad) / tbl.dphase
        i0 = np.floor(p).astype(np.int64) % tbl.n_pts
        fr = p - np.floor(p)
        i1 = (i0 + 1) % tbl.n_pts
        return arr[i0] + fr * (arr[i1] - arr[i0])

    km_h = interp_periodic(tbl_h, tbl_h.km_n_m, phi_grid) * 1e-6
    ka_h = interp_periodic(tbl_h, tbl_h.ka_n_m, phi_grid) * 1e-6
    ste_h = interp_periodic(tbl_h, tbl_h.ste_m, phi_grid) * 1e6
    egap_h = interp_periodic(tbl_h, tbl_h.egap_m, phi_grid) * 1e6

    km_m = interp_periodic(tbl_m, tbl_m.km_n_m, phi_grid) * 1e-6
    ka_m = interp_periodic(tbl_m, tbl_m.ka_n_m, phi_grid) * 1e-6
    ste_m = interp_periodic(tbl_m, tbl_m.ste_m, phi_grid) * 1e6
    egap_m = interp_periodic(tbl_m, tbl_m.egap_m, phi_grid) * 1e6

    k_ymin, k_ymax = 85.0, 215.0
    e_ymin, e_ymax = -2.2, 11.5

    # ---------------- 上图：健康模型 6-DOF 原理示意 + 准静态双刚度/STE 输入 ----------------
    fig = plt.figure(figsize=(13.2, 5.45))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.18], left=0.03, right=0.98, bottom=0.11, top=0.92, wspace=0.20, hspace=0.38)
    ax_schem = fig.add_subplot(gs[:, 0])
    ax_k = fig.add_subplot(gs[0, 1])
    ax_e = fig.add_subplot(gs[1, 1], sharex=ax_k)

    ax_schem.set_xlim(-0.78, 2.35)
    ax_schem.set_ylim(-1.14, 1.15)
    ax_schem.set_aspect("equal")
    ax_schem.axis("off")

    c1_pos = (0.0, 0.12)
    c2_pos = (1.36, 0.12)
    r1_vis, r2_vis = 0.28, 0.62

    g1_circle = Circle(c1_pos, r1_vis, facecolor="#DBEAFE", edgecolor="#1D4ED8", linewidth=2.0, zorder=3)
    g2_circle = Circle(c2_pos, r2_vis, facecolor="#EFF6FF", edgecolor="#1E40AF", linewidth=2.2, zorder=3)
    g1_base = Circle(c1_pos, r1_vis * 0.93, facecolor="none", edgecolor="#3B82F6", linestyle="--", linewidth=1.0, zorder=4)
    g2_base = Circle(c2_pos, r2_vis * 0.93, facecolor="none", edgecolor="#3B82F6", linestyle="--", linewidth=1.0, zorder=4)
    ax_schem.add_patch(g1_circle)
    ax_schem.add_patch(g2_circle)
    ax_schem.add_patch(g1_base)
    ax_schem.add_patch(g2_base)
    ax_schem.scatter([c1_pos[0], c2_pos[0]], [c1_pos[1], c2_pos[1]], color="#1E3A8A", s=18, zorder=5)

    # 轴承弹簧示意（X/Y 向）
    _draw_spring_2d(ax_schem, (-0.58, 0.12), (-0.29, 0.12), coils=4, amp=0.035, color="#475569")
    _draw_spring_2d(ax_schem, (0.0, -0.48), (0.0, -0.17), coils=4, amp=0.035, color="#475569")
    _draw_spring_2d(ax_schem, (1.99, 0.12), (2.26, 0.12), coils=4, amp=0.035, color="#475569")
    _draw_spring_2d(ax_schem, (1.36, -0.80), (1.36, -0.51), coils=4, amp=0.035, color="#475569")
    ax_schem.plot([-0.60, -0.60], [0.02, 0.22], color="#0F172A", lw=2.0)
    ax_schem.plot([-0.10, 0.10], [-0.50, -0.50], color="#0F172A", lw=2.0)
    ax_schem.plot([2.27, 2.27], [0.02, 0.22], color="#0F172A", lw=2.0)
    ax_schem.plot([1.26, 1.46], [-0.82, -0.82], color="#0F172A", lw=2.0)

    # 啮合线弹簧阻尼与摩擦示意
    p_m1 = (0.19, 0.34)
    p_m2 = (0.77, -0.02)
    _draw_spring_2d(ax_schem, p_m1, p_m2, coils=5, amp=0.048, color="#DC2626", lw=1.6)
    ax_schem.annotate(
        r"啮合线 $\phi_m=-70^\circ$" + "\n" + r"双刚度 $k_a, k_l(\theta_1)$" + "\n" + r"阻尼 $\zeta_m=0.01$ | 摩擦 $\mu=0.08$",
        xy=(0.48, 0.16),
        xytext=(-0.72, 0.72),
        fontsize=8.1,
        color="#991B1B",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
        zorder=7,
    )

    ax_schem.text(
        0.0,
        0.46,
        "主动轮 G1 (Z1=29)\n(x1, y1, θ1)",
        ha="center",
        va="bottom",
        fontsize=7.9,
        fontweight="bold",
        color="#1E3A8A",
        zorder=6,
    )
    ax_schem.text(
        1.36,
        0.36,
        "从动轮 G2（中间轴, Z2=95）\n(x2, y2, θ2)",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color="#1E3A8A",
        zorder=6,
    )
    ax_schem.text(
        1.36,
        -0.12,
        "负载阻力矩 T2 = 10 N·m",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#1E40AF",
        zorder=6,
    )
    ax_schem.text(-0.74, -0.36, "轴承 ER-16K\nk = 1e8 N/m\nc1 = 700 N·s/m", fontsize=7.5, color="#334155")
    ax_schem.text(1.52, -0.80, "轴承 k = 1e8 N/m\nc2 = 1500 N·s/m", fontsize=7.5, color="#334155")

    mode_str = " / ".join(f"{m[0]:.1f}" for m in coupled_modes)
    info_box = (
        f"精确轮廓质量: m1={cfg.g1.mass:.3f} kg, m2={cfg.g2.mass:.3f} kg | 重合度 ε={cfg.contact_ratio:.3f}\n"
        f"耦合固有频率: {mode_str} Hz（对齐 Abaqus 846.5/1751.4 Hz）\n"
        f"数值链路: 0.15 s 稳态预热 + 102.4 kHz RK4 + 5400 Hz 零相位抗混叠 → 12800 Hz"
    )
    ax_schem.text(
        -0.72,
        -0.93,
        info_box,
        fontsize=7.6,
        color="#0F172A",
        va="top",
        linespacing=1.42,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9),
    )
    ax_schem.set_title("① 第一级直齿轮副 6-DOF 弯扭耦合集中参数动力学模型（Stage1LPM v3）", fontsize=10.4, fontweight="bold", loc="left")

    # 右上：健康双刚度
    ax_k.plot(tooth_grid, ka_h, color="#1D4ED8", linewidth=1.5, label=f"平均割线刚度 $k_a$（均值 {np.mean(ka_h):.1f} MN/m）")
    ax_k.plot(tooth_grid, km_h, color="#0EA5E9", linewidth=1.25, linestyle="--", label=f"局部切线刚度 $k_l$（均值 {np.mean(km_h):.1f} MN/m）")
    for k_t in range(13, 19):
        ax_k.axvline(k_t, color="#94A3B8", linestyle=":", linewidth=0.8)
    ax_k.set_ylim(k_ymin, k_ymax)
    ax_k.set_ylabel("啮合刚度 (MN/m)", fontsize=9.0)
    ax_k.set_title("② 健康基准输入激励：单/双齿区平滑周期交替双刚度曲线（#13~#17 齿窗口）", fontsize=9.8, fontweight="bold")
    ax_k.legend(loc="lower right", fontsize=8.0)
    ax_k.grid(True, alpha=0.25)

    # 右下：健康 STE 与几何轮廓空程
    ax_e.plot(tooth_grid, ste_h, color="#2563EB", linewidth=1.35, label="弹性静态传递误差 STE (μm)")
    ax_e.plot(tooth_grid, egap_h, color="#64748B", linewidth=1.2, linestyle="--", label="无载接触离散轮廓空程 $e_{\\mathrm{gap}}$ (μm)")
    for k_t in range(13, 19):
        ax_e.axvline(k_t, color="#94A3B8", linestyle=":", linewidth=0.8)
    ax_e.set_xlim(13.0, 18.0)
    ax_e.set_ylim(e_ymin, e_ymax)
    ax_e.set_xlabel("从动大齿轮啮合齿序号（1 齿距 = 2π/29 主动轮转角）", fontsize=9.0)
    ax_e.set_ylabel("位移激励 (μm)", fontsize=9.0)
    ax_e.set_title("③ 健康基准位移激励：无附加故障脱啮空程（与缺齿图严格同纵轴）", fontsize=9.8, fontweight="bold")
    ax_e.legend(loc="upper right", fontsize=8.0)
    ax_e.grid(True, alpha=0.25)

    p02_h = LPM_EXTRA_GRAPH_DIR / "LPM模型对照_图1_健康模型原理与双刚度激励.png"
    fig.savefig(p02_h, bbox_inches="tight")
    plt.close(fig)

    # ---------------- 下图：缺齿模型机理示意 + 刚度断崖跌落/+9.53 μm 几何空程 ----------------
    fig = plt.figure(figsize=(13.2, 5.45))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.18], left=0.06, right=0.98, bottom=0.12, top=0.92, wspace=0.20, hspace=0.38)
    ax_mech = fig.add_subplot(gs[:, 0])
    ax_km = fig.add_subplot(gs[0, 1])
    ax_em = fig.add_subplot(gs[1, 1], sharex=ax_km)

    # 左侧绘制 Abruzzo 分段非线性接触律 F_m(delta) 与缺齿三阶段演化框图
    delta_um = np.linspace(-10.0, max(4.2, stats["m_dte_max_um"] + 0.45), 500)
    delta_m = delta_um * 1e-6
    a1_ref = float(np.mean(tbl_h.a1_n_m))
    a2_ref = float(np.mean(tbl_h.a2_n_m2))
    fm_curve = np.where(delta_m > 0.0, np.maximum(0.0, (a1_ref + a2_ref * delta_m) * delta_m), 0.0)

    ax_mech.plot(delta_um, fm_curve, color="#DC2626", linewidth=2.2, label=r"Abruzzo 二次接触律 $F_{\mathrm{el}}=(a_1+a_2\delta)\delta$")
    ax_mech.axvspan(-10.0, 0.0, color="#FEF08A", alpha=0.35, label=r"脱啮空档区 $\delta \leq 0 \Rightarrow F_m = 0\ \mathrm{N}$")
    d_lo, d_hi = stats["h_dte_min_um"], stats["h_dte_max_um"]
    d_min, d_max = stats["m_dte_min_um"], stats["m_dte_max_um"]
    ax_mech.axvspan(d_lo, d_hi, color="#DBEAFE", alpha=0.55, label=f"健康稳态工作区 ({d_lo:.2f}~{d_hi:.2f} μm)")
    ax_mech.scatter([d_min, d_max], [0.0, float((a1_ref + a2_ref * d_max * 1e-6) * d_max * 1e-6)], color=["#B45309", "#991B1B"], s=48, zorder=6)
    ax_mech.annotate(
        f"#15 缺齿完全脱啮极值\nδ_min = {d_min:.2f} μm (Fm = 0 N)",
        xy=(d_min, 0.0),
        xytext=(-9.5, 135.0),
        fontsize=8.2,
        fontweight="bold",
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor="#F59E0B"),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.1),
    )
    f_imp_est = float((a1_ref + a2_ref * d_max * 1e-6) * d_max * 1e-6)
    ax_mech.annotate(
        f"#16 角外重啮合追赶碰撞\nδ_max = +{d_max:.2f} μm（含碰撞阻尼 Fm_max = {stats['m_fm_max_n']:.1f} N）",
        xy=(d_max, f_imp_est),
        xytext=(-4.6, 390.0),
        fontsize=8.2,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.1),
    )
    ax_mech.axhline(cfg.nominal_mesh_force_n, color="#475569", linestyle="--", linewidth=1.0, label="稳态均值法向力 149.4 N")
    ax_mech.set_xlim(-10.0, max(4.3, d_max + 0.45))
    ax_mech.set_ylim(-25.0, max(560.0, f_imp_est * 1.08))
    ax_mech.set_xlabel(r"有效啮合穿透变形 $\delta = \mathbf{v}_1^T\mathbf{q} - e_{\mathrm{gap}}(\theta_1)$ (μm)", fontsize=9.0)
    ax_mech.set_ylabel("弹性啮合接触力 (N)", fontsize=9.0)
    ax_mech.set_title("① 第 15 号齿全缺非线性接触机理：空程脱啮归零 → 自由加速追赶 → 重啮合冲击", fontsize=10.0, fontweight="bold")
    ax_mech.legend(loc="upper left", fontsize=7.8)
    ax_mech.grid(True, alpha=0.25)

    # 右上：缺齿双刚度断崖跌落
    ax_km.plot(tooth_grid, ka_h, color="#94A3B8", linewidth=1.0, linestyle=":", label="健康割线刚度基线")
    ax_km.plot(tooth_grid, ka_m, color="#DC2626", linewidth=1.55, label=f"缺齿割线刚度 $k_a$（谷值 {np.min(ka_m):.1f} MN/m）")
    ax_km.plot(tooth_grid, km_m, color="#F97316", linewidth=1.25, linestyle="--", label=f"缺齿切线刚度 $k_l$（谷值 {np.min(km_m):.1f} MN/m）")
    ax_km.axvspan(15.0, 16.0, color="#FEE2E2", alpha=0.55, zorder=0, label="#15 缺齿单齿失载区")
    for k_t in range(13, 19):
        ax_km.axvline(k_t, color="#94A3B8", linestyle=":", linewidth=0.8)
    ax_km.set_ylim(k_ymin, k_ymax)
    ax_km.set_ylabel("啮合刚度 (MN/m)", fontsize=9.0)
    ax_km.set_title("② 第 15 号齿全缺刚度激励：单齿啮合窗口双刚度同步断崖跌落", fontsize=9.8, fontweight="bold")
    ax_km.legend(loc="lower right", ncol=2, fontsize=7.6)
    ax_km.grid(True, alpha=0.25)

    # 右下：缺齿 +9.53 μm 几何脱啮空程
    ax_em.plot(tooth_grid, ste_m, color="#2563EB", linewidth=1.25, alpha=0.85, label="缺齿准静态弹性 STE (μm)")
    ax_em.plot(tooth_grid, egap_m, color="#DC2626", linewidth=1.65, label=f"缺齿无载接触空程 $e_{{\\mathrm{{gap}}}}$（峰值 +{tbl_m.max_fault_gap_m*1e6:.2f} μm）")
    ax_em.axvspan(15.0, 16.0, color="#FEF08A", alpha=0.48, zorder=0)
    for k_t in range(13, 19):
        ax_em.axvline(k_t, color="#94A3B8", linestyle=":", linewidth=0.8)
    pk_i = int(np.argmax(egap_m))
    ax_em.annotate(
        f"+{tbl_m.max_fault_gap_m*1e6:.2f} μm 几何脱啮空程",
        xy=(float(tooth_grid[pk_i]), float(egap_m[pk_i])),
        xytext=(16.15, 8.2),
        fontsize=8.2,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0),
    )
    ax_em.set_xlim(13.0, 18.0)
    ax_em.set_ylim(e_ymin, e_ymax)
    ax_em.set_xlabel("从动大齿轮啮合齿序号（每转 1 圈 T_mid = 0.1092 s 触发 1 次 #15 缺齿过啮合）", fontsize=9.0)
    ax_em.set_ylabel("位移激励 (μm)", fontsize=9.0)
    ax_em.set_title("③ 第 15 号齿全缺空程激励：准静态有限元精确提取 +9.53 μm 脱啮空程与重啮合斜率跳变", fontsize=9.8, fontweight="bold")
    ax_em.legend(loc="upper left", fontsize=7.8)
    ax_em.grid(True, alpha=0.25)

    p02_m = LPM_EXTRA_GRAPH_DIR / "LPM模型对照_图2_缺齿脱啮机理与空程激励.png"
    fig.savefig(p02_m, bbox_inches="tight")
    plt.close(fig)
    return p02_h, p02_m


# ==============================================================================
# 步骤 1 ~ 步骤 5（自适应 LPM 数据量程，同时健康与缺齿严格统一纵轴/色标）
# ==============================================================================
def run_step1(impact_centers: List[float]) -> Dict[str, Tuple[Path, Path]]:
    raw_cache = {}
    max_wave_pk = 0.0
    max_zoom_pk = 0.0

    for case_cn, fn, data_dir in [
        ("健康", HEALTHY_CSV, LPM_HEALTHY_DATA_DIR),
        ("缺齿", MISSING_CSV, LPM_MISSING_DATA_DIR),
    ]:
        all_data = {}
        rows = []
        for col, desc, color in CHANNELS_STEP1:
            t, acc, _, meta = load_simulation_csv(filename=fn, column=col, trim_start_s=0.0)
            all_data[col] = (t, acc, desc, color, meta)
            steady = (t >= SIM_TRIM_START_S) & (t <= SIM_TRIM_END_S)
            acc_st = acc[steady]
            pk = float(np.max(np.abs(acc_st)))
            max_wave_pk = max(max_wave_pk, pk)
            if col.startswith("RP2"):
                mz = (t >= 0.20) & (t <= 0.21)
                max_zoom_pk = max(max_zoom_pk, float(np.max(np.abs(acc[mz]))))
            rows.append(
                {
                    "通道": col,
                    "物理位置与方向": desc,
                    "总点数": len(t),
                    "稳态有效区间_s": f"{SIM_TRIM_START_S:.2f}~{SIM_TRIM_END_S:.3f}",
                    "稳态点数": int(np.sum(steady)),
                    "稳态均值_m_s2": round(float(np.mean(acc_st)), 2),
                    "稳态RMS_m_s2": round(float(np.sqrt(np.mean(acc_st**2))), 2),
                    "稳态峰值_m_s2": round(pk, 2),
                    "稳态峰峰值_m_s2": round(float(np.max(acc_st) - np.min(acc_st)), 2),
                }
            )
        pd.DataFrame(rows).to_csv(
            data_dir / f"LPM步骤1_{case_cn}四通道基础体检表.csv", index=False, encoding="utf-8-sig"
        )
        raw_cache[case_cn] = all_data

    wave_ylim = _nice_ceil(max_wave_pk * 1.11, 40.0)  # ~640 m/s^2
    zoom_ylim = _nice_ceil(max_zoom_pk * 1.18, 10.0)  # ~120 m/s^2
    yticks = np.linspace(-wave_ylim, wave_ylim, 5)

    out_figs = {}
    for case_cn, is_missing, graph_dir in [
        ("健康", False, LPM_HEALTHY_GRAPH_DIR),
        ("缺齿", True, LPM_MISSING_GRAPH_DIR),
    ]:
        all_data = raw_cache[case_cn]
        fig, axes = plt.subplots(4, 1, figsize=(12, 9.6), sharex=True, sharey=True)
        for ax, (col, desc, color) in zip(axes, CHANNELS_STEP1):
            t, acc, _, _, _ = all_data[col]
            steady = (t >= SIM_TRIM_START_S) & (t <= SIM_TRIM_END_S)
            st_rms = float(np.sqrt(np.mean(acc[steady] ** 2)))
            st_pk = float(np.max(np.abs(acc[steady])))
            ax.plot(t[steady], acc[steady], color=color, linewidth=0.65)
            if is_missing:
                for idx_imp, tc in enumerate(impact_centers):
                    lbl_imp = f"{len(impact_centers)} 次缺齿冲击时刻 (ΔT ≈ 0.1092 s)" if idx_imp == 0 else None
                    ax.axvline(tc, color="#b45309", linestyle=":", linewidth=0.95, alpha=0.75, label=lbl_imp)
                if col == "RP1_A1":
                    ax.legend(loc="upper right", fontsize=8.5)
            ax.set_ylim(-wave_ylim, wave_ylim)
            ax.set_yticks(yticks)
            ax.set_ylabel(r"加速度 ($\mathrm{m/s^2}$)", fontsize=9)
            ax.set_title(
                rf"{col} — {desc}    [稳态 RMS = {st_rms:.1f}, 峰值 = {st_pk:.1f} $\mathrm{{m/s^2}}$]",
                fontsize=10.0,
                fontweight="bold",
            )
            ax.grid(True, alpha=0.25)

        axes[-1].set_xlim(SIM_TRIM_START_S, SIM_TRIM_END_S)
        axes[-1].set_xticks(np.arange(0.05, 0.651, 0.05))
        axes[-1].set_xlabel(
            rf"仿真时间 (s)（稳态段 {SIM_TRIM_START_S:.2f}~{SIM_TRIM_END_S:.3f} s，保留原始时间刻度；LPM 统一纵轴 ±{wave_ylim:.0f} $\mathrm{{m/s^2}}$）",
            fontsize=9.5,
        )
        fault_tag = "（SS1.5-95 单齿全缺）" if is_missing else ""
        fig.suptitle(f"LPM {case_cn}仿真{fault_tag}四通道稳态时域波形对照（30 Hz，5 周期稳态段）", fontsize=13, fontweight="bold", y=0.995)
        fig.tight_layout()
        g1 = graph_dir / f"LPM步骤1_{case_cn}_图1_四通道稳态波形.png"
        fig.savefig(g1, bbox_inches="tight")
        plt.close(fig)

        # 图 2：时间步长检查与局部 10 ms 啮合周期
        t0, acc_rp2_y, _, _, _ = all_data["RP2_A2"]
        _, acc_rp2_x, _, _, _ = all_data["RP2_A1"]
        dt_us = np.diff(t0) * 1e6
        ideal_dt_us = 1e6 / SIM_FS_TARGET

        fig, axes = plt.subplots(2, 1, figsize=(12, 6.6))
        axes[0].plot(t0[1:], dt_us, color="#1f77b4", linewidth=0.7, label="LPM RK4 降采样实际输出时间步长")
        axes[0].axhline(ideal_dt_us, color="#d62728", linestyle="--", linewidth=1.1, label=f"理想等间隔步长 ({ideal_dt_us:.3f} μs = 1/12800 s)")
        axes[0].set_ylim(ideal_dt_us - 0.05, ideal_dt_us + 0.05)
        axes[0].set_title(
            f"预处理检查 1：{case_cn}仿真时间步长均匀性（范围 {dt_us.min():.3f} ~ {dt_us.max():.3f} μs）——严格等间隔采样",
            fontsize=10.5,
            fontweight="bold",
        )
        axes[0].set_xlabel("仿真时间 (s)", fontsize=9)
        axes[0].set_ylabel("相邻采样步长 (μs)", fontsize=9)
        axes[0].set_xlim(SIM_TRIM_START_S, SIM_TRIM_END_S)
        axes[0].legend(loc="upper right", fontsize=9)
        axes[0].grid(True, alpha=0.3)

        mask_zoom = (t0 >= 0.20) & (t0 <= 0.21)
        t_ms = (t0[mask_zoom] - 0.20) * 1000.0
        axes[1].plot(t_ms, acc_rp2_y[mask_zoom], color="#9467bd", linewidth=1.2, label="RP2_A2（中间轴 Y向·切向）")
        axes[1].plot(t_ms, acc_rp2_x[mask_zoom], color="#2ca02c", linewidth=1.0, alpha=0.85, label="RP2_A1（中间轴 X向·径向）")
        tm1_ms = 1000.0 / FM1
        for k in range(1, 9):
            axes[1].axvline(k * tm1_ms, color="#888888", linestyle=":", linewidth=0.9, alpha=0.7)
        zoom_title = (
            rf"预处理检查 2：缺齿相邻两次冲击之间的平稳啮合段 10 ms 放大（$T_{{m1}} \approx 1.15\ \mathrm{{ms}}$，冲击已完全衰减）"
            if is_missing
            else rf"预处理检查 2：稳态局部 10 ms 放大（竖虚线间距 = 1 个啮合周期 $T_{{m1}} = 1/870\ \mathrm{{s}} \approx 1.15\ \mathrm{{ms}}$）"
        )
        axes[1].set_title(zoom_title, fontsize=10.5, fontweight="bold")
        axes[1].set_xlabel(
            "相对时间 (ms)（非冲击常规啮合窗口 0.20 ~ 0.21 s，第 1 与第 2 次冲击之间）"
            if is_missing
            else "相对时间 (ms)（非冲击常规啮合窗口 0.20 ~ 0.21 s）",
            fontsize=9,
        )
        axes[1].set_ylabel(r"加速度 ($\mathrm{m/s^2}$)", fontsize=9)
        axes[1].set_xlim(0.0, 10.0)
        axes[1].set_ylim(-zoom_ylim, zoom_ylim)
        axes[1].legend(loc="upper right", fontsize=9)
        axes[1].grid(True, alpha=0.25)

        fig.tight_layout()
        g2 = graph_dir / f"LPM步骤1_{case_cn}_图2_时间步长与局部周期.png"
        fig.savefig(g2, bbox_inches="tight")
        plt.close(fig)
        out_figs[case_cn] = (g1, g2)
    return out_figs


def run_step2() -> Dict[str, Tuple[Path, Path]]:
    cache = {}
    max_dim = 0.0
    max_nodim = 0.0
    max_hist_density = 0.0

    for case_cn, fn, data_dir in [
        ("健康", HEALTHY_CSV, LPM_HEALTHY_DATA_DIR),
        ("缺齿", MISSING_CSV, LPM_MISSING_DATA_DIR),
    ]:
        signals = {}
        rows = []
        for col, short_label, _ in CHANNELS_STEP2:
            _, x = load_simulation_steady_uniform(filename=fn, column=col)
            signals[col] = x
            rms = float(np.sqrt(np.mean(x**2)))
            peak = float(np.max(np.abs(x)))
            p2p = float(np.max(x) - np.min(x))
            mean_abs = float(np.mean(np.abs(x)))
            kurt = float(kurtosis(x, fisher=False))
            crest = peak / rms if rms > 0 else 0.0
            impulse = peak / mean_abs if mean_abs > 0 else 0.0
            max_dim = max(max_dim, p2p)
            max_nodim = max(max_nodim, kurt, crest, impulse)
            if col in ("RP2_A2", "RP1_A2"):
                z = x / np.std(x)
                hist_vals, _ = np.histogram(z, bins=80, range=(-6, 6), density=True)
                max_hist_density = max(max_hist_density, float(np.max(hist_vals)))
            rows.append(
                {
                    "通道": col,
                    "标签": short_label.replace("\n", " "),
                    "有效值RMS_m_s2": round(rms, 2),
                    "峰值_m_s2": round(peak, 2),
                    "峰峰值_m_s2": round(p2p, 2),
                    "峭度": round(kurt, 3),
                    "峰值因子": round(crest, 3),
                    "脉冲因子": round(impulse, 3),
                }
            )
        df = pd.DataFrame(rows)
        df.to_csv(data_dir / f"LPM步骤2_{case_cn}时域特征表.csv", index=False, encoding="utf-8-sig")
        cache[case_cn] = (df, signals)

    dim_ylim = _nice_ceil(max_dim * 1.15, 50.0)       # ~1300 m/s^2
    nodim_ylim = _nice_ceil(max_nodim * 1.40, 0.5)    # ~7.0（留足右上角图例空间）
    hist_ylim = _nice_ceil(max(max_hist_density, 0.42) * 1.12, 0.05)

    out_figs = {}
    z_grid = np.linspace(-6, 6, 480)
    normal_pdf = norm.pdf(z_grid, 0, 1)

    for case_cn, is_missing, graph_dir in [
        ("健康", False, LPM_HEALTHY_GRAPH_DIR),
        ("缺齿", True, LPM_MISSING_GRAPH_DIR),
    ]:
        df, signals = cache[case_cn]
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
        x_pos = np.arange(len(CHANNELS_STEP2))
        width = 0.25
        x_labels = [c[1] for c in CHANNELS_STEP2]

        ax = axes[0]
        b1 = ax.bar(x_pos - width, df["有效值RMS_m_s2"], width, label="有效值 RMS", color="#1f77b4")
        b2 = ax.bar(x_pos, df["峰值_m_s2"], width, label="峰值 Peak", color="#ff7f0e")
        b3 = ax.bar(x_pos + width, df["峰峰值_m_s2"], width, label="峰峰值 Peak-to-Peak", color="#2ca02c")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=9.5)
        ax.set_ylabel(r"加速度 ($\mathrm{m/s^2}$)", fontsize=10)
        ax.set_title(
            "有量纲指标（RMS 平稳，中间轴 RP2 峰值显著跃升）" if is_missing else "有量纲指标（反映振动整体强弱，健康/缺齿同纵轴）",
            fontsize=11.0,
            fontweight="bold",
        )
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(True, axis="y", alpha=0.3)
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + dim_ylim * 0.015, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8)
        ax.set_ylim(0, dim_ylim)

        ax = axes[1]
        b4 = ax.bar(x_pos - width, df["峭度"], width, label="峭度 Kurtosis", color="#9467bd")
        b5 = ax.bar(x_pos, df["峰值因子"], width, label="峰值因子 Crest", color="#d62728")
        b6 = ax.bar(x_pos + width, df["脉冲因子"], width, label="脉冲因子 Impulse", color="#17becf")
        ax.axhline(3.0, color="#9467bd", linestyle="--", linewidth=1.1, alpha=0.75, label="标准正态峭度基准 = 3.0")
        ax.axhline(1.5, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.75, label="纯正弦波峭度基准 = 1.5")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=9.5)
        ax.set_ylabel("无量纲比值", fontsize=10)
        ax.set_title(
            "无量纲指标（RP2 峰值因子与脉冲因子显著抬升）" if is_missing else "无量纲指标（反映波形尖锐度，健康/缺齿同纵轴）",
            fontsize=11.0,
            fontweight="bold",
        )
        ax.legend(fontsize=8.3, loc="upper right")
        ax.grid(True, axis="y", alpha=0.3)
        for bars in (b4, b5, b6):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + nodim_ylim * 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, nodim_ylim)

        fig.suptitle(
            f"LPM {case_cn}仿真（30 Hz 稳态段 {SIM_TRIM_START_S:.2f}~{SIM_TRIM_END_S:.3f} s"
            + (" · SS1.5-95 单齿全缺" if is_missing else "")
            + "）时域特征",
            fontsize=13,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout()
        g1 = graph_dir / f"LPM步骤2_{case_cn}_图1_时域指标对比.png"
        fig.savefig(g1, bbox_inches="tight")
        plt.close(fig)

        # 图 2：标准化概率分布
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharex=True, sharey=True)
        z_max_rp2 = float(np.max(np.abs(signals["RP2_A2"] / np.std(signals["RP2_A2"]))))
        focus = [
            (
                "RP2_A2",
                f"主力监测通道：RP2_A2（中间轴 Y向·缺齿延伸至 ±{z_max_rp2:.1f}σ 重尾）" if is_missing else "主力监测通道：RP2_A2（中间轴 Y向）",
                "#9467bd",
            ),
            ("RP1_A2", "对照通道：RP1_A2（输入轴 Y向）", "#d62728"),
        ]
        for ax, (col, title, color) in zip(axes, focus):
            x = signals[col]
            z = x / np.std(x)
            k_val = float(kurtosis(x, fisher=False))
            ax.hist(
                z,
                bins=80,
                range=(-6, 6),
                density=True,
                color=color,
                alpha=0.55,
                edgecolor="white",
                linewidth=0.3,
                label=f"LPM {case_cn}分布 (峭度={k_val:.2f})",
            )
            ax.plot(z_grid, normal_pdf, color="black", linestyle="--", linewidth=1.4, label="标准正态分布 (峭度=3.00)")
            ax.set_title(title, fontsize=10.6, fontweight="bold")
            ax.set_xlabel(r"标准化加速度 ($x / \sigma$，单位：倍标准差)", fontsize=9.5)
            ax.set_xlim(-6.0, 6.0)
            ax.set_ylim(0, hist_ylim)
            ax.legend(loc="upper right", fontsize=8.8)
            ax.grid(True, alpha=0.25)
        axes[0].set_ylabel("概率密度", fontsize=9.5)
        fig.suptitle(
            f"LPM {case_cn}仿真标准化分布：常规啮合分布外侧延伸出重尾脉冲，推高峭度与峰值因子"
            if is_missing
            else f"LPM {case_cn}仿真标准化分布：稳态周期啮合谐波叠加形态（无超 ±3σ 冲击尾）",
            fontsize=12.0,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout()
        g2 = graph_dir / f"LPM步骤2_{case_cn}_图2_概率分布与峭度.png"
        fig.savefig(g2, bbox_inches="tight")
        plt.close(fig)
        out_figs[case_cn] = (g1, g2)
    return out_figs


def run_step3(coupled_modes: List[Tuple[float, str]]) -> Dict[str, Tuple[Path, Path]]:
    def peak_near(freqs: np.ndarray, amp: np.ndarray, target_hz: float, tol_hz: float = 2.5) -> float:
        m = np.abs(freqs - target_hz) <= tol_hz
        return float(np.max(amp[m])) if np.any(m) else 0.0

    def sideband_mean(freqs: np.ndarray, amp: np.ndarray, center_hz: float, orders: int = 3) -> float:
        vals = []
        for k in range(1, orders + 1):
            vals.append(peak_near(freqs, amp, center_hz - k * F_MID, tol_hz=1.5))
            vals.append(peak_near(freqs, amp, center_hz + k * F_MID, tol_hz=1.5))
        return float(np.mean(vals))

    cache = {}
    rp1_max, rp2_max = 0.0, 0.0
    zoom_peaks = {("RP2_A2", 870.0): 0.0, ("RP2_A2", 1740.0): 0.0, ("RP1_A2", 870.0): 0.0, ("RP1_A2", 1740.0): 0.0}

    for case_cn, fn, data_dir in [
        ("健康", HEALTHY_CSV, LPM_HEALTHY_DATA_DIR),
        ("缺齿", MISSING_CSV, LPM_MISSING_DATA_DIR),
    ]:
        spectra = {}
        rows = []
        for col, desc, color in CHANNELS_SHORT:
            _, x = load_simulation_steady_uniform(filename=fn, column=col)
            win = np.hanning(len(x))
            a = np.abs(np.fft.rfft(x * win, n=NFFT_PADDED)) * (2.0 / np.sum(win))
            f = np.fft.rfftfreq(NFFT_PADDED, d=1.0 / SIM_FS_TARGET)
            spectra[col] = (f, a, desc, color)

            m64 = f <= 6400.0
            if col.startswith("RP1"):
                rp1_max = max(rp1_max, float(np.max(a[m64])))
            else:
                rp2_max = max(rp2_max, float(np.max(a[m64])))

            if col in ("RP2_A2", "RP1_A2"):
                for fc in (870.0, 1740.0):
                    mz = (f >= fc - 50.0) & (f <= fc + 50.0)
                    zoom_peaks[(col, fc)] = max(zoom_peaks[(col, fc)], float(np.max(a[mz])))

            a_h = [peak_near(f, a, k * FM1) for k in range(1, 7)]
            sb1 = sideband_mean(f, a, FM1)
            sb2 = sideband_mean(f, a, 2 * FM1)
            rows.append(
                {
                    "通道": col,
                    "方向": desc,
                    "1fm1_870Hz幅值": round(a_h[0], 2),
                    "2fm1_1740Hz幅值": round(a_h[1], 2),
                    "3fm1_2610Hz幅值": round(a_h[2], 2),
                    "4fm1_3480Hz幅值": round(a_h[3], 2),
                    "5fm1_4350Hz幅值": round(a_h[4], 2),
                    "6fm1_5220Hz幅值": round(a_h[5], 2),
                    "1fm1两侧边频均值": round(sb1, 2),
                    "2fm1两侧边频均值": round(sb2, 2),
                    "2fm1边频比_%": round(sb2 / a_h[1] * 100.0, 2) if a_h[1] > 0 else 0.0,
                }
            )
        df = pd.DataFrame(rows)
        tag_tbl = "频域特征基线表" if case_cn == "健康" else "频域特征表"
        df.to_csv(data_dir / f"LPM步骤3_{case_cn}{tag_tbl}.csv", index=False, encoding="utf-8-sig")
        cache[case_cn] = (df, spectra)

    rp1_ylim = _nice_ceil(rp1_max * 1.16, 20.0)  # ~200 m/s^2
    rp2_ylim = _nice_ceil(rp2_max * 1.18, 8.0)   # ~64 or 72 m/s^2
    zoom_ylims = {k: _nice_ceil(v * 1.18, 4.0) for k, v in zoom_peaks.items()}
    fn3_hz = coupled_modes[2][0]

    out_figs = {}
    harmonics = [(k * FM1, rf"${k}f_{{m1}}$={int(k*FM1)}") for k in range(1, 8)]

    for case_cn, is_missing, graph_dir in [
        ("健康", False, LPM_HEALTHY_GRAPH_DIR),
        ("缺齿", True, LPM_MISSING_GRAPH_DIR),
    ]:
        df, spectra = cache[case_cn]
        sb_ratio_rp2 = float(df.loc[df["通道"] == "RP2_A2", "2fm1边频比_%"].iloc[0])

        fig, axes = plt.subplots(4, 1, figsize=(13.0, 10.0), sharex=True)
        for idx, (col, desc, color) in enumerate(CHANNELS_SHORT):
            ax = axes[idx]
            f, a, _, _ = spectra[col]
            m = f <= 6400.0
            ax.plot(f[m], a[m], color=color, linewidth=0.9)
            ylim = rp1_ylim if col.startswith("RP1") else rp2_ylim
            ax.set_ylim(0, ylim)
            ax.set_yticks(np.linspace(0, ylim, 5))
            ax.set_ylabel(r"幅值 ($\mathrm{m/s^2}$)", fontsize=9)
            ax.set_title(f"{col} — {desc}", fontsize=10.5, fontweight="bold")
            ax.grid(True, alpha=0.25)
            ax.axvspan(4000.0, 6000.0, color="#f1f5f9", alpha=0.75, zorder=0)

            for hf, hlabel in harmonics:
                ax.axvline(hf, color="#dc2626", linestyle="--", linewidth=0.85, alpha=0.58)
                if idx == 0:
                    if hf > 5800:
                        ax.text(hf - 25, ylim * 0.90, hlabel, color="#dc2626", fontsize=7.8, va="top", ha="right")
                    else:
                        ax.text(hf + 22, ylim * 0.90, hlabel, color="#dc2626", fontsize=7.8, va="top")

            for mf, mlabel in coupled_modes:
                ax.axvline(mf, color="#0284c7", linestyle="-.", linewidth=0.85, alpha=0.55)
                if idx == 3:
                    y_pos = ylim * 0.86 if abs(mf - coupled_modes[1][0]) > 1.0 else ylim * 0.68
                    ax.text(mf + 20, y_pos, mlabel, color="#0369a1", fontsize=7.6, va="top")

        axes[-1].set_xlim(0, 6400.0)
        axes[-1].set_xticks(np.arange(0, 6401, 500))
        axes[-1].set_xlabel(
            "频率 (Hz)（缺齿脱啮与碰撞冲击在各阶啮合谐波两侧及共振带激发出清晰密集调制边频簇）"
            if is_missing
            else "频率 (Hz)（红虚线：啮合倍频 1~7fm1；蓝点划线：LPM 线性化耦合模态频率；灰底：4~6 kHz 高频模态区）",
            fontsize=9.2,
        )
        fig.suptitle(
            f"LPM {case_cn}仿真（30 Hz 稳态段 · SS1.5-95 单齿全缺）四通道全频谱 0 ~ 6400 Hz"
            if is_missing
            else f"LPM {case_cn}仿真（30 Hz 稳态段）四通道全频谱 0 ~ 6400 Hz（完整奈奎斯特带宽 + 模态标定）",
            fontsize=13,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout()
        g1 = graph_dir / f"LPM步骤3_{case_cn}_图1_四通道全频谱.png"
        fig.savefig(g1, bbox_inches="tight")
        plt.close(fig)

        # 图 2：边频带放大
        fig, axes = plt.subplots(2, 2, figsize=(13, 7.6))
        focus_rows = [
            ("RP2_A2", "主力监测通道：RP2_A2（中间轴 Y向·缺齿所在轴）", "#9467bd"),
            ("RP1_A2", "对照通道：RP1_A2（输入轴 Y向）", "#d62728"),
        ]
        centers = [
            (FM1, r"一级啮合基频 $f_{m1}=870\ \mathrm{Hz}$ 两侧（±50 Hz）"),
            (
                2 * FM1,
                rf"二倍啮合频率 $2f_{{m1}}=1740\ \mathrm{{Hz}}$ 两侧（±50 Hz，边频比跃升至 {sb_ratio_rp2:.2f}%）"
                if is_missing
                else rf"二倍啮合频率 $2f_{{m1}}=1740\ \mathrm{{Hz}}$ 两侧（±50 Hz，紧邻 $f_{{n3}}={fn3_hz:.1f}\ \mathrm{{Hz}}$）",
            ),
        ]
        for r_idx, (col, r_title, color) in enumerate(focus_rows):
            f, a, _, _ = spectra[col]
            for c_idx, (fc, c_title) in enumerate(centers):
                ax = axes[r_idx, c_idx]
                m = (f >= fc - 50.0) & (f <= fc + 50.0)
                ax.plot(f[m], a[m], color=color, linewidth=1.25)
                ax.set_ylim(0, zoom_ylims[(col, fc)])
                ax.axvline(fc, color="#d62728", linestyle="--", linewidth=1.2, label=f"中心 {fc:.0f} Hz")
                if fc == 1740.0:
                    ax.axvline(fn3_hz, color="#0284c7", linestyle="-.", linewidth=1.0, alpha=0.8, label=rf"3阶耦合模态 $f_{{n3}}={fn3_hz:.1f}\ \mathrm{{Hz}}$")
                for k in (-3, -2, -1, 1, 2, 3):
                    fsb = fc + k * F_MID
                    lbl = r"理论缺齿边频 $\pm n f_{\mathrm{mid}}$ ($\pm 9.16\ \mathrm{Hz}$)" if k == 1 else None
                    ax.axvline(fsb, color="#1f77b4", linestyle=":", linewidth=1.0, alpha=0.75, label=lbl)
                ax.set_xlim(fc - 50.0, fc + 50.0)
                ax.set_xticks(np.arange(fc - 50.0, fc + 51.0, 10.0))
                ax.set_title(f"{r_title}\n{c_title}", fontsize=9.6, fontweight="bold")
                ax.grid(True, alpha=0.25)
                if r_idx == 1:
                    ax.set_xlabel("频率 (Hz)", fontsize=9.5)
                if c_idx == 0:
                    ax.set_ylabel(r"幅值 ($\mathrm{m/s^2}$)", fontsize=9.5)
                if r_idx == 0 and c_idx == 1:
                    ax.legend(loc="upper right", fontsize=8.0)

        fig.suptitle(
            rf"LPM {case_cn}仿真边频带放大（与健康严格同纵轴）：蓝点线处（$f_c \pm n \times 9.16\ \mathrm{{Hz}}$）浮现清晰等距边频簇"
            if is_missing
            else rf"LPM {case_cn}仿真边频带基线检查（与缺齿严格同纵轴）：蓝点线处（$f_c \pm n \times 9.16\ \mathrm{{Hz}}$）平贴底噪无调制峰",
            fontsize=12.2,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout()
        g2 = graph_dir / f"LPM步骤3_{case_cn}_图2_边频带放大.png"
        fig.savefig(g2, bbox_inches="tight")
        plt.close(fig)
        out_figs[case_cn] = (g1, g2)
    return out_figs


def run_step4(impact_centers: List[float]) -> Dict[str, Tuple[Path, Path]]:
    pad_start_s, pad_end_s = 0.032, 0.6495
    steady_start_s, steady_end_s = 0.050, 0.645

    def bandpass_and_envelope(fn: str, col: str):
        t_raw, acc_raw, _, _ = load_simulation_csv(filename=fn, column=col, trim_start_s=0.0, trim_end_s=None)
        t_pad = np.arange(pad_start_s, min(pad_end_s, float(t_raw[-1])), 1.0 / SIM_FS_TARGET)
        x_pad = np.interp(t_pad, t_raw, acc_raw)
        st_mask = (t_pad >= steady_start_s) & (t_pad <= steady_end_s)
        x_pad = x_pad - float(np.mean(x_pad[st_mask]))
        nyq = 0.5 * SIM_FS_TARGET
        b, a = butter(4, [BAND_LOW / nyq, BAND_HIGH / nyq], btype="bandpass")
        xf_pad = filtfilt(b, a, x_pad)
        t = t_pad[st_mask]
        x_filt = xf_pad[st_mask]
        fk = float(kurtosis(x_filt, fisher=False))
        env = np.abs(hilbert(x_filt))
        env0 = env - float(np.mean(env))
        win = np.hanning(len(env0))
        env_amp = np.abs(np.fft.rfft(env0 * win, n=NFFT_PADDED)) * (2.0 / np.sum(win))
        freqs = np.fft.rfftfreq(NFFT_PADDED, d=1.0 / SIM_FS_TARGET)
        return t, x_filt, env, fk, freqs, env_amp

    def peak_near(freqs: np.ndarray, amp: np.ndarray, target_hz: float, tol_hz: float = 1.5) -> float:
        m = np.abs(freqs - target_hz) <= tol_hz
        return float(np.max(amp[m])) if np.any(m) else 0.0

    def true_bg_floor(freqs: np.ndarray, amp: np.ndarray) -> float:
        m = (freqs >= 3.0) & (freqs <= 60.0)
        for k in range(1, 7):
            m &= np.abs(freqs - k * F_MID) > 2.8
        m &= np.abs(freqs - F_IN) > 2.8
        return float(np.mean(amp[m]))

    cache = {}
    fig1_wave_max = 0.0
    fig1_spec_max = 0.0
    rp1_spec_max = 0.0
    rp2_spec_max = 0.0

    for case_cn, fn, data_dir in [
        ("健康", HEALTHY_CSV, LPM_HEALTHY_DATA_DIR),
        ("缺齿", MISSING_CSV, LPM_MISSING_DATA_DIR),
    ]:
        results = {}
        rows = []
        for col, desc, color in CHANNELS_SHORT:
            t, xf, env, fk, f_env, a_env = bandpass_and_envelope(fn, col)
            results[col] = (t, xf, env, fk, f_env, a_env, desc, color)
            m60 = (f_env >= 0.5) & (f_env <= 60.0)
            s_max = float(np.max(a_env[m60]))
            if col.startswith("RP1"):
                rp1_spec_max = max(rp1_spec_max, s_max)
            else:
                rp2_spec_max = max(rp2_spec_max, s_max)
            if col == "RP2_A2":
                fig1_wave_max = max(fig1_wave_max, float(np.max(env)), float(np.max(np.abs(xf))))
                fig1_spec_max = max(fig1_spec_max, s_max)

            bg = true_bg_floor(f_env, a_env)
            a_1x = peak_near(f_env, a_env, 1 * F_MID)
            a_2x = peak_near(f_env, a_env, 2 * F_MID)
            a_3x = peak_near(f_env, a_env, 3 * F_MID)
            a_in = peak_near(f_env, a_env, F_IN)
            rows.append(
                {
                    "通道": col,
                    "方向": desc,
                    "解调频带_Hz": f"{int(BAND_LOW)}-{int(BAND_HIGH)}",
                    "带通滤波峭度": round(fk, 2),
                    "1x中间轴_9.16Hz": round(a_1x, 4),
                    "2x中间轴_18.32Hz": round(a_2x, 4),
                    "3x中间轴_27.47Hz": round(a_3x, 4),
                    "输入轴_30Hz": round(a_in, 4),
                    "纯背景底噪": round(bg, 4),
                    "9.16Hz峰噪比": round(a_1x / bg, 2) if bg > 0 else 0.0,
                }
            )
        df = pd.DataFrame(rows)
        tag_tbl = "包络特征基线表" if case_cn == "健康" else "包络特征表"
        df.to_csv(data_dir / f"LPM步骤4_{case_cn}{tag_tbl}.csv", index=False, encoding="utf-8-sig")
        cache[case_cn] = (df, results)

    wave_ylim = _nice_ceil(fig1_wave_max * 1.18, 4.0)    # ~24 m/s^2
    spec1_ylim = _nice_ceil(fig1_spec_max * 1.46, 0.1)   # ~1.5 m/s^2（留足右上角图例空间）
    rp1_ylim = _nice_ceil(rp1_spec_max * 1.16, 0.4)      # ~4.4 m/s^2
    rp2_ylim = _nice_ceil(rp2_spec_max * 1.22, 0.2)      # ~1.4 m/s^2

    out_figs = {}
    for case_cn, is_missing, graph_dir in [
        ("健康", False, LPM_HEALTHY_GRAPH_DIR),
        ("缺齿", True, LPM_MISSING_GRAPH_DIR),
    ]:
        df, results = cache[case_cn]
        t, x_filt, env, filt_kurt, f_env, a_env, _, _ = results["RP2_A2"]

        fig, axes = plt.subplots(2, 1, figsize=(12.2, 6.8))
        axes[0].plot(
            t,
            x_filt,
            color="#9467bd",
            alpha=0.55,
            linewidth=0.7,
            label=f"① 优选频带滤波波 ({int(BAND_LOW)}~{int(BAND_HIGH)} Hz，峭度 = {filt_kurt:.2f})",
        )
        axes[0].plot(t, env, color="#d62728", linewidth=1.45, label=f"② 希尔伯特提取的包络外轮廓（LPM {case_cn}）")
        if is_missing:
            for idx_i, tc in enumerate(impact_centers):
                axes[0].axvline(tc, color="#b45309", linestyle=":", linewidth=0.95, alpha=0.7)
                axes[0].text(tc + 0.003, -wave_ylim * 0.88, f"冲击#{idx_i+1}", color="#b45309", fontsize=8.3, fontweight="bold")
            axes[0].text(
                0.012,
                0.93,
                f"避开 1740 Hz 与 2610 Hz 强啮合载波后，2000~2500 Hz 带内清晰剥离出 {len(impact_centers)} 次周期性针状冲击脉冲",
                transform=axes[0].transAxes,
                fontsize=8.2,
                va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor="#f59e0b", alpha=0.92),
            )
        axes[0].set_title(f"LPM {case_cn}主力通道 RP2_A2：优选频带（2000~2500 Hz）包络提取", fontsize=11, fontweight="bold")
        axes[0].set_xlabel(
            f"仿真时间 (s)（稳态段 {steady_start_s:.2f} ~ {steady_end_s:.3f} s，冲击间隔 ΔT ≈ 0.1092 s）"
            if is_missing
            else rf"仿真时间 (s)（全稳态段 {steady_start_s:.2f} ~ {steady_end_s:.3f} s，与缺齿同纵轴 ±{wave_ylim:.0f} $\mathrm{{m/s^2}}$）",
            fontsize=9.5,
        )
        axes[0].set_ylabel(r"加速度 ($\mathrm{m/s^2}$)", fontsize=9.5)
        axes[0].set_xlim(steady_start_s, steady_end_s)
        axes[0].set_ylim(-wave_ylim, wave_ylim)
        axes[0].legend(loc="upper right", fontsize=8.8)
        axes[0].grid(True, alpha=0.25)

        m60 = f_env <= 60.0
        axes[1].plot(f_env[m60], a_env[m60], color="#d62728", linewidth=1.35)
        axes[1].set_ylim(0, spec1_ylim)
        for k in range(1, 7):
            fx = k * F_MID
            lbl = r"理论缺齿冲击谐波簇 $k \times f_{\mathrm{mid}}$ (9.16 Hz 整数倍)" if k == 1 else None
            axes[1].axvline(fx, color="#1f77b4", linestyle="--", linewidth=1.0, alpha=0.8, label=lbl)
            tag_x = f"{k}x={fx:.1f}" if is_missing else f"{k}x"
            axes[1].text(fx + 0.35, spec1_ylim * 0.69, tag_x, color="#1f77b4", fontsize=8.0, va="bottom")
        axes[1].axvline(F_IN, color="#2ca02c", linestyle=":", linewidth=1.1, alpha=0.85, label="输入轴转频 30.0 Hz")
        rp2_snr = float(df.loc[df["通道"] == "RP2_A2", "9.16Hz峰噪比"].iloc[0])
        axes[1].set_title(
            f"③ RP2_A2 LPM {case_cn}包络谱（0 ~ 60 Hz，与{'健康' if is_missing else '缺齿'}同纵轴），9.16 Hz 峰噪比 {rp2_snr:.2f}",
            fontsize=10.8,
            fontweight="bold",
        )
        axes[1].set_xlabel("包络频率 (Hz)", fontsize=9.5)
        axes[1].set_ylabel(r"包络幅值 ($\mathrm{m/s^2}$)", fontsize=9.5)
        axes[1].set_xlim(0, 60.0)
        axes[1].set_xticks(np.arange(0, 61, 5))
        axes[1].legend(loc="upper right", fontsize=8.5)
        axes[1].grid(True, alpha=0.25)

        fig.tight_layout()
        g1 = graph_dir / f"LPM步骤4_{case_cn}_图1_包络解调过程_RP2_A2.png"
        fig.savefig(g1, bbox_inches="tight")
        plt.close(fig)

        # 图 2：四通道包络谱
        fig, axes = plt.subplots(4, 1, figsize=(12.2, 9.4), sharex=True)
        for idx, (col, desc, color) in enumerate(CHANNELS_SHORT):
            ax = axes[idx]
            _, _, _, fk, f_e, a_e, _, _ = results[col]
            snr_val = float(df.loc[df["通道"] == col, "9.16Hz峰噪比"].iloc[0])
            m = f_e <= 60.0
            ax.plot(f_e[m], a_e[m], color=color, linewidth=1.25)
            ylim = rp1_ylim if col.startswith("RP1") else rp2_ylim
            ax.set_ylim(0, ylim)
            ax.set_yticks(np.linspace(0, ylim, 5))
            ax.set_ylabel(r"包络幅值 ($\mathrm{m/s^2}$)", fontsize=9)
            ax.set_title(
                f"{col} — {desc}    [2000~2500 Hz 滤波峭度 = {fk:.2f} | 9.16 Hz 峰噪比 = {snr_val:.2f}]",
                fontsize=10.0,
                fontweight="bold",
            )
            ax.grid(True, alpha=0.25)
            for k in range(1, 7):
                fx = k * F_MID
                ax.axvline(fx, color="#1f77b4", linestyle="--", linewidth=0.85, alpha=0.68)
                if idx == 0:
                    ax.text(fx + 0.35, ylim * 0.88, f"{k}f_mid", color="#1f77b4", fontsize=7.8, va="top")
            ax.axvline(F_IN, color="#2ca02c", linestyle=":", linewidth=1.0, alpha=0.75)
            if idx == 0:
                ax.text(F_IN + 0.35, ylim * 0.65, "f_in=30Hz", color="#2ca02c", fontsize=7.8, va="top")

        axes[-1].set_xlim(0, 60.0)
        axes[-1].set_xticks(np.arange(0, 61, 5))
        axes[-1].set_xlabel(
            "包络频率 (Hz)（四通道全线检出 9.16 Hz 及其整数倍冲击谐波族）"
            if is_missing
            else rf"包络频率 (Hz)（健康与缺齿严格统一纵轴：RP1 为 0~{rp1_ylim:.1f}，RP2 为 0~{rp2_ylim:.1f} $\mathrm{{m/s^2}}$）",
            fontsize=9.5,
        )
        fig.suptitle(f"LPM {case_cn}仿真四通道包络谱（0 ~ 60 Hz，谱峭度优选带 2000~2500 Hz）", fontsize=13, fontweight="bold", y=0.995)
        fig.tight_layout()
        g2 = graph_dir / f"LPM步骤4_{case_cn}_图2_四通道包络谱.png"
        fig.savefig(g2, bbox_inches="tight")
        plt.close(fig)
        out_figs[case_cn] = (g1, g2)
    return out_figs


def run_step5(impact_centers: List[float]) -> Dict[str, Tuple[Path, Path]]:
    pad_start_s = 0.030
    nperseg, noverlap, nfft = 256, 240, 512
    db_span = 48.0

    cache = {}
    ch_db_max = {col: -100.0 for col, _, _ in CHANNELS_SHORT}
    rp2_2fm1_max = 0.0
    rp2_inter_max = 0.0

    for case_cn, fn, data_dir in [
        ("健康", HEALTHY_CSV, LPM_HEALTHY_DATA_DIR),
        ("缺齿", MISSING_CSV, LPM_MISSING_DATA_DIR),
    ]:
        stft_res = {}
        rows = []
        for col, desc, _ in CHANNELS_SHORT:
            t_raw, acc_raw, _, _ = load_simulation_csv(filename=fn, column=col, trim_start_s=0.0, trim_end_s=None)
            t_end_pad = min(SIM_TRIM_END_S + 0.0015, float(t_raw[-1]))
            t_u = np.arange(pad_start_s, t_end_pad, 1.0 / SIM_FS_TARGET)
            x = np.interp(t_u, t_raw, acc_raw)
            x = x - float(np.mean(x[t_u >= SIM_TRIM_START_S]))

            f, t_seg, Zxx = stft(x, fs=SIM_FS_TARGET, window="hann", nperseg=nperseg, noverlap=noverlap, nfft=nfft, boundary="zeros")
            t_seg = pad_start_s + t_seg
            mk = (t_seg >= SIM_TRIM_START_S) & (t_seg <= SIM_TRIM_END_S)
            t_seg = t_seg[mk]
            amp = np.abs(Zxx[:, mk]) * 2.0
            amp_db = 20.0 * np.log10(np.maximum(amp, 1e-6))
            stft_res[col] = (f, t_seg, amp, amp_db, desc)

            ch_db_max[col] = max(ch_db_max[col], float(np.max(amp_db)))
            m_st = (t_seg >= 0.06) & (t_seg <= SIM_TRIM_END_S - 0.015)
            m_2fm1 = (f >= 2 * FM1 - 100.0) & (f <= 2 * FM1 + 100.0)
            m_inter = (f >= 2000.0) & (f <= 2500.0)
            if col == "RP2_A2":
                rp2_2fm1_max = max(rp2_2fm1_max, float(np.max(amp[m_2fm1])))
                rp2_inter_max = max(rp2_inter_max, float(np.max(amp[m_inter])))

            fe_all = np.sum(amp[:, m_st] ** 2, axis=0)
            fe_2fm1 = np.sum(amp[m_2fm1][:, m_st] ** 2, axis=0)
            fe_inter = np.sum(amp[m_inter][:, m_st] ** 2, axis=0)
            band_ratio = float(np.mean(fe_2fm1 / np.maximum(fe_all, 1e-12)) * 100.0)
            rms_frame = np.sqrt(fe_all)
            cv_pct = float(np.std(rms_frame) / np.mean(rms_frame) * 100.0)
            rms_inter = np.sqrt(fe_inter)
            cv_inter_pct = float(np.std(rms_inter) / np.mean(rms_inter) * 100.0)

            rows.append(
                {
                    "通道": col,
                    "方向": desc,
                    "稳态帧数": int(np.sum(m_st)),
                    "全频带能量波动CV_%": round(cv_pct, 2),
                    "2000_2500Hz冲击带CV_%": round(cv_inter_pct, 2),
                    "2fm1频带能量占比_%": round(band_ratio, 2),
                    "全频带峰值分贝_dB": round(float(np.max(amp_db[:, m_st])), 2),
                }
            )
        df = pd.DataFrame(rows)
        tag_tbl = "时频平稳性基线表" if case_cn == "健康" else "时频平稳性特征表"
        df.to_csv(data_dir / f"LPM步骤5_{case_cn}{tag_tbl}.csv", index=False, encoding="utf-8-sig")
        cache[case_cn] = (df, stft_res)

    ch_vmax = {col: _nice_ceil(v + 0.8, 0.5) for col, v in ch_db_max.items()}
    ylim_2fm1 = _nice_ceil(rp2_2fm1_max * 1.22, 5.0)    # ~75 m/s^2
    ylim_inter = _nice_ceil(rp2_inter_max * 1.25, 0.5)  # ~7.0 m/s^2

    out_figs = {}
    for case_cn, is_missing, graph_dir in [
        ("健康", False, LPM_HEALTHY_GRAPH_DIR),
        ("缺齿", True, LPM_MISSING_GRAPH_DIR),
    ]:
        _, stft_res = cache[case_cn]

        fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), sharex=True, sharey=True)
        for idx, (col, desc, _) in enumerate(CHANNELS_SHORT):
            r, c = divmod(idx, 2)
            ax = axes[r, c]
            f, t_seg, _, amp_db, _ = stft_res[col]
            vmax = ch_vmax[col]
            vmin = vmax - db_span
            pcm = ax.pcolormesh(t_seg, f, amp_db, shading="gouraud", cmap="inferno", vmin=vmin, vmax=vmax)
            cbar = fig.colorbar(pcm, ax=ax, pad=0.015)
            cbar.set_label("幅值 (dB)", fontsize=8.5)
            for k in range(1, 8):
                ax.axhline(k * FM1, color="white", linestyle=":", linewidth=0.7, alpha=0.5)
                if c == 1 and k <= 6:
                    ax.text(SIM_TRIM_END_S - 0.006, k * FM1 + 65, f"{k}fm1", color="white", fontsize=7.6, ha="right", alpha=0.85)
            if is_missing:
                for tc in impact_centers:
                    ax.axvline(tc, color="#fde047", linestyle="-.", linewidth=0.75, alpha=0.45)
            ax.set_title(f"{col} — {desc}（色标 {vmin:.1f} ~ {vmax:.1f} dB）", fontsize=10.2, fontweight="bold")
            if r == 1:
                ax.set_xlabel(
                    f"仿真时间 (s)（黄点划线标出 {len(impact_centers)} 次缺齿宽频竖向冲击条，间距 ΔT ≈ 0.1092 s）"
                    if is_missing
                    else f"仿真时间 (s)（稳态段 {SIM_TRIM_START_S:.2f}~{SIM_TRIM_END_S:.3f} s，保留原始时间刻度）",
                    fontsize=9,
                )
            if c == 0:
                ax.set_ylabel("频率 (Hz)", fontsize=9.5)
            ax.set_xlim(SIM_TRIM_START_S, SIM_TRIM_END_S)
            ax.set_ylim(0.0, 6400.0)
            ax.set_xticks(np.arange(0.05, 0.651, 0.05))
            ax.set_yticks(np.arange(0.0, 6401.0, 800.0))

        fig.suptitle(
            f"LPM {case_cn}仿真（SS1.5-95 单齿全缺）四通道 STFT 时频图（0 ~ 6400 Hz，窗长 20 ms，与健康统一色标）"
            if is_missing
            else f"LPM {case_cn}仿真四通道 STFT 时频图（0 ~ 6400 Hz，窗长 20 ms，与缺齿统一色标）——啮合亮带笔直无竖条",
            fontsize=12.2,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout()
        g1 = graph_dir / f"LPM步骤5_{case_cn}_图1_四通道STFT.png"
        fig.savefig(g1, bbox_inches="tight")
        plt.close(fig)

        # 图 2：RP2_A2 时频图 + 双频带演化
        f, t_seg, amp, amp_db, _ = stft_res["RP2_A2"]
        m_4k5 = f <= 4500.0
        m_2fm1 = (f >= 2 * FM1 - 100.0) & (f <= 2 * FM1 + 100.0)
        m_inter = (f >= 2000.0) & (f <= 2500.0)
        band_2fm1_t = np.max(amp[m_2fm1], axis=0)
        band_inter_t = np.max(amp[m_inter], axis=0)

        fig = plt.figure(figsize=(12.4, 7.4))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.024], height_ratios=[2.1, 1.05], wspace=0.02, hspace=0.15)
        ax0 = fig.add_subplot(gs[0, 0])
        cax = fig.add_subplot(gs[0, 1])
        ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)

        vmax = ch_vmax["RP2_A2"]
        vmin = vmax - db_span
        pcm = ax0.pcolormesh(t_seg, f[m_4k5], amp_db[m_4k5], shading="gouraud", cmap="inferno", vmin=vmin, vmax=vmax)
        cbar = fig.colorbar(pcm, cax=cax)
        cbar.set_label("幅值 (dB)", fontsize=9)
        ax0.axhspan(2000.0, 2500.0, color="#38bdf8", alpha=0.14)
        ax0.text(0.06, 2230, "步骤4优选冲击监测带 (2000~2500 Hz)", color="#bae6fd", fontsize=8.3, va="center")
        for k in range(1, 6):
            ax0.axhline(k * FM1, color="white", linestyle=":", linewidth=0.85, alpha=0.6)
            ax0.text(SIM_TRIM_END_S - 0.008, k * FM1 + 55, rf"${k}f_{{m1}}={int(k*FM1)}\ \mathrm{{Hz}}$", color="white", fontsize=8.3, ha="right")
        if is_missing:
            for idx_i, tc in enumerate(impact_centers):
                ax0.axvline(tc, color="#fde047", linestyle="-.", linewidth=0.9, alpha=0.65)
                ax0.text(tc + 0.004, 4220, f"冲击#{idx_i+1}", color="#fef08a", fontsize=8.0, fontweight="bold")
        ax0.set_ylabel("频率 (Hz)", fontsize=9.5)
        ax0.set_ylim(0, 4500)
        ax0.set_yticks(np.arange(0, 4501, 500))
        ax0.tick_params(labelbottom=False)
        ax0.set_title(
            f"LPM {case_cn}主力通道 RP2_A2（中间轴 Y向）STFT 时频图（0 ~ 4500 Hz，稳态段，{len(impact_centers)} 条宽频冲击亮带）"
            if is_missing
            else f"LPM {case_cn}主力通道 RP2_A2（中间轴 Y向）STFT 时频图（0 ~ 4500 Hz，稳态段，与缺齿同色标）",
            fontsize=11,
            fontweight="bold",
        )

        ax1.plot(
            t_seg,
            band_2fm1_t,
            color="#9467bd",
            linewidth=1.5,
            label=r"$2f_{m1}$ 啮合载波带 (1740±100 Hz) 瞬时峰值 [左轴：脱啮与重啮合瞬间扰动]" if is_missing else r"$2f_{m1}$ 啮合载波带 (1740±100 Hz) 瞬时峰值 [左轴]",
        )
        ax1.set_ylim(0, ylim_2fm1)
        ax1.set_ylabel(r"$2f_{m1}$ 幅值 ($\mathrm{m/s^2}$)", fontsize=9.2, color="#6b21a8")

        ax1_r = ax1.twinx()
        ax1_r.plot(
            t_seg,
            band_inter_t,
            color="#dc2626",
            linewidth=1.35,
            label=f"2000~2500 Hz 瞬态冲击带峰值 [右轴：{len(impact_centers)} 次碰撞尖峰突出]" if is_missing else "2000~2500 Hz 瞬态冲击带峰值 [右轴]",
        )
        ax1_r.set_ylim(0, ylim_inter)
        ax1_r.set_ylabel(r"冲击带幅值 ($\mathrm{m/s^2}$)", fontsize=9.2, color="#b91c1c")

        l1, lb1 = ax1.get_legend_handles_labels()
        l2, lb2 = ax1_r.get_legend_handles_labels()
        ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.3)
        ax1.set_xlabel(
            "仿真时间 (s)（双轨联动印证：脱啮与重啮合扰动 2fm1 载波，同时激发 2000~2500 Hz 周期脉冲峰）"
            if is_missing
            else rf"仿真时间 (s)（健康稳态下紫线笔直稳定在 ~{np.mean(band_2fm1_t):.0f} $\mathrm{{m/s^2}}$，红线平稳无周期冲击尖峰）",
            fontsize=9.5,
        )
        ax1.set_xlim(SIM_TRIM_START_S, SIM_TRIM_END_S)
        ax1.set_xticks(np.arange(0.05, 0.651, 0.05))
        ax1.grid(True, alpha=0.25)

        g2 = graph_dir / f"LPM步骤5_{case_cn}_图2_RP2_A2时频与能量演化.png"
        fig.savefig(g2, bbox_inches="tight")
        plt.close(fig)
        out_figs[case_cn] = (g1, g2)
    return out_figs


# ==============================================================================
# P13：补充 · 冲击瞬间（第 3 次冲击四通道放大 + RP2 全部 5 次周期冲击细节对比）
# ==============================================================================
def build_p13_impact_zoom_figures(impact_centers: List[float]) -> Tuple[Path, Path]:
    tm1_ms = 1000.0 / FM1
    channels = [
        ("RP2_A2", "中间轴 RP2 · Y向（切向/主力测点）"),
        ("RP2_A1", "中间轴 RP2 · X向（径向/中心距方向）"),
        ("RP1_A2", "输入轴 RP1 · Y向（切向/啮合受力方向）"),
        ("RP1_A1", "输入轴 RP1 · X向（径向/中心距方向）"),
    ]
    data = {}
    for col, _ in channels:
        th, ah, _, _ = load_simulation_csv(HEALTHY_CSV, column=col, trim_start_s=0.0)
        tm, am, _, _ = load_simulation_csv(MISSING_CSV, column=col, trim_start_s=0.0)
        data[col] = (th, ah, tm, am)

    # 图 1：第 3 次冲击瞬间四通道放大
    t0 = float(impact_centers[2])
    win_l_ms, win_r_ms = -8.0, 14.0
    t_start, t_end = t0 + win_l_ms / 1000.0, t0 + win_r_ms / 1000.0

    fig, axes = plt.subplots(4, 1, figsize=(12.5, 10.2), sharex=True)
    for ax, (col, desc) in zip(axes, channels):
        th, ah, tm, am = data[col]
        mh = (th >= t_start) & (th <= t_end)
        mm = (tm >= t_start) & (tm <= t_end)
        th_ms = (th[mh] - t0) * 1000.0
        tm_ms = (tm[mm] - t0) * 1000.0
        ah_w, am_w = ah[mh], am[mm]

        m_imp_zone = (tm_ms >= -2.5) & (tm_ms <= 4.5)
        if np.any(m_imp_zone):
            zone_indices = np.flatnonzero(m_imp_zone)
            idx_pk = int(zone_indices[np.argmax(np.abs(am_w[m_imp_zone]))])
        else:
            idx_pk = int(np.argmax(np.abs(am_w)))
        t_pk_ms = float(tm_ms[idx_pk])
        v_pk = float(am_w[idx_pk])
        h_pk = float(np.max(np.abs(ah_w)))
        ratio = abs(v_pk) / h_pk if h_pk > 0 else 0.0

        ax.axvspan(-2.0, 4.0, color="#F59E0B", alpha=0.12, zorder=0)
        for k in range(int(math.ceil(win_l_ms / tm1_ms)), int(math.floor(win_r_ms / tm1_ms)) + 1):
            ax.axvline(k * tm1_ms, color="#94A3B8", linestyle=":", linewidth=0.65, alpha=0.55, zorder=1)

        ax.plot(th_ms, ah_w, color=C_HEALTHY, linewidth=1.15, alpha=0.78, label="健康基准 (LPM v3)", zorder=2)
        ax.plot(tm_ms, am_w, color=C_MISSING, linewidth=1.35, alpha=0.95, label="缺齿故障 (SS1.5-95 单齿全缺)", zorder=3)
        ax.scatter([t_pk_ms], [v_pk], color="#991B1B", s=36, zorder=5)

        ylim = max(float(np.max(np.abs(am_w))), float(np.max(np.abs(ah_w)))) * 1.30
        ax.set_ylim(-ylim, ylim)
        offset_y = 0.16 * ylim if v_pk < 0 else -0.20 * ylim
        va_align = "bottom" if v_pk < 0 else "top"
        ax.annotate(
            rf"峰值 {v_pk:+.1f} $\mathrm{{m/s^2}}$" + f"\n(健康峰值 {h_pk:.1f}，{ratio:.2f}×)",
            xy=(t_pk_ms, v_pk),
            xytext=(min(t_pk_ms + 2.2, win_r_ms - 5.2), v_pk + offset_y),
            fontsize=8.6,
            fontweight="bold",
            color="#7F1D1D",
            va=va_align,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.9),
            arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0, connectionstyle="arc3,rad=0.12"),
            zorder=6,
        )
        ax.set_ylabel(r"加速度 ($\mathrm{m/s^2}$)", fontsize=9.5)
        ax.set_title(f"{col} — {desc}", fontsize=10.5, fontweight="bold", loc="left", pad=5)
        ax.grid(True, axis="y", color="#CBD5E1", alpha=0.55, linewidth=0.7)
        if col == "RP2_A2":
            ax.legend(loc="upper right", fontsize=9.0, framealpha=0.92)

    axes[-1].set_xlim(win_l_ms, win_r_ms)
    axes[-1].set_xticks(np.arange(win_l_ms, win_r_ms + 0.1, 2.0))
    axes[-1].set_xlabel(
        rf"相对冲击中心时间 $\Delta t$ (ms)（中心时刻 $t_0 = {t0:.4f}\ \mathrm{{s}}$，竖虚线间距 = 1 个啮合周期 $T_{{m1}} \approx 1.15\ \mathrm{{ms}}$）",
        fontsize=9.8,
    )
    fig.suptitle("LPM 缺齿仿真（v3 光滑齿面）第 3 次冲击瞬间四通道时域波形放大对照（健康 vs 缺齿）", fontsize=13.5, fontweight="bold", y=0.992)
    fig.tight_layout()
    g1 = LPM_EXTRA_GRAPH_DIR / "LPM缺齿_冲击瞬间_图1_单次冲击四通道放大.png"
    fig.savefig(g1, bbox_inches="tight")
    plt.close(fig)

    # 图 2：中间轴 RP2 全部 5 次周期性冲击细节对比
    win_half_ms = 9.0
    n_imp = len(impact_centers)
    fig, axes = plt.subplots(2, n_imp, figsize=(3.6 * n_imp, 6.8), sharex=True, sharey="row")
    rp2_rows = [
        ("RP2_A2", "中间轴 RP2_A2（Y向·切向）"),
        ("RP2_A1", "中间轴 RP2_A1（X向·径向）"),
    ]
    for row_idx, (col, row_label) in enumerate(rp2_rows):
        th, ah, tm, am = data[col]
        row_ylim = float(max(np.max(np.abs(ah[th >= 0.05])), np.max(np.abs(am[tm >= 0.05])))) * 1.22
        for col_idx, tc in enumerate(impact_centers):
            ax = axes[row_idx, col_idx]
            t_s, t_e = tc - win_half_ms / 1000.0, tc + win_half_ms / 1000.0
            mh = (th >= t_s) & (th <= t_e)
            mm = (tm >= t_s) & (tm <= t_e)
            th_ms = (th[mh] - tc) * 1000.0
            tm_ms = (tm[mm] - tc) * 1000.0
            ah_w, am_w = ah[mh], am[mm]

            m_imp_z2 = (tm_ms >= -2.5) & (tm_ms <= 4.5)
            if np.any(m_imp_z2):
                z2_idx = np.flatnonzero(m_imp_z2)
                idx_pk = int(z2_idx[np.argmax(np.abs(am_w[m_imp_z2]))])
            else:
                idx_pk = int(np.argmax(np.abs(am_w)))
            t_pk_ms, v_pk = float(tm_ms[idx_pk]), float(am_w[idx_pk])

            ax.axvspan(-2.0, 4.0, color="#F59E0B", alpha=0.12, zorder=0)
            ax.plot(th_ms, ah_w, color=C_HEALTHY, linewidth=1.0, alpha=0.72, label="健康基准")
            ax.plot(tm_ms, am_w, color=C_MISSING, linewidth=1.25, alpha=0.95, label="缺齿故障")
            ax.scatter([t_pk_ms], [v_pk], color="#991B1B", s=26, zorder=5)
            ax.text(
                0.96,
                0.92,
                rf"峰值 {v_pk:+.1f} $\mathrm{{m/s^2}}$",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.2,
                fontweight="bold",
                color="#7F1D1D",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.8),
            )
            ax.set_ylim(-row_ylim, row_ylim)
            ax.set_xlim(-win_half_ms, win_half_ms)
            ax.grid(True, color="#CBD5E1", alpha=0.55, linewidth=0.65)
            if row_idx == 0:
                ax.set_title(f"第 {col_idx + 1} 次冲击 (t ≈ {tc:.4f} s)", fontsize=10.2, fontweight="bold", pad=6)
            if col_idx == 0:
                ax.set_ylabel(f"{row_label}\n" + r"加速度 ($\mathrm{m/s^2}$)", fontsize=9.2)
            if row_idx == 1:
                ax.set_xlabel(r"相对时间 $\Delta t$ (ms)", fontsize=9.2)
            if row_idx == 0 and col_idx == 0:
                ax.legend(loc="lower left", fontsize=8.3, framealpha=0.9)

    fig.suptitle(
        rf"LPM 中间轴 RP2 全部 {n_imp} 次周期性缺齿冲击瞬间对照（周期 $T_{{\mathrm{{mid}}}} \approx 0.1092\ \mathrm{{s}}$，$f_{{\mathrm{{mid}}}} = 9.16\ \mathrm{{Hz}}$）",
        fontsize=13.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    g2 = LPM_EXTRA_GRAPH_DIR / "LPM缺齿_冲击瞬间_图2_五次周期性冲击细节对比.png"
    fig.savefig(g2, bbox_inches="tight")
    plt.close(fig)
    return g1, g2


# ==============================================================================
# P14：补充 · 啮合力联动（时变刚度/空程 + 总啮合接触力/动态变形 + 四通道振动联动）
# ==============================================================================
def build_p14_contact_force_figures(res_h: dict, res_m: dict, meta: dict, impact_centers: List[float]) -> Tuple[Path, Path]:
    cfg = Stage1Config()
    tbl_h = load_stage1_fe_table("healthy", cfg=cfg)
    tbl_m = load_stage1_fe_table("missing", cfg=cfg)

    t = res_m["t"]
    phi_h = np.mod(cfg.omega_in * t, tbl_h.period_rad)
    phi_m = np.mod(float(meta["final_missing_initial_phase_rad"]) + cfg.omega_in * t, tbl_m.period_rad)

    def eval_egap_um(tbl, phi: np.ndarray) -> np.ndarray:
        pos = phi / tbl.dphase
        i0 = np.floor(pos).astype(np.int64) % tbl.n_pts
        fr = pos - np.floor(pos)
        i1 = (i0 + 1) % tbl.n_pts
        return (tbl.egap_m[i0] + fr * (tbl.egap_m[i1] - tbl.egap_m[i0])) * 1e6

    egap_h_um = eval_egap_um(tbl_h, phi_h)
    egap_m_um = eval_egap_um(tbl_m, phi_m)

    # 定位第 3 次冲击窗口
    t0 = float(impact_centers[2])
    t_win_l, t_win_r = t0 - 0.0065, t0 + 0.0095
    mw = (t >= t_win_l) & (t <= t_win_r)
    tw = t[mw]

    fig, axes = plt.subplots(4, 1, figsize=(13.0, 11.2), sharex=True, gridspec_kw={"height_ratios": [1.05, 1.30, 1.0, 1.0]})

    # Row 0: 时变切线刚度 km 与几何脱啮空程 e_gap
    ax0 = axes[0]
    ax0.plot(tw, res_h["km"][mw] * 1e-6, color=C_HEALTHY, linewidth=1.2, alpha=0.72, label="健康切线啮合刚度 $k_l$ (MN/m)")
    ax0.plot(tw, res_m["km"][mw] * 1e-6, color=C_MISSING, linewidth=1.55, label="缺齿切线啮合刚度 $k_l$ (MN/m)")
    ax0.set_ylim(85.0, 215.0)
    ax0.set_ylabel("切线刚度 (MN/m)", fontsize=9.5, color="#1E293B")
    ax0_r = ax0.twinx()
    ax0_r.plot(tw, egap_m_um[mw], color="#D97706", linewidth=1.5, linestyle="--", label="缺齿几何脱啮空程 $e_{\\mathrm{gap}}$ (μm) [右轴]")
    ax0_r.plot(tw, egap_h_um[mw], color="#64748B", linewidth=0.95, linestyle=":", alpha=0.7, label="健康接触轮廓 $e_{\\mathrm{gap}}$ [右轴]")
    ax0_r.set_ylim(-2.5, 12.0)
    ax0_r.set_ylabel("空程激励 (μm)", fontsize=9.2, color="#B45309")
    l1, lb1 = ax0.get_legend_handles_labels()
    l2, lb2 = ax0_r.get_legend_handles_labels()
    ax0.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=2, fontsize=8.0, framealpha=0.92)
    ax0.set_title(f"① 激励源演化：#15 缺齿过啮合瞬间刚度跌至 ~{np.min(res_m['km'][mw]) * 1e-6:.0f} MN/m，同时打开 +{tbl_m.max_fault_gap_m * 1e6:.2f} μm 几何脱啮空程", fontsize=10.6, fontweight="bold", loc="left")
    ax0.grid(True, alpha=0.28)

    # Row 1: 总法向接触力 Fm 与动态啮合变形 DTE (delta)
    ax1 = axes[1]
    fm_h_w = res_h["Fm"][mw]
    fm_m_w = res_m["Fm"][mw]
    dte_m_um = res_m["DTE"][mw] * 1e6
    ax1.plot(tw, fm_h_w, color=C_HEALTHY, linewidth=1.25, alpha=0.72, label="健康总法向接触力 $F_m$ (理论均值 149.4 N)")
    ax1.plot(tw, fm_m_w, color=C_MISSING, linewidth=1.7, label="缺齿总法向接触力 $F_m$（脱啮归零 → 重啮合碰撞尖峰）")
    ax1.axhline(cfg.nominal_mesh_force_n, color="#64748B", linestyle=":", linewidth=0.95)

    pk_idx = int(np.argmax(fm_m_w))
    t_cf_pk, v_cf_pk = float(tw[pk_idx]), float(fm_m_w[pk_idx])
    zero_mask = fm_m_w < 1.0
    if np.any(zero_mask):
        tz_l, tz_r = float(np.min(tw[zero_mask])), float(np.max(tw[zero_mask]))
        ax1.axvspan(tz_l - 0.00015, max(tz_r, t_cf_pk) + 0.00035, color="#FEF08A", alpha=0.52, zorder=0, label="#15 缺齿完全脱啮 (Fm=0) 与 #16 碰撞区")
    ax1.scatter([t_cf_pk], [v_cf_pk], color="#991B1B", s=38, zorder=5)
    ax1.annotate(
        f"重啮合碰撞力峰值\n{v_cf_pk:.1f} N ({v_cf_pk / cfg.nominal_mesh_force_n:.2f}× 均值)",
        xy=(t_cf_pk, v_cf_pk),
        xytext=(t_cf_pk + 0.0012, v_cf_pk * 0.78),
        fontsize=8.5,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0),
    )
    ax1.set_ylim(-18.0, max(325.0, v_cf_pk * 1.20))
    ax1.set_ylabel("法向接触力 (N)", fontsize=9.8)

    ax1_r = ax1.twinx()
    ax1_r.plot(tw, dte_m_um, color="#0284C7", linewidth=1.2, linestyle="-.", alpha=0.85, label="缺齿有效穿透变形 $\\delta$ (μm) [右轴：<0 脱啮]")
    ax1_r.axhline(0.0, color="#0284C7", linestyle=":", linewidth=0.8, alpha=0.6)
    ax1_r.set_ylim(-9.0, 6.0)
    ax1_r.set_ylabel("穿透变形 δ (μm)", fontsize=9.2, color="#0369A1")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=2, fontsize=7.9, framealpha=0.92)
    ax1.set_title(f"② 接触力与穿透变形：δ 跌至 {np.min(dte_m_um):.2f} μm 触发完全脱啮归零（Fm = 0 N），随后追赶碰撞打出尖峰", fontsize=10.6, fontweight="bold", loc="left")
    ax1.grid(True, alpha=0.28)

    # Row 2: 中间轴 RP2 两通道振动
    ax2 = axes[2]
    for ch, ls, lbl_p in [("RP2_A2", "-", "RP2_Y (切向)"), ("RP2_A1", "--", "RP2_X (径向)")]:
        ax2.plot(tw, res_h[ch][mw], color=C_HEALTHY, linestyle=ls, linewidth=1.1, alpha=0.68, label=f"健康 {lbl_p}")
        ax2.plot(tw, res_m[ch][mw], color=C_MISSING, linestyle=ls, linewidth=1.45, alpha=0.95, label=f"缺齿 {lbl_p}")
    ax2.set_ylabel(r"加速度 ($\mathrm{m/s^2}$)", fontsize=9.8)
    ax2.set_title("③ 中间轴 RP2（故障所在轴）两通道振动响应：与脱啮卸载及重啮合碰撞尖峰同步爆发冲击脉冲", fontsize=10.6, fontweight="bold", loc="left")
    ax2.legend(loc="upper right", ncol=4, fontsize=8.2, framealpha=0.92)
    ax2.grid(True, alpha=0.28)

    # Row 3: 输入轴 RP1 两通道振动
    ax3 = axes[3]
    for ch, ls, lbl_p in [("RP1_A2", "-", "RP1_Y (切向)"), ("RP1_A1", "--", "RP1_X (径向)")]:
        ax3.plot(tw, res_h[ch][mw], color=C_HEALTHY, linestyle=ls, linewidth=1.1, alpha=0.68, label=f"健康 {lbl_p}")
        ax3.plot(tw, res_m[ch][mw], color=C_MISSING, linestyle=ls, linewidth=1.45, alpha=0.95, label=f"缺齿 {lbl_p}")
    ax3.set_ylabel(r"加速度 ($\mathrm{m/s^2}$)", fontsize=9.8)
    ax3.set_title("④ 输入轴 RP1 两通道振动响应：同瞬态同步激振，印证“空程脱啮—碰撞力—轴心响应”严格因果闭环", fontsize=10.6, fontweight="bold", loc="left")
    ax3.set_xlabel(f"仿真时间 (s)（保留原始时间刻度，第 3 次缺齿过啮合局部窗口 {t_win_l:.4f} ~ {t_win_r:.4f} s）", fontsize=10.0)
    ax3.legend(loc="upper right", ncol=4, fontsize=8.2, framealpha=0.92)
    ax3.grid(True, alpha=0.28)
    ax3.set_xlim(t_win_l, t_win_r)

    fig.suptitle("LPM 缺齿过啮合瞬间啮合刚度、空程脱啮、总法向接触力与四通道振动时域对照", fontsize=13.3, fontweight="bold", y=0.994)
    fig.tight_layout()
    g1 = LPM_EXTRA_GRAPH_DIR / "LPM缺齿_啮合力联动_图1_脱啮接触力与四通道振动对照.png"
    fig.savefig(g1, bbox_inches="tight")
    plt.close(fig)

    # 图 2：全稳态 5 周期总啮合接触力与 RP2_A2 振动加速度锁相联动
    ms = (t >= SIM_TRIM_START_S) & (t <= SIM_TRIM_END_S)
    ts = t[ms]
    fig, axes = plt.subplots(2, 1, figsize=(13.0, 6.8), sharex=True)

    ax = axes[0]
    ax.plot(ts, res_h["Fm"][ms], color=C_HEALTHY, linewidth=0.85, alpha=0.72, label="健康基准 总法向接触力")
    ax.plot(ts, res_m["Fm"][ms], color=C_MISSING, linewidth=0.95, alpha=0.92, label="缺齿故障 总法向接触力（5 次周期脱啮归零 + 碰撞尖峰）")
    ax.axhline(cfg.nominal_mesh_force_n, color="#475569", linestyle="--", linewidth=0.9, label="理论稳态法向力 149.4 N")
    ymax_f = max(320.0, float(np.max(res_m["Fm"][ms])) * 1.15)
    ax.set_ylim(-12.0, ymax_f)
    for idx_i, tc in enumerate(impact_centers):
        ax.axvline(tc, color="#D97706", linestyle=":", linewidth=0.9, alpha=0.7)
        ax.text(tc + 0.004, ymax_f * 0.88, f"#{idx_i+1}", color="#B45309", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("总法向接触力 (N)", fontsize=9.8)
    ax.set_title("① 稳态 5 周期总啮合接触力演化（0.05 ~ 0.648 s）：每隔 0.1092 s 稳定复现“脱啮归零 + 碰撞尖峰”", fontsize=10.8, fontweight="bold", loc="left")
    ax.legend(loc="upper right", fontsize=8.6)
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    ax.plot(ts, res_h["RP2_A2"][ms], color=C_HEALTHY, linewidth=0.75, alpha=0.72, label="健康基准 RP2_A2")
    ax.plot(ts, res_m["RP2_A2"][ms], color=C_MISSING, linewidth=0.85, alpha=0.92, label="缺齿故障 RP2_A2")
    for tc in impact_centers:
        ax.axvline(tc, color="#D97706", linestyle=":", linewidth=0.9, alpha=0.7)
    ax.set_xlim(SIM_TRIM_START_S, SIM_TRIM_END_S)
    ax.set_xticks(np.arange(0.05, 0.651, 0.05))
    ax.set_ylabel(r"RP2_A2 加速度 ($\mathrm{m/s^2}$)", fontsize=9.8)
    ax.set_xlabel("仿真时间 (s)（保留原始时间刻度，稳态段完整覆盖 5 个缺齿故障周期）", fontsize=9.8)
    ax.set_title("② 同时间轴中间轴主力振动通道 RP2_A2：5 次周期性冲击脉冲与接触力突变严格锁相", fontsize=10.8, fontweight="bold", loc="left")
    ax.legend(loc="upper right", fontsize=8.6)
    ax.grid(True, alpha=0.25)

    fig.suptitle("LPM 稳态 5 周期总啮合接触力与轴心振动加速度锁相对照（健康 vs 缺齿）", fontsize=13.2, fontweight="bold", y=0.992)
    fig.tight_layout()
    g2 = LPM_EXTRA_GRAPH_DIR / "LPM缺齿_啮合力联动_图2_五周期总接触力与振动联动.png"
    fig.savefig(g2, bbox_inches="tight")
    plt.close(fig)
    return g1, g2


# ==============================================================================
# P15：汇总总表与四维特征同轴叠绘总览
# ==============================================================================
def build_lpm_master_comparison_csv() -> pd.DataFrame:
    s2_h = pd.read_csv(LPM_HEALTHY_DATA_DIR / "LPM步骤2_健康时域特征表.csv").set_index("通道")
    s2_m = pd.read_csv(LPM_MISSING_DATA_DIR / "LPM步骤2_缺齿时域特征表.csv").set_index("通道")
    s3_h = pd.read_csv(LPM_HEALTHY_DATA_DIR / "LPM步骤3_健康频域特征基线表.csv").set_index("通道")
    s3_m = pd.read_csv(LPM_MISSING_DATA_DIR / "LPM步骤3_缺齿频域特征表.csv").set_index("通道")
    s4_h = pd.read_csv(LPM_HEALTHY_DATA_DIR / "LPM步骤4_健康包络特征基线表.csv").set_index("通道")
    s4_m = pd.read_csv(LPM_MISSING_DATA_DIR / "LPM步骤4_缺齿包络特征表.csv").set_index("通道")
    s5_h = pd.read_csv(LPM_HEALTHY_DATA_DIR / "LPM步骤5_健康时频平稳性基线表.csv").set_index("通道")
    s5_m = pd.read_csv(LPM_MISSING_DATA_DIR / "LPM步骤5_缺齿时频平稳性特征表.csv").set_index("通道")

    metric_specs = [
        ("步骤2·时域有量纲", "有效值RMS (m/s²)", s2_h, s2_m, "有效值RMS_m_s2"),
        ("步骤2·时域有量纲", "稳态峰值 (m/s²)", s2_h, s2_m, "峰值_m_s2"),
        ("步骤2·时域无量纲", "峭度 Kurtosis", s2_h, s2_m, "峭度"),
        ("步骤2·时域无量纲", "峰值因子 Crest Factor", s2_h, s2_m, "峰值因子"),
        ("步骤2·时域无量纲", "脉冲因子 Impulse Factor", s2_h, s2_m, "脉冲因子"),
        ("步骤3·频域特征", "2fm1 (1740 Hz) 幅值 (m/s²)", s3_h, s3_m, "2fm1_1740Hz幅值"),
        ("步骤3·频域特征", "5fm1 (4350 Hz) 幅值 (m/s²)", s3_h, s3_m, "5fm1_4350Hz幅值"),
        ("步骤3·频域边频", "2fm1 两侧 ±1~3f_mid 边频均值 (m/s²)", s3_h, s3_m, "2fm1两侧边频均值"),
        ("步骤3·频域边频", "2fm1 边频比 (%)", s3_h, s3_m, "2fm1边频比_%"),
        ("步骤4·包络解调", "2000~2500 Hz 带通滤波峭度", s4_h, s4_m, "带通滤波峭度"),
        ("步骤4·包络解调", "9.16 Hz 包络幅值 (m/s²)", s4_h, s4_m, "1x中间轴_9.16Hz"),
        ("步骤4·包络解调", "9.16 Hz 真实峰噪比 SNR", s4_h, s4_m, "9.16Hz峰噪比"),
        ("步骤5·STFT时频", "全频带稳态能量波动 CV (%)", s5_h, s5_m, "全频带能量波动CV_%"),
        ("步骤5·STFT时频", "2000~2500 Hz 冲击带能量波动 CV (%)", s5_h, s5_m, "2000_2500Hz冲击带CV_%"),
    ]

    rows = []
    for ch in ["RP1_A1", "RP1_A2", "RP2_A1", "RP2_A2"]:
        for step_cat, m_label, df_h, df_m, col_name in metric_specs:
            vh = float(df_h.loc[ch, col_name])
            vm = float(df_m.loc[ch, col_name])
            diff = vm - vh
            ratio = vm / vh if abs(vh) > 1e-9 else np.nan
            pct = (vm - vh) / vh * 100.0 if abs(vh) > 1e-9 else np.nan
            rows.append(
                {
                    "通道": ch,
                    "分析步骤": step_cat,
                    "特征指标": m_label,
                    "健康基准": round(vh, 3),
                    "缺齿故障": round(vm, 3),
                    "变化量": round(diff, 3),
                    "缺齿_健康倍数": round(ratio, 2) if np.isfinite(ratio) else np.nan,
                    "相对变化率_%": round(pct, 1) if np.isfinite(pct) else np.nan,
                }
            )

    out_df = pd.DataFrame(rows)
    out_csv = RESULT_DATA_DIR / "LPM五步_健康vs缺齿核心特征对比总表.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out_df


def build_lpm_four_panel_overlay(impact_centers: List[float]) -> Path:
    s2_h = pd.read_csv(LPM_HEALTHY_DATA_DIR / "LPM步骤2_健康时域特征表.csv").set_index("通道")
    s2_m = pd.read_csv(LPM_MISSING_DATA_DIR / "LPM步骤2_缺齿时域特征表.csv").set_index("通道")
    s4_h = pd.read_csv(LPM_HEALTHY_DATA_DIR / "LPM步骤4_健康包络特征基线表.csv").set_index("通道")
    s4_m = pd.read_csv(LPM_MISSING_DATA_DIR / "LPM步骤4_缺齿包络特征表.csv").set_index("通道")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))

    # ① 四通道敏感度倍数
    ax = axes[0, 0]
    chs = ["RP1_A1", "RP1_A2", "RP2_A1", "RP2_A2"]
    x_pos = np.arange(len(chs))
    w = 0.24
    r_kurt = [float(s2_m.loc[c, "峭度"] / s2_h.loc[c, "峭度"]) for c in chs]
    r_crest = [float(s2_m.loc[c, "峰值因子"] / s2_h.loc[c, "峰值因子"]) for c in chs]
    r_env_snr = [float(s4_m.loc[c, "9.16Hz峰噪比"] / max(float(s4_h.loc[c, "9.16Hz峰噪比"]), 0.05)) for c in chs]

    b1 = ax.bar(x_pos - w, r_kurt, w, color="#9467bd", label="原始时域峭度倍数")
    b2 = ax.bar(x_pos, r_crest, w, color="#f59e0b", label="时域峰值因子倍数")
    b3 = ax.bar(x_pos + w, r_env_snr, w, color="#dc2626", label="优选带包络 9.16Hz 峰噪比倍数")
    ax.axhline(1.0, color="#64748b", linestyle="--", linewidth=1.0, label="无变化基准 (1.0×)")
    ymax_bar = 1.28 * max(r_crest + r_kurt + r_env_snr)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + ymax_bar * 0.012, f"{h:.2f}×", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["RP1_X\n(输入径向)", "RP1_Y\n(输入切向)", "RP2_X\n(中间径向)", "RP2_Y\n(中间切向)"], fontsize=9.2)
    ax.set_ylim(0, ymax_bar)
    ax.set_ylabel("故障敏感倍数（缺齿 / 健康）", fontsize=9.5)
    ax.set_title("① 四通道时域指标与 9.16 Hz 包络峰噪比的缺齿 / 健康倍数", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=8.0)
    ax.grid(True, axis="y", alpha=0.25)

    # ② 步骤 3 同轴叠绘：RP2_A2 在 2fm1 两侧边频带
    ax = axes[0, 1]
    max_sb_local = 0.0
    for fn, col_c, lbl, lw, alp in [
        (HEALTHY_CSV, C_HEALTHY, "健康基准", 1.2, 0.82),
        (MISSING_CSV, C_MISSING, "缺齿故障", 1.35, 0.92),
    ]:
        _, x = load_simulation_steady_uniform(fn, "RP2_A2")
        win = np.hanning(len(x))
        amp = np.abs(np.fft.rfft(x * win, n=NFFT_PADDED)) * (2.0 / np.sum(win))
        freqs = np.fft.rfftfreq(NFFT_PADDED, 1.0 / SIM_FS_TARGET)
        m = (freqs >= 1690.0) & (freqs <= 1790.0)
        ax.plot(freqs[m], amp[m], color=col_c, linewidth=lw, alpha=alp, label=lbl)
        msb = m & (np.abs(freqs - 1740.0) >= 6.0)
        max_sb_local = max(max_sb_local, float(np.max(amp[msb])))
    for k in (-4, -3, -2, -1, 1, 2, 3, 4):
        ax.axvline(1740.0 + k * F_MID, color="#64748b", linestyle=":", linewidth=0.85, alpha=0.65)
    sb_ylim = _nice_ceil(max(max_sb_local * 3.0, 12.0), 2.0)
    ax.set_xlim(1690.0, 1790.0)
    ax.set_ylim(0, sb_ylim)
    ax.text(1743.2, sb_ylim * 0.92, "↑ 2fm1 主峰超出显示范围\n纵轴放大以显示两侧边频", fontsize=7.8, color="#334155", va="top")
    ax.set_xlabel("频率 (Hz)（竖虚线 = 1740 ± k×9.16 Hz）", fontsize=9.2)
    ax.set_ylabel(r"幅值 ($\mathrm{m/s^2}$)", fontsize=9.5)
    ax.set_title("② 步骤 3 同轴叠绘：RP2_A2 在 2fm1 两侧浮现不对称 AM+FM 边频簇", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(True, alpha=0.25)

    # ③ 步骤 4 同轴叠绘：RP2_A2 包络谱
    ax = axes[1, 0]
    nyq = 0.5 * SIM_FS_TARGET
    b, a = butter(4, [BAND_LOW / nyq, BAND_HIGH / nyq], btype="bandpass")
    ea_peak = 0.0
    for fn, col_c, lbl, lw in [
        (HEALTHY_CSV, C_HEALTHY, "健康基准", 1.3),
        (MISSING_CSV, C_MISSING, "缺齿故障", 1.5),
    ]:
        tr, ar, _, _ = load_simulation_csv(fn, "RP2_A2", 0.0, None)
        tp = np.arange(0.032, min(0.6495, float(tr[-1])), 1.0 / SIM_FS_TARGET)
        xp = np.interp(tp, tr, ar)
        st = (tp >= SIM_TRIM_START_S) & (tp <= SIM_TRIM_END_S - 0.003)
        xp -= float(np.mean(xp[st]))
        xf = filtfilt(b, a, xp)[st]
        env = np.abs(hilbert(xf))
        env0 = env - float(np.mean(env))
        win = np.hanning(len(env0))
        ea = np.abs(np.fft.rfft(env0 * win, n=NFFT_PADDED)) * (2.0 / np.sum(win))
        ef = np.fft.rfftfreq(NFFT_PADDED, 1.0 / SIM_FS_TARGET)
        m60 = ef <= 60.0
        ax.plot(ef[m60], ea[m60], color=col_c, linewidth=lw, label=lbl)
        ea_peak = max(ea_peak, float(np.max(ea[(ef >= 1.0) & (ef <= 60.0)])))
    env_ylim = _nice_ceil(ea_peak * 1.28, 0.1)
    for k in range(1, 7):
        fx = k * F_MID
        ax.axvline(fx, color="#1d4ed8", linestyle="--", linewidth=0.85, alpha=0.55)
        ax.text(fx + 0.35, env_ylim * 0.80, f"{k}f_mid", color="#1d4ed8", fontsize=7.8)
    ax.set_xlim(0, 60.0)
    ax.set_ylim(0, env_ylim)
    ax.set_xlabel("包络频率 (Hz)", fontsize=9.2)
    ax.set_ylabel(r"包络幅值 ($\mathrm{m/s^2}$)", fontsize=9.5)
    ax.set_title("③ 步骤 4 同轴叠绘：RP2_A2 希尔伯特包络谱（2000~2500 Hz 优选频带）", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.4)
    ax.grid(True, alpha=0.25)

    # ④ 步骤 5 同轴叠绘：RP2_A2 在 2000~2500 Hz 频带的 STFT 瞬时峰值演化
    ax = axes[1, 1]
    pad_s = 0.030
    pk_all = 0.0
    for fn, col_c, lbl, lw in [
        (HEALTHY_CSV, C_HEALTHY, "健康基准（平稳基线）", 1.25),
        (MISSING_CSV, C_MISSING, f"缺齿故障（{len(impact_centers)} 次周期脉冲）", 1.45),
    ]:
        tr, ar, _, _ = load_simulation_csv(fn, "RP2_A2", 0.0, None)
        tu = np.arange(pad_s, min(SIM_TRIM_END_S + 0.0015, float(tr[-1])), 1.0 / SIM_FS_TARGET)
        xu = np.interp(tu, tr, ar)
        xu -= float(np.mean(xu[tu >= SIM_TRIM_START_S]))
        f_s, t_s, Z = stft(xu, fs=SIM_FS_TARGET, window="hann", nperseg=256, noverlap=240, nfft=512, boundary="zeros")
        t_s = pad_s + t_s
        mk = (t_s >= SIM_TRIM_START_S) & (t_s <= SIM_TRIM_END_S)
        amp_s = np.abs(Z[:, mk]) * 2.0
        t_s = t_s[mk]
        m_in = (f_s >= 2000.0) & (f_s <= 2500.0)
        pk_t = np.max(amp_s[m_in], axis=0)
        pk_all = max(pk_all, float(np.max(pk_t)))
        ax.plot(t_s, pk_t, color=col_c, linewidth=lw, label=lbl)
    stft_ylim = _nice_ceil(pk_all * 1.25, 0.5)
    for idx_i, tc in enumerate(impact_centers):
        ax.axvline(tc, color="#d97706", linestyle=":", linewidth=0.9, alpha=0.7)
        ax.text(tc + 0.005, stft_ylim * 0.85, f"#{idx_i+1}", color="#b45309", fontsize=8.2, fontweight="bold")
    ax.set_xlim(SIM_TRIM_START_S, SIM_TRIM_END_S)
    ax.set_ylim(0, stft_ylim)
    ax.set_xlabel("仿真时间 (s)（稳态 5 周期，冲击间隔 T_mid ≈ 0.1092 s）", fontsize=9.2)
    ax.set_ylabel(r"STFT 冲击带瞬时峰值 ($\mathrm{m/s^2}$)", fontsize=9.5)
    ax.set_title("④ 步骤 5 同轴叠绘：RP2_A2 在 2000~2500 Hz 频带的瞬时幅值演化", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.1)
    ax.grid(True, alpha=0.25)

    fig.suptitle("第一级齿轮副 LPM v3 健康与缺齿的五步分析对照", fontsize=13.5, fontweight="bold", y=0.992)
    fig.tight_layout()
    out_png = RESULT_GRAPH_DIR / "LPM五步_健康vs缺齿四维特征同轴叠绘总览.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return out_png


# ==============================================================================
# 15 页 A4 竖版 PDF 排版与逐页 PNG 预览输出
# ==============================================================================
def _draw_header_and_notes(fig, title_left: str, page_no: int, total_pages: int, note_top: float = 0.135) -> None:
    fig.text(0.055, 0.962, title_left, fontsize=12.5, fontweight="bold", color="#0f172a", va="center")
    fig.text(0.945, 0.962, f"{page_no} / {total_pages}", fontsize=9.5, color="#64748b", ha="right", va="center")
    fig.add_artist(plt.Line2D([0.055, 0.945], [0.944, 0.944], transform=fig.transFigure, color="#cbd5e1", linewidth=0.9))
    fig.add_artist(plt.Line2D([0.055, 0.945], [note_top, note_top], transform=fig.transFigure, color="#cbd5e1", linewidth=0.8))
    fig.text(0.055, note_top - 0.018, "批注 / 笔记：", fontsize=8.8, fontweight="bold", color="#64748b", va="top")


def _place_image_in_box(fig, img_path: Path, box: Tuple[float, float, float, float], tag_text: str = "", tag_color: str = "#1e293b") -> None:
    ax = fig.add_axes(box)
    ax.axis("off")
    img = mpimg.imread(str(img_path))
    ax.imshow(img)
    if tag_text:
        fig.text(box[0], box[1] + box[3] + 0.004, tag_text, fontsize=9.2, fontweight="bold", color=tag_color, va="bottom")


def _save_pdf_and_preview(pdf: PdfPages, fig, page_no: int) -> None:
    pdf.savefig(fig, dpi=200)
    fig.savefig(LPM_PREVIEW_DIR / f"页面_{page_no:02d}.png", dpi=150)
    plt.close(fig)


def build_lpm_print_pdf(
    p02_figs: Tuple[Path, Path],
    s1_figs: Dict[str, Tuple[Path, Path]],
    s2_figs: Dict[str, Tuple[Path, Path]],
    s3_figs: Dict[str, Tuple[Path, Path]],
    s4_figs: Dict[str, Tuple[Path, Path]],
    s5_figs: Dict[str, Tuple[Path, Path]],
    p13_figs: Tuple[Path, Path],
    p14_figs: Tuple[Path, Path],
    overlay_png: Path,
    comparison: pd.DataFrame,
    impact_centers: List[float],
) -> Path:
    rp2 = comparison.loc[comparison["通道"] == "RP2_A2"].set_index("特征指标")

    def pair(metric: str, digits: int = 2) -> str:
        row = rp2.loc[metric]
        return f"{row['健康基准']:.{digits}f} → {row['缺齿故障']:.{digits}f}"

    out_pdf = RESULT_REPORT_DIR / "LPM健康与缺齿分析图集.pdf"
    a4_size = (8.27, 11.69)

    paired_pages = [
        ("模型对照   第一级齿轮副集中参数动力学模型与啮合激励", p02_figs[0], p02_figs[1]),
        ("步骤 1 · 图 1   四通道全时段时域波形（稳态段 0.05~0.648 s）", s1_figs["健康"][0], s1_figs["缺齿"][0]),
        ("步骤 1 · 图 2   时间步长检查与稳态局部啮合周期", s1_figs["健康"][1], s1_figs["缺齿"][1]),
        ("步骤 2 · 图 1   四通道时域统计特征（健康与缺齿统一纵轴）", s2_figs["健康"][0], s2_figs["缺齿"][0]),
        ("步骤 2 · 图 2   标准化加速度概率分布与峭度重尾对照", s2_figs["健康"][1], s2_figs["缺齿"][1]),
        ("步骤 3 · 图 1   四通道全奈奎斯特频谱（0 ~ 6400 Hz + 模态标定）", s3_figs["健康"][0], s3_figs["缺齿"][0]),
        ("步骤 3 · 图 2   啮合基频与二倍频边频带放大（同纵轴对照）", s3_figs["健康"][1], s3_figs["缺齿"][1]),
        ("步骤 4 · 图 1   RP2_A2 谱峭度优选带（2000~2500 Hz）包络解调过程", s4_figs["健康"][0], s4_figs["缺齿"][0]),
        ("步骤 4 · 图 2   四通道希尔伯特包络谱（0 ~ 60 Hz）", s4_figs["健康"][1], s4_figs["缺齿"][1]),
        ("步骤 5 · 图 1   四通道 STFT 时频图（0 ~ 6400 Hz，统一色标）", s5_figs["健康"][0], s5_figs["缺齿"][0]),
        ("步骤 5 · 图 2   RP2_A2 时频图与双频带瞬时幅值联动演化", s5_figs["健康"][1], s5_figs["缺齿"][1]),
    ]
    total_pages = 15

    with PdfPages(out_pdf) as pdf:
        # === P01：封面目录与关键参数速查 ===
        fig = plt.figure(figsize=a4_size, facecolor="white")
        fig.text(
            0.06,
            0.935,
            "第一级齿轮副健康 vs 缺齿 LPM 仿真五步分析图集（v3 光滑齿面 · 5 周期 + 啮合力联动版）",
            fontsize=13.6,
            fontweight="bold",
            color="#0f172a",
        )
        fig.text(
            0.06,
            0.903,
            f"工况：输入 30 Hz (1800 rpm) | 中间轴 f_mid = 9.16 Hz (T = 0.1092 s) | 啮合 f_m1 = 870 Hz | fs = 12800 Hz | 稳态 {SIM_TRIM_START_S:.2f}~{SIM_TRIM_END_S:.3f} s (5 周期)",
            fontsize=7.9,
            color="#475569",
        )
        fig.add_artist(plt.Line2D([0.06, 0.94], [0.886, 0.886], transform=fig.transFigure, color="#94a3b8", linewidth=1.1))

        toc_items = [(idx + 2, p[0]) for idx, p in enumerate(paired_pages)] + [
            (13, "补充 · 冲击瞬间   单次冲击四通道放大与 RP2 五次周期性冲击细节对比"),
            (14, "补充 · 啮合力联动 刚度/空程突变、总接触力脱啮碰撞与四通道振动时域对照"),
            (15, "五步总结总览   健康 vs 缺齿四维特征同轴叠绘与敏感度对比"),
        ]
        y_cursor = 0.852
        for pno, ptitle in toc_items:
            fig.text(0.065, y_cursor, f"P{pno:02d}", fontsize=9.8, fontweight="bold", color="#2563eb", va="center")
            fig.text(0.125, y_cursor, ptitle, fontsize=9.4, color="#1e293b", va="center")
            fig.add_artist(plt.Line2D([0.06, 0.94], [y_cursor - 0.019, y_cursor - 0.019], transform=fig.transFigure, color="#f1f5f9", linewidth=0.8))
            y_cursor -= 0.041

        summary_text = (
            f"Stage1LPM v3 分析窗口为 {SIM_TRIM_START_S:.2f}～{SIM_TRIM_END_S:.3f} s，共覆盖 {len(impact_centers)} 次第 15 号单齿缺失过啮合冲击。\n"
            "模型接入准静态双刚度、+9.53 μm 故障几何脱啮空程与 μ=0.08 节点变向滑动摩擦，经 5400 Hz 抗混叠降采样至 12800 Hz。\n"
            "v3 光滑齿面版直接采用 0.20 mm 准静态网格的齿面接触轮廓（不再放大至 Explicit 0.40 mm 粗网格水平），更接近真实光滑渐开线齿面。\n"
            "频谱覆盖 0～6400 Hz 并标定 LPM 线性化耦合模态；包络分析在 2000～2500 Hz 带通后解调（0.050～0.645 s 避开滤波边缘）。\n"
            "总法向啮合接触力、有效穿透变形与四通道轴心加速度共用时间轴，完整呈现“脱啮归零 → 追赶碰撞尖峰”的动力学闭环。"
        )
        fig.text(
            0.06,
            0.275,
            summary_text,
            fontsize=7.9,
            color="#1e293b",
            va="top",
            linespacing=1.55,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.9),
        )
        fig.add_artist(plt.Line2D([0.06, 0.94], [0.135, 0.135], transform=fig.transFigure, color="#cbd5e1", linewidth=0.8))
        fig.text(0.06, 0.118, "总批注 / 阅读笔记：", fontsize=9.0, fontweight="bold", color="#64748b", va="top")
        fig.text(0.94, 0.025, f"1 / {total_pages}", fontsize=9.2, color="#64748b", ha="right")
        _save_pdf_and_preview(pdf, fig, 1)

        # === P02 ~ P12：健康（上）vs 缺齿（下）配对对照页 ===
        for idx, (ptitle, img_h, img_m) in enumerate(paired_pages, start=2):
            fig = plt.figure(figsize=a4_size, facecolor="white")
            _draw_header_and_notes(fig, ptitle, idx, total_pages, note_top=0.125)
            tag_h = "健康基准模型与准静态双刚度激励（LPM v3）" if idx == 2 else "健康基准（LPM v3）"
            tag_m = "第 15 号齿全缺脱啮接触机理与空程激励（LPM v3）" if idx == 2 else "缺齿故障（第 15 号齿，LPM v3）"
            _place_image_in_box(fig, img_h, (0.055, 0.540, 0.890, 0.375), tag_h, C_HEALTHY)
            _place_image_in_box(fig, img_m, (0.055, 0.140, 0.890, 0.375), tag_m, C_MISSING)
            _save_pdf_and_preview(pdf, fig, idx)

        # === P13：补充 · 冲击瞬间 ===
        fig = plt.figure(figsize=a4_size, facecolor="white")
        _draw_header_and_notes(fig, "补充 · 冲击瞬间   典型冲击四通道放大与五次周期性冲击对照", 13, total_pages, note_top=0.125)
        _place_image_in_box(
            fig,
            p13_figs[0],
            (0.055, 0.515, 0.890, 0.400),
            f"图 1：第 3 次缺齿冲击瞬间（t ≈ {impact_centers[2]:.4f} s）四通道健康 vs 缺齿叠加",
            "#991b1b",
        )
        _place_image_in_box(
            fig,
            p13_figs[1],
            (0.055, 0.140, 0.890, 0.350),
            "图 2：中间轴 RP2 全部 5 次周期性冲击瞬间细节对照（ΔT ≈ 0.1092 s）",
            "#991b1b",
        )
        _save_pdf_and_preview(pdf, fig, 13)

        # === P14：补充 · 啮合力联动 ===
        fig = plt.figure(figsize=a4_size, facecolor="white")
        _draw_header_and_notes(fig, "补充 · 啮合力联动   刚度/空程突变、总接触力脱啮碰撞与四通道振动对照", 14, total_pages, note_top=0.125)
        _place_image_in_box(
            fig,
            p14_figs[0],
            (0.055, 0.485, 0.890, 0.430),
            "图 1：第 3 次缺齿过啮合瞬间刚度/空程、总法向接触力脱啮碰撞与四通道振动同轴对照",
            "#991b1b",
        )
        _place_image_in_box(
            fig,
            p14_figs[1],
            (0.055, 0.140, 0.890, 0.320),
            "图 2：稳态 5 周期（0.05~0.648 s）总啮合接触力与 RP2_A2 振动加速度联动演化",
            "#0f172a",
        )
        _save_pdf_and_preview(pdf, fig, 14)

        # === P15：五步总结总览 ===
        fig = plt.figure(figsize=a4_size, facecolor="white")
        _draw_header_and_notes(fig, "五步总结总览   健康 vs 缺齿四维特征同轴叠绘与诊断结论", 15, total_pages, note_top=0.22)
        _place_image_in_box(fig, overlay_png, (0.050, 0.360, 0.900, 0.555), "主力通道 RP2_A2 及四通道故障敏感度同图叠绘（LPM v3）", "#0f172a")
        concl_box = (
            "中间轴切向通道 RP2_A2（LPM v3：健康 → 缺齿）\n"
            + rf"时域  RMS {pair('有效值RMS (m/s²)')} $\mathrm{{m/s^2}}$，稳态峰值 {pair('稳态峰值 (m/s²)')} $\mathrm{{m/s^2}}$。" + "\n"
            + rf"频域  1740 Hz 幅值 {pair('2fm1 (1740 Hz) 幅值 (m/s²)')} $\mathrm{{m/s^2}}$，二倍啮合频率边频比 {pair('2fm1 边频比 (%)')} %。" + "\n"
            + f"包络  2000～2500 Hz 滤波峭度 {pair('2000~2500 Hz 带通滤波峭度')}，9.16 Hz 峰噪比 {pair('9.16 Hz 真实峰噪比 SNR')}。\n"
            + f"时频  全频带波动 CV {pair('全频带稳态能量波动 CV (%)')} %，冲击带波动 CV {pair('2000~2500 Hz 冲击带能量波动 CV (%)')} %。"
        )
        fig.text(
            0.055,
            0.335,
            concl_box,
            fontsize=8.3,
            color="#0f172a",
            va="top",
            linespacing=1.52,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=0.9),
        )
        _save_pdf_and_preview(pdf, fig, 15)

    return out_pdf


def main() -> None:
    for d in (
        LPM_HEALTHY_DATA_DIR,
        LPM_MISSING_DATA_DIR,
        LPM_HEALTHY_GRAPH_DIR,
        LPM_MISSING_GRAPH_DIR,
        LPM_EXTRA_GRAPH_DIR,
        LPM_PREVIEW_DIR,
        RESULT_REPORT_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)

    meta = load_lpm_metadata()
    impact_centers = [float(x) for x in meta.get("detected_lpm_impact_times_s", [0.14375, 0.25297, 0.36211, 0.47133, 0.58055])]

    print("[1/5] 运行 64 子步 LPM v3 动力学积分以提取内部接触力、动态变形与模态频率...")
    res_h, res_m, coupled_modes = run_lpm_internal_histories(meta)

    print("[2/5] 绘制 P02 模型原理示意与步骤 1~5 配对分析图表...")
    stats = compute_contact_stats(res_h, res_m)
    print("    接触统计:", {k: round(v, 3) for k, v in stats.items()})
    p02_figs = build_p02_model_figures(coupled_modes, stats)
    s1_figs = run_step1(impact_centers)
    s2_figs = run_step2()
    s3_figs = run_step3(coupled_modes)
    s4_figs = run_step4(impact_centers)
    s5_figs = run_step5(impact_centers)

    print("[3/5] 绘制 P13 冲击瞬间放大图与 P14 啮合力-振动锁相联动图...")
    p13_figs = build_p13_impact_zoom_figures(impact_centers)
    p14_figs = build_p14_contact_force_figures(res_h, res_m, meta, impact_centers)

    print("[4/5] 汇总 LPM 五步核心特征对比总表与 P15 四维同轴叠绘总览图...")
    comparison = build_lpm_master_comparison_csv()
    overlay_png = build_lpm_four_panel_overlay(impact_centers)

    print("[5/5] 排版生成 15 页 A4 竖版内嵌字体打印版 PDF 与逐页预览 PNG...")
    out_pdf = build_lpm_print_pdf(
        p02_figs=p02_figs,
        s1_figs=s1_figs,
        s2_figs=s2_figs,
        s3_figs=s3_figs,
        s4_figs=s4_figs,
        s5_figs=s5_figs,
        p13_figs=p13_figs,
        p14_figs=p14_figs,
        overlay_png=overlay_png,
        comparison=comparison,
        impact_centers=impact_centers,
    )
    print("已完成独立 LPM 五步图集 PDF:", out_pdf)


if __name__ == "__main__":
    main()
