"""
风电机组第一级齿轮副健康 vs 缺齿时域振动动态对照动画（v2 精修仿真数据）

输出：
    analysis/result/graphs/仿真健康与缺齿时域波形对照动画.mp4
布局（16:9 高清 1920x1080，30 fps）：
    - 左侧（全景演化）：RP2_A1（上）与 RP2_A2（下）0~0.50 s 全时段逐步绘制 + 滑动 20 ms 视窗框
    - 右侧（局部示波）：同步滚动放大 20 ms 窗口，清晰展示一级啮合周期与 0.145/0.254/0.363/0.472 s 缺齿冲击突发
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Rectangle
import numpy as np

# 复用项目统一数据读取模块
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from 数据读取模块 import PROJECT_ROOT, load_simulation_csv

# 字体与渲染配置（无缺失字形）
plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "PingFang HK", "STHeiti", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["animation.ffmpeg_path"] = "/opt/homebrew/bin/ffmpeg"

HEALTHY_FILE = "sim_healthy_30Hz_12800Hz_v2.csv"
MISSING_FILE = "sim_missing_30Hz_12800Hz_v2.csv"
OUT_MP4 = PROJECT_ROOT / "analysis" / "result" / "graphs" / "仿真健康与缺齿时域波形对照动画.mp4"

# 核心物理参数与缺齿冲击时刻
STARTUP_END = 0.050
IMPACT_TIMES = [0.145, 0.254, 0.363, 0.472]
ZOOM_WIN = 0.020  # 20 ms 局部滚动示波窗口（约 17.4 个啮合周期）
ZOOM_LEAD = 0.004  # 当前时刻右侧留白 4 ms，视觉更自然

# 配色（学术演示高对比浅色主题）
C_HEALTHY = "#2563EB"   # 蓝色：健康基准
C_MISSING = "#DC2626"   # 红色：缺齿故障
C_IMPACT = "#D97706"    # 琥珀：冲击高亮
C_BG = "#FFFFFF"
C_PANEL = "#F8FAFC"
C_TEXT = "#0F172A"
C_MUTED = "#475569"
C_GRID = "#E2E8F0"


def build_animation() -> None:
    # 1. 读取 v2 健康与缺齿的 RP2_A1 / RP2_A2 数据
    t_h, a1_h, _, _ = load_simulation_csv(HEALTHY_FILE, column="RP2_A1", trim_start_s=0.0)
    _, a2_h, _, _ = load_simulation_csv(HEALTHY_FILE, column="RP2_A2", trim_start_s=0.0)
    t_m, a1_m, _, _ = load_simulation_csv(MISSING_FILE, column="RP2_A1", trim_start_s=0.0)
    _, a2_m, _, _ = load_simulation_csv(MISSING_FILE, column="RP2_A2", trim_start_s=0.0)

    t_max = float(min(t_h[-1], t_m[-1]))

    # 统一纵轴范围（留 14% 余量，避免峰值贴边）
    lim_a1 = float(max(np.max(np.abs(a1_h)), np.max(np.abs(a1_m)))) * 1.14
    lim_a2 = float(max(np.max(np.abs(a2_h)), np.max(np.abs(a2_m)))) * 1.14

    # 2. 创建 16:9 画布（16x9 英寸 @ 120 dpi = 1920x1080）
    fig = plt.figure(figsize=(16.0, 9.0), dpi=120, facecolor=C_BG)
    gs = fig.add_gridspec(
        2, 2,
        left=0.055, right=0.975, top=0.845, bottom=0.085,
        wspace=0.16, hspace=0.30,
        width_ratios=[1.48, 1.0],
    )

    ax_a1_full = fig.add_subplot(gs[0, 0])
    ax_a1_zoom = fig.add_subplot(gs[0, 1])
    ax_a2_full = fig.add_subplot(gs[1, 0])
    ax_a2_zoom = fig.add_subplot(gs[1, 1])

    # 顶部标题与动态状态栏
    fig.text(
        0.055, 0.945,
        "风电机组第一级齿轮副健康 vs 缺齿时域振动动态对照（v2 精修仿真）",
        fontsize=18, fontweight="bold", color=C_TEXT, va="center",
    )
    fig.text(
        0.055, 0.903,
        "输入转速 1800 rpm (30 Hz)  |  采样率 12800 Hz（抗混叠滤波）  |  中间轴转频 9.16 Hz（缺齿冲击周期 T = 0.109 s）",
        fontsize=10.8, color=C_MUTED, va="center",
    )

    # 右上角动态计时与冲击状态胶囊
    time_badge = fig.text(
        0.975, 0.945,
        "t = 0.000 s / 0.500 s",
        fontsize=14.5, fontweight="bold", color="#1E3A8A",
        ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=1.2),
    )
    status_badge = fig.text(
        0.975, 0.900,
        "阶段：启动升速段（0 ~ 0.05 s）",
        fontsize=10.5, fontweight="bold", color="#334155",
        ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=1.0),
    )

    # 3. 初始化 4 个子图静态装饰
    def style_ax(ax, title: str, ylabel: str, ylim: float, xlabel: str = "") -> None:
        ax.set_facecolor(C_PANEL)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=C_TEXT, pad=8, loc="left")
        ax.set_ylabel(ylabel, fontsize=10, color=C_TEXT)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=10, color=C_TEXT)
        ax.set_ylim(-ylim, ylim)
        ax.axhline(0.0, color="#94A3B8", linewidth=0.7, zorder=1)
        ax.grid(True, linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#94A3B8")
            ax.spines[sp].set_linewidth(0.9)
        ax.tick_params(colors=C_MUTED, labelsize=9.2)

    style_ax(
        ax_a1_full,
        r"RP2_A1（中间轴 X 向 · 冲击最敏感，稳态峰值 3.05×）— 全时段演化",
        r"加速度 ($\mathrm{m/s^2}$)",
        lim_a1,
    )
    style_ax(
        ax_a1_zoom,
        "RP2_A1 实时局部示波窗口（宽 20 ms ≈ 17.4 个啮合周期）",
        r"加速度 ($\mathrm{m/s^2}$)",
        lim_a1,
    )
    style_ax(
        ax_a2_full,
        r"RP2_A2（中间轴 Y 向 · 主力监测通道，稳态峰值 2.14×）— 全时段演化",
        r"加速度 ($\mathrm{m/s^2}$)",
        lim_a2,
        xlabel="仿真时间 (s)",
    )
    style_ax(
        ax_a2_zoom,
        "RP2_A2 实时局部示波窗口（宽 20 ms）",
        r"加速度 ($\mathrm{m/s^2}$)",
        lim_a2,
        xlabel="仿真时间 (s)",
    )

    for ax_full, lim in ((ax_a1_full, lim_a1), (ax_a2_full, lim_a2)):
        ax_full.set_xlim(0.0, t_max)
        # 启动段底纹
        ax_full.axvspan(0.0, STARTUP_END, color="#E2E8F0", alpha=0.55, zorder=1)
        ax_full.axvline(STARTUP_END, color="#64748B", linestyle=":", linewidth=1.0, zorder=2)
        ax_full.text(0.025, lim * 0.86, "启动段", fontsize=8.5, color="#475569", ha="center", va="top")
        # 4 次缺齿冲击理论/实测时刻辅助线
        for k, ti in enumerate(IMPACT_TIMES, start=1):
            ax_full.axvline(ti, color=C_IMPACT, linestyle="--", linewidth=0.9, alpha=0.55, zorder=2)
            ax_full.text(ti, lim * 0.93, f"#{k}", fontsize=8.2, fontweight="bold", color=C_IMPACT, ha="center", va="top")

    # 预绘制极浅的全时段背景轮廓（便于观众预判整体形态）
    ax_a1_full.plot(t_m, a1_m, color=C_MISSING, linewidth=0.5, alpha=0.12, zorder=2)
    ax_a1_full.plot(t_h, a1_h, color=C_HEALTHY, linewidth=0.5, alpha=0.14, zorder=2)
    ax_a2_full.plot(t_m, a2_m, color=C_MISSING, linewidth=0.5, alpha=0.12, zorder=2)
    ax_a2_full.plot(t_h, a2_h, color=C_HEALTHY, linewidth=0.5, alpha=0.14, zorder=2)

    # 动态曲线对象（缺齿在底层略粗、健康在上层或半透明叠加，便于对比冲击突出部分）
    line_a1_m_full, = ax_a1_full.plot([], [], color=C_MISSING, linewidth=1.05, alpha=0.90, label="缺齿仿真 (Missing v2)", zorder=4)
    line_a1_h_full, = ax_a1_full.plot([], [], color=C_HEALTHY, linewidth=0.95, alpha=0.85, label="健康基准 (Healthy v2)", zorder=5)
    line_a2_m_full, = ax_a2_full.plot([], [], color=C_MISSING, linewidth=1.05, alpha=0.90, zorder=4)
    line_a2_h_full, = ax_a2_full.plot([], [], color=C_HEALTHY, linewidth=0.95, alpha=0.85, zorder=5)

    # 全景图当前游标与滑动 20 ms 高亮框
    cursor_a1 = ax_a1_full.axvline(0.0, color="#0F172A", linewidth=1.2, zorder=7)
    cursor_a2 = ax_a2_full.axvline(0.0, color="#0F172A", linewidth=1.2, zorder=7)
    box_a1 = Rectangle((0.0, -lim_a1), ZOOM_WIN, 2 * lim_a1, facecolor="#FEF3C7", edgecolor=C_IMPACT, alpha=0.35, linewidth=1.0, zorder=3)
    box_a2 = Rectangle((0.0, -lim_a2), ZOOM_WIN, 2 * lim_a2, facecolor="#FEF3C7", edgecolor=C_IMPACT, alpha=0.35, linewidth=1.0, zorder=3)
    ax_a1_full.add_patch(box_a1)
    ax_a2_full.add_patch(box_a2)

    # 局部放大示波曲线 + 当前时刻点
    line_a1_m_zoom, = ax_a1_zoom.plot([], [], color=C_MISSING, linewidth=1.35, alpha=0.92, zorder=4)
    line_a1_h_zoom, = ax_a1_zoom.plot([], [], color=C_HEALTHY, linewidth=1.20, alpha=0.88, zorder=5)
    dot_a1_m, = ax_a1_zoom.plot([], [], "o", color=C_MISSING, markersize=5.0, zorder=6)
    dot_a1_h, = ax_a1_zoom.plot([], [], "o", color=C_HEALTHY, markersize=4.5, zorder=7)
    zcur_a1 = ax_a1_zoom.axvline(0.0, color="#0F172A", linestyle=":", linewidth=1.0, alpha=0.75, zorder=3)

    line_a2_m_zoom, = ax_a2_zoom.plot([], [], color=C_MISSING, linewidth=1.35, alpha=0.92, zorder=4)
    line_a2_h_zoom, = ax_a2_zoom.plot([], [], color=C_HEALTHY, linewidth=1.20, alpha=0.88, zorder=5)
    dot_a2_m, = ax_a2_zoom.plot([], [], "o", color=C_MISSING, markersize=5.0, zorder=6)
    dot_a2_h, = ax_a2_zoom.plot([], [], "o", color=C_HEALTHY, markersize=4.5, zorder=7)
    zcur_a2 = ax_a2_zoom.axvline(0.0, color="#0F172A", linestyle=":", linewidth=1.0, alpha=0.75, zorder=3)

    # 局部窗口动态指标小卡片
    hud_a1 = ax_a1_zoom.text(
        0.98, 0.94, "", transform=ax_a1_zoom.transAxes,
        fontsize=8.6, color=C_TEXT, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.92),
        zorder=8,
    )
    hud_a2 = ax_a2_zoom.text(
        0.98, 0.94, "", transform=ax_a2_zoom.transAxes,
        fontsize=8.6, color=C_TEXT, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.92),
        zorder=8,
    )

    # 共享图例放在左上图上方
    ax_a1_full.legend(
        loc="upper right", ncol=2, frameon=True,
        facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.2,
    )

    # 底部注释栏
    fig.text(
        0.055, 0.024,
        "提示：左侧展示 0~0.50 s 全局趋势，右侧实时放大当前 20 ms 窗口；每当游标掠过 #1~#4（0.145 / 0.254 / 0.363 / 0.472 s）时，缺齿冲击脉冲清晰凸显。",
        fontsize=9.2, color=C_MUTED, va="center",
    )

    # 4. 构造动画时间轴（420 帧匀速推进 + 45 帧结尾定格 = 465 帧 @ 30 fps ≈ 15.5 s）
    fps = 30
    n_sweep = 420
    n_hold = 45
    t_frames = np.concatenate([
        np.linspace(0.002, t_max, n_sweep),
        np.full(n_hold, t_max),
    ])

    def update(frame_idx: int):
        tc = float(t_frames[frame_idx])
        idx_h = int(np.searchsorted(t_h, tc, side="right"))
        idx_m = int(np.searchsorted(t_m, tc, side="right"))
        idx_h = max(1, min(idx_h, len(t_h)))
        idx_m = max(1, min(idx_m, len(t_m)))

        # 更新全时段渐进曲线
        line_a1_h_full.set_data(t_h[:idx_h], a1_h[:idx_h])
        line_a1_m_full.set_data(t_m[:idx_m], a1_m[:idx_m])
        line_a2_h_full.set_data(t_h[:idx_h], a2_h[:idx_h])
        line_a2_m_full.set_data(t_m[:idx_m], a2_m[:idx_m])

        cursor_a1.set_xdata([tc, tc])
        cursor_a2.set_xdata([tc, tc])

        # 计算滚动 20 ms 视窗 [w0, w1]
        w1 = max(ZOOM_WIN, min(t_max, tc + ZOOM_LEAD))
        w0 = w1 - ZOOM_WIN
        box_a1.set_x(w0)
        box_a2.set_x(w0)

        # 切片局部窗口数据（只画到当前时刻 tc，保留示波扫描感）
        zh0 = int(np.searchsorted(t_h, w0, side="left"))
        zm0 = int(np.searchsorted(t_m, w0, side="left"))

        th_z, a1h_z, a2h_z = t_h[zh0:idx_h], a1_h[zh0:idx_h], a2_h[zh0:idx_h]
        tm_z, a1m_z, a2m_z = t_m[zm0:idx_m], a1_m[zm0:idx_m], a2_m[zm0:idx_m]

        ax_a1_zoom.set_xlim(w0, w1)
        ax_a2_zoom.set_xlim(w0, w1)

        line_a1_h_zoom.set_data(th_z, a1h_z)
        line_a1_m_zoom.set_data(tm_z, a1m_z)
        dot_a1_h.set_data([th_z[-1]], [a1h_z[-1]])
        dot_a1_m.set_data([tm_z[-1]], [a1m_z[-1]])
        zcur_a1.set_xdata([tc, tc])

        line_a2_h_zoom.set_data(th_z, a2h_z)
        line_a2_m_zoom.set_data(tm_z, a2m_z)
        dot_a2_h.set_data([th_z[-1]], [a2h_z[-1]])
        dot_a2_m.set_data([tm_z[-1]], [a2m_z[-1]])
        zcur_a2.set_xdata([tc, tc])

        # 局部窗口实时峰值对比
        pk1_h = float(np.max(np.abs(a1h_z))) if len(a1h_z) else 0.0
        pk1_m = float(np.max(np.abs(a1m_z))) if len(a1m_z) else 0.0
        pk2_h = float(np.max(np.abs(a2h_z))) if len(a2h_z) else 0.0
        pk2_m = float(np.max(np.abs(a2m_z))) if len(a2m_z) else 0.0
        r1 = pk1_m / pk1_h if pk1_h > 1e-6 else 1.0
        r2 = pk2_m / pk2_h if pk2_h > 1e-6 else 1.0

        hud_a1.set_text(f"窗内峰值  健康 {pk1_h:5.1f} | 缺齿 {pk1_m:5.1f} ({r1:.2f}×)")
        hud_a2.set_text(f"窗内峰值  健康 {pk2_h:5.1f} | 缺齿 {pk2_m:5.1f} ({r2:.2f}×)")

        # 更新时间与冲击高亮状态
        time_badge.set_text(f"t = {tc:.3f} s / {t_max:.3f} s")
        hit_idx = None
        for k, ti in enumerate(IMPACT_TIMES, start=1):
            if abs(tc - ti) <= 0.011:
                hit_idx = k
                break

        if tc < STARTUP_END:
            status_badge.set_text("阶段：启动升速段（0 ~ 0.05 s）")
            status_badge.set_color("#334155")
            status_badge.get_bbox_patch().set_facecolor("#F1F5F9")
            status_badge.get_bbox_patch().set_edgecolor("#CBD5E1")
            ax_a1_zoom.set_facecolor(C_PANEL)
            ax_a2_zoom.set_facecolor(C_PANEL)
        elif hit_idx is not None:
            status_badge.set_text(f"缺齿冲击触发 #{hit_idx}（t ≈ {IMPACT_TIMES[hit_idx - 1]:.3f} s）")
            status_badge.set_color("#991B1B")
            status_badge.get_bbox_patch().set_facecolor("#FEF2F2")
            status_badge.get_bbox_patch().set_edgecolor("#EF4444")
            ax_a1_zoom.set_facecolor("#FFF7ED")
            ax_a2_zoom.set_facecolor("#FFF7ED")
        else:
            status_badge.set_text("阶段：稳态啮合段（0.05 ~ 0.50 s）")
            status_badge.set_color("#065F46")
            status_badge.get_bbox_patch().set_facecolor("#ECFDF5")
            status_badge.get_bbox_patch().set_edgecolor("#6EE7B7")
            ax_a1_zoom.set_facecolor(C_PANEL)
            ax_a2_zoom.set_facecolor(C_PANEL)

        return (
            line_a1_h_full, line_a1_m_full, line_a2_h_full, line_a2_m_full,
            cursor_a1, cursor_a2, box_a1, box_a2,
            line_a1_h_zoom, line_a1_m_zoom, dot_a1_h, dot_a1_m, zcur_a1,
            line_a2_h_zoom, line_a2_m_zoom, dot_a2_h, dot_a2_m, zcur_a2,
            hud_a1, hud_a2, time_badge, status_badge,
        )

    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    anim = FuncAnimation(fig, update, frames=len(t_frames), interval=1000 / fps, blit=False)
    writer = FFMpegWriter(
        fps=fps,
        codec="libx264",
        bitrate=3600,
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    anim.save(str(OUT_MP4), writer=writer, dpi=120)
    plt.close(fig)

    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"动画生成成功: {OUT_MP4} ({len(t_frames)} 帧, {len(t_frames)/fps:.1f} s, {size_mb:.2f} MB)")


if __name__ == "__main__":
    build_animation()
