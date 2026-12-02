# -*- coding: utf-8 -*-
"""
生成“左：齿轮啮合实时彩虹 Von Mises 应力云图 + 跟随齿号标注 | 右：竖向五轨独立分列（#13, #14, #16, #17, 总接触力）+ 轴心振动”慢动作动画

支持：
  - --preview <out_png> : 渲染碰撞峰值单帧高清预览图用于版面质检
  - 默认正式模式        : 输出高清 30 fps 慢动作 MP4 与 20 fps GIF
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
import numpy as np
from scipy.signal import butter, sosfiltfilt

# 统一宋体 + STIX 数学字体
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["SimSun", "NSimSun", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"

# 经典 Abaqus 12 阶彩虹应力色表（深蓝 -> 青 -> 翠绿 -> 明黄 -> 橙 -> 鲜红）
ABAQUS_RAINBOW = LinearSegmentedColormap.from_list(
    "abaqus_rainbow",
    [
        "#0000FF",
        "#0055FF",
        "#00AAFF",
        "#00FFFF",
        "#00FFAA",
        "#00FF44",
        "#66FF00",
        "#CCFF00",
        "#FFEE00",
        "#FFAA00",
        "#FF5500",
        "#FF0000",
    ],
    N=256,
)

TOOTH_COLORS = {
    13: "#475569",  # 深灰蓝
    14: "#0284C7",  # 亮天蓝
    16: "#EA580C",  # 鲜橙红（缺齿后猛撞主齿）
    17: "#9333EA",  # 亮紫
}

X_VIEW = (14.2, 31.2)
Y_VIEW = (-10.8, 10.8)


def _lowpass_clean(t_raw: np.ndarray, y_raw: np.ndarray, cutoff_hz: float = 5400.0, nonneg: bool = False) -> tuple[np.ndarray, np.ndarray]:
    fs_hi = 128000.0
    t_u = np.arange(float(t_raw[0]), float(t_raw[-1]) + 1e-12, 1.0 / fs_hi)
    y_u = np.interp(t_u, t_raw, y_raw)
    if len(y_u) > 30:
        sos = butter(6, cutoff_hz / (0.5 * fs_hi), btype="low", output="sos")
        y_u = sosfiltfilt(sos, y_u)
    if nonneg:
        y_u = np.maximum(y_u, 0.0)
    return t_u, y_u


def render_animation(npz_path: Path, out_mp4: Path | None, out_gif: Path | None, preview_png: Path | None = None) -> None:
    d = np.load(npz_path)
    c29, conn29 = d["c29"], d["conn29"]
    c95, conn95 = d["c95"], d["conn95"]
    ftimes = d["frame_times"]
    u29, u95 = d["u29"], d["u95"]
    s29, s95 = d["s29"], d["s95"]
    tip_keys = d["tooth_tip_keys"]
    tip_idxs = {int(k): int(idx) for k, idx in zip(tip_keys, d["tooth_tip_idxs"])}

    t_win_start = float(ftimes[0])
    t_win_end = float(ftimes[-1])

    # 处理历程曲线（单齿接触力 + 总力 + RP2_A2）
    t_cf_raw = d["t_cf"]
    t_cf, cf_total = _lowpass_clean(t_cf_raw, d["CFNM_TEETH"], nonneg=True)
    cf_teeth = {}
    for ti in (13, 14, 16, 17):
        _, cf_teeth[ti] = _lowpass_clean(t_cf_raw, d[f"CFNM_T{ti}"], nonneg=True)

    m_cf = (t_cf >= t_win_start - 0.0003) & (t_cf <= t_win_end + 0.0003)
    t_cf_w = t_cf[m_cf]
    cf_total_w = cf_total[m_cf]
    cf_teeth_w = {ti: cf_teeth[ti][m_cf] for ti in (13, 14, 16, 17)}

    t_rp_raw = d["t_rp2"]
    t_rp, rp2_a2 = _lowpass_clean(t_rp_raw, d["RP2_A2_mms2"] / 1000.0, nonneg=False)
    rp2_a2 = rp2_a2 - float(np.mean(rp2_a2[t_rp >= 0.05]))
    m_rp = (t_rp >= t_win_start - 0.0003) & (t_rp <= t_win_end + 0.0003)
    t_rp_w = t_rp[m_rp]
    rp2_w = rp2_a2[m_rp]

    # 计算啮合视窗内的非线性增强彩虹色标上限
    vis_stresses = []
    for k in range(len(ftimes)):
        p29 = c29 + u29[k]
        ec29 = np.mean(p29[conn29], axis=1)
        m29 = (ec29[:, 0] >= X_VIEW[0] - 2) & (ec29[:, 0] <= X_VIEW[1] + 2) & (np.abs(ec29[:, 1]) <= Y_VIEW[1] + 2)
        p95 = c95 + u95[k]
        ec95 = np.mean(p95[conn95], axis=1)
        m95 = (ec95[:, 0] >= X_VIEW[0] - 2) & (ec95[:, 0] <= X_VIEW[1] + 2) & (np.abs(ec95[:, 1]) <= Y_VIEW[1] + 2)
        vis_stresses.append(s29[k, m29])
        vis_stresses.append(s95[k, m95])
    all_vis_s = np.concatenate(vis_stresses)
    vmax_mpa = float(max(30.0, np.percentile(all_vis_s, 99.85)))
    norm = PowerNorm(gamma=0.58, vmin=0.0, vmax=vmax_mpa)

    # ==================== 构建画布布局（左：应力网格+色棒 | 右：5行接触力分轨 + 1行振动 = 共6行） ====================
    fig = plt.figure(figsize=(15.2, 8.6), dpi=135, facecolor="white")
    outer_gs = fig.add_gridspec(
        1, 4,
        width_ratios=[1.08, 0.028, 0.14, 1.24],
        left=0.045, right=0.978, bottom=0.075, top=0.890,
        wspace=0.05,
    )
    ax_mesh = fig.add_subplot(outer_gs[0, 0])
    cax = fig.add_subplot(outer_gs[0, 1])

    right_gs = outer_gs[0, 3].subgridspec(
        6, 1,
        height_ratios=[1.0, 1.0, 1.0, 1.0, 1.08, 1.22],
        hspace=0.16,
    )

    fig.suptitle(
        "第一级齿轮副缺齿过啮合慢动作机理对照（左：实时 Von Mises 应力云图  |  右：五轨接触力分解与轴心振动）",
        fontsize=15.5, fontweight="bold", y=0.962, color="#0F2942",
    )

    # --- 左图：有限元网格与应力云图 ---
    ax_mesh.set_facecolor("#F8FAFC")
    ax_mesh.set_aspect("equal")
    ax_mesh.set_xlim(*X_VIEW)
    ax_mesh.set_ylim(*Y_VIEW)
    ax_mesh.set_xlabel("X 坐标", fontsize=11.5)
    ax_mesh.set_ylabel("Y 坐标", fontsize=11.5)
    ax_mesh.set_title("主动小轮（左，逆时针） /  从动大轮（右，顺时针）", fontsize=12.8, fontweight="bold", pad=10)

    poly_coll = PolyCollection([], cmap=ABAQUS_RAINBOW, norm=norm, edgecolors="#1E293B", linewidths=0.22, antialiased=True)
    ax_mesh.add_collection(poly_coll)
    cbar = fig.colorbar(poly_coll, cax=cax)
    cbar.set_label("Von Mises 应力", fontsize=11.5)

    time_badge = ax_mesh.text(
        0.03, 0.965, "", transform=ax_mesh.transAxes, va="top", ha="left",
        fontsize=11.5, fontweight="bold", color="#0F2942",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#94A3B8", alpha=0.94),
    )
    state_badge = ax_mesh.text(
        0.03, 0.035, "", transform=ax_mesh.transAxes, va="bottom", ha="left",
        fontsize=11.2, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FEF2F2", edgecolor="#FCA5A5", alpha=0.94),
    )

    tooth_texts = {}
    for ti in (13, 14, 16, 17):
        tooth_texts[ti] = ax_mesh.text(
            0, 0, f"#{ti}", fontsize=11.5, fontweight="bold", color="white",
            ha="center", va="center", visible=False,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=TOOTH_COLORS[ti], edgecolor="white", lw=1.0, alpha=0.92),
        )
    gap_text = ax_mesh.text(
        0, 0, "#15 缺齿", fontsize=11.0, fontweight="bold", color="#B91C1C",
        ha="center", va="center", visible=False,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF08A", edgecolor="#DC2626", lw=1.2, ls="--", alpha=0.95),
    )

    # --- 右上五行独立接触力轨道（#13, #14, #16, #17, 总接触力，严格统一纵轴量程 0~395 N） ---
    cf_ymax = float(max(395.0, np.max(cf_total_w) * 1.12))
    track_specs = [
        ("T13", "#13 齿接触力", cf_teeth_w[13], TOOTH_COLORS[13]),
        ("T14", "#14 齿接触力", cf_teeth_w[14], TOOTH_COLORS[14]),
        ("T16", "#16 齿接触力", cf_teeth_w[16], TOOTH_COLORS[16]),
        ("T17", "#17 齿接触力", cf_teeth_w[17], TOOTH_COLORS[17]),
        ("ALL", "总法向接触力", cf_total_w, "#0F172A"),
    ]

    cf_axes = []
    cf_lines = {}
    cf_dots = {}
    cf_cursors = []
    cf_val_texts = {}

    for idx_r, (key, label_txt, y_arr, col) in enumerate(track_specs):
        ax_r = fig.add_subplot(right_gs[idx_r, 0], sharex=cf_axes[0] if cf_axes else None)
        cf_axes.append(ax_r)

        if idx_r == 0:
            ax_r.set_title("单齿与总法向接触力五轨独立实时轮询（统一量程，单位：N）", fontsize=12.5, fontweight="bold", pad=8)

        # 浅色底纹完整轨迹预览
        ax_r.plot(t_cf_w * 1000.0, y_arr, color=col, lw=1.0, alpha=0.18)
        if key == "ALL":
            # 标出 #15 缺齿踏空极窄高亮条
            ax_r.axvspan(142.05, 142.32, color="#FEF08A", alpha=0.65, zorder=0)

        ln, = ax_r.plot([], [], color=col, lw=2.1)
        dt, = ax_r.plot([], [], "o", color=col, markersize=5.8, zorder=6)
        cur = ax_r.axvline(t_win_start * 1000.0, color="#DC2626", lw=1.15, ls=":", alpha=0.85)

        cf_lines[key] = (ln, y_arr)
        cf_dots[key] = dt
        cf_cursors.append(cur)

        ax_r.set_ylim(-15, cf_ymax)
        ax_r.set_yticks([0, 200, 350])
        ax_r.tick_params(axis="y", labelsize=9.2)
        ax_r.grid(True, alpha=0.22)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        plt.setp(ax_r.get_xticklabels(), visible=False)

        if idx_r == 2:
            ax_r.set_ylabel("接触力", fontsize=11.5)

        # 左上角轨道名称标签 + 右上角实时数值
        ax_r.text(
            0.015, 0.84, label_txt, transform=ax_r.transAxes, va="top", ha="left",
            fontsize=10.2, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
        )
        cf_val_texts[key] = ax_r.text(
            0.985, 0.84, "", transform=ax_r.transAxes, va="top", ha="right",
            fontsize=10.2, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#E2E8F0", alpha=0.90),
        )

    # --- 第 6 行（右下）：同时间轴 RP2_A2 轴心振动响应 ---
    ax_vib = fig.add_subplot(right_gs[5, 0], sharex=cf_axes[0])
    vib_ymax = float(max(265.0, np.max(np.abs(rp2_w)) * 1.15))
    ax_vib.plot(t_rp_w * 1000.0, rp2_w, color="#FCA5A5", lw=1.0, alpha=0.25)
    ax_vib.axhline(0.0, color="#94A3B8", lw=0.8, ls="--")
    line_vib, = ax_vib.plot([], [], color="#DC2626", lw=2.0)
    dot_vib, = ax_vib.plot([], [], "o", color="#991B1B", markersize=5.8, zorder=6)
    cursor_vib = ax_vib.axvline(t_win_start * 1000.0, color="#DC2626", lw=1.15, ls=":", alpha=0.85)

    ax_vib.set_xlim(t_win_start * 1000.0, t_win_end * 1000.0)
    ax_vib.set_ylim(-vib_ymax, vib_ymax)
    ax_vib.set_yticks([-200, 0, 200])
    ax_vib.tick_params(axis="both", labelsize=9.8)
    ax_vib.set_xlabel("仿真时间", fontsize=11.5)
    ax_vib.set_ylabel("加速度", fontsize=10.8)
    ax_vib.grid(True, alpha=0.22)
    ax_vib.spines["top"].set_visible(False)
    ax_vib.spines["right"].set_visible(False)

    ax_vib.text(
        0.015, 0.85, "中间轴切向振动 RP2_A2", transform=ax_vib.transAxes, va="top", ha="left",
        fontsize=10.2, fontweight="bold", color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
    )
    vib_val_text = ax_vib.text(
        0.985, 0.85, "", transform=ax_vib.transAxes, va="top", ha="right",
        fontsize=10.2, fontweight="bold", color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FEF2F2", edgecolor="#FECACA", alpha=0.90),
    )

    def update(frame_idx: int):
        tk = float(ftimes[frame_idx])
        tk_ms = tk * 1000.0

        # 1. 更新两个齿轮视窗内的变形单元与应力色值
        p29 = c29 + u29[frame_idx]
        polys29 = p29[conn29]
        ec29 = np.mean(polys29, axis=1)
        m29 = (ec29[:, 0] >= X_VIEW[0] - 2.5) & (ec29[:, 0] <= X_VIEW[1] + 2.5) & (np.abs(ec29[:, 1]) <= Y_VIEW[1] + 2.5)

        p95 = c95 + u95[frame_idx]
        polys95 = p95[conn95]
        ec95 = np.mean(polys95, axis=1)
        m95 = (ec95[:, 0] >= X_VIEW[0] - 2.5) & (ec95[:, 0] <= X_VIEW[1] + 2.5) & (np.abs(ec95[:, 1]) <= Y_VIEW[1] + 2.5)

        verts = np.concatenate([polys29[m29], polys95[m95]], axis=0)
        svals = np.concatenate([s29[frame_idx, m29], s95[frame_idx, m95]], axis=0)
        poly_coll.set_verts(verts)
        poly_coll.set_array(svals)

        # 2. 更新跟随旋转的齿号标签
        for ti in (13, 14, 16, 17):
            if ti in tip_idxs:
                pt = p95[tip_idxs[ti]]
                vec_x = (93.0 - pt[0])
                vec_y = (0.0 - pt[1])
                vlen = max(1e-6, float(np.hypot(vec_x, vec_y)))
                lx = float(pt[0] + 3.7 * vec_x / vlen)
                ly = float(pt[1] + 3.7 * vec_y / vlen)
                in_box = (X_VIEW[0] + 0.8 <= lx <= X_VIEW[1] - 0.8) and (Y_VIEW[0] + 0.8 <= ly <= Y_VIEW[1] - 0.8)
                tooth_texts[ti].set_position((lx, ly))
                tooth_texts[ti].set_visible(in_box)

        if 14 in tip_idxs and 16 in tip_idxs:
            p14 = p95[tip_idxs[14]]
            p16 = p95[tip_idxs[16]]
            mid_x = 0.5 * (p14[0] + p16[0]) + 1.6
            mid_y = 0.5 * (p14[1] + p16[1])
            in_gap = (X_VIEW[0] + 1.0 <= mid_x <= X_VIEW[1] - 1.0) and (Y_VIEW[0] + 0.8 <= mid_y <= Y_VIEW[1] - 0.8)
            gap_text.set_position((mid_x, mid_y))
            gap_text.set_visible(in_gap)

        # 3. 更新右侧 5 行独立接触力轨道
        mc = t_cf_w <= tk + 1e-7
        t_ms_sub = t_cf_w[mc] * 1000.0
        for cur in cf_cursors:
            cur.set_xdata([tk_ms, tk_ms])

        tot_now = 0.0
        for key, (ln, y_arr) in cf_lines.items():
            ys = y_arr[mc]
            ln.set_data(t_ms_sub, ys)
            if len(ys) > 0:
                val_now = float(ys[-1])
                cf_dots[key].set_data([t_ms_sub[-1]], [val_now])
            else:
                val_now = 0.0
                cf_dots[key].set_data([], [])
            cf_val_texts[key].set_text(f"{val_now:5.1f} N")
            if key == "ALL":
                tot_now = val_now

        # 4. 更新右下振动曲线
        mv = t_rp_w <= tk + 1e-7
        tv_sub = t_rp_w[mv] * 1000.0
        yv_sub = rp2_w[mv]
        line_vib.set_data(tv_sub, yv_sub)
        if len(yv_sub) > 0:
            v_now = float(yv_sub[-1])
            dot_vib.set_data([tv_sub[-1]], [v_now])
            vib_val_text.set_text(f"{v_now:+6.1f} m/s²")
        cursor_vib.set_xdata([tk_ms, tk_ms])

        # 5. 动态状态解说标签
        time_badge.set_text(f"t = {tk_ms:.2f} ms")
        if 0.1419 <= tk <= 0.14235 and tot_now < 25.0:
            state_badge.set_text("阶段：#15 缺齿悬空踏空（总接触力跌至 0 N！）")
        elif 0.14235 < tk <= 0.14385:
            state_badge.set_text("阶段：#16 齿滞后追赶猛撞（齿面爆红 + 触发剧烈振动冲击！）")
        elif 0.1403 <= tk < 0.1419:
            state_badge.set_text("阶段：#14 齿独自承载 → 即将退出啮合")
        elif tk > 0.14385:
            state_badge.set_text("阶段：#17 齿平稳接班，冲击振动阻尼衰减")
        else:
            state_badge.set_text("阶段：#13 → #14 齿正常渐开线交替啮合")

        return [poly_coll, line_vib, dot_vib, cursor_vib, time_badge, state_badge]

    if preview_png is not None:
        pk_f = int(np.argmax(np.max(s95, axis=1)))
        update(pk_f)
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png)
        plt.close(fig)
        print("[PREVIEW_OK]", preview_png)
        return

    anim = FuncAnimation(fig, update, frames=len(ftimes), interval=33, blit=False)
    if out_mp4 is not None:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        writer_mp4 = FFMpegWriter(fps=30, bitrate=4500, extra_args=["-pix_fmt", "yuv420p"])
        anim.save(str(out_mp4), writer=writer_mp4)
        print("[MP4_OK]", out_mp4)

    if out_gif is not None:
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        anim_gif = FuncAnimation(fig, update, frames=range(0, len(ftimes), 2), interval=50, blit=False)
        anim_gif.save(str(out_gif), writer=PillowWriter(fps=20))
        print("[GIF_OK]", out_gif)

    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--mp4", default="")
    ap.add_argument("--gif", default="")
    ap.add_argument("--preview", default="")
    args = ap.parse_args()

    render_animation(
        npz_path=Path(args.npz),
        out_mp4=Path(args.mp4) if args.mp4 else None,
        out_gif=Path(args.gif) if args.gif else None,
        preview_png=Path(args.preview) if args.preview else None,
    )
