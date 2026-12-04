"""
仿真五步汇总对照与打印版图集生成脚本（v3，第一级齿轮副）

功能与产出：
  1. 汇总健康与缺齿五步 CSV 表，生成全景定量变化率总表：
     analysis/result/data/仿真五步_健康vs缺齿核心特征对比总表.csv
  2. 生成主力通道 RP2_A2 与四通道无量纲指标“健康 vs 缺齿”同图同轴叠绘总览图：
     analysis/result/graphs/仿真五步_健康vs缺齿四维特征同轴叠绘总览.png
  3. 生成跨平台内嵌中文字体（TrueType Type 42，杜绝 Windows/macOS 乱码）的 A4 打印版对照图集 PDF（含局部接触力时共 15 页）：
     analysis/result/仿真健康与缺齿五步分析图集_打印版.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert, stft

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from 数据读取模块 import (
    PROJECT_ROOT,
    RESULT_DATA_DIR,
    RESULT_GRAPH_DIR,
    SIM_FS_TARGET,
    SIM_HEALTHY_DATA_DIR,
    SIM_HEALTHY_GRAPH_DIR,
    SIM_IMPACT_CENTERS,
    SIM_MISSING_DATA_DIR,
    SIM_MISSING_GRAPH_DIR,
    SIM_TRIM_END_S,
    SIM_TRIM_START_S,
    configure_plot_style,
    load_simulation_csv,
    load_simulation_steady_uniform,
)

configure_plot_style(plt, dpi=160)
# 确保 PDF 内嵌 TrueType 子集字体（Type 42），彻底解决跨系统中文乱码
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

HEALTHY_CSV = "sim_healthy_30Hz_12800Hz_v2.csv"
MISSING_CSV = "sim_missing_30Hz_12800Hz_v2.csv"
FM1 = 870.0
F_MID = 30.0 * 29.0 / 95.0

C_HEALTHY = "#2563EB"
C_MISSING = "#DC2626"


def build_master_comparison_csv() -> pd.DataFrame:
    """合并步骤 1~5 健康与缺齿核心定量指标，输出对比总表。"""
    s2_h = pd.read_csv(SIM_HEALTHY_DATA_DIR / "仿真步骤2_健康时域特征表.csv").set_index("通道")
    s2_m = pd.read_csv(SIM_MISSING_DATA_DIR / "仿真步骤2_缺齿时域特征表.csv").set_index("通道")
    s3_h = pd.read_csv(SIM_HEALTHY_DATA_DIR / "仿真步骤3_健康频域特征基线表.csv").set_index("通道")
    s3_m = pd.read_csv(SIM_MISSING_DATA_DIR / "仿真步骤3_缺齿频域特征表.csv").set_index("通道")
    s4_h = pd.read_csv(SIM_HEALTHY_DATA_DIR / "仿真步骤4_健康包络特征基线表.csv").set_index("通道")
    s4_m = pd.read_csv(SIM_MISSING_DATA_DIR / "仿真步骤4_缺齿包络特征表.csv").set_index("通道")
    s5_h = pd.read_csv(SIM_HEALTHY_DATA_DIR / "仿真步骤5_健康时频平稳性基线表.csv").set_index("通道")
    s5_m = pd.read_csv(SIM_MISSING_DATA_DIR / "仿真步骤5_缺齿时频平稳性特征表.csv").set_index("通道")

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
            rows.append({
                "通道": ch,
                "分析步骤": step_cat,
                "特征指标": m_label,
                "健康基准": round(vh, 3),
                "缺齿故障": round(vm, 3),
                "变化量": round(diff, 3),
                "缺齿_健康倍数": round(ratio, 2),
                "相对变化率_%": round(pct, 1),
            })

    out_df = pd.DataFrame(rows)
    out_csv = RESULT_DATA_DIR / "仿真五步_健康vs缺齿核心特征对比总表.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("已生成五步核心特征对比总表:", out_csv)
    return out_df


def build_four_panel_overlay() -> Path:
    """绘制健康（蓝）vs 缺齿（红）四维核心诊断特征同图同轴叠绘总览。"""
    s2_h = pd.read_csv(SIM_HEALTHY_DATA_DIR / "仿真步骤2_健康时域特征表.csv").set_index("通道")
    s2_m = pd.read_csv(SIM_MISSING_DATA_DIR / "仿真步骤2_缺齿时域特征表.csv").set_index("通道")
    s4_h = pd.read_csv(SIM_HEALTHY_DATA_DIR / "仿真步骤4_健康包络特征基线表.csv").set_index("通道")
    s4_m = pd.read_csv(SIM_MISSING_DATA_DIR / "仿真步骤4_缺齿包络特征表.csv").set_index("通道")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))

    # --- (0, 0) 四通道诊断敏感度倍数对比（缺齿 / 健康倍数） ---
    ax = axes[0, 0]
    chs = ["RP1_A1", "RP1_A2", "RP2_A1", "RP2_A2"]
    x_pos = np.arange(len(chs))
    w = 0.24
    r_crest = [float(s2_m.loc[c, "峰值因子"] / s2_h.loc[c, "峰值因子"]) for c in chs]
    r_kurt = [float(s2_m.loc[c, "峭度"] / s2_h.loc[c, "峭度"]) for c in chs]
    r_env_snr = [float(s4_m.loc[c, "9.16Hz峰噪比"] / s4_h.loc[c, "9.16Hz峰噪比"]) for c in chs]

    b1 = ax.bar(x_pos - w, r_kurt, w, color="#9467bd", label="原始时域峭度倍数")
    b2 = ax.bar(x_pos, r_crest, w, color="#f59e0b", label="时域峰值因子倍数")
    b3 = ax.bar(x_pos + w, r_env_snr, w, color="#dc2626", label="优选带包络 9.16Hz 峰噪比倍数")
    ax.axhline(1.0, color="#64748b", linestyle="--", linewidth=1.0, label="无变化基准 (1.0×)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.14, f"{h:.2f}×", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["RP1_X\n(输入径向)", "RP1_Y\n(输入切向)", "RP2_X\n(中间径向)", "RP2_Y\n(中间切向)"], fontsize=9.2)
    ax.set_ylim(0, 1.30 * max(r_crest + r_kurt + r_env_snr))
    ax.set_ylabel("故障敏感倍数（缺齿 / 健康）", fontsize=9.5)
    ax.set_title("① 四通道时域指标与 9.16 Hz 包络峰噪比的缺齿 / 健康倍数", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=8.0)
    ax.grid(True, axis="y", alpha=0.25)

    # --- (0, 1) 主力通道 RP2_A2：2fm1 (1740 Hz) 两侧边频带同轴叠绘 ---
    ax = axes[0, 1]
    nfft = 32768
    for fn, col_c, lbl, lw, alp in [
        (HEALTHY_CSV, C_HEALTHY, "健康基准", 1.2, 0.82),
        (MISSING_CSV, C_MISSING, "缺齿故障", 1.35, 0.92),
    ]:
        _, x = load_simulation_steady_uniform(fn, "RP2_A2")
        win = np.hanning(len(x))
        amp = np.abs(np.fft.rfft(x * win, n=nfft)) * (2.0 / np.sum(win))
        freqs = np.fft.rfftfreq(nfft, 1.0 / SIM_FS_TARGET)
        m = (freqs >= 1690.0) & (freqs <= 1790.0)
        ax.plot(freqs[m], amp[m], color=col_c, linewidth=lw, alpha=alp, label=lbl)
    for k in (-4, -3, -2, -1, 1, 2, 3, 4):
        ax.axvline(1740.0 + k * F_MID, color="#64748b", linestyle=":", linewidth=0.85, alpha=0.65)
    ax.set_xlim(1690.0, 1790.0)
    ax.set_ylim(0, 22.0)  # 局部放大边频底座区域（截断 80 m/s² 主峰顶部以便看清 0~10 m/s² 边频跃升）
    ax.text(1741.2, 20.2, "↑ 2fm1 主峰超出显示范围\n纵轴放大以显示两侧边频", fontsize=7.8, color="#334155", va="top")
    ax.set_xlabel("频率 (Hz)（竖虚线 = 1740 ± k×9.16 Hz）", fontsize=9.2)
    ax.set_ylabel(r"幅值 ($\mathrm{m/s^2}$)", fontsize=9.5)
    ax.set_title("② 步骤 3 同轴叠绘：RP2_A2 在 2fm1 两侧浮现不对称 AM+FM 边频簇", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(True, alpha=0.25)

    # --- (1, 0) 主力通道 RP2_A2：2000~2500 Hz 包络谱同轴叠绘 ---
    ax = axes[1, 0]
    nyq = 0.5 * SIM_FS_TARGET
    b, a = butter(4, [2000.0 / nyq, 2500.0 / nyq], btype="bandpass")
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
        ea = np.abs(np.fft.rfft(env0 * win, n=nfft)) * (2.0 / np.sum(win))
        ef = np.fft.rfftfreq(nfft, 1.0 / SIM_FS_TARGET)
        m60 = ef <= 60.0
        ax.plot(ef[m60], ea[m60], color=col_c, linewidth=lw, label=lbl)
    for k in range(1, 7):
        fx = k * F_MID
        ax.axvline(fx, color="#1d4ed8", linestyle="--", linewidth=0.85, alpha=0.55)
        ax.text(fx + 0.35, 1.08, f"{k}f_mid", color="#1d4ed8", fontsize=7.8)
    ax.set_xlim(0, 60.0)
    ax.set_ylim(0, 1.38)
    ax.set_xlabel("包络频率 (Hz)", fontsize=9.2)
    ax.set_ylabel(r"包络幅值 ($\mathrm{m/s^2}$)", fontsize=9.5)
    ax.set_title("③ 步骤 4 同轴叠绘：RP2_A2 希尔伯特包络谱（2000~2500 Hz 优选频带）", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.4)
    ax.grid(True, alpha=0.25)

    # --- (1, 1) 主力通道 RP2_A2：STFT 2000~2500 Hz 瞬态冲击带时间演化同轴叠绘（纯稳态段，无启动段） ---
    ax = axes[1, 1]
    pad_s = 0.030
    for fn, col_c, lbl, lw in [
        (HEALTHY_CSV, C_HEALTHY, "健康基准（平稳贴零）", 1.25),
        (MISSING_CSV, C_MISSING, f"缺齿故障（{len(SIM_IMPACT_CENTERS)} 次周期脉冲）", 1.45),
    ]:
        tr, ar, _, _ = load_simulation_csv(fn, "RP2_A2", 0.0, None)
        tu = np.arange(pad_s, min(SIM_TRIM_END_S + 0.0015, float(tr[-1])), 1.0 / SIM_FS_TARGET)
        xu = np.interp(tu, tr, ar)
        xu -= float(np.mean(xu[tu >= SIM_TRIM_START_S]))
        f_s, t_s, Z = stft(xu, fs=SIM_FS_TARGET, window="hann", nperseg=256, noverlap=240, nfft=512, boundary="zeros")
        t_s = pad_s + t_s
        m_keep = (t_s >= SIM_TRIM_START_S) & (t_s <= SIM_TRIM_END_S)
        amp_s = np.abs(Z[:, m_keep]) * 2.0
        t_s = t_s[m_keep]
        m_in = (f_s >= 2000.0) & (f_s <= 2500.0)
        pk_t = np.max(amp_s[m_in], axis=0)
        ax.plot(t_s, pk_t, color=col_c, linewidth=lw, label=lbl)
    for idx_i, tc in enumerate(SIM_IMPACT_CENTERS):
        ax.axvline(tc, color="#d97706", linestyle=":", linewidth=0.9, alpha=0.7)
        ax.text(tc + 0.005, 9.8, f"#{idx_i+1}", color="#b45309", fontsize=8.2, fontweight="bold")
    ax.set_xlim(SIM_TRIM_START_S, SIM_TRIM_END_S)
    ax.set_ylim(0, 11.6)
    ax.set_xlabel("仿真时间 (s)（稳态 5 周期，冲击间隔 T_mid ≈ 0.1092 s）", fontsize=9.2)
    ax.set_ylabel(r"STFT 冲击带瞬时峰值 ($\mathrm{m/s^2}$)", fontsize=9.5)
    ax.set_title("④ 步骤 5 同轴叠绘：RP2_A2 在 2000~2500 Hz 频带的瞬时幅值演化", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.1)
    ax.grid(True, alpha=0.25)

    fig.suptitle("第一级齿轮副 v3 健康与缺齿的五步分析对照", fontsize=13.5, fontweight="bold", y=0.992)
    fig.tight_layout()
    out_png = RESULT_GRAPH_DIR / "仿真五步_健康vs缺齿四维特征同轴叠绘总览.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("已生成四维同轴叠绘总览图:", out_png)
    return out_png


def _draw_header_and_notes(fig, title_left: str, page_no: int, total_pages: int, note_top: float = 0.135) -> None:
    """为 A4 竖版页面添加统一页眉、分隔线与底部手写批注栏。"""
    fig.text(0.055, 0.962, title_left, fontsize=12.5, fontweight="bold", color="#0f172a", va="center")
    fig.text(0.945, 0.962, f"{page_no} / {total_pages}", fontsize=9.5, color="#64748b", ha="right", va="center")
    line_top = plt.Line2D([0.055, 0.945], [0.944, 0.944], transform=fig.transFigure, color="#cbd5e1", linewidth=0.9)
    line_bot = plt.Line2D([0.055, 0.945], [note_top, note_top], transform=fig.transFigure, color="#cbd5e1", linewidth=0.8)
    fig.add_artist(line_top)
    fig.add_artist(line_bot)
    fig.text(0.055, note_top - 0.018, "批注 / 笔记：", fontsize=8.8, fontweight="bold", color="#64748b", va="top")


def _place_image_in_box(fig, img_path: Path, box: tuple[float, float, float, float], tag_text: str = "", tag_color: str = "#1e293b") -> None:
    """将 PNG 等比例缩放居中放置于归一化矩形框 box=(left, bottom, width, height) 中。"""
    ax = fig.add_axes(box)
    ax.axis("off")
    img = mpimg.imread(str(img_path))
    ax.imshow(img)
    if tag_text:
        fig.text(box[0], box[1] + box[3] + 0.004, tag_text, fontsize=9.2, fontweight="bold", color=tag_color, va="bottom")


def build_print_pdf(overlay_png: Path, comparison: pd.DataFrame | None = None) -> Path:
    """生成带中文字体的打印图集，以本次五步总表标注末页指标。"""
    if comparison is None:
        comparison = build_master_comparison_csv()
    rp2 = comparison.loc[comparison["通道"] == "RP2_A2"].set_index("特征指标")

    def pair(metric: str, digits: int = 2) -> str:
        row = rp2.loc[metric]
        return f"{row['健康基准']:.{digits}f} → {row['缺齿故障']:.{digits}f}"

    out_pdf = PROJECT_ROOT / "analysis" / "result" / "仿真健康与缺齿五步分析图集_打印版.pdf"
    a4_size = (8.27, 11.69)  # A4 英寸尺寸

    paired_pages = [
        ("模型对照   第一级齿轮副有限元模型", SIM_HEALTHY_GRAPH_DIR / "健康仿真.png", SIM_MISSING_GRAPH_DIR / "缺齿仿真.png"),
        ("步骤 1 · 图 1   四通道全时段时域波形（稳态段 0.05~0.648 s）", SIM_HEALTHY_GRAPH_DIR / "仿真步骤1_图1_四通道全时段波形与启动段剔除.png", SIM_MISSING_GRAPH_DIR / "仿真步骤1_缺齿_图1_四通道全时段波形与启动段剔除.png"),
        ("步骤 1 · 图 2   时间步长检查与稳态局部啮合周期", SIM_HEALTHY_GRAPH_DIR / "仿真步骤1_图2_时间步长检查与啮合周期细节.png", SIM_MISSING_GRAPH_DIR / "仿真步骤1_缺齿_图2_时间步长检查与啮合周期细节.png"),
        ("步骤 2 · 图 1   四通道时域统计特征（健康与缺齿统一纵轴）", SIM_HEALTHY_GRAPH_DIR / "仿真步骤2_图1_四通道有量纲与无量纲指标对比.png", SIM_MISSING_GRAPH_DIR / "仿真步骤2_缺齿_图1_四通道有量纲与无量纲指标对比.png"),
        ("步骤 2 · 图 2   标准化加速度概率分布与峭度重尾对照", SIM_HEALTHY_GRAPH_DIR / "仿真步骤2_图2_加速度概率分布与峭度直觉.png", SIM_MISSING_GRAPH_DIR / "仿真步骤2_缺齿_图2_加速度概率分布与峭度直觉.png"),
        ("步骤 3 · 图 1   四通道全奈奎斯特频谱（0 ~ 6400 Hz + 模态标定）", SIM_HEALTHY_GRAPH_DIR / "仿真步骤3_图1_四通道全频谱_0至6400Hz.png", SIM_MISSING_GRAPH_DIR / "仿真步骤3_缺齿_图1_四通道全频谱_0至6400Hz.png"),
        ("步骤 3 · 图 2   啮合基频与二倍频边频带放大（同纵轴对照）", SIM_HEALTHY_GRAPH_DIR / "仿真步骤3_图2_啮合频率边频带基线放大.png", SIM_MISSING_GRAPH_DIR / "仿真步骤3_缺齿_图2_啮合频率边频带放大.png"),
        ("步骤 4 · 图 1   RP2_A2 谱峭度优选带（2000~2500 Hz）包络解调过程", SIM_HEALTHY_GRAPH_DIR / "仿真步骤4_图1_包络解调过程演示_RP2_A2.png", SIM_MISSING_GRAPH_DIR / "仿真步骤4_缺齿_图1_包络解调过程演示_RP2_A2.png"),
        ("步骤 4 · 图 2   四通道希尔伯特包络谱（0 ~ 60 Hz）", SIM_HEALTHY_GRAPH_DIR / "仿真步骤4_图2_四通道健康包络谱基线_0至60Hz.png", SIM_MISSING_GRAPH_DIR / "仿真步骤4_缺齿_图2_四通道缺齿包络谱_0至60Hz.png"),
        ("步骤 5 · 图 1   四通道 STFT 时频图（0 ~ 6400 Hz，统一色标）", SIM_HEALTHY_GRAPH_DIR / "仿真步骤5_图1_四通道STFT时频图_0至6400Hz.png", SIM_MISSING_GRAPH_DIR / "仿真步骤5_缺齿_图1_四通道STFT时频图_0至6400Hz.png"),
        ("步骤 5 · 图 2   RP2_A2 时频图与双频带瞬时幅值联动演化", SIM_HEALTHY_GRAPH_DIR / "仿真步骤5_图2_主力通道RP2_A2时频与能量演化.png", SIM_MISSING_GRAPH_DIR / "仿真步骤5_缺齿_图2_主力通道RP2_A2时频与能量演化.png"),
    ]

    cf_fig1 = SIM_MISSING_GRAPH_DIR / "仿真缺齿_局部齿接触力_图1_单齿接触力与四通道振动时域对照.png"
    cf_fig2 = SIM_MISSING_GRAPH_DIR / "仿真缺齿_局部齿接触力_图2_五周期稳态总接触力与振动联动.png"
    has_cf_page = cf_fig1.exists() and cf_fig2.exists()
    total_pages = 1 + len(paired_pages) + 2 + (1 if has_cf_page else 0)

    with PdfPages(out_pdf) as pdf:
        # === 第 1 页：封面目录与关键参数速查 ===
        fig = plt.figure(figsize=a4_size, facecolor="white")
        fig.text(0.06, 0.935, "第一级齿轮副健康 vs 缺齿仿真五步分析图集（v3 · 5 周期 + 单齿接触力版）", fontsize=14.8, fontweight="bold", color="#0f172a")
        fig.text(
            0.06, 0.903,
            f"工况：输入 30 Hz (1800 rpm) | 中间轴 f_mid = 9.16 Hz (T = 0.1092 s) | 啮合 f_m1 = 870 Hz | fs = 12800 Hz | 稳态 {SIM_TRIM_START_S:.2f}~{SIM_TRIM_END_S:.3f} s (5 周期)",
            fontsize=7.9, color="#475569",
        )
        fig.add_artist(plt.Line2D([0.06, 0.94], [0.886, 0.886], transform=fig.transFigure, color="#94a3b8", linewidth=1.1))

        toc_items = [(idx + 2, p[0]) for idx, p in enumerate(paired_pages)] + [
            (13, "补充 · 冲击瞬间   单次冲击四通道放大与 RP2 五次周期性冲击细节对比"),
        ]
        if has_cf_page:
            toc_items.append((14, "补充 · 局部接触力 单齿接触力交替（#13~#17）与四通道振动时域对照"))
            toc_items.append((15, "五步总结总览   健康 vs 缺齿四维特征同轴叠绘与敏感度对比"))
        else:
            toc_items.append((14, "五步总结总览   健康 vs 缺齿四维特征同轴叠绘与敏感度对比"))
        y_cursor = 0.852
        for pno, ptitle in toc_items:
            fig.text(0.065, y_cursor, f"P{pno:02d}", fontsize=9.8, fontweight="bold", color="#2563eb", va="center")
            fig.text(0.125, y_cursor, ptitle, fontsize=9.5, color="#1e293b", va="center")
            fig.add_artist(plt.Line2D([0.06, 0.94], [y_cursor - 0.019, y_cursor - 0.019], transform=fig.transFigure, color="#f1f5f9", linewidth=0.8))
            y_cursor -= 0.041

        # 核心修复说明框
        summary_text = (
            f"v3 分析窗口为 {SIM_TRIM_START_S:.2f}～{SIM_TRIM_END_S:.3f} s，共覆盖 {len(SIM_IMPACT_CENTERS)} 次缺齿冲击。\n"
            "四通道加速度以 12800 Hz 采样。频谱覆盖 0～6400 Hz，并标出 870 Hz 啮合频率及其倍频。\n"
            "包络分析在 2000～2500 Hz 带通后解调，使用 0.050～0.645 s 的信号避开滤波边缘。\n"
            "局部齿面接触力与轴心加速度共用时间轴，可检查脱啮和重新啮合时的响应。"
        )
        fig.text(
            0.06, 0.275, summary_text,
            fontsize=8.0, color="#1e293b", va="top", linespacing=1.55,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.9),
        )
        fig.add_artist(plt.Line2D([0.06, 0.94], [0.135, 0.135], transform=fig.transFigure, color="#cbd5e1", linewidth=0.8))
        fig.text(0.06, 0.118, "总批注 / 阅读笔记：", fontsize=9.0, fontweight="bold", color="#64748b", va="top")
        fig.text(0.94, 0.025, f"1 / {total_pages}", fontsize=9.2, color="#64748b", ha="right")
        pdf.savefig(fig, dpi=200)
        plt.close(fig)

        # === 第 2 ~ 12 页：健康（上）vs 缺齿（下）配对对照页 ===
        for idx, (ptitle, img_h, img_m) in enumerate(paired_pages, start=2):
            fig = plt.figure(figsize=a4_size, facecolor="white")
            _draw_header_and_notes(fig, ptitle, idx, total_pages, note_top=0.125)
            _place_image_in_box(fig, img_h, (0.055, 0.540, 0.890, 0.375), ("健康模型几何示意" if idx == 2 else "健康基准（v3）"), C_HEALTHY)
            _place_image_in_box(fig, img_m, (0.055, 0.140, 0.890, 0.375), ("第 15 号齿全缺模型几何示意" if idx == 2 else "缺齿故障（第 15 号齿，v3）"), C_MISSING)
            pdf.savefig(fig, dpi=200)
            plt.close(fig)

        # === 第 13 页：冲击瞬间时域波形放大两图汇总 ===
        fig = plt.figure(figsize=a4_size, facecolor="white")
        _draw_header_and_notes(fig, "补充 · 冲击瞬间   典型冲击四通道放大与五次周期性冲击对照", 13, total_pages, note_top=0.125)
        _place_image_in_box(
            fig,
            SIM_MISSING_GRAPH_DIR / "仿真缺齿_冲击瞬间_图1_典型单次冲击四通道时域放大.png",
            (0.055, 0.515, 0.890, 0.400),
            "图 1：第 3 次缺齿冲击瞬间（t ≈ 0.3613 s）四通道健康 vs 缺齿叠加",
            "#991b1b",
        )
        _place_image_in_box(
            fig,
            SIM_MISSING_GRAPH_DIR / "仿真缺齿_冲击瞬间_图2_五次周期性冲击局部细节对比.png",
            (0.055, 0.140, 0.890, 0.350),
            "图 2：中间轴 RP2 全部 5 次周期性冲击瞬间细节对照（ΔT ≈ 0.1092 s）",
            "#991b1b",
        )
        pdf.savefig(fig, dpi=200)
        plt.close(fig)

        # === 可选新增页：局部齿接触力与振动时域对照 ===
        if has_cf_page:
            fig = plt.figure(figsize=a4_size, facecolor="white")
            _draw_header_and_notes(fig, "补充 · 局部接触力   单齿接触力交替（#13~#17）与四通道振动时域对照", 14, total_pages, note_top=0.125)
            _place_image_in_box(
                fig, cf_fig1, (0.055, 0.485, 0.890, 0.430),
                "图 1：第 3 次缺齿过啮合瞬间局部单齿接触力（#13~#17）与四通道振动同轴对照", "#991b1b",
            )
            _place_image_in_box(
                fig, cf_fig2, (0.055, 0.140, 0.890, 0.320),
                "图 2：稳态 5 周期（0.05~0.648 s）总啮合接触力与 RP2_A2 振动加速度联动演化", "#0f172a",
            )
            pdf.savefig(fig, dpi=200)
            plt.close(fig)

        # === 末页：四维同轴叠绘总览页 ===
        fig = plt.figure(figsize=a4_size, facecolor="white")
        _draw_header_and_notes(fig, "五步总结总览   健康 vs 缺齿四维特征同轴叠绘与诊断结论", total_pages, total_pages, note_top=0.22)
        _place_image_in_box(fig, overlay_png, (0.050, 0.360, 0.900, 0.555), "主力通道 RP2_A2 及四通道故障敏感度同图叠绘", "#0f172a")
        concl_box = (
            "中间轴切向通道 RP2_A2（健康 → 缺齿）\n"
            f"时域  RMS {pair('有效值RMS (m/s²)')} m/s²，稳态峰值 {pair('稳态峰值 (m/s²)')} m/s²。\n"
            f"频域  1740 Hz 幅值 {pair('2fm1 (1740 Hz) 幅值 (m/s²)')} m/s²，二倍啮合频率边频比 {pair('2fm1 边频比 (%)')} %。\n"
            f"包络  2000～2500 Hz 滤波峭度 {pair('2000~2500 Hz 带通滤波峭度')}，9.16 Hz 峰噪比 {pair('9.16 Hz 真实峰噪比 SNR')}。\n"
            f"时频  全频带波动 CV {pair('全频带稳态能量波动 CV (%)')} %，冲击带波动 CV {pair('2000~2500 Hz 冲击带能量波动 CV (%)')} %。"
        )
        fig.text(
            0.055, 0.335, concl_box,
            fontsize=8.3, color="#0f172a", va="top", linespacing=1.52,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=0.9),
        )
        pdf.savefig(fig, dpi=200)
        plt.close(fig)

    print("已重新生成内嵌中文字体的打印版对照图集 PDF:", out_pdf)
    return out_pdf


def main() -> None:
    comparison = build_master_comparison_csv()
    overlay_png = build_four_panel_overlay()
    build_print_pdf(overlay_png, comparison)


if __name__ == "__main__":
    main()
