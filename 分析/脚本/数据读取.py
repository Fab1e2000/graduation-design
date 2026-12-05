"""
通用振动数据读取模块（面向实测 DT9837B 与 Abaqus 仿真数据）

统一约定：
- 加速度单位统一转换为 m/s^2
- 采样率统一从采集配置文件读取真实硬件采样率 actual_rate_hz
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# 项目根目录：毕业设计/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
HEALTH_DATA_DIR = PROJECT_ROOT / "数据" / "采集数据" / "健康"
SIM_DATA_DIR = PROJECT_ROOT / "数据" / "仿真数据"
RESULT_DATA_DIR = PROJECT_ROOT / "分析" / "结果" / "表格"
RESULT_GRAPH_DIR = PROJECT_ROOT / "分析" / "结果" / "图形"
RESULT_REPORT_DIR = PROJECT_ROOT / "分析" / "结果" / "报告"
RESULT_MEDIA_DIR = PROJECT_ROOT / "分析" / "结果" / "视频"
RESULT_PPT_DIR = PROJECT_ROOT / "分析" / "结果" / "汇报配图"

# 按数据来源分层的输出目录
MEASURED_DATA_DIR = RESULT_DATA_DIR / "实测"
MEASURED_GRAPH_DIR = RESULT_GRAPH_DIR / "实测"
SIM_HEALTHY_DATA_DIR = RESULT_DATA_DIR / "仿真健康"
SIM_HEALTHY_GRAPH_DIR = RESULT_GRAPH_DIR / "仿真健康"
SIM_MISSING_DATA_DIR = RESULT_DATA_DIR / "仿真缺齿"
SIM_MISSING_GRAPH_DIR = RESULT_GRAPH_DIR / "仿真缺齿"

# 9 组健康工况的标准顺序
HEALTH_CASES: List[str] = [
    "第一级_10Hz", "第一级_20Hz", "第一级_30Hz",
    "第二级_10Hz", "第二级_20Hz", "第二级_30Hz",
    "第三级_10Hz", "第三级_20Hz", "第三级_30Hz",
]

# 测点物理含义说明
STAGE_DESC: Dict[str, str] = {
    "第一级": "输入电机侧",
    "第二级": "定轴箱输出级",
    "第三级": "行星级",
}

G_TO_MS2 = 9.80665

# Abaqus v3 仿真统一分析区间约定（5 个完整缺齿周期）：
# - 剔除前 0.05 s Smooth Step 升速启动瞬态（不在图中体现，保留真实时间刻度）
# - 剔除末尾 > 0.648 s 滤波边界保护段
SIM_TRIM_START_S: float = 0.05
SIM_TRIM_END_S: float = 0.648
SIM_FS_TARGET: float = 12800.0
SIM_IMPACT_CENTERS: List[float] = [0.1432, 0.2521, 0.3613, 0.4708, 0.5800]

# 兼容 Windows 与 macOS 的科研绘图中文字体列表
PLOT_FONT_SANS: List[str] = [
    "Microsoft YaHei",
    "SimHei",
    "Hiragino Sans GB",
    "PingFang HK",
    "STHeiti",
    "Arial Unicode MS",
]


def configure_plot_style(plt_module, dpi: int = 150) -> None:
    """统一配置跨平台中文字体、负号显示与输出分辨率。"""
    plt_module.rcParams["font.sans-serif"] = PLOT_FONT_SANS
    plt_module.rcParams["axes.unicode_minus"] = False
    plt_module.rcParams["figure.dpi"] = dpi


def _read_float32_wav(wav_path: Path) -> np.ndarray:
    """读取 IEEE Float32 单声道 WAV 文件中的原始电压数组（单位：V）。"""
    raw = wav_path.read_bytes()
    pos = 12  # 跳过 RIFF header
    while pos + 8 <= len(raw):
        chunk_id = raw[pos : pos + 4]
        chunk_size = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        if chunk_id == b"data":
            data_bytes = raw[pos + 8 : pos + 8 + chunk_size]
            return np.frombuffer(data_bytes, dtype="<f4").astype(np.float64)
        pos += 8 + chunk_size + (chunk_size % 2)
    raise ValueError(f"在 {wav_path} 中未找到 data 数据块")


def load_health_case(case_name: str, remove_dc: bool = False) -> Tuple[np.ndarray, np.ndarray, float, dict]:
    """
    读取单个实测健康工况。

    参数：
        case_name: 如 '第一级_30Hz'
        remove_dc: 是否去除直流偏置（减去均值）

    返回：
        t: 时间数组 (s)
        acc: 加速度数组 (m/s^2)
        fs: 实际硬件采样率 (Hz)
        meta: 元信息字典
    """
    case_dir = HEALTH_DATA_DIR / case_name
    run_dirs = sorted(case_dir.glob("运行_*"))
    if not run_dirs:
        raise FileNotFoundError(f"未在 {case_dir} 下找到 运行_* 目录")
    run_dir = run_dirs[0]

    cfg = json.loads((run_dir / "采集配置.json").read_text(encoding="utf-8"))
    fs = float(cfg["actual_rate_hz"])

    # CH2 灵敏度 (mV/g) -> 换算为 (m/s^2)/V
    ch_idx = int(cfg["channels"][0])
    sens_mv_per_g = float(cfg["sensitivities_mV_per_g"][ch_idx])
    v_to_ms2 = G_TO_MS2 / (sens_mv_per_g / 1000.0)

    volts = _read_float32_wav(run_dir / cfg["full_sample_wav"])
    acc = volts * v_to_ms2
    dc_offset = float(np.mean(acc))
    if remove_dc:
        acc = acc - dc_offset

    t = np.arange(len(acc), dtype=np.float64) / fs
    stage, freq_str = case_name.split("_")
    meta = {
        "case_name": case_name,
        "stage": stage,
        "stage_desc": STAGE_DESC.get(stage, ""),
        "input_freq_hz": int(freq_str.removesuffix("Hz")),
        "requested_rate_hz": float(cfg["requested_rate_hz"]),
        "actual_rate_hz": fs,
        "duration_s": float(t[-1]),
        "num_samples": len(acc),
        "dc_offset_ms2": dc_offset,
        "iepe": bool(cfg.get("iepe", False)),
        "coupling": cfg.get("coupling", ""),
        "sensitivity_mv_per_g": sens_mv_per_g,
        "run_dir": str(run_dir),
    }
    return t, acc, fs, meta


def load_simulation_csv(
    filename: str = "仿真_健康_30Hz_12800Hz.csv",
    column: str = "RP2_A2",
    trim_start_s: float = 0.0,
    trim_end_s: float | None = None,
) -> Tuple[np.ndarray, np.ndarray, float, dict]:
    """
    读取 Abaqus 导出的空格对齐仿真数据，并自动将 mm/s^2 转换为 m/s^2。

    列对应关系：
        0: Time (s)
        1: RP1_A1 (输入轴 X)
        2: RP2_A1 (中间轴 X)
        3: RP1_A2 (输入轴 Y)
        4: RP2_A2 (中间轴 Y)
    """
    col_map = {
        "RP1_A1": 1,
        "RP2_A1": 2,
        "RP1_A2": 3,
        "RP2_A2": 4,
    }
    if column not in col_map:
        raise ValueError(f"column 必须是 {list(col_map.keys())} 之一")

    csv_path = SIM_DATA_DIR / filename
    data = np.loadtxt(csv_path, skiprows=5)
    t = data[:, 0]
    acc_ms2 = data[:, col_map[column]] / 1000.0  # mm/s^2 -> m/s^2

    dt = np.diff(t)
    fs_est = float(1.0 / np.median(dt))

    mask = np.ones_like(t, dtype=bool)
    if trim_start_s > 0:
        mask &= t >= trim_start_s
    if trim_end_s is not None:
        mask &= t <= trim_end_s
    t = t[mask]
    acc_ms2 = acc_ms2[mask]

    meta = {
        "filename": filename,
        "column": column,
        "fs_est_hz": fs_est,
        "dt_min_us": float(np.min(dt) * 1e6),
        "dt_max_us": float(np.max(dt) * 1e6),
        "num_samples": len(t),
        "duration_s": float(t[-1] - t[0]),
    }
    return t, acc_ms2, fs_est, meta


def load_simulation_steady_uniform(
    filename: str = "仿真_健康_30Hz_12800Hz.csv",
    column: str = "RP2_A2",
    trim_start_s: float = SIM_TRIM_START_S,
    trim_end_s: float = SIM_TRIM_END_S,
    fs_target: float = SIM_FS_TARGET,
    remove_mean: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    读取仿真数据，在首尾双截断区间 [trim_start_s, trim_end_s] 上线性插值重采样至严格等间隔 fs_target。
    先读取全时段信号，再按指定的稳态窗口插值。
    """
    t_raw, acc_raw, _, _ = load_simulation_csv(
        filename=filename,
        column=column,
        trim_start_s=0.0,
        trim_end_s=None,
    )
    n_pts = int(np.floor((trim_end_s - trim_start_s) * fs_target)) + 1
    t_u = trim_start_s + np.arange(n_pts, dtype=np.float64) / fs_target
    t_u = t_u[t_u <= min(trim_end_s + 1e-12, float(t_raw[-1]))]
    x_u = np.interp(t_u, t_raw, acc_raw)
    if remove_mean:
        x_u = x_u - float(np.mean(x_u))
    return t_u, x_u


def load_contact_force_csv(
    tag: str = "missing",
    trim_start_s: float = SIM_TRIM_START_S,
    trim_end_s: float | None = SIM_TRIM_END_S,
):
    """读取 12800 Hz 总啮合接触力与局部单齿接触力 CSV（返回 pandas.DataFrame）。"""
    import pandas as pd

    tag_cn = {"healthy": "健康", "missing": "缺齿"}.get(tag, tag)
    csv_path = SIM_DATA_DIR / f"接触力_{tag_cn}_12800Hz.csv"
    df = pd.read_csv(csv_path)
    mask = np.ones(len(df), dtype=bool)
    if trim_start_s > 0:
        mask &= df["Time_s"].to_numpy() >= trim_start_s
    if trim_end_s is not None:
        mask &= df["Time_s"].to_numpy() <= trim_end_s
    return df.loc[mask].reset_index(drop=True)
