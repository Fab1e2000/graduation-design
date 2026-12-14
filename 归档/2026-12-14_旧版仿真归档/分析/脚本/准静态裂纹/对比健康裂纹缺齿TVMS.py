# -*- coding: utf-8 -*-
"""绘制健康、15号齿根裂纹、15号缺齿的 TVMS/STE 三工况统一对比。
默认读取全周期 CSV，在15号齿附近对齐；也允许直接指定局部CSV。
不运行 Abaqus。
"""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
N_PER_MN = 1.0e6


def tvms_to_mn(values):
    """N/m 转 MN/m；仅用于绘图，不改变输入数据。"""
    return np.asarray(values, dtype=float) / N_PER_MN


def load_series(path: Path, phase_shift_deg: float, pitch: float) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding='utf-8-sig').sort_values('phase_deg')
    frame = frame[np.isfinite(frame.phase_deg)].copy()
    is_local = frame.phase_deg.min() < -1e-8 and frame.phase_deg.max() < 2 * pitch
    if is_local:
        frame['aligned_phase_deg'] = frame.phase_deg + phase_shift_deg
    else:
        # 全周期坐标：15.5齿距为15号裂纹齿中心。
        frame['aligned_phase_deg'] = frame.phase_deg - 15.5 * pitch
        if frame.phase_deg.max() < 90 * pitch:
            base = frame[frame.phase_deg < pitch - 1e-9].copy()
            copies = []
            for tooth in range(95):
                copy = base.copy()
                copy['phase_deg'] = copy.phase_deg + tooth * pitch
                copy['aligned_phase_deg'] = copy.phase_deg - 15.5 * pitch
                copies.append(copy)
            frame = pd.concat(copies, ignore_index=True)
    return frame.sort_values('aligned_phase_deg')


def plot_compare(healthy: Path, crack: Path, missing: Path, output: Path,
                 healthy_shift=0.0, crack_shift=0.0, missing_shift=0.0) -> None:
    pitch = 360 / 29
    series = [
        ('健康', load_series(healthy, healthy_shift, pitch), '#6f6f6f', '--'),
        ('15号齿根裂纹', load_series(crack, crack_shift, pitch), '#d62728', '-'),
        ('15号缺齿', load_series(missing, missing_shift, pitch), '#1768ac', '-'),
    ]
    for font_path in ('/System/Library/Fonts/Hiragino Sans GB.ttc',
                      'C:/Windows/Fonts/msyh.ttc'):
        if Path(font_path).is_file():
            font_manager.fontManager.addfont(font_path)
    plt.rcParams.update({'font.sans-serif': ['PingFang HK', 'Hiragino Sans GB',
                                            'Microsoft YaHei', 'Arial Unicode MS'],
                         'axes.unicode_minus': False, 'font.size': 11})
    # 仅显示15号缺陷齿附近，避免95个健康周期重叠掩盖局部差异。
    series = [(name, data[np.abs(data.aligned_phase_deg) <= 3 * pitch], color, style)
              for name, data, color, style in series]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True)
    for ax, col, scale, label in ((axes[0], 'km_N_m', 1.0 / N_PER_MN, '线啮合刚度 $k_m$ (MN/m)'),
                                  (axes[1], 'ste_rad', 1e3, 'STE (mrad)')):
        for name, data, color, style in series:
            data = data.sort_values('aligned_phase_deg')
            ax.plot(data.aligned_phase_deg, data[col] * scale, style, color=color,
                    linewidth=1.5, label=name)
        ax.axvline(0, color='black', linestyle=':', linewidth=0.8)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.22)
        ax.legend(frameon=False, ncol=3)
    axes[0].set_title('第一级齿轮副：健康 / 齿根裂纹 / 单齿缺失 TVMS 与 STE')
    axes[1].set_xlabel('对齐小齿轮相位 (°)；0°为15号裂纹齿中心')
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--healthy', type=Path,
                        default=ROOT / '数据/准静态/TVMS_S1_健康_10Nm_0.20mm.csv')
    parser.add_argument('--crack', type=Path,
                        default=ROOT / '数据/准静态裂纹/正式/TVMS_S1_裂纹_10Nm_全周期.csv')
    parser.add_argument('--missing', type=Path,
                        default=ROOT / '数据/准静态缺齿/正式/TVMS_S1_缺齿_10Nm_全周期.csv')
    parser.add_argument('--healthy-shift-deg', type=float, default=0.0)
    parser.add_argument('--crack-shift-deg', type=float, default=0.0)
    # 若传缺齿局部CSV：0°为15/16齿间槽中心，15号齿中心需 -0.5 齿距。
    parser.add_argument('--missing-shift-deg', type=float, default=0.0)
    parser.add_argument('--output', type=Path,
                        default=ROOT / '分析/结果/准静态裂纹/图形/TVMS_STE_健康vs裂纹vs缺齿_对齐.png')
    args = parser.parse_args()
    plot_compare(args.healthy, args.crack, args.missing, args.output,
                 args.healthy_shift_deg, args.crack_shift_deg, args.missing_shift_deg)


if __name__ == '__main__':
    main()
