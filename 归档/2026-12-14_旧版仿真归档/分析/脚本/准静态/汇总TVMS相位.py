# -*- coding: utf-8 -*-
"""汇总逐相位准静态 TVMS/STE CSV，检查周期性并绘图。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks


def configure_plot_style() -> None:
    plt.rcParams['font.sans-serif'] = [
        'Microsoft YaHei', 'SimHei', 'Hiragino Sans GB',
        'PingFang HK', 'STHeiti', 'Arial Unicode MS'
    ]
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 150


def load_results(results_dir: Path) -> pd.DataFrame:
    files = sorted(results_dir.glob('TVMS_S1_*_P*.csv'))
    files = [p for p in files if '_曲线' not in p.stem]
    if not files:
        raise FileNotFoundError('未找到相位结果 CSV: %s' % results_dir)
    frames = [pd.read_csv(path) for path in files]
    data = pd.concat(frames, ignore_index=True)
    return data.sort_values('phase_deg').reset_index(drop=True)


def periodic_metrics(data: pd.DataFrame, tooth_pitch_deg: float) -> dict:
    cycle = data[(data['phase_deg'] >= -1e-9) & (data['phase_deg'] <= tooth_pitch_deg + 1e-9)].copy()
    if len(cycle) < 3:
        raise ValueError('一个齿距内的数据点不足')

    phase_uniform = np.linspace(0.0, tooth_pitch_deg, 601)
    km_uniform = np.interp(phase_uniform, cycle['phase_deg'], cycle['km_N_m'])
    ste_uniform = np.interp(phase_uniform, cycle['phase_deg'], cycle['ste_rad'])

    km_start = float(km_uniform[0])
    km_end = float(km_uniform[-1])
    ste_start = float(ste_uniform[0])
    ste_end = float(ste_uniform[-1])
    km_mean = float(np.mean(km_uniform))
    ste_mean = float(np.mean(ste_uniform))

    km_closure = abs(km_end - km_start) / max(abs(km_mean), 1.0)
    ste_closure = abs(ste_end - ste_start) / max(abs(ste_mean), 1e-12)

    peaks, _ = find_peaks(km_uniform, prominence=0.02 * np.ptp(km_uniform))
    valleys, _ = find_peaks(-km_uniform, prominence=0.02 * np.ptp(km_uniform))

    return {
        'tooth_pitch_deg': tooth_pitch_deg,
        'cycle_points': int(len(cycle)),
        'km_start_N_m': km_start,
        'km_end_N_m': km_end,
        'km_mean_N_m': km_mean,
        'km_min_N_m': float(np.min(km_uniform)),
        'km_max_N_m': float(np.max(km_uniform)),
        'km_peak_to_valley_ratio': float(np.max(km_uniform) / max(np.min(km_uniform), 1e-12)),
        'km_closure_relative_error': float(km_closure),
        'ste_start_rad': ste_start,
        'ste_end_rad': ste_end,
        'ste_mean_rad': ste_mean,
        'ste_min_rad': float(np.min(ste_uniform)),
        'ste_max_rad': float(np.max(ste_uniform)),
        'ste_closure_relative_error': float(ste_closure),
        'km_peak_count': int(len(peaks)),
        'km_valley_count': int(len(valleys)),
        'km_peak_phase_deg': [float(phase_uniform[i]) for i in peaks],
        'km_valley_phase_deg': [float(phase_uniform[i]) for i in valleys],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='汇总逐相位 TVMS/STE 结果')
    parser.add_argument('--results-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--tooth-pitch-deg', type=float, default=360.0 / 29.0)
    parser.add_argument('--mesh-label', default='0.30mm')
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    data = load_results(results_dir)
    metrics = periodic_metrics(data, args.tooth_pitch_deg)
    metrics['mesh_label'] = args.mesh_label
    metrics['total_points'] = int(len(data))

    summary_csv = output_dir / ('TVMS_相位汇总_%s.csv' % args.mesh_label)
    data.to_csv(summary_csv, index=False, encoding='utf-8-sig')
    metrics_json = output_dir / ('TVMS_相位指标_%s.json' % args.mesh_label)
    metrics_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')

    cycle = data[(data['phase_deg'] >= -1e-9) & (data['phase_deg'] <= args.tooth_pitch_deg + 1e-9)]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=True)
    axes[0].plot(cycle['phase_deg'], cycle['km_N_m'] / 1e6, marker='o', markersize=3, linewidth=1.2)
    axes[0].set_ylabel('线啮合刚度 $k_m$ (MN/m)')
    axes[0].set_title('第一级健康齿轮 TVMS — %s' % args.mesh_label)
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(cycle['phase_deg'], cycle['ste_rad'] * 1e3, marker='o', markersize=3, linewidth=1.2, color='#d62728')
    axes[1].set_ylabel('STE (mrad)')
    axes[1].set_xlabel('啮合相位 (°)')
    axes[1].grid(True, alpha=0.25)
    axes[1].set_xlim(0.0, args.tooth_pitch_deg)
    fig.tight_layout()
    fig.savefig(output_dir / ('TVMS_STE_相位曲线_%s.png' % args.mesh_label), bbox_inches='tight')
    plt.close(fig)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print('saved:', summary_csv)
    print('saved:', metrics_json)


if __name__ == '__main__':
    main()
