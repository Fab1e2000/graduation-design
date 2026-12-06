# -*- coding: utf-8 -*-
"""比较 0.30 / 0.20 / 0.15 mm 三档 TVMS 网格收敛。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_cycle(path: Path, tooth_pitch_deg: float) -> pd.DataFrame:
    data = pd.read_csv(path)
    data = data[(data['phase_deg'] >= -1e-9) & (data['phase_deg'] <= tooth_pitch_deg + 1e-9)]
    return data.sort_values('phase_deg')


def relative_error(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser(description='比较 TVMS 网格收敛')
    parser.add_argument('--coarse', required=True)
    parser.add_argument('--medium', required=True)
    parser.add_argument('--fine', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--tooth-pitch-deg', type=float, default=360.0 / 29.0)
    args = parser.parse_args()

    plt.rcParams['font.sans-serif'] = [
        'Microsoft YaHei', 'SimHei', 'Hiragino Sans GB',
        'PingFang HK', 'STHeiti', 'Arial Unicode MS'
    ]
    plt.rcParams['axes.unicode_minus'] = False

    coarse = load_cycle(Path(args.coarse), args.tooth_pitch_deg)
    medium = load_cycle(Path(args.medium), args.tooth_pitch_deg)
    fine = load_cycle(Path(args.fine), args.tooth_pitch_deg)
    phase = np.linspace(0.0, args.tooth_pitch_deg, 601)

    series = {}
    for label, frame in (('0.30mm', coarse), ('0.20mm', medium), ('0.15mm', fine)):
        series[label] = {
            'km': np.interp(phase, frame['phase_deg'], frame['km_N_m']),
            'ste': np.interp(phase, frame['phase_deg'], frame['ste_rad']),
        }

    metrics = {}
    for label, values in series.items():
        metrics[label] = {
            'km_mean_N_m': float(np.mean(values['km'])),
            'km_min_N_m': float(np.min(values['km'])),
            'km_max_N_m': float(np.max(values['km'])),
            'ste_mean_rad': float(np.mean(values['ste'])),
            'ste_min_rad': float(np.min(values['ste'])),
            'ste_max_rad': float(np.max(values['ste'])),
        }

    comparison = {}
    for label in ('0.30mm', '0.20mm'):
        comparison[label + '_vs_0.15mm'] = {
            key: relative_error(metrics[label][key], metrics['0.15mm'][key])
            for key in metrics['0.15mm']
        }
        comparison[label + '_vs_0.15mm']['km_pointwise_rmse_relative'] = float(
            np.sqrt(np.mean((series[label]['km'] - series['0.15mm']['km']) ** 2))
            / max(np.mean(series['0.15mm']['km']), 1e-12)
        )
        comparison[label + '_vs_0.15mm']['ste_pointwise_rmse_relative'] = float(
            np.sqrt(np.mean((series[label]['ste'] - series['0.15mm']['ste']) ** 2))
            / max(np.mean(np.abs(series['0.15mm']['ste'])), 1e-12)
        )

    passed = all(
        value < 0.03
        for value in comparison['0.20mm_vs_0.15mm'].values()
    )
    result = {
        'tooth_pitch_deg': args.tooth_pitch_deg,
        'mesh_metrics': metrics,
        'comparison': comparison,
        'medium_fine_pass_3pct': passed,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'TVMS_网格收敛.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    rows = []
    for label, values in metrics.items():
        row = {'mesh': label}
        row.update(values)
        row.update(comparison.get(label + '_vs_0.15mm', {}))
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / 'TVMS_网格收敛.csv', index=False, encoding='utf-8-sig')

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=True)
    colors = {'0.30mm': '#7f7f7f', '0.20mm': '#1f77b4', '0.15mm': '#d62728'}
    for label, values in series.items():
        axes[0].plot(phase, values['km'] / 1e6, linewidth=1.3, label=label, color=colors[label])
        axes[1].plot(phase, values['ste'] * 1e3, linewidth=1.3, label=label, color=colors[label])
    axes[0].set_ylabel('线啮合刚度 $k_m$ (MN/m)')
    axes[0].set_title('第一级健康 TVMS 网格收敛')
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)
    axes[1].set_ylabel('STE (mrad)')
    axes[1].set_xlabel('啮合相位 (°)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)
    axes[1].set_xlim(0.0, args.tooth_pitch_deg)
    fig.tight_layout()
    fig.savefig(output_dir / 'TVMS_网格收敛.png', bbox_inches='tight')
    plt.close(fig)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
