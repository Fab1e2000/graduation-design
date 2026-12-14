
# -*- coding: utf-8 -*-
"""Mac绘制少字2D/3D三工况对比图；不运行Abaqus。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def read(path):
    with open(path, encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def array(rows, key):
    return np.array([float(r[key]) for r in rows])


def style():
    font = '/System/Library/Fonts/Hiragino Sans GB.ttc'
    if Path(font).is_file():
        font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.sans-serif': ['Hiragino Sans GB', 'Microsoft YaHei'],
                         'axes.unicode_minus': False, 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', default='数据/准静态3D')
    p.add_argument('--output-dir', default='分析/结果/准静态3D')
    args = p.parse_args()
    data, out = Path(args.data_dir), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    style()
    h2 = read('数据/准静态/TVMS_S1_健康_10Nm_0.20mm.csv')
    h3 = read(data / 'TVMS_S1_3D_健康_10Nm_120pt.csv')
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.8), sharex=True)
    x2, x3 = array(h2, 'phase_deg'), array(h3, 'phase_deg')
    axes[0].plot(x2, array(h2, 'km_N_m') / 1e6, 'o--', ms=2.8, lw=1, label='2D · 60点 · 0.20 mm')
    axes[0].plot(x3, array(h3, 'km_N_m') / 1e6, '-', lw=1.6, label='3D · 120点 · 0.10 mm')
    axes[0].set_ylabel('TVMS / (MN/m)')
    axes[0].legend(frameon=False, ncol=2)
    axes[1].plot(x2, array(h2, 'ste_rad') * 1e3, 'o--', ms=2.8, lw=1)
    axes[1].plot(x3, array(h3, 'ste_rad') * 1e3, '-', lw=1.6)
    axes[1].set(xlabel='相位 / °', ylabel='STE / mrad')
    fig.tight_layout()
    fig.savefig(out / 'TVMS_STE_2D_vs_3D_健康.png', dpi=220)
    plt.close(fig)

    fault_specs = [('裂纹', '数据/准静态裂纹/正式/TVMS_S1_裂纹_10Nm_0.20mm.csv'),
                   ('缺齿', '数据/准静态缺齿/正式/TVMS_S1_缺齿_10Nm_0.20mm.csv')]
    available = []
    for name, old in fault_specs:
        new = data / ('TVMS_S1_3D_%s_10Nm_120pt_局部.csv' % name)
        if new.is_file():
            available.append((name, read(old), read(new)))
    if available:
        fig, axes = plt.subplots(2, len(available), figsize=(6.0 * len(available), 6.8), squeeze=False)
        for col, (name, f2, f3) in enumerate(available):
            calculated = [r for r in f3 if '3d_calculated' in r.get('data_source', '')]
            axes[0, col].plot(array(f2, 'phase_deg'), array(f2, 'km_N_m') / 1e6, '--', lw=1, label='2D')
            if calculated:
                axes[0, col].plot(array(calculated, 'phase_deg'), array(calculated, 'km_N_m') / 1e6,
                                  'o', ms=3, label='3D 计算')
            axes[0, col].set(title=name, ylabel='TVMS / (MN/m)')
            axes[0, col].legend(frameon=False)
            axes[1, col].plot(array(f2, 'phase_deg'), array(f2, 'ste_rad') * 1e3, '--', lw=1)
            if calculated:
                axes[1, col].plot(array(calculated, 'phase_deg'), array(calculated, 'ste_rad') * 1e3,
                                  'o', ms=3)
            axes[1, col].set(xlabel='局部相位 / °', ylabel='STE / mrad')
        fig.tight_layout()
        fig.savefig(out / 'TVMS_STE_2D_vs_3D_三工况.png', dpi=220)
        plt.close(fig)
    quant = dict(healthy_2d_km_mean=float(np.mean(array(h2, 'km_N_m'))),
                 healthy_3d_km_mean=float(np.mean(array(h3, 'km_N_m'))),
                 healthy_2d_ste_mean=float(np.mean(array(h2, 'ste_rad'))),
                 healthy_3d_ste_mean=float(np.mean(array(h3, 'ste_rad'))))
    quant['healthy_km_mean_ratio'] = quant['healthy_3d_km_mean'] / quant['healthy_2d_km_mean']
    (out / '定量对比.json').write_text(json.dumps(quant, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(quant, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
