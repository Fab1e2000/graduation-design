# -*- coding: utf-8 -*-
"""从导出裂纹应力场NPZ绘制局部/整体云图（Mac，不运行Abaqus）。"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.tri import Triangulation
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--field', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    font_path = '/System/Library/Fonts/Hiragino Sans GB.ttc'
    if Path(font_path).is_file():
        font_manager.fontManager.addfont(font_path)
    plt.rcParams['font.sans-serif'] = ['Hiragino Sans GB', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    data = np.load(args.field)['data']
    tri = Triangulation(data[:, 2], data[:, 3])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    views = [((18, 30), (-6, 6), '15号齿根裂纹局部'),
             ((15, 171), (-76, 76), '大齿轮整体')]
    for ax, (xlim, ylim, title) in zip(axes, views):
        image = ax.tripcolor(tri, data[:, 4], shading='gouraud', cmap='turbo',
                             vmin=0, vmax=150)
        ax.set(xlim=xlim, ylim=ylim, aspect='equal', title=title,
               xlabel='X / mm', ylabel='Y / mm')
        if '局部' in title:
            ax.plot([23.619, 24.917], [-1.836, -0.573], 'w--', lw=1,
                    label='裂纹槽中心线')
            ax.legend(loc='upper right')
    fig.colorbar(image, ax=axes, label='von Mises / MPa（显示上限150 MPa）')
    fig.suptitle('受拉侧齿根裂纹相位0° 位移后应力云图')
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(args.output)


if __name__ == '__main__':
    main()
