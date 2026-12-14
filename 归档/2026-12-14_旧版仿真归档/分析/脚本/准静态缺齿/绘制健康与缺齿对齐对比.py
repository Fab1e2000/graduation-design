# -*- coding: utf-8 -*-
"""绘制健康与15号缺齿TVMS/STE对齐对比图。"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HEALTHY = ROOT / '数据/准静态/TVMS_S1_健康_10Nm_0.20mm.csv'
MISSING = ROOT / '数据/准静态缺齿/正式/TVMS_S1_缺齿_10Nm_0.20mm.csv'
OUTPUT = ROOT / '分析/结果/准静态缺齿/TVMS_STE_健康vs缺齿_对齐.png'

plt.rcParams.update({
    'font.sans-serif': ['PingFang HK', 'Hiragino Sans GB', 'Microsoft YaHei', 'Arial Unicode MS'],
    'axes.unicode_minus': False,
    'font.size': 11,
})

healthy = pd.read_csv(HEALTHY).sort_values('phase_deg')
missing = pd.read_csv(MISSING).sort_values('phase_deg')
pitch = 360.0 / 29.0
x = missing['phase_deg'].to_numpy()
# 局部0°为缺齿槽中心；健康周期查表需平移半齿距。
healthy_x = (x + 0.5 * pitch) % pitch
healthy_km = np.interp(healthy_x, healthy['phase_deg'], healthy['km_N_m'])
healthy_ste = np.interp(healthy_x, healthy['phase_deg'], healthy['ste_rad'])

fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.2), sharex=True)
for ax, healthy_y, missing_y, ylabel, scale in (
    (axes[0], healthy_km, missing['km_N_m'], '线啮合刚度 $k_m$ (MN/m)', 1e6),
    (axes[1], healthy_ste * 1e3, missing['ste_rad'] * 1e3, 'STE (mrad)', 1.0),
):
    ax.plot(x, healthy_y / scale, color='#7f7f7f', linewidth=1.4,
            linestyle='--', label='健康')
    ax.plot(x, missing_y / scale, color='#1768ac', linewidth=1.5,
            label='15号缺齿')
    ax.axvspan(-pitch / 2, pitch / 2, color='#f2a65a', alpha=0.10, linewidth=0)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(loc='upper right', frameon=False, ncol=2)

axes[0].set_title('第一级齿轮副：健康与15号缺齿 TVMS / STE 对比')
axes[1].set_xlabel('小齿轮等效啮合相位 (°)；0°为缺齿槽中心')
axes[1].set_xlim(x.min(), x.max())
fig.tight_layout()
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT, dpi=220, bbox_inches='tight')
plt.close(fig)
print(OUTPUT)
