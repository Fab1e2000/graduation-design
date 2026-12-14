# -*- coding: utf-8 -*-
"""生成3D逐相位manifest；相位严格按小齿轮齿距等分。"""
import argparse
import csv
import math
from pathlib import Path

PITCH = 360.0 / 29.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--case', required=True, choices=['healthy', 'crack', 'missing'])
    p.add_argument('--points-per-pitch', type=int, default=120)
    p.add_argument('--window-pitch', type=float, default=0.0, help='0=健康单齿距；故障为半窗口齿距数')
    p.add_argument('--output', required=True)
    p.add_argument('--script-dir', required=True)
    p.add_argument('--builder-name', default='构建准静态3D.py')
    p.add_argument('--root-prefix', default='phase')
    p.add_argument('--tooth-size', type=float, default=0.10)
    args = p.parse_args()
    n = args.points_per_pitch
    if args.case == 'healthy':
        indices = list(range(n + 1))  # 含首尾121点；正式表另去闭合端点
    else:
        half = int(round(args.window_pitch * n))
        indices = list(range(-half, half + 1))
    with open(args.output, 'w', encoding='utf-8-sig', newline='') as handle:
        fields = ['index', 'case', 'phase_deg', 'phase_index_in_pitch', 'job_name',
                  'work_subdir', 'script_dir', 'builder', 'tooth_size_mm',
                  'root_size_mm', 'body_size_mm', 'crack_size_mm']
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for order, idx in enumerate(indices):
            phase = idx * PITCH / n
            tag = 'H' if args.case == 'healthy' else {'crack': 'C', 'missing': 'M'}[args.case]
            name = 'S1_3D_%s_N%d_P%06d_T%03d_R%03d_B%03d' % (
                tag, n, idx, round(args.tooth_size * 1000),
                round(0.18 * 1000), round(2.80 * 1000))
            writer.writerow(dict(index=order, case=args.case, phase_deg='%.12f' % phase,
                                 phase_index_in_pitch=idx % n, job_name=name,
                                 work_subdir=args.root_prefix + '\\p%06d' % idx,
                                 script_dir=args.script_dir, builder=args.script_dir + '\\' + args.builder_name,
                                 tooth_size_mm=args.tooth_size, root_size_mm=0.18,
                                 body_size_mm=2.80, crack_size_mm=0.045))
    print('%s: %d phases, %.12f deg/step' % (args.case, len(indices), PITCH / n))


if __name__ == '__main__':
    main()
