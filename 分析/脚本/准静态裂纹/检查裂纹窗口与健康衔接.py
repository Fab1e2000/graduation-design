# -*- coding: utf-8 -*-
"""独立检查裂纹局部窗口与健康周期衔接（不运行 Abaqus）。"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def check_boundaries(healthy_csv: Path, crack_csv: Path, pitch_deg: float,
                     center_deg: float = 0.0, threshold: float = 0.03) -> dict:
    healthy = pd.read_csv(healthy_csv, encoding='utf-8-sig').sort_values('phase_deg')
    crack = pd.read_csv(crack_csv, encoding='utf-8-sig').sort_values('phase_deg')
    healthy = healthy[(healthy.phase_deg >= -1e-9) &
                      (healthy.phase_deg <= pitch_deg + 1e-9)]
    if healthy.phase_deg.iloc[0] > 1e-8 or healthy.phase_deg.iloc[-1] < pitch_deg - 1e-8:
        raise ValueError('健康CSV必须覆盖0和一个完整齿距')
    checks = []
    for side, phase in (('start', float(crack.phase_deg.min())),
                        ('end', float(crack.phase_deg.max()))):
        row = crack.iloc[np.argmin(np.abs(crack.phase_deg.to_numpy() - phase))]
        # 局部0=15号裂纹中心；健康坐标需 +0.5 小齿距。
        ref_phase = (phase + center_deg + 0.5 * pitch_deg) % pitch_deg
        values = {col: float(np.interp(ref_phase, healthy.phase_deg, healthy[col]))
                  for col in ('km_N_m', 'ste_rad')}
        valid = bool(row.get('valid', np.isfinite(row.km_N_m) and np.isfinite(row.ste_rad)))
        km_error = abs(float(row.km_N_m) / values['km_N_m'] - 1) if valid else None
        ste_error = abs(float(row.ste_rad) - values['ste_rad']) if valid else None
        checks.append({
            'side': side, 'phase_deg': float(row.phase_deg), 'valid': valid,
            'healthy_reference_phase_deg': ref_phase,
            'healthy_km_N_m': values['km_N_m'], 'crack_km_N_m': float(row.km_N_m) if valid else None,
            'km_relative_error': km_error,
            'healthy_ste_rad': values['ste_rad'], 'crack_ste_rad': float(row.ste_rad) if valid else None,
            'ste_absolute_error_rad': ste_error,
            'passed': bool(km_error is not None and km_error < threshold),
        })
    return {'threshold_km_relative': threshold,
            'passed': all(item['passed'] for item in checks), 'boundaries': checks,
            'note': 'STE同时报告绝对误差；计划硬判据为TVMS边界偏差<3%。'}


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--healthy-csv', type=Path,
                        default=root / '数据/准静态/TVMS_S1_健康_10Nm_0.20mm.csv')
    parser.add_argument('--crack-csv', type=Path,
                        default=root / '数据/准静态裂纹/正式/TVMS_S1_裂纹_10Nm_0.20mm.csv')
    parser.add_argument('--pitch-deg', type=float, default=360 / 29)
    parser.add_argument('--output', type=Path,
                        default=root / '分析/结果/准静态裂纹/表格/裂纹窗口边界检查.json')
    args = parser.parse_args()
    result = check_boundaries(args.healthy_csv, args.crack_csv, args.pitch_deg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
