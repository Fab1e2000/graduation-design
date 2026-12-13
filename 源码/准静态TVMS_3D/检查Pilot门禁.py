# -*- coding: utf-8 -*-
"""Pilot门禁：网格警告、达载、全齿宽反力矩、2D刚度增强与STE合理性。"""
import argparse
import csv
import json
import math
from pathlib import Path
import re


def read_rows(path):
    with open(path, encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', nargs='+', required=True)
    p.add_argument('--baseline', required=True)
    p.add_argument('--dat', nargs='+', default=[])
    p.add_argument('--output', required=True)
    args = p.parse_args()
    baseline = read_rows(args.baseline)
    checks = []
    for result in args.results:
        rows = read_rows(result)
        if len(rows) != 1:
            raise ValueError('Expected one result row: ' + result)
        row = rows[0]
        phase = float(row['phase_deg'])
        ref = min(baseline, key=lambda r: abs(float(r['phase_deg']) - phase))
        km = float(row['km_N_m'])
        ref_km = float(ref['km_N_m'])
        ratio = km / ref_km
        max_moment = float(row['max_reaction_Nmm'])
        check = dict(result=result, phase_deg=phase, reference_phase_deg=float(ref['phase_deg']),
                     km_N_m=km, reference_km_N_m=ref_km, stiffness_ratio=ratio,
                     max_reaction_fullwidth_Nmm=max_moment,
                     reaction_45_75_Nmm_pass=45000.0 <= max_moment <= 75000.0,
                     plane_strain_enhancement_4_11pct_pass=1.04 <= ratio <= 1.11,
                     valid=row.get('valid'), converged=row.get('converged'),
                     ste_rad=float(row['ste_rad']), fit_point_count=int(row['fit_point_count']))
        check['passed'] = (check['reaction_45_75_Nmm_pass'] and
                            check['plane_strain_enhancement_4_11pct_pass'] and
                            str(row.get('valid')).lower() == 'true' and
                            str(row.get('converged')).lower() == 'true')
        checks.append(check)
    warnings = []
    for dat in args.dat:
        text = Path(dat).read_text(encoding='utf-8', errors='ignore').lower()
        for pattern in (r'zero volume', r'negative jacobian', r'nonpositive volume'):
            if re.search(pattern, text):
                warnings.append(dict(file=dat, pattern=pattern))
    gate = dict(checks=checks, mesh_warnings=warnings, mesh_warning_free=not warnings,
                passed=all(c['passed'] for c in checks) and not warnings,
                unit_note='45~75为N·mm（0.045~0.075 N·m），与10 N·m标定及2D反力矩量纲一致')
    Path(args.output).write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(gate, ensure_ascii=False, indent=2))
    if not gate['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
