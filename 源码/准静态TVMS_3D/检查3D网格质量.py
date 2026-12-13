# -*- coding: utf-8 -*-
"""解析Abaqus INP，按part统计C3D8R角点Jacobi与六面体体积。"""
import argparse
import json
from pathlib import Path
import numpy as np

SIGNS = [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
         (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]
FACES = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]


def tet(a,b,c,d):
    u,v,w = b-a, c-a, d-a
    return float(np.dot(u, np.cross(v,w)) / 6.0)


def analyze_part(nodes, elements):
    if not elements:
        return dict(elements=0, min_jacobian=None, nonpositive_jacobian=0, min_volume=None)
    xyz = np.array([[nodes[n] for n in conn[:8]] for _,conn in elements], dtype=float)
    min_j = float('inf')
    bad = 0
    for xi,eta,zeta in SIGNS:
        dN = np.array([[sx*(1+sy*eta)*(1+sz*zeta),
                        sy*(1+sx*xi)*(1+sz*zeta),
                        sz*(1+sx*xi)*(1+sy*eta)] for sx,sy,sz in SIGNS]) / 8.0
        J = np.einsum('ni,enj->eij', dN, xyz)
        det = np.linalg.det(J)
        min_j = min(min_j, float(det.min()))
        bad += int(np.count_nonzero(det <= 1e-12))
    volumes = []
    for coords in xyz:
        volumes.append(sum(tet(np.zeros(3),coords[f[0]],coords[f[1]],coords[f[2]]) +
                           tet(np.zeros(3),coords[f[0]],coords[f[2]],coords[f[3]]) for f in FACES))
    return dict(elements=len(elements), min_jacobian=min_j,
                nonpositive_jacobian=bad, min_volume=float(np.min(volumes)),
                nonpositive_volume=int(np.count_nonzero(np.array(volumes) <= 1e-12)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('inp')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    nodes, elements, part, mode, current = {}, [], '?', None, None
    reports = {}
    def flush():
        if part != '?':
            reports[part] = analyze_part(nodes, elements)
    for raw in open(args.inp, encoding='utf-8', errors='ignore'):
        s = raw.strip()
        if s.startswith('*'):
            if s.upper().startswith('*END PART'):
                if current: elements.append(current); current = None
                flush(); nodes, elements = {}, []; part = '?'
            key = s.split(',')[0].upper()
            if key == '*PART': part = s.split('name=')[1]
            mode = 'NODE' if key == '*NODE' else ('ELEM' if key == '*ELEMENT' else None)
            continue
        if not s or s.startswith('**'): continue
        values = [x.strip() for x in s.split(',') if x.strip()]
        if mode == 'NODE':
            nodes[int(values[0])] = tuple(float(x) for x in values[1:4])
        elif mode == 'ELEM':
            if not raw.startswith(','):
                if current: elements.append(current)
                current = [int(values[0]), [int(x) for x in values[1:]]]
            else:
                current[1].extend(int(x) for x in values)
    if current: elements.append(current)
    flush()
    passed = all(r['nonpositive_jacobian'] == 0 and r.get('nonpositive_volume',0) == 0 for r in reports.values())
    result = dict(passed=passed, parts=reports)
    Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    if not passed: raise SystemExit(2)


if __name__ == '__main__':
    main()
