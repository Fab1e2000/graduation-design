# -*- coding: utf-8 -*-
"""修复C3D8R扫掠网格的节点顺序错误；不移动节点、不改变几何。"""
import argparse
import itertools
from pathlib import Path
import numpy as np

SIGNS = [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
         (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]
PERMS = list(itertools.permutations(range(4)))


def apply_known_repair(path, labels, order, updates):
    """应用经前处理验证的裂纹槽口单元连接顺序与节点微调。"""
    path = Path(path)
    lines = path.read_text(encoding='utf-8', errors='replace').splitlines(keepends=True)
    labels, updates = set(labels), {int(k): v for k, v in updates.items()}
    part, mode = None, None
    changed = 0
    for i, raw in enumerate(lines):
        stripped = raw.strip()
        if stripped.startswith('*'):
            key = stripped.split(',')[0].upper()
            if key == '*PART':
                part = stripped.split('name=')[1]
            mode = 'NODE' if key == '*NODE' else ('ELEM' if key == '*ELEMENT' else None)
            continue
        if part != 'Gear_95' or not stripped or stripped.startswith('**'):
            continue
        values = [x.strip() for x in stripped.split(',') if x.strip()]
        if mode == 'NODE' and int(values[0]) in updates:
            xy = updates[int(values[0])]
            lines[i] = '    %s, %.12g, %.12g, %s\n' % (values[0], xy[0], xy[1], values[3])
            changed += 1
        elif mode == 'ELEM' and not raw.startswith(',') and int(values[0]) in labels:
            conn = [int(x) for x in values[1:9]]
            conn = [conn[j] for j in order]
            lines[i] = '    %d, %s\n' % (int(values[0]), ', '.join(str(n) for n in conn))
            changed += 1
    tmp = path.with_suffix('.repair.tmp')
    tmp.write_text(''.join(lines), encoding='utf-8', newline='\n')
    tmp.replace(path)
    return changed


def corner_dets(coords):
    dets = []
    for xi, eta, zeta in SIGNS:
        dN = np.array([[sx*(1+sy*eta)*(1+sz*zeta),
                        sy*(1+sx*xi)*(1+sz*zeta),
                        sz*(1+sx*xi)*(1+sy*eta)] for sx,sy,sz in SIGNS]) / 8.0
        dets.append(np.linalg.det(dN.T @ coords))
    return np.array(dets)


def repair_inp(path):
    path = Path(path)
    lines = path.read_text(encoding='utf-8', errors='replace').splitlines(keepends=True)
    replacements = []
    nodes, elements = {}, []
    mode, current = None, None
    repaired = 0

    def process_part():
        nonlocal repaired
        if not elements:
            return
        xyz = np.array([[nodes[n] for n in conn] for _, conn, _, _ in elements], dtype=float)
        faces = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
        volume = np.zeros(len(elements), dtype=float)
        for face in faces:
            for tri in ((face[0],face[1],face[2]), (face[0],face[2],face[3])):
                a, b, c = xyz[:,tri[0]], xyz[:,tri[1]], xyz[:,tri[2]]
                # 以原点为四面体第四点：det(b-a,c-a,-a)。
                volume += np.einsum('ij,ij->i', b-a, np.cross(c-a, -a)) / 6.0
        bad = np.abs(volume) <= 1e-12
        for idx in np.flatnonzero(bad):
            label, conn, first, last = elements[idx]
            coords = xyz[idx]
            best = None
            for perm in PERMS:
                order = list(perm) + [i + 4 for i in perm]
                score = float(corner_dets(coords[order]).min())
                if best is None or score > best[0]:
                    best = (score, order)
                if score > 1e-12:
                    break
            if best[0] <= 1e-12:
                for bottom in PERMS:
                    for top in PERMS:
                        order = list(bottom) + [i + 4 for i in top]
                        score = float(corner_dets(coords[order]).min())
                        if score > best[0]:
                            best = (score, order)
            if best is None or best[0] <= 1e-12:
                raise RuntimeError('无法通过节点重排修复元素 %s' % label)
            new_conn = [conn[i] for i in best[1]]
            newline = '    %d, %s\n' % (label, ', '.join(str(n) for n in new_conn))
            replacements.append((first, last, newline))
            repaired += 1

    for i, raw in enumerate(lines):
        stripped = raw.strip()
        if stripped.startswith('*'):
            if stripped.upper().startswith('*END PART'):
                if current:
                    elements.append(current)
                    current = None
                process_part()
                nodes, elements = {}, []
            key = stripped.split(',')[0].upper()
            mode = 'NODE' if key == '*NODE' else ('ELEM' if key == '*ELEMENT' else None)
            continue
        if not stripped or stripped.startswith('**'):
            continue
        values = [x.strip() for x in stripped.split(',') if x.strip()]
        if mode == 'NODE':
            nodes[int(values[0])] = tuple(float(x) for x in values[1:4])
        elif mode == 'ELEM':
            if not raw.startswith(','):
                if current:
                    elements.append(current)
                current = [int(values[0]), [int(x) for x in values[1:9]], i, i]
            else:
                current[1].extend(int(x) for x in values)
                current[3] = i
    if current:
        elements.append(current)
        process_part()
    for first, last, newline in sorted(replacements, reverse=True):
        lines[first:last + 1] = [newline]
    if replacements:
        tmp = path.with_suffix('.repaired.tmp')
        tmp.write_text(''.join(lines), encoding='utf-8', newline='\n')
        tmp.replace(path)
    return repaired


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('inp')
    args = p.parse_args()
    count = repair_inp(args.inp)
    print('REPAIRED_ELEMENTS=%d' % count)
