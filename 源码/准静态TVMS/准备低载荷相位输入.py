# -*- coding: utf-8 -*-
"""复用逐相位输入文件，修改为低载荷高分辨率转角/历史输出。"""
import argparse
import re
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('source_dir')
    parser.add_argument('target_dir')
    parser.add_argument('--rotation-range', type=float, default=0.001)
    parser.add_argument('--intervals', type=int, default=41)
    args = parser.parse_args()

    source = Path(args.source_dir)
    target = Path(args.target_dir)
    target.mkdir(parents=True, exist_ok=True)

    manifest = source / 'phase_manifest.csv'
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    shutil.copy2(manifest, target / manifest.name)

    inp_files = sorted(source.glob('*.inp'))
    if not inp_files:
        raise FileNotFoundError('源目录没有输入文件: %s' % source)

    for inp in inp_files:
        text = inp.read_text(encoding='gbk')
        lines = text.splitlines()
        output_count = 0
        boundary_count = 0
        for index, line in enumerate(lines):
            lower = line.lower()
            if lower.startswith('*output') and 'history' in lower and re.search(r'number\s*interval', lower):
                lines[index] = re.sub(r'number\s*interval\s*=\s*\d+', 'number interval=%d' % args.intervals, line, flags=re.I)
                output_count += 1
            if lower.startswith('*boundary') and 'amp-input' in lower:
                for data_index in range(index + 1, len(lines)):
                    data_line = lines[data_index]
                    if data_line.startswith('*'):
                        break
                    fields = [field.strip() for field in data_line.split(',')]
                    if len(fields) >= 4:
                        fields[-1] = '%.12g' % args.rotation_range
                        lines[data_index] = ', '.join(fields)
                        boundary_count += 1
                        break
                if boundary_count == 0:
                    raise RuntimeError('边界条件后缺少幅值数据行: %s' % inp)
        if output_count == 0 or boundary_count == 0:
            raise RuntimeError('未找到历史输出或输入转角边界: %s' % inp)
        (target / inp.name).write_text('\n'.join(lines) + '\n', encoding='gbk')

    print('prepared=%d rotation_range=%.12g intervals=%d target=%s' % (
        len(inp_files), args.rotation_range, args.intervals, target
    ))


if __name__ == '__main__':
    main()
