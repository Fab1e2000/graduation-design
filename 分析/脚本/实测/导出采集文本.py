# -*- coding: utf-8 -*-
"""从 WAV 和采集配置重新生成采集文本文件。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from 数据读取 import G_TO_MS2, PROJECT_ROOT, _read_float32_wav


def export_one(run_dir: Path, output_path: Path | None = None) -> Path:
    cfg_path = run_dir / "采集配置.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    wav_path = run_dir / cfg["full_sample_wav"]
    volts = _read_float32_wav(wav_path)

    fs = float(cfg["actual_rate_hz"])
    ch_idx = int(cfg["channels"][0])
    sens_mv_per_g = float(cfg["sensitivities_mV_per_g"][ch_idx])
    v_to_ms2 = G_TO_MS2 / (sens_mv_per_g / 1000.0)
    acc = volts * v_to_ms2
    t = np.arange(len(volts), dtype=np.float64) / fs

    out_path = output_path or (run_dir / cfg["full_sample_txt"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ch_name = f"CH{ch_idx}"
    header = (
        "# DT9837B full sampling data; EVERY acquired sample frame is saved.\n"
        f"# Source={cfg.get('mode', 'DT9837B')}; requested_rate_hz={cfg.get('requested_rate_hz', '')}; "
        f"actual_rate_hz={fs:.15g}\n"
        "# Time_s is relative to the first acquired sample; channels in volts and optional calibrated m/s^2.\n"
        f"SampleIndex\tTime_s\t{ch_name}_V\t{ch_name}_m_s2\n"
    )
    np.savetxt(
        out_path,
        np.column_stack((np.arange(len(volts)), t, volts, acc)),
        fmt=("%d", "%.9f", "%.15f", "%.13f"),
        delimiter="\t",
        header=header.rstrip("\n"),
        comments="",
        encoding="utf-8",
    )
    return out_path


def iter_run_dirs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.rglob("采集配置.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path, help="单个采集运行目录")
    parser.add_argument("--all", action="store_true", help="导出全部采集运行目录")
    parser.add_argument("--output", type=Path, help="单个导出的输出路径")
    parser.add_argument("--output-root", type=Path, help="批量导出的输出根目录")
    args = parser.parse_args()

    if args.all:
        root = PROJECT_ROOT / "数据" / "采集数据"
        run_dirs = iter_run_dirs(root)
        for run_dir in run_dirs:
            rel = run_dir.relative_to(root)
            out_path = (args.output_root / rel / "采集文本.txt") if args.output_root else None
            print(export_one(run_dir, out_path))
        print(f"共导出 {len(run_dirs)} 组。")
        return

    if args.run_dir is None:
        parser.error("请提供采集运行目录，或使用 --all。")
    print(export_one(args.run_dir.resolve(), args.output.resolve() if args.output else None))


if __name__ == "__main__":
    main()
