# -*- coding: utf-8 -*-
"""按A→B→C顺序启动独立3D队列；任一阶段不完整立即停止。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    log_path = Path(cfg['master_log'])
    handle = log_path.open('a', encoding='utf-8', buffering=1)
    sys.stdout = handle
    sys.stderr = handle
    from datetime import datetime
    deadline = datetime.fromisoformat(cfg['deadline']).timestamp()
    runner = Path(__file__).with_name('运行3D相位.py')
    for stage in cfg['stages']:
        if time.time() >= deadline:
            print('[MASTER] deadline reached before ' + stage['name'], flush=True)
            raise SystemExit(2)
        cmd = [sys.executable, '-u', str(runner), '--manifest', stage['manifest'],
               '--root', stage['root'], '--parallel', str(stage.get('parallel', 8)),
               '--cpus', str(stage.get('cpus', 4)), '--deadline', cfg['deadline']]
        print('[MASTER] start stage ' + stage['name'], flush=True)
        proc = subprocess.run(cmd)
        print('[MASTER] stage %s exit=%s' % (stage['name'], proc.returncode), flush=True)
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
        summary = stage.get("summary")
        if summary:
            summary_script = Path(__file__).with_name("汇总3D结果.py")
            cmd = [sys.executable, "-u", str(summary_script)] + summary["args"]
            print("[MASTER] summarize stage " + stage["name"], flush=True)
            result = subprocess.run(cmd)
            if result.returncode != 0:
                raise SystemExit(result.returncode)
    print('[MASTER] all stages complete', flush=True)


if __name__ == '__main__':
    main()
