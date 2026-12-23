from pathlib import Path
import importlib.util
import json
import math
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "数据" / "成果" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
RAW = ROOT / "数据" / "准静态2D_正式"
spec = importlib.util.spec_from_file_location("extract", next((ROOT / "代码" / "准静态2D").glob("提取刚度*.py")))
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)
LOADS = (5, 10, 15, 20, 30)

def load_case(case):
    records = []
    raw_dir = RAW / case / "原始曲线"
    for path in sorted(raw_dir.glob("*_summary.json")):
        info = json.loads(path.read_text(encoding="utf-8-sig"))
        if not info.get("converged", False):
            continue
        curve = pd.read_csv(raw_dir / info["curve_csv"], encoding="utf-8-sig")
        theta = curve["theta1_rad"].to_numpy(dtype=float)
        moment = ext.signed_forward_torque(curve["reaction1_Nmm"].to_numpy(dtype=float))
        onset = ext.estimate_onset_angle(theta, moment)
        records.append((info, theta, moment, onset))
    if not records:
        raise RuntimeError(f"没有收敛的原始曲线: {raw_dir}")
    return records

cases = {key: load_case(key) for key in ("healthy", "crack", "missing")}
healthy = cases["healthy"]
reference = [r[3] for r in healthy if r[0].get("group") == "healthy_005" and math.isfinite(r[3])]
if not reference:
    reference = [r[3] for r in healthy if math.isfinite(r[3])]
if not reference:
    raise RuntimeError("无法确定健康工况的统一接触参考角")
theta_zero_ref = float(np.mean(reference))
data = {}
rows = []
for case, records in cases.items():
    points = []
    for info, theta, moment, onset in records:
        for torque in LOADS:
            result = ext.extract_at_torque(theta, moment, torque, theta_zero_ref, onset)
            stiffness = float(result["km_eff_N_m"]) / 1e6
            if result["reached"] and math.isfinite(stiffness):
                point = [round(float(info["phase_deg"]), 6), torque, round(stiffness, 6)]
                points.append(point)
                rows.append([case, *point])
    points.sort(key=lambda p: (p[1], p[0]))
    if not points:
        raise RuntimeError(f"{case} 没有可绘制点")
    data[case] = points
pd.DataFrame(rows, columns=["case", "phase_deg", "torque_Nm", "km_eff_MN_per_m"]).to_csv(OUT / "点阵数据.csv", index=False, encoding="utf-8-sig")
payload = {"cases": data, "reference_mrad": theta_zero_ref * 1000, "loads": LOADS}
template = (HERE / "点阵模板.html").read_text(encoding="utf-8")
(OUT / "时变啮合刚度_三维点阵.html").write_text(template.replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":"))), encoding="utf-8")
print("参考角(mrad):", theta_zero_ref * 1000)
print("点数:", {k: len(v) for k, v in data.items()})
