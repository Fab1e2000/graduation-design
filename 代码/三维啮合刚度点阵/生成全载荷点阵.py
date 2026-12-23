from pathlib import Path
import importlib.util, json, math
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "数据" / "成果" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("extract", next((ROOT / "代码" / "准静态2D").glob("提取刚度*.py")))
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)
cases = {}
for case in ("healthy", "crack", "missing"):
    records = []
    raw = ROOT / "数据" / "准静态2D_正式" / case / "原始曲线"
    for path in sorted(raw.glob("*_summary.json")):
        info = json.loads(path.read_text(encoding="utf-8-sig"))
        if not info.get("converged", False):
            continue
        curve = pd.read_csv(raw / info["curve_csv"], encoding="utf-8-sig")
        theta = curve["theta1_rad"].to_numpy(dtype=float)
        moment = ext.signed_forward_torque(curve["reaction1_Nmm"].to_numpy(dtype=float))
        onset = ext.estimate_onset_angle(theta, moment)
        records.append((info, theta, moment, onset))
    if not records:
        raise RuntimeError(f"没有收敛的原始曲线: {case}")
    cases[case] = records
ref = [r[3] for r in cases["healthy"] if r[0].get("group") == "healthy_005" and math.isfinite(r[3])]
if not ref:
    ref = [r[3] for r in cases["healthy"] if math.isfinite(r[3])]
theta_ref = float(np.mean(ref))
data, curves, rows = {}, {}, []
for case, records in cases.items():
    points, packed = [], []
    for info, theta, moment, onset in records:
        order = np.argsort(theta)
        th, m = theta[order], moment[order] / 1000.0
        env = np.maximum.accumulate(m)
        phase = float(info["phase_deg"])
        packed.append([phase, [[round(float(a), 9), round(float(b), 12)] for a, b in zip(env, th)]])
        target = m[np.isfinite(m) & (m > 0) & (m >= env[0])]
        th_target = np.interp(target, env, th)
        ste = th_target - theta_ref
        k = np.divide(target, ste * ext.RB1_MM**2, out=np.full_like(target, np.nan), where=ste > 1e-12)
        for load, stiffness in zip(target, k):
            if math.isfinite(stiffness) and stiffness > 0:
                p = [round(phase, 6), round(float(load), 6), round(float(stiffness), 6)]
                points.append(p)
                rows.append([case, *p])
    data[case], curves[case] = points, packed
pd.DataFrame(rows, columns=["case", "phase_deg", "torque_Nm", "km_eff_MN_per_m"]).to_csv(OUT / "全载荷采样点.csv", index=False, encoding="utf-8-sig")
payload = {"cases": data, "curves": curves, "reference_mrad": theta_ref*1000, "radius_mm": ext.RB1_MM}
template = (HERE / "全载荷模板.html").read_text(encoding="utf-8")
(OUT / "时变啮合刚度_全载荷点阵.html").write_text(template.replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":"))), encoding="utf-8")
print("参考角 mrad:", theta_ref*1000, "点数:", {k:len(v) for k,v in data.items()})
