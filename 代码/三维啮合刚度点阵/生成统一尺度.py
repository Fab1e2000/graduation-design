from pathlib import Path
import json, math
from collections import defaultdict
here = Path(__file__).resolve().parent
out = here.parents[1] / "数据" / "成果" / here.name
html = (out / "时变啮合刚度_全载荷点阵.html").read_text(encoding="utf-8")
prefix = "const dataset="
start = html.index(prefix) + len(prefix)
end = html.index(";", start)
data = json.loads(html[start:end])
pitch = 360.0 / 29
step = pitch / 120
def core_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        idx = round(row[0] / step)
        if 0 <= idx < 120:
            groups[idx].append(row)
    assert set(groups) == set(range(120)), "健康基本齿距缺少相位"
    return groups
points_core = core_groups(data["cases"]["healthy"])
curves_core = core_groups(data["curves"]["healthy"])
assert all(len(curves_core[i]) == 1 for i in range(120))
healthy_points, healthy_curves = [], []
for i in range(-120, 181):
    x = round(i * step, 6)
    healthy_points.extend([[x, *r[1:]] for r in points_core[i % 120]])
    healthy_curves.extend([[x, r[1]] for r in curves_core[i % 120]])
data["cases"]["healthy"] = healthy_points
data["curves"]["healthy"] = healthy_curves
for case in ("crack", "missing"):
    indices = {round(r[0] / step) for r in data["curves"][case]}
    assert indices == set(range(-120, 181)), f"{case} 相位范围与预期不符"
all_points = [p for rows in data["cases"].values() for p in rows]
data["bounds"] = {"xmin": round(-pitch, 6), "xmax": round(1.5 * pitch, 6), "ymax": math.ceil(max(p[1] for p in all_points) / 10) * 10, "zmax": math.ceil(max(p[2] for p in all_points) * 1.05 / 20) * 20}
html = html[:start] + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + html[end:]
assert html.count("function targetPoints()") == 1 and html.count("dataset.curves[select.value]") == 1
html = html.replace("function targetPoints()", "function targetPoints(key=select.value)").replace("dataset.curves[select.value]", "dataset.curves[key]")
a = html.index("function setData()")
b = html.index("function project(", a)
js = """function setData() {
  const allMode = document.getElementById("mode").value === "all";
  points = allMode ? dataset.cases[select.value] : targetPoints(select.value);
  tip.style.display = "none";
  xmin = dataset.bounds.xmin; xmax = dataset.bounds.xmax;
  ymin = 0; ymax = dataset.bounds.ymax; zmax = dataset.bounds.zmax;
  if (!allMode) {
    let maxTarget = 0;
    for (const key of Object.keys(dataset.curves)) {
      for (const p of targetPoints(key)) maxTarget = Math.max(maxTarget, p[2]);
    }
    zmax = Math.max(zmax, Math.ceil(maxTarget * 1.05 / 20) * 20);
  }
  if (!points.length) {
    ctx.clearRect(0, 0, W, H);
    document.getElementById("meta").textContent = "无可显示点：检查目标载荷或曲线范围";
    return;
  }
  document.getElementById("meta").textContent = `${points.length} 个点 · 三工况共用坐标 · 参考角 ${dataset.reference_mrad.toFixed(4)} mrad`;
  draw();
}
"""
html = html[:a] + js + html[b:]
note = '<strong>统一比较窗口：−1 至 +1.5 齿距（齿距 360°/29）。健康 0–119 相位为原始数据，其余由该齿距周期复制，并非新增仿真；裂纹和缺齿保留局部原始结果。三工况共用相位、载荷和刚度尺度及色标；自选载荷如超出基础刚度范围，三工况共同扩展刻度。</strong> '
assert '<p class="note">' in html
html = html.replace('<p class="note">', '<p class="note">' + note, 1)
(out / "时变啮合刚度_统一尺度.html").write_text(html, encoding="utf-8")
print("统一范围", data["bounds"], "点数", {k: len(v) for k, v in data["cases"].items()})
import re
note2 = "统一比较窗口为 −1 至 +1.5 齿距（齿距 = 360°/29 ≈ 12.414°）。健康的相位序号 0–119 来自原始数据，窗口其余部分由该单齿距周期复制，不是新增仿真；裂纹和单齿缺失保留局部原始结果。三工况共享相位、载荷和刚度坐标及色标；自选载荷若超出基础刚度量程，三工况共同扩展 Z 轴。原始载荷取实际反力矩，自选载荷仅在各曲线范围内插值，不外推。刚度采用共同健康接触参考角的等效割线定义；低载区可能受接触起点影响。此窗口不是全周期。"
html, n = re.subn(r'<p class="note">.*?</p>', lambda m: '<p class="note">' + note2 + '</p>', html, count=1, flags=re.S)
assert n == 1 and "颜色按当前工况的 Z 轴范围" in html
html = html.replace("颜色按当前工况的 Z 轴范围", "颜色按三工况共享的 Z 轴范围")
html = html.replace("时变啮合刚度 · 三维点阵", "时变啮合刚度 · 三维点阵（统一尺度）")
(out / "时变啮合刚度_统一尺度.html").write_text(html, encoding="utf-8")
