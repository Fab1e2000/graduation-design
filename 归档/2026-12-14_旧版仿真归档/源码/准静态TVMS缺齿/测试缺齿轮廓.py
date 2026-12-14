# -*- coding: utf-8 -*-
"""不依赖 Abaqus 的缺齿轮廓拓扑自测。"""
import ast
import math
from pathlib import Path

SOURCE = Path(__file__).with_name('构建缺齿准静态齿轮几何.py')
tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
function = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef)
                and node.name == 'sketch_smooth_involute_gear')
module = ast.Module(body=[function], type_ignores=[])
namespace = {'math': math, 'MODULE_M': 1.5, 'ALPHA_DEG': 20.0,
             'N_FLANK': 20, 'COUNTERCLOCKWISE': 1}
exec(compile(module, str(SOURCE), 'exec'), namespace)


class Sketch:
    def __init__(self):
        self.splines = 0
        self.arcs = []

    def Spline(self, points):
        assert len(points) == 22
        self.splines += 1

    def ArcByCenterEnds(self, center, point1, point2, direction):
        assert center == (0.0, 0.0)
        r1 = math.hypot(*point1)
        r2 = math.hypot(*point2)
        assert abs(r1 - r2) < 1e-8
        self.arcs.append((point1, point2))


for missing in (-1, 15):
    sketch = Sketch()
    namespace['sketch_smooth_involute_gear'](sketch, 95, missing_tooth_idx=missing)
    expected_teeth = 95 - (missing >= 0)
    assert sketch.splines == 2 * expected_teeth
    assert len(sketch.arcs) == 2 * expected_teeth
    rf = 0.5 * 1.5 * 95 - 1.25 * 1.5
    assert all(abs(math.hypot(*arc[0]) - rf) < 1e-8
               and abs(math.hypot(*arc[1]) - rf) < 1e-8
               for arc in sketch.arcs[1::2])
    print('PASS missing=%s teeth=%d edges=%d' % (
        missing, expected_teeth, 4 * expected_teeth))
