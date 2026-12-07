# -*- coding: utf-8 -*-
"""缺齿相位零点与健康周期映射自测（不依赖 Abaqus）。"""
import math

Z1, Z2, MISSING = 29, 95, 15
PITCH1 = 360.0 / Z1


def gear_offsets_deg(phase_deg):
    phi = math.radians(phase_deg)
    offset1 = phi + math.pi / Z1
    offset2 = math.pi - MISSING * 2.0 * math.pi / Z2 - (Z1 / Z2) * phi
    return math.degrees(offset1), math.degrees(offset2)


def missing_center_deg(phase_deg):
    return (gear_offsets_deg(phase_deg)[1]
            + MISSING * 360.0 / Z2) % 360.0


assert abs(missing_center_deg(0.0) - 180.0) < 1e-10
assert abs(gear_offsets_deg(0.0)[0] - 180.0 / Z1) < 1e-10
assert abs((15.5 * PITCH1) - 192.41379310344828) < 1e-10
for phase, healthy_phase in ((-2.75 * PITCH1, 0.75 * PITCH1),
                             (2.75 * PITCH1, 0.25 * PITCH1)):
    mapped = (phase + 15.5 * PITCH1) % PITCH1
    assert abs(mapped - healthy_phase) < 1e-10
print('PASS missing slot center=180deg at local phase 0')
print('PASS full-cycle offset=15.5 pitch=192.41379310344828deg')
print('PASS local window boundaries map to healthy phases 0.75/0.25 pitch')
