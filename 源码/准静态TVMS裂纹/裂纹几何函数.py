# -*- coding: utf-8 -*-
"""齿根贯穿直槽的纯几何函数（不依赖 Abaqus，可独立测试）。

大齿轮 15 号齿受拉侧（全局 -y 侧；齿中心为 pi 时位于 pi+theta_root）齿根开槽。
健康基准P030两侧齿根主应力核验：+y为压应力，-y为拉应力。
默认 50% 齿根厚定义为：沿 45° 槽轴线的槽长 = 50% × 两齿根
圆弧端点间的弦厚；不是径向深度。2D 槽代表全齿宽贯穿 EDM 槽。
受拉侧由运动/载荷方向定义：小齿轮 +UR3 驱动，大齿轮 -UR3；
受拉侧以健康基准ODB主应力定侧，而非仅凭运动学推测：相位0全局-y
侧（局部齿中心角 +theta_root）为拉应力，+y侧为压应力。
"""
from __future__ import annotations
import math

DEFAULTS = {
    'tooth_idx': 15, 'depth_fraction': 0.50, 'angle_deg': 45.0,
    'width_mm': 0.20, 'tip_radius_mm': 0.05, 'side': 'ccw_left_flank',
}


def validate_config(config=None):
    cfg = dict(DEFAULTS)
    if config:
        unknown = set(config) - set(cfg)
        if unknown:
            raise ValueError('未知裂纹参数: %s' % sorted(unknown))
        cfg.update(config)
    if not 0 < float(cfg['depth_fraction']) < 1:
        raise ValueError('depth_fraction 必须位于 0 与 1 之间')
    if not 0 < float(cfg['angle_deg']) < 90:
        raise ValueError('angle_deg 必须位于 0 与 90 度之间')
    if not 0.04 <= float(cfg['width_mm']) <= 0.30:
        raise ValueError('width_mm 必须位于 0.04~0.30 mm')
    if not 0 < float(cfg['tip_radius_mm']) < float(cfg['width_mm']) / 2:
        raise ValueError('tip_radius_mm 必须为正且小于半槽宽')
    if cfg['side'] != 'ccw_left_flank':
        raise ValueError('本模型只允许健康应力核验的受拉侧 ccw_left_flank')
    return cfg


def crack_slot_geometry(Z=95, module_mm=1.5, alpha_deg=20.0,
                        angle_offset=0.0, config=None):
    """返回开口槽多边形、危险截面起点和几何追溯信息。"""
    cfg = validate_config(config)
    idx = int(cfg['tooth_idx'])
    if not 0 <= idx < Z:
        raise ValueError('裂纹齿编号越界')
    r = 0.5 * module_mm * Z
    rb = r * math.cos(math.radians(alpha_deg))
    rf = r - 1.25 * module_mm
    step = 2 * math.pi / Z
    inv_a = math.tan(math.radians(alpha_deg)) - math.radians(alpha_deg)
    psi_b = math.pi / (2 * Z) + inv_a
    r_start = max(rb, rf + 0.05)
    ak = math.acos(min(1.0, rb / r_start))
    th_start = psi_b - (math.tan(ak) - ak)
    th_root = min(th_start + 0.08 * step, 0.40 * step)
    # 两齿根圆弧端点间的齿根弦厚。
    root_thickness = 2 * rf * math.sin(th_root)
    length = float(cfg['depth_fraction']) * root_thickness
    half = float(cfg['width_mm']) / 2
    rad_tip = float(cfg['tip_radius_mm'])
    a0 = idx * step + float(angle_offset)
    # 30° 切线危险截面近似：齿根过渡段最大应力处，沿全局-y受拉侧。
    angle = a0 + th_root
    radial = (math.cos(angle), math.sin(angle))
    tangent = (-math.sin(angle), math.cos(angle))
    # 向齿根内侧并朝齿中心线偏转 45°；仅适用于全局-y受拉侧。
    inward = (-math.cos(math.radians(cfg['angle_deg'])),
              -math.sin(math.radians(cfg['angle_deg'])))
    # 槽轴在齿根局部坐标系内；angle_offset 只旋转整齿位置。
    axis = (math.cos(a0) * inward[0] + math.sin(a0) * inward[1],
            -math.sin(a0) * inward[0] + math.cos(a0) * inward[1])
    normal = (-axis[1], axis[0])
    # 起点伸出齿根圆 0.03 mm，确保切槽与外部边界连通而非封闭孔。
    start = (radial[0] * (rf + 0.03), radial[1] * (rf + 0.03))
    tip_center = (start[0] + axis[0] * (length - rad_tip),
                  start[1] + axis[1] * (length - rad_tip))
    polygon = []
    for sign, base in ((1, start), (-1, start)):
        polygon.append((base[0] + sign * normal[0] * half,
                        base[1] + sign * normal[1] * half))
    for k in range(9):
        phi = math.pi + (math.pi * k / 8.0)  # 从 +normal 一侧绕到另一侧
        polygon.append((tip_center[0] + rad_tip * (normal[0] * math.cos(phi) + axis[0] * math.sin(phi)),
                        tip_center[1] + rad_tip * (normal[1] * math.cos(phi) + axis[1] * math.sin(phi))))
    info = {
        'crack_tooth_idx': idx, 'crack_gear': 'Gear_95',
        'side': cfg['side'], 'side_definition': 'healthy_odb_verified_tension_global_minus_y_at_tooth_center_pi_local_plus_theta_root',
        'depth_fraction': float(cfg['depth_fraction']),
        'depth_definition': 'slot_axis_length_over_root_chord_thickness',
        'root_thickness_chord_mm': root_thickness,
        'slot_axis_length_mm': length,
        'root_radius_mm': rf, 'base_radius_mm': rb,
        'danger_section_start_deg_local': math.degrees(th_root),
        'angle_deg_from_tooth_centerline': float(cfg['angle_deg']),
        'slot_width_mm': float(cfg['width_mm']),
        'slot_tip_radius_mm': rad_tip,
        'through_width_2d': True, 'model_width_mm': 15.0,
        'slot_polygon_local': polygon,
        'start_point_local': start,
        'tip_center_local': tip_center,
    }
    return {'polygon': polygon, 'info': info}


def draw_crack_slot(sketch, Z=95, angle_offset=0.0, config=None):
    """在 ConstrainedSketch 已有齿廓上增加连通外界的开口槽闭环。"""
    geometry = crack_slot_geometry(Z=Z, angle_offset=angle_offset, config=config)
    points = geometry['polygon']
    for i, point in enumerate(points):
        sketch.Line(point1=point, point2=points[(i + 1) % len(points)])
    return geometry['info']
