# -*- coding: utf-8 -*-
"""齿根贯穿直槽的纯几何函数（不依赖 Abaqus，可独立测试）。

大齿轮 15 号齿受拉侧（全局 -y 侧；齿中心为 pi 时位于 pi+theta_root）齿根开槽。
沿用经健康基准 ODB 主应力核验的受拉侧与 50% 齿根弦厚 / 45° 贯穿直槽定义。
"""
from __future__ import annotations
import math

DEFAULTS = {
    'tooth_idx': 15,
    'depth_fraction': 0.50,
    'angle_deg': 45.0,
    'width_mm': 0.20,
    'tip_radius_mm': 0.05,
    'side': 'ccw_left_flank',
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
    step = 2.0 * math.pi / Z
    inv_a = math.tan(math.radians(alpha_deg)) - math.radians(alpha_deg)
    psi_b = math.pi / (2.0 * Z) + inv_a
    r_start = max(rb, rf + 0.05)
    ak = math.acos(min(1.0, rb / r_start))
    th_start = psi_b - (math.tan(ak) - ak)
    th_root = min(th_start + 0.08 * step, 0.40 * step)
    root_thickness = 2.0 * rf * math.sin(th_root)
    length = float(cfg['depth_fraction']) * root_thickness
    half = float(cfg['width_mm']) / 2.0
    rad_tip = float(cfg['tip_radius_mm'])
    a0 = idx * step + float(angle_offset)
    angle = a0 + th_root
    radial = (math.cos(angle), math.sin(angle))
    inward = (-math.cos(math.radians(cfg['angle_deg'])),
              -math.sin(math.radians(cfg['angle_deg'])))
    axis = (math.cos(a0) * inward[0] - math.sin(a0) * inward[1],
            math.sin(a0) * inward[0] + math.cos(a0) * inward[1])
    normal = (-axis[1], axis[0])
    # 槽口几何基准位于齿根圆角处；向齿槽空隙外伸 0.25 mm 保证布尔裁切完全贯通，不留槽口小毛刺
    start = (radial[0] * rf, radial[1] * rf)
    mouth_overhang = 0.25
    mouth_start = (start[0] - axis[0] * mouth_overhang,
                   start[1] - axis[1] * mouth_overhang)
    tip_center = (start[0] + axis[0] * (length - rad_tip),
                  start[1] + axis[1] * (length - rad_tip))
    polygon = []
    for sign in (1, -1):
        polygon.append((mouth_start[0] + sign * normal[0] * half,
                        mouth_start[1] + sign * normal[1] * half))
    # phi 由 pi 降至 0（sin(phi) >= 0），沿 +axis 向外凸出形成光滑圆角尖端
    for k in range(13):
        phi = math.pi * (1.0 - k / 12.0)
        polygon.append((
            tip_center[0] + rad_tip * (normal[0] * math.cos(phi) + axis[0] * math.sin(phi)),
            tip_center[1] + rad_tip * (normal[1] * math.cos(phi) + axis[1] * math.sin(phi)),
        ))
    info = {
        'crack_tooth_idx': idx,
        'crack_gear': 'Gear_95',
        'side': cfg['side'],
        'depth_fraction': float(cfg['depth_fraction']),
        'root_thickness_chord_mm': root_thickness,
        'slot_axis_length_mm': length,
        'root_radius_mm': rf,
        'base_radius_mm': rb,
        'angle_deg_from_tooth_centerline': float(cfg['angle_deg']),
        'slot_width_mm': float(cfg['width_mm']),
        'slot_tip_radius_mm': rad_tip,
        'start_point_local': start,
        'tip_center_local': tip_center,
        'slot_polygon_local': polygon,
    }
    return {'polygon': polygon, 'info': info}


def draw_crack_slot(sketch, Z=95, angle_offset=0.0, config=None):
    """在 ConstrainedSketch 上绘制连通外界的开口槽闭环。"""
    geometry = crack_slot_geometry(Z=Z, angle_offset=angle_offset, config=config)
    points = geometry['polygon']
    for i, point in enumerate(points):
        sketch.Line(point1=point, point2=points[(i + 1) % len(points)])
    return geometry['info']
