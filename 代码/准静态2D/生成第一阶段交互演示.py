# -*- coding: utf-8 -*-
"""
生成第一阶段（29/95 2D 准静态高分辨率 0.05 mm 固定网格）交互式理解页面：
- 左侧：真实渐开线齿轮副实时啮合局部视图（健康 / 裂纹 / 缺齿切换，含啮合线与实时接触点）
- 右上：当前相位下的真实 Abaqus M-θ 曲线（含统一零点参考、脱啮空程高亮、10 N·m 割线）
- 右中：TVMS-θ 轮询曲线 + 实时数值（含名义零刚度虚线）
- 右下：STE-θ 轮询曲线 + 实时数值
- 底部：可拖动时间轴 + 播放/暂停/倍速 + 4 齿距严格无缝循环

用法：
  .venv/bin/python 代码/准静态2D/生成第一阶段交互演示.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
FORMAL_ROOT = PROJECT_ROOT / '数据' / '准静态2D_正式'
OUT_HTML = PROJECT_ROOT / '数据' / '成果' / '演示模型' / '第一阶段准静态啮合与TVMS_STE交互演示.html'

_crack_spec = importlib.util.spec_from_file_location('crack_geom_2d', SCRIPT_DIR / '裂纹几何函数.py')
_crack_mod = importlib.util.module_from_spec(_crack_spec)
_crack_spec.loader.exec_module(_crack_mod)

Z1, Z2 = 29, 95
MODULE_MM = 1.5
ALPHA_DEG = 20.0
PITCH_DEG = 360.0 / Z1
PTS_PER_PITCH = 120
STEP_DEG = PITCH_DEG / PTS_PER_PITCH
K_MIN = -240  # -2 齿距 (-24.828°)
K_MAX = 240   # +2 齿距 (+24.828°)，4 齿距整周期无缝循环


def signed_forward_torque(m_signed: np.ndarray) -> np.ndarray:
    sign = 1.0 if m_signed[-1] >= 0.0 else -1.0
    return np.maximum(0.0, sign * m_signed)


def parse_phase_index(job_name: str) -> int:
    m = re.search(r'_([MP])(\d+)$', job_name)
    if not m:
        raise ValueError(f'无法解析相位索引: {job_name}')
    val = int(m.group(2))
    return -val if m.group(1) == 'M' else val


def rdp_simplify(pts: list[tuple[float, float]], eps: float, x_scale: float, y_scale: float) -> list[tuple[float, float]]:
    if len(pts) <= 2:
        return pts
    x0, y0 = pts[0][0] / x_scale, pts[0][1] / y_scale
    x1, y1 = pts[-1][0] / x_scale, pts[-1][1] / y_scale
    dx, dy = x1 - x0, y1 - y0
    denom = math.hypot(dx, dy)
    max_d = -1.0
    idx = 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i][0] / x_scale, pts[i][1] / y_scale
        if denom < 1e-12:
            d = math.hypot(px - x0, py - y0)
        else:
            d = abs(dy * px - dx * py + x1 * y0 - y1 * x0) / denom
        if d > max_d:
            max_d = d
            idx = i
    if max_d > eps:
        left = rdp_simplify(pts[: idx + 1], eps, x_scale, y_scale)
        right = rdp_simplify(pts[idx:], eps, x_scale, y_scale)
        return left[:-1] + right
    return [pts[0], pts[-1]]


def compress_m_theta(th_rad: np.ndarray, m_nmm: np.ndarray, theta_10_mrad: float) -> tuple[list[float], list[float]]:
    """保留 M-θ 曲线关键折点与 10 N·m 精确点（截断至 M<=35 N·m 或全曲线），大幅压缩体积且保持视觉无损。"""
    th_mrad = th_rad * 1000.0
    m_nm = m_nmm / 1000.0
    order = np.argsort(th_mrad)
    th_mrad = th_mrad[order]
    m_nm = m_nm[order]

    # 裁剪至稍微超过显示上限 (32 N·m)，避免无用高位点占用体积
    cut_idx = np.where(m_nm > 32.0)[0]
    if len(cut_idx) > 0:
        end_i = min(len(th_mrad), int(cut_idx[0]) + 2)
        th_mrad = th_mrad[:end_i]
        m_nm = m_nm[:end_i]

    pts = [(float(x), float(y)) for x, y in zip(th_mrad, m_nm)]
    # 强制保留 10 N·m 交点附近，先分段再合并
    simp = rdp_simplify(pts, eps=0.0022, x_scale=0.90, y_scale=28.0)

    # 确保 (theta_10_mrad, 10.0) 在折线上，保证红点严格贴合曲线
    if np.isfinite(theta_10_mrad):
        simp.append((float(theta_10_mrad), 10.0))
        simp.sort(key=lambda p: (p[0], p[1]))

    xs = [round(p[0], 4) for p in simp]
    ys = [round(p[1], 2) for p in simp]
    return xs, ys


def load_case_pack(case: str, local_csv: str) -> dict:
    case_dir = FORMAL_ROOT / case
    df = pd.read_csv(case_dir / local_csv, encoding='utf-8-sig')
    df = df.sort_values('phase_idx').reset_index(drop=True)

    raw_dir = case_dir / '原始曲线'
    raw_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for sf in sorted(raw_dir.glob('*_summary.json')):
        s = json.loads(sf.read_text(encoding='utf-8-sig'))
        k = parse_phase_index(s['job_name'])
        cdf = pd.read_csv(raw_dir / s['curve_csv'], encoding='utf-8-sig')
        th = cdf['theta1_rad'].to_numpy(dtype=float)
        m_fwd = signed_forward_torque(cdf['reaction1_Nmm'].to_numpy(dtype=float))
        raw_map[k] = (th, m_fwd)

    records = {}
    for _, row in df.iterrows():
        k = int(row['phase_idx'])
        th, m_fwd = raw_map[k]
        th10_mrad = float(row['theta1_at_10Nm_rad']) * 1000.0
        cx, cy = compress_m_theta(th, m_fwd, th10_mrad)
        records[k] = {
            'km': round(float(row['km_eff_N_m']) / 1e6, 2),
            'kmn': round(float(row['km_nominal_N_m']) / 1e6, 2),
            'ste': round(float(row['ste_total_rad']) * 1000.0, 4),
            'gap': round(float(row['theta_gap_rad']) * 1000.0, 4),
            'on': round(float(row['theta_onset_rad']) * 1000.0, 4),
            't10': round(th10_mrad, 4),
            'dis': 1 if bool(row['nominal_disengaged']) else 0,
            'cx': cx,
            'cy': cy,
        }
    return records


def build_payload() -> dict:
    audit = json.loads((FORMAL_ROOT / '汇总审计报告.json').read_text(encoding='utf-8'))
    theta0_mrad = round(float(audit['zero_reference']['theta_zero_ref_mrad']), 5)

    healthy_rec = load_case_pack('healthy', 'TVMS_S1_健康_10Nm_0.05mm_局部.csv')
    crack_rec = load_case_pack('crack', 'TVMS_S1_裂纹_10Nm_0.05mm_局部.csv')
    missing_rec = load_case_pack('missing', 'TVMS_S1_缺齿_10Nm_0.05mm_局部.csv')

    # 存储紧凑数组：healthy 为 0..119（120 点周期表），crack/missing 为 -120..180（301 点局部表）
    # JS 端按 k ∈ [-240, 240] 查表：窗口内用故障实算数据，窗口外用 healthy[(k%120+120)%120]
    healthy_arr = [healthy_rec[k] for k in range(PTS_PER_PITCH)]
    crack_arr = [crack_rec[k] for k in range(-120, 181)]
    missing_arr = [missing_rec[k] for k in range(-120, 181)]

    # 直接从 裂纹几何函数.py 导出 15 号齿局部坐标（齿中心位于 angle=0）的真实 Abaqus 裂纹槽多边形
    a0_ref = 15 * 2.0 * math.pi / float(Z2)
    c_raw = _crack_mod.crack_slot_geometry(Z=Z2, module_mm=MODULE_MM, alpha_deg=ALPHA_DEG, angle_offset=-a0_ref)
    crack_poly_local = [[round(float(x), 5), round(float(y), 5)] for x, y in c_raw['polygon']]

    return {
        'z1': Z1,
        'z2': Z2,
        'm': MODULE_MM,
        'alphaDeg': ALPHA_DEG,
        'pitchDeg': round(PITCH_DEG, 6),
        'stepDeg': round(STEP_DEG, 6),
        'ptsPerPitch': PTS_PER_PITCH,
        'kMin': K_MIN,
        'kMax': K_MAX,
        'localMin': -120,
        'localMax': 180,
        'theta0': theta0_mrad,
        'crackPoly': crack_poly_local,
        'healthy': healthy_arr,
        'crack': crack_arr,
        'missing': missing_arr,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>第一阶段齿轮啮合 · M-θ / TVMS / STE</title>
<style>
  :root {
    --bg: #f5f7fb;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --blue: #2563eb;
    --red: #dc2626;
    --amber: #d97706;
    --green: #059669;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Helvetica Neue", "Microsoft YaHei", sans-serif;
    user-select: none;
    -webkit-user-select: none;
  }
  .app {
    display: grid;
    grid-template-rows: 1fr 56px;
    width: 100vw; height: 100vh;
  }
  .stage {
    display: grid;
    grid-template-columns: 44% 1fr;
    gap: 10px;
    padding: 10px 10px 0 10px;
    min-height: 0;
  }
  .card {
    position: relative;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    min-height: 0;
  }
  .right-col {
    display: grid;
    grid-template-rows: 1.06fr 1fr 1fr;
    gap: 10px;
    min-height: 0;
  }
  canvas {
    display: block;
    width: 100%;
    height: 100%;
  }

  /* 左侧齿轮视图的极简悬浮控件 */
  .seg-ctrl {
    position: absolute;
    top: 10px; left: 10px;
    display: inline-flex;
    background: rgba(241, 245, 249, 0.92);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 2px;
    gap: 2px;
    z-index: 5;
  }
  .seg-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 12.5px;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.14s ease;
  }
  .seg-btn:hover { color: var(--text); }
  .seg-btn.active {
    background: #ffffff;
    color: var(--text);
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
  }
  .seg-btn.active[data-case="crack"] { color: var(--red); }
  .seg-btn.active[data-case="missing"] { color: var(--blue); }

  .state-chip {
    position: absolute;
    top: 12px; right: 12px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
    font-size: 12px;
    font-weight: 600;
    color: var(--text);
    z-index: 5;
  }
  .state-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: var(--blue);
  }

  /* 右侧卡片顶部极简角标与大数值 */
  .plot-hud {
    position: absolute;
    top: 8px; left: 12px; right: 12px;
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    pointer-events: none;
    z-index: 4;
  }
  .plot-tag {
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.01em;
    color: var(--text);
  }
  .plot-val {
    display: flex;
    align-items: baseline;
    gap: 8px;
    font-variant-numeric: tabular-nums;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  .val-main {
    font-size: 20px;
    font-weight: 750;
    color: var(--blue);
  }
  .val-unit {
    font-size: 11.5px;
    font-weight: 600;
    color: var(--muted);
    margin-left: 4px;
  }
  .val-sub {
    font-size: 12px;
    font-weight: 600;
    color: var(--amber);
  }
  .scrubbable { cursor: ew-resize; }

  /* 底部极简时间轴 */
  .timeline-bar {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 0 14px;
    background: var(--card);
    border-top: 1px solid var(--border);
    margin-top: 10px;
  }
  .play-btn {
    width: 34px; height: 34px;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: #ffffff;
    color: var(--text);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    flex-shrink: 0;
    transition: background 0.12s;
  }
  .play-btn:hover { background: #f1f5f9; }
  .speed-group {
    display: inline-flex;
    background: #f1f5f9;
    border-radius: 7px;
    padding: 2px;
    gap: 2px;
    flex-shrink: 0;
  }
  .spd-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 11.5px;
    font-weight: 600;
    padding: 4px 8px;
    border-radius: 5px;
    cursor: pointer;
    font-variant-numeric: tabular-nums;
  }
  .spd-btn.active {
    background: #ffffff;
    color: var(--text);
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
  }
  .slider-wrap {
    position: relative;
    flex: 1;
    height: 30px;
    display: flex;
    align-items: center;
  }
  .slider-track-bg {
    position: absolute;
    left: 0; right: 0;
    height: 6px;
    border-radius: 999px;
    background: #e2e8f0;
    overflow: hidden;
    pointer-events: none;
  }
  .slider-fault-band {
    position: absolute;
    top: 0; bottom: 0;
    background: rgba(245, 158, 11, 0.35);
    pointer-events: none;
  }
  .slider-fill {
    position: absolute;
    left: 0; top: 0; bottom: 0;
    background: var(--blue);
    opacity: 0.25;
    pointer-events: none;
  }
  input[type="range"].phase-slider {
    position: relative;
    width: 100%;
    height: 28px;
    background: transparent;
    -webkit-appearance: none;
    appearance: none;
    cursor: pointer;
    z-index: 2;
  }
  input[type="range"].phase-slider::-webkit-slider-thumb {
    -webkit-appearance: none;
    width: 16px; height: 16px;
    border-radius: 50%;
    background: var(--blue);
    border: 2.5px solid #ffffff;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.28);
  }
  input[type="range"].phase-slider::-moz-range-thumb {
    width: 16px; height: 16px;
    border-radius: 50%;
    background: var(--blue);
    border: 2.5px solid #ffffff;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.28);
  }
  .phase-readout {
    min-width: 96px;
    text-align: right;
    font-size: 13px;
    font-weight: 700;
    color: var(--text);
    font-variant-numeric: tabular-nums;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    flex-shrink: 0;
  }
</style>
</head>
<body>
<div class="app">
  <div class="stage">
    <!-- 左侧：实时啮合局部视图 -->
    <div class="card">
      <div class="seg-ctrl" id="caseCtrl">
        <button class="seg-btn" data-case="healthy">健康</button>
        <button class="seg-btn" data-case="crack">裂纹</button>
        <button class="seg-btn active" data-case="missing">缺齿</button>
      </div>
      <div class="state-chip">
        <span class="state-dot" id="stateDot"></span>
        <span id="stateText">双齿啮合</span>
      </div>
      <canvas id="gearCanvas"></canvas>
    </div>

    <!-- 右侧：M-θ / TVMS / STE 三联动卡片 -->
    <div class="right-col">
      <div class="card">
        <div class="plot-hud">
          <span class="plot-tag">M - θ</span>
          <div class="plot-val">
            <span class="val-sub" id="gapReadout"></span>
          </div>
        </div>
        <canvas id="mthetaCanvas"></canvas>
      </div>

      <div class="card scrubbable" id="tvmsCard">
        <div class="plot-hud">
          <span class="plot-tag">TVMS</span>
          <div class="plot-val">
            <span class="val-sub" id="tvmsSub"></span>
            <span><span class="val-main" id="tvmsVal">184.2</span><span class="val-unit">MN/m</span></span>
          </div>
        </div>
        <canvas id="tvmsCanvas"></canvas>
      </div>

      <div class="card scrubbable" id="steCard">
        <div class="plot-hud">
          <span class="plot-tag">STE</span>
          <div class="plot-val">
            <span><span class="val-main" id="steVal">0.134</span><span class="val-unit">mrad</span></span>
          </div>
        </div>
        <canvas id="steCanvas"></canvas>
      </div>
    </div>
  </div>

  <!-- 底部时间轴 -->
  <div class="timeline-bar">
    <button class="play-btn" id="playBtn" title="播放 / 暂停 (空格)">
      <svg id="iconPause" width="14" height="14" viewBox="0 0 14 14" fill="currentColor">
        <rect x="2.5" y="2" width="3.2" height="10" rx="1"/>
        <rect x="8.3" y="2" width="3.2" height="10" rx="1"/>
      </svg>
      <svg id="iconPlay" width="14" height="14" viewBox="0 0 14 14" fill="currentColor" style="display:none">
        <path d="M3.2 2.2a.8.8 0 0 1 1.22-.68l7.4 4.8a.8.8 0 0 1 0 1.36l-7.4 4.8a.8.8 0 0 1-1.22-.68V2.2z"/>
      </svg>
    </button>

    <div class="speed-group" id="speedCtrl">
      <button class="spd-btn" data-spd="0.25">0.25×</button>
      <button class="spd-btn active" data-spd="0.5">0.5×</button>
      <button class="spd-btn" data-spd="1">1×</button>
      <button class="spd-btn" data-spd="2">2×</button>
    </div>

    <div class="slider-wrap">
      <div class="slider-track-bg">
        <div class="slider-fault-band" id="faultBand"></div>
        <div class="slider-fill" id="sliderFill"></div>
      </div>
      <input class="phase-slider" id="phaseSlider" type="range" min="-240" max="240" step="0.25" value="-120" />
    </div>

    <div class="phase-readout" id="phaseReadout">φ = -12.41°</div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;

// ============================================================
// 齿轮副精确渐开线几何（与 Abaqus 构建脚本 100% 同源）
// ============================================================
const Z1 = DATA.z1, Z2 = DATA.z2, MOD = DATA.m;
const ALPHA = DATA.alphaDeg * Math.PI / 180;
const R1 = 0.5 * MOD * Z1, R2 = 0.5 * MOD * Z2;
const RB1 = R1 * Math.cos(ALPHA), RB2 = R2 * Math.cos(ALPHA);
const RA1 = R1 + MOD, RA2 = R2 + MOD;
const RF1 = R1 - 1.25 * MOD, RF2 = R2 - 1.25 * MOD;
const CENTER_DIST = R1 + R2; // 93.0 mm
const BASE_OFF1 = Math.PI / Z1;
const BASE_OFF2 = Math.PI - 15 * 2 * Math.PI / Z2;

// 理论啮合线范围（以节圆切点 P=(R1, 0) 为 s=0，沿啮合线向右上为正）
const S_MIN = -(Math.sqrt(RA2 * RA2 - RB2 * RB2) - R2 * Math.sin(ALPHA)); // -4.0889 mm
const S_MAX =  (Math.sqrt(RA1 * RA1 - RB1 * RB1) - R1 * Math.sin(ALPHA)); // +3.6443 mm
const LOA_UX = Math.sin(ALPHA);
const LOA_UY = Math.cos(ALPHA);

function buildSingleToothPoly(Z, nFlank = 22) {
  const r = 0.5 * MOD * Z;
  const rb = r * Math.cos(ALPHA);
  const ra = r + MOD;
  const rf = r - 1.25 * MOD;
  const step = 2 * Math.PI / Z;
  const invA = Math.tan(ALPHA) - ALPHA;
  const psiB = Math.PI / (2 * Z) + invA;
  const invTheta = (rk) => {
    const ak = Math.acos(Math.min(1, rb / rk));
    return psiB - (Math.tan(ak) - ak);
  };
  const rStart = Math.max(rb, rf + 0.05);
  const thStart = invTheta(rStart);
  const thRoot = Math.min(thStart + 0.08 * step, 0.40 * step);

  const pts = [];
  pts.push([rf * Math.cos(-thRoot), rf * Math.sin(-thRoot)]);
  for (let i = 0; i <= nFlank; i++) {
    const rk = rStart + (ra - rStart) * i / nFlank;
    const th = -invTheta(rk);
    pts.push([rk * Math.cos(th), rk * Math.sin(th)]);
  }
  // 齿顶圆弧
  const tipTh = invTheta(ra);
  for (let i = 1; i <= 5; i++) {
    const th = -tipTh + (2 * tipTh) * i / 6;
    pts.push([ra * Math.cos(th), ra * Math.sin(th)]);
  }
  for (let i = nFlank; i >= 0; i--) {
    const rk = rStart + (ra - rStart) * i / nFlank;
    const th = invTheta(rk);
    pts.push([rk * Math.cos(th), rk * Math.sin(th)]);
  }
  pts.push([rf * Math.cos(thRoot), rf * Math.sin(thRoot)]);
  return { pts, rf, ra, r, step, thRoot };
}

const TOOTH1 = buildSingleToothPoly(Z1, 20);
const TOOTH2 = buildSingleToothPoly(Z2, 20);

// 15 号齿根裂纹：直接采用 Abaqus 建模脚本 (裂纹几何函数.py) 导出的精确多边形顶点（齿中心位于 angle = 0）
const CRACK_POLY_ABAQUS = DATA.crackPoly;

// ============================================================
// 数据查表与连续插值
// ============================================================
const K_MIN = DATA.kMin, K_MAX = DATA.kMax;
const K_SPAN = K_MAX - K_MIN; // 480 (整 4 齿距)
const THETA0 = DATA.theta0;

function getRawPoint(caseName, kInt) {
  const k = Math.round(kInt);
  if (caseName !== 'healthy' && k >= DATA.localMin && k <= DATA.localMax) {
    return DATA[caseName][k - DATA.localMin];
  }
  const idx = ((k % DATA.ptsPerPitch) + DATA.ptsPerPitch) % DATA.ptsPerPitch;
  return DATA.healthy[idx];
}

// 预构建全 4 齿距序列（481 点，k=-240..240），用于高速绘制背景曲线
const SERIES = {};
for (const c of ['healthy', 'crack', 'missing']) {
  const arr = [];
  for (let k = K_MIN; k <= K_MAX; k++) {
    const p = getRawPoint(c, k);
    arr.push({ k, deg: k * DATA.stepDeg, km: p.km, kmn: p.kmn, ste: p.ste, dis: p.dis });
  }
  SERIES[c] = arr;
}

function evalCurveAt(cx, cy, x) {
  if (x <= cx[0]) return cy[0];
  if (x >= cx[cx.length - 1]) return cy[cy.length - 1];
  let lo = 0, hi = cx.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (cx[mid] <= x) lo = mid; else hi = mid;
  }
  const dx = cx[hi] - cx[lo];
  const t = dx > 1e-12 ? (x - cx[lo]) / dx : 0;
  return cy[lo] + t * (cy[hi] - cy[lo]);
}

function sampleState(caseName, kFloat) {
  const kc = Math.max(K_MIN, Math.min(K_MAX, kFloat));
  const k0 = Math.floor(kc);
  const k1 = Math.min(K_MAX, k0 + 1);
  const frac = kc - k0;
  const p0 = getRawPoint(caseName, k0);
  const p1 = getRawPoint(caseName, k1);

  // 合并两端点 x 网格做 M-θ 曲线的平滑插值
  let cx, cy;
  if (frac < 1e-4 || k0 === k1) {
    cx = p0.cx; cy = p0.cy;
  } else if (frac > 1 - 1e-4) {
    cx = p1.cx; cy = p1.cy;
  } else {
    const mergedX = Array.from(new Set([...p0.cx, ...p1.cx])).sort((a, b) => a - b);
    cx = mergedX;
    cy = mergedX.map(x => (1 - frac) * evalCurveAt(p0.cx, p0.cy, x) + frac * evalCurveAt(p1.cx, p1.cy, x));
  }

  return {
    k: kc,
    deg: kc * DATA.stepDeg,
    km: p0.km + frac * (p1.km - p0.km),
    kmn: (p0.dis && p1.dis) ? 0 : (p0.kmn + frac * (p1.kmn - p0.kmn)),
    ste: p0.ste + frac * (p1.ste - p0.ste),
    gap: p0.gap + frac * (p1.gap - p0.gap),
    on: p0.on + frac * (p1.on - p0.on),
    t10: p0.t10 + frac * (p1.t10 - p0.t10),
    dis: (frac < 0.5 ? p0.dis : p1.dis) === 1,
    cx, cy,
  };
}

// ============================================================
// 状态与交互（支持可选 URL 参数 ?case=missing&k=24&pause=1）
// ============================================================
const URL_PARAMS = new URLSearchParams(window.location.search);
let currentCase = ['healthy', 'crack', 'missing'].includes(URL_PARAMS.get('case'))
  ? URL_PARAMS.get('case') : 'missing';
let currentK = URL_PARAMS.has('k') && !Number.isNaN(parseFloat(URL_PARAMS.get('k')))
  ? Math.max(K_MIN, Math.min(K_MAX, parseFloat(URL_PARAMS.get('k')))) : -120.0;
let isPlaying = URL_PARAMS.get('pause') !== '1';
let speedMul = 0.5;
let lastTs = 0;

const CASE_COLOR = {
  healthy: '#334155',
  crack: '#dc2626',
  missing: '#2563eb',
};

const gearCanvas = document.getElementById('gearCanvas');
const mthetaCanvas = document.getElementById('mthetaCanvas');
const tvmsCanvas = document.getElementById('tvmsCanvas');
const steCanvas = document.getElementById('steCanvas');

const slider = document.getElementById('phaseSlider');
const sliderFill = document.getElementById('sliderFill');
const faultBand = document.getElementById('faultBand');
const phaseReadout = document.getElementById('phaseReadout');
const tvmsValEl = document.getElementById('tvmsVal');
const tvmsSubEl = document.getElementById('tvmsSub');
const steValEl = document.getElementById('steVal');
const gapReadoutEl = document.getElementById('gapReadout');
const stateDotEl = document.getElementById('stateDot');
const stateTextEl = document.getElementById('stateText');
const iconPlay = document.getElementById('iconPlay');
const iconPause = document.getElementById('iconPause');

function syncCanvasSize(cv) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = cv.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (cv.width !== w || cv.height !== h) {
    cv.width = w; cv.height = h;
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height };
}

function updateFaultBandUI() {
  if (currentCase === 'healthy') {
    faultBand.style.display = 'none';
    return;
  }
  faultBand.style.display = 'block';
  // 缺齿脱啮区约 +0.90°~+4.05° (k≈9~39)；裂纹单齿主受载区约 -4°~+9°
  const kA = currentCase === 'missing' ? 8.7 : -38;
  const kB = currentCase === 'missing' ? 39.2 : 85;
  const pA = ((kA - K_MIN) / K_SPAN) * 100;
  const pB = ((kB - K_MIN) / K_SPAN) * 100;
  faultBand.style.left = pA + '%';
  faultBand.style.width = (pB - pA) + '%';
  faultBand.style.background = currentCase === 'missing'
    ? 'rgba(245, 158, 11, 0.42)'
    : 'rgba(220, 38, 38, 0.24)';
}

// ============================================================
// 绘制 1：左侧齿轮实时啮合局部视图
// ============================================================
function drawGearView(st) {
  const { ctx, w, h } = syncCanvasSize(gearCanvas);
  ctx.clearRect(0, 0, w, h);

  // 物理视窗：以节圆接触点 P=(21.75, 0) 为中心，严格 1:1 等比例
  // 限制纵向可视范围 <= ±7.6 mm，确保 ±2 齿距循环折返时 15 号齿已完全移出画幅（绝对无缝）
  const cxPhys = R1;
  const cyPhys = 0.0;
  const scale = Math.max(w / 14.0, h / 15.2);
  const toX = (x) => w * 0.5 + (x - cxPhys) * scale;
  const toY = (y) => h * 0.5 - (y - cyPhys) * scale;

  const phaseRad = st.deg * Math.PI / 180;
  const rot1 = phaseRad;
  const rot2 = -(Z1 / Z2) * phaseRad;

  // 淡网格与节圆参考弧
  ctx.save();
  ctx.strokeStyle = '#eef2f6';
  ctx.lineWidth = 1;
  const gridStep = 2.0;
  const xMinPhys = cxPhys - (w * 0.5) / scale;
  const xMaxPhys = cxPhys + (w * 0.5) / scale;
  const yMinPhys = cyPhys - (h * 0.5) / scale;
  const yMaxPhys = cyPhys + (h * 0.5) / scale;
  for (let gx = Math.ceil(xMinPhys / gridStep) * gridStep; gx <= xMaxPhys; gx += gridStep) {
    ctx.beginPath(); ctx.moveTo(toX(gx), 0); ctx.lineTo(toX(gx), h); ctx.stroke();
  }
  for (let gy = Math.ceil(yMinPhys / gridStep) * gridStep; gy <= yMaxPhys; gy += gridStep) {
    ctx.beginPath(); ctx.moveTo(0, toY(gy)); ctx.lineTo(w, toY(gy)); ctx.stroke();
  }
  // 两轮节圆虚线
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = 'rgba(100, 116, 139, 0.25)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(toX(0), toY(0), R1 * scale, -0.55, 0.55);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(toX(CENTER_DIST), toY(0), R2 * scale, Math.PI - 0.22, Math.PI + 0.22);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.restore();

  // 绘制单个齿轮（连续闭环齿廓 + 齿根圆弧，零接缝线）
  function drawGearSector(centerX, Z, toothGeom, baseOff, rot, fillColor, strokeColor, isGear2) {
    const step = toothGeom.step;
    const rf = toothGeom.rf;
    const targetAng = isGear2 ? Math.PI : 0;
    const halfSpan = isGear2 ? 0.20 : 0.60;

    // 收集视窗附近所有齿，按角度升序排列
    const visibleTeeth = [];
    for (let i = 0; i < Z; i++) {
      let rawAng = i * step + baseOff + rot;
      let dAng = ((rawAng - targetAng + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
      if (Math.abs(dAng) <= halfSpan) {
        visibleTeeth.push({ i, ang: targetAng + dAng, dAng });
      }
    }
    visibleTeeth.sort((a, b) => a.ang - b.ang);
    if (visibleTeeth.length === 0) return;

    const rInner = Math.max(4.0, rf - (isGear2 ? 18.0 : 14.0));
    const startAng = visibleTeeth[0].ang - step * 0.5;
    const endAng = visibleTeeth[visibleTeeth.length - 1].ang + step * 0.5;

    const gearPath = new Path2D();
    gearPath.moveTo(toX(centerX + rf * Math.cos(startAng)), toY(rf * Math.sin(startAng)));

    let curArcAng = startAng;
    let missing15Info = null;
    let crack15Info = null;

    for (const t of visibleTeeth) {
      const isMissing15 = isGear2 && currentCase === 'missing' && t.i === 15;
      const isCrack15 = isGear2 && currentCase === 'crack' && t.i === 15;
      if (isMissing15) {
        missing15Info = t;
        continue; // 跳过缺齿，沿齿根圆弧直接跨越
      }
      if (isCrack15) crack15Info = t;

      const rootStart = t.ang - toothGeom.thRoot;
      if (rootStart > curArcAng) {
        const nArc = Math.max(2, Math.ceil((rootStart - curArcAng) / 0.02));
        for (let k = 1; k <= nArc; k++) {
          const a = curArcAng + (rootStart - curArcAng) * k / nArc;
          gearPath.lineTo(toX(centerX + rf * Math.cos(a)), toY(rf * Math.sin(a)));
        }
      }
      const ca = Math.cos(t.ang), sa = Math.sin(t.ang);
      for (let j = 0; j < toothGeom.pts.length; j++) {
        const lx = toothGeom.pts[j][0], ly = toothGeom.pts[j][1];
        gearPath.lineTo(toX(centerX + lx * ca - ly * sa), toY(lx * sa + ly * ca));
      }
      curArcAng = t.ang + toothGeom.thRoot;
    }

    // 补足末尾齿根圆弧并绕轮体内部闭合
    if (endAng > curArcAng) {
      const nArc = Math.max(2, Math.ceil((endAng - curArcAng) / 0.02));
      for (let k = 1; k <= nArc; k++) {
        const a = curArcAng + (endAng - curArcAng) * k / nArc;
        gearPath.lineTo(toX(centerX + rf * Math.cos(a)), toY(rf * Math.sin(a)));
      }
    }
    const nBack = 16;
    for (let k = 0; k <= nBack; k++) {
      const a = endAng + (startAng - endAng) * k / nBack;
      gearPath.lineTo(toX(centerX + rInner * Math.cos(a)), toY(rInner * Math.sin(a)));
    }
    gearPath.closePath();

    ctx.save();
    ctx.fillStyle = fillColor;
    ctx.fill(gearPath);
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 1.5;
    ctx.lineJoin = 'round';
    ctx.stroke(gearPath);

    // 缺失 15 号齿：仅在空缺处画淡琥珀虚线轮廓
    if (missing15Info) {
      const ca = Math.cos(missing15Info.ang), sa = Math.sin(missing15Info.ang);
      ctx.save();
      ctx.beginPath();
      for (let j = 0; j < toothGeom.pts.length; j++) {
        const lx = toothGeom.pts[j][0], ly = toothGeom.pts[j][1];
        const sx = toX(centerX + lx * ca - ly * sa), sy = toY(lx * sa + ly * ca);
        if (j === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      }
      ctx.closePath();
      ctx.fillStyle = 'rgba(245, 158, 11, 0.09)';
      ctx.fill();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = 'rgba(217, 119, 6, 0.72)';
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.restore();
    }

    // 裂纹 15 号齿：1:1 复刻 Abaqus part.Cut 布尔裁切后的真实裂纹轮廓（前宽 0.20 mm -> 尖端 0.10 mm 及原样尖端圆弧）
    if (crack15Info) {
      const ca = Math.cos(crack15Info.ang), sa = Math.sin(crack15Info.ang);
      const crackPath = new Path2D();
      for (let j = 0; j < CRACK_POLY_ABAQUS.length; j++) {
        const lx = CRACK_POLY_ABAQUS[j][0], ly = CRACK_POLY_ABAQUS[j][1];
        const sx = toX(centerX + lx * ca - ly * sa), sy = toY(lx * sa + ly * ca);
        if (j === 0) crackPath.moveTo(sx, sy); else crackPath.lineTo(sx, sy);
      }
      crackPath.closePath();

      // 1) 白底裁切（模拟 Abaqus 布尔挖槽并清除槽口处齿轮原描边）
      ctx.save();
      ctx.fillStyle = '#ffffff';
      ctx.fill(crackPath);
      ctx.restore();

      // 2) 严格裁剪在齿轮实体内部，用与齿面一致的细线勾勒切槽真实内表面
      ctx.save();
      ctx.clip(gearPath);
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 1.5;
      ctx.lineJoin = 'round';
      ctx.stroke(crackPath);
      ctx.restore();
    }

    // 大齿轮齿号标注（简洁）
    if (isGear2) {
      for (const t of visibleTeeth) {
        if (Math.abs(t.dAng) >= 0.14) continue;
        const rLbl = rf - 0.9;
        const sx = toX(centerX + rLbl * Math.cos(t.ang));
        const sy = toY(rLbl * Math.sin(t.ang));
        if (sy > 26 && sy < h - 18) {
          ctx.save();
          ctx.font = (t.i === 15 ? '700 ' : '600 ') + '11.5px ui-monospace, SFMono-Regular, Menlo, monospace';
          ctx.textAlign = 'left';
          ctx.textBaseline = 'middle';
          ctx.fillStyle = (t.i === 15 && currentCase !== 'healthy')
            ? (currentCase === 'missing' ? '#d97706' : '#dc2626')
            : '#64748b';
          const tag = (t.i === 15 && currentCase === 'missing') ? '#15 (缺)' : ('#' + t.i);
          ctx.fillText(tag, sx + 4, sy);
          ctx.restore();
        }
      }
    }
    ctx.restore();
  }

  drawGearSector(0, Z1, TOOTH1, BASE_OFF1, rot1, '#dbeafe', '#1d4ed8', false);
  drawGearSector(CENTER_DIST, Z2, TOOTH2, BASE_OFF2, rot2, '#f1f5f9', '#334155', true);

  // 计算当前啮合线上的所有有效接触点
  const activeContacts = [];
  for (let i = 10; i <= 20; i++) {
    if (currentCase === 'missing' && i === 15) continue;
    const phasePitchRad = (i - 15 + 0.25) * (2 * Math.PI / Z1);
    const s = RB1 * (phaseRad - phasePitchRad);
    if (s >= S_MIN - 0.02 && s <= S_MAX + 0.02) {
      activeContacts.push({
        tooth: i,
        s,
        x: R1 + s * LOA_UX,
        y: s * LOA_UY,
      });
    }
  }

  // 绘制理论啮合线 B1 -> B2
  const b1x = toX(R1 + S_MIN * LOA_UX), b1y = toY(S_MIN * LOA_UY);
  const b2x = toX(R1 + S_MAX * LOA_UX), b2y = toY(S_MAX * LOA_UY);
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = activeContacts.length === 0 ? '#d97706' : 'rgba(37, 99, 235, 0.55)';
  ctx.lineWidth = activeContacts.length === 0 ? 2.0 : 1.5;
  ctx.beginPath();
  ctx.moveTo(b1x, b1y);
  ctx.lineTo(b2x, b2y);
  ctx.stroke();
  ctx.setLineDash([]);

  // 绘制实时接触点发光圆点
  for (const c of activeContacts) {
    const px = toX(c.x), py = toY(c.y);
    const col = (c.tooth === 15 && currentCase === 'crack') ? '#dc2626' : '#2563eb';
    ctx.beginPath();
    ctx.arc(px, py, 9, 0, Math.PI * 2);
    ctx.fillStyle = (c.tooth === 15 && currentCase === 'crack')
      ? 'rgba(220, 38, 38, 0.18)' : 'rgba(37, 99, 235, 0.18)';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(px, py, 4.2, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  }
  ctx.restore();

  // 更新右上角极简啮合状态标签
  if (activeContacts.length === 0) {
    stateDotEl.style.background = '#d97706';
    stateTextEl.textContent = '脱啮空程';
  } else if (activeContacts.length === 1) {
    const isCrackActive = currentCase === 'crack' && activeContacts[0].tooth === 15;
    stateDotEl.style.background = isCrackActive ? '#dc2626' : '#0891b2';
    stateTextEl.textContent = isCrackActive ? '单齿啮合 · #15裂纹' : '单齿啮合';
  } else {
    stateDotEl.style.background = '#2563eb';
    stateTextEl.textContent = '双齿啮合';
  }
}

// ============================================================
// 绘制 2：右上 M-θ 实时曲线
// ============================================================
function drawMTheta(st) {
  const { ctx, w, h } = syncCanvasSize(mthetaCanvas);
  ctx.clearRect(0, 0, w, h);

  const pad = { l: 44, r: 16, t: 30, b: 26 };
  const pw = Math.max(10, w - pad.l - pad.r);
  const ph = Math.max(10, h - pad.t - pad.b);

  const xMin = 0.0, xMax = 0.90; // mrad
  const yMin = 0.0, yMax = 26.0; // N·m
  const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
  const sy = (y) => pad.t + (1 - (y - yMin) / (yMax - yMin)) * ph;

  // 网格与坐标轴
  ctx.save();
  ctx.strokeStyle = '#f1f5f9';
  ctx.lineWidth = 1;
  for (const yv of [0, 5, 10, 15, 20, 25]) {
    const py = sy(yv);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
  }
  for (const xv of [0, 0.2, 0.4, 0.6, 0.8]) {
    const px = sx(xv);
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
  }

  // 坐标刻度文字
  ctx.fillStyle = '#94a3b8';
  ctx.font = '10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (const yv of [0, 10, 20]) {
    ctx.fillText(yv.toString(), pad.l - 6, sy(yv));
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (const xv of [0, 0.2, 0.4, 0.6, 0.8]) {
    ctx.fillText(xv.toFixed(1), sx(xv), pad.t + ph + 5);
  }
  ctx.textAlign = 'right';
  ctx.fillText('θ (mrad)', pad.l + pw, pad.t + ph + 5);
  ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
  ctx.fillText('N·m', pad.l - 6, pad.t + 6);

  // 外框底线与左线
  ctx.strokeStyle = '#cbd5e1';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, pad.t + ph);
  ctx.lineTo(pad.l + pw, pad.t + ph);
  ctx.stroke();

  // 10 N·m 额定负载水平虚线 & 统一零点 θ0 竖直虚线
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = 'rgba(100, 116, 139, 0.45)';
  ctx.beginPath(); ctx.moveTo(pad.l, sy(10)); ctx.lineTo(pad.l + pw, sy(10)); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(sx(THETA0), pad.t); ctx.lineTo(sx(THETA0), pad.t + ph); ctx.stroke();
  ctx.setLineDash([]);

  // 脱啮空程高亮条（θ0 -> θ_onset）
  if (st.dis && st.gap > 0.015) {
    const xA = sx(THETA0), xB = sx(Math.min(xMax, st.on));
    ctx.fillStyle = 'rgba(245, 158, 11, 0.16)';
    ctx.fillRect(xA, pad.t, xB - xA, ph);
    ctx.strokeStyle = '#d97706';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(xA, sy(0) - 1);
    ctx.lineTo(xB, sy(0) - 1);
    ctx.stroke();
    gapReadoutEl.textContent = `空程 ${st.gap.toFixed(3)} mrad`;
  } else {
    gapReadoutEl.textContent = '';
  }

  // 裁剪绘图区
  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.l, pad.t, pw, ph);
  ctx.clip();

  // 10 N·m 等效割线 (θ0, 0) -> (θ_10Nm, 10)
  const col = CASE_COLOR[currentCase];
  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = 'rgba(100, 116, 139, 0.55)';
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.moveTo(sx(THETA0), sy(0));
  ctx.lineTo(sx(st.t10), sy(10));
  ctx.stroke();
  ctx.setLineDash([]);

  // 真实 Abaqus M-θ 曲线
  ctx.strokeStyle = col;
  ctx.lineWidth = 2.2;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 0; i < st.cx.length; i++) {
    const px = sx(st.cx[i]), py = sy(st.cy[i]);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.restore();

  // 10 N·m 额定工作点（实心圆点 + STE 水平跨度指示）
  const p10x = sx(st.t10), p10y = sy(10);
  const xZero = sx(THETA0);
  ctx.strokeStyle = col;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(xZero, p10y);
  ctx.lineTo(p10x, p10y);
  ctx.stroke();

  if (p10x - xZero > 28) {
    ctx.fillStyle = col;
    ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText('STE', (xZero + p10x) * 0.5, p10y - 4);
  }

  ctx.beginPath();
  ctx.arc(p10x, p10y, 5, 0, Math.PI * 2);
  ctx.fillStyle = col;
  ctx.fill();
  ctx.lineWidth = 1.8;
  ctx.strokeStyle = '#ffffff';
  ctx.stroke();

  ctx.restore();
}

// ============================================================
// 绘制 3 & 4：TVMS-θ 和 STE-θ 轮询图（同参考视频风格）
// ============================================================
const PLOT_BOUNDS = { tvms: null, ste: null };

function drawSweepPlot(canvas, key, st, opts) {
  const { ctx, w, h } = syncCanvasSize(canvas);
  ctx.clearRect(0, 0, w, h);

  const pad = { l: 44, r: 16, t: 32, b: 22 };
  const pw = Math.max(10, w - pad.l - pad.r);
  const ph = Math.max(10, h - pad.t - pad.b);
  PLOT_BOUNDS[key] = { l: pad.l, pw };

  const xMin = K_MIN * DATA.stepDeg;
  const xMax = K_MAX * DATA.stepDeg;
  const { yMin, yMax, ticks, field, showNominalZero } = opts;

  const sx = (deg) => pad.l + ((deg - xMin) / (xMax - xMin)) * pw;
  const sy = (v) => pad.t + (1 - (v - yMin) / (yMax - yMin)) * ph;

  ctx.save();

  // 水平网格线
  ctx.strokeStyle = '#f1f5f9';
  ctx.lineWidth = 1;
  for (const tv of ticks) {
    const py = sy(tv);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
  }
  // 0° 淡参考线
  ctx.setLineDash([3, 4]);
  ctx.strokeStyle = '#e2e8f0';
  ctx.beginPath(); ctx.moveTo(sx(0), pad.t); ctx.lineTo(sx(0), pad.t + ph); ctx.stroke();
  ctx.setLineDash([]);

  // 缺齿脱啮浅底带
  if (currentCase === 'missing') {
    const xA = sx(0.90), xB = sx(4.05);
    ctx.fillStyle = 'rgba(245, 158, 11, 0.10)';
    ctx.fillRect(xA, pad.t, xB - xA, ph);
  }

  // Y 轴刻度与 X 轴刻度
  ctx.fillStyle = '#94a3b8';
  ctx.font = '10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (const tv of ticks) {
    ctx.fillText(opts.fmtTick(tv), pad.l - 6, sy(tv));
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (const xd of [-20, -10, 0, 10, 20]) {
    ctx.fillText(xd + '°', sx(xd), pad.t + ph + 4);
  }

  // 轴线
  ctx.strokeStyle = '#cbd5e1';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, pad.t + ph);
  ctx.lineTo(pad.l + pw, pad.t + ph);
  ctx.stroke();

  const arr = SERIES[currentCase];
  const col = CASE_COLOR[currentCase];

  // 健康淡虚线基准（在裂纹/缺齿工况下便于一眼看出偏差）
  if (currentCase !== 'healthy') {
    const hArr = SERIES.healthy;
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    for (let i = 0; i < hArr.length; i++) {
      const px = sx(hArr[i].deg), py = sy(hArr[i][field]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  // 1) 全程淡灰原始曲线背景（类似参考视频）
  ctx.strokeStyle = '#cbd5e1';
  ctx.lineWidth = 1.35;
  ctx.beginPath();
  for (let i = 0; i < arr.length; i++) {
    const px = sx(arr[i].deg), py = sy(arr[i][field]);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.stroke();

  // 若缺齿 TVMS，仅在脱啮空程区画出空载名义零刚度细点线（其余区保持干净灰线）
  if (showNominalZero && currentCase === 'missing') {
    ctx.save();
    ctx.setLineDash([2.5, 2.5]);
    ctx.strokeStyle = 'rgba(217, 119, 6, 0.85)';
    ctx.lineWidth = 1.5;
    let inSeg = false;
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const nearDead = arr[i].dis === 1 || (i > 0 && arr[i - 1].dis === 1) || (i + 1 < arr.length && arr[i + 1].dis === 1);
      if (nearDead) {
        const px = sx(arr[i].deg), py = sy(arr[i].kmn);
        if (!inSeg) { ctx.moveTo(px, py); inSeg = true; } else ctx.lineTo(px, py);
      } else {
        inSeg = false;
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  // 2) 已轮询走过的加粗彩色曲线（左端 -> 当前相位）
  const curVal = st[field];
  const curX = sx(st.deg);
  const curY = sy(curVal);
  ctx.strokeStyle = col;
  ctx.lineWidth = 2.2;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i].k > st.k) break;
    const px = sx(arr[i].deg), py = sy(arr[i][field]);
    if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
  }
  if (started) ctx.lineTo(curX, curY);
  ctx.stroke();

  // 3) 游标竖虚线 + 当前发光点
  ctx.save();
  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = 'rgba(15, 23, 42, 0.42)';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(curX, pad.t);
  ctx.lineTo(curX, pad.t + ph);
  ctx.stroke();
  ctx.restore();

  ctx.beginPath();
  ctx.arc(curX, curY, 7.5, 0, Math.PI * 2);
  ctx.fillStyle = currentCase === 'crack' ? 'rgba(220,38,38,0.18)' : 'rgba(37,99,235,0.18)';
  ctx.fill();
  ctx.beginPath();
  ctx.arc(curX, curY, 4.0, 0, Math.PI * 2);
  ctx.fillStyle = col;
  ctx.fill();
  ctx.lineWidth = 1.6;
  ctx.strokeStyle = '#ffffff';
  ctx.stroke();

  ctx.restore();
}

function renderAll() {
  const st = sampleState(currentCase, currentK);
  const col = CASE_COLOR[currentCase];

  drawGearView(st);
  drawMTheta(st);

  // TVMS 数值与轮询图
  tvmsValEl.textContent = st.km.toFixed(1);
  tvmsValEl.style.color = col;
  tvmsSubEl.textContent = (currentCase === 'missing' && st.dis) ? '空载名义 0' : '';

  const tvmsOpts = currentCase === 'missing'
    ? { yMin: -8, yMax: 210, ticks: [0, 50, 100, 150, 200], field: 'km', showNominalZero: true, fmtTick: v => String(v) }
    : { yMin: 110, yMax: 205, ticks: [120, 150, 180, 200], field: 'km', showNominalZero: false, fmtTick: v => String(v) };
  drawSweepPlot(tvmsCanvas, 'tvms', st, tvmsOpts);

  // STE 数值与轮询图
  steValEl.textContent = st.ste.toFixed(3);
  steValEl.style.color = col;

  const steOpts = currentCase === 'missing'
    ? { yMin: 0.08, yMax: 0.65, ticks: [0.1, 0.3, 0.5], field: 'ste', showNominalZero: false, fmtTick: v => v.toFixed(1) }
    : { yMin: 0.11, yMax: 0.21, ticks: [0.12, 0.16, 0.20], field: 'ste', showNominalZero: false, fmtTick: v => v.toFixed(2) };
  drawSweepPlot(steCanvas, 'ste', st, steOpts);

  // 同步底部时间轴
  slider.value = currentK.toFixed(2);
  const pct = ((currentK - K_MIN) / K_SPAN) * 100;
  sliderFill.style.width = pct + '%';
  const signStr = st.deg >= 0 ? '+' : '';
  phaseReadout.textContent = `φ = ${signStr}${st.deg.toFixed(2)}°`;
}

// ============================================================
// 事件绑定（工况切换、拖动、直接拖拽图表、无缝循环播放）
// ============================================================
document.getElementById('caseCtrl').addEventListener('click', (e) => {
  const btn = e.target.closest('.seg-btn');
  if (!btn) return;
  currentCase = btn.dataset.case;
  document.querySelectorAll('.seg-btn').forEach(b => b.classList.toggle('active', b === btn));
  updateFaultBandUI();
  renderAll();
});

document.getElementById('speedCtrl').addEventListener('click', (e) => {
  const btn = e.target.closest('.spd-btn');
  if (!btn) return;
  speedMul = parseFloat(btn.dataset.spd);
  document.querySelectorAll('.spd-btn').forEach(b => b.classList.toggle('active', b === btn));
});

function setPlaying(p) {
  isPlaying = p;
  iconPause.style.display = p ? 'block' : 'none';
  iconPlay.style.display = p ? 'none' : 'block';
}
document.getElementById('playBtn').addEventListener('click', () => setPlaying(!isPlaying));
window.addEventListener('keydown', (e) => {
  if (e.code === 'Space') { e.preventDefault(); setPlaying(!isPlaying); }
  if (e.code === 'ArrowRight') { setPlaying(false); currentK = ((currentK - K_MIN + 2) % K_SPAN) + K_MIN; renderAll(); }
  if (e.code === 'ArrowLeft') { setPlaying(false); currentK = ((currentK - K_MIN - 2 + K_SPAN) % K_SPAN) + K_MIN; renderAll(); }
});

slider.addEventListener('input', () => {
  currentK = parseFloat(slider.value);
  renderAll();
});

// 支持直接在 TVMS / STE 图表上点击或拖动定位相位
function bindChartScrub(cardEl, canvasEl, key) {
  let dragging = false;
  const scrubFromEvent = (ev) => {
    const b = PLOT_BOUNDS[key];
    if (!b) return;
    const rect = canvasEl.getBoundingClientRect();
    const t = Math.max(0, Math.min(1, (ev.clientX - rect.left - b.l) / b.pw));
    currentK = K_MIN + t * K_SPAN;
    renderAll();
  };
  cardEl.addEventListener('pointerdown', (ev) => {
    dragging = true;
    cardEl.setPointerCapture(ev.pointerId);
    scrubFromEvent(ev);
  });
  cardEl.addEventListener('pointermove', (ev) => {
    if (dragging) scrubFromEvent(ev);
  });
  cardEl.addEventListener('pointerup', () => { dragging = false; });
  cardEl.addEventListener('pointercancel', () => { dragging = false; });
}
bindChartScrub(document.getElementById('tvmsCard'), tvmsCanvas, 'tvms');
bindChartScrub(document.getElementById('steCard'), steCanvas, 'ste');

window.addEventListener('resize', renderAll);

function tick(ts) {
  if (!lastTs) lastTs = ts;
  const dt = Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts;
  if (isPlaying) {
    // 1x 速度：约 12 秒走完 4 个齿距（480 步）-> 40 步/秒
    currentK += dt * 40.0 * speedMul;
    if (currentK >= K_MAX) {
      currentK = K_MIN + (currentK - K_MAX); // 严格无缝回绕
    }
    renderAll();
  }
  requestAnimationFrame(tick);
}

// 同步初始按钮状态（适配 URL 参数）
document.querySelectorAll('.seg-btn').forEach(b => b.classList.toggle('active', b.dataset.case === currentCase));
setPlaying(isPlaying);
updateFaultBandUI();
renderAll();
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    data_json = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
    html = HTML_TEMPLATE.replace('__DATA_JSON__', data_json)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding='utf-8')
    print(f'[DONE] {OUT_HTML} ({len(html) / 1024:.1f} KB)')


if __name__ == '__main__':
    main()
