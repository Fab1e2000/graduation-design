# -*- coding: utf-8 -*-
"""汇总第一级裂纹局部 TVMS/STE，并生成明确标记来源的全周期重建数据。

仅处理已有逐相位结果，不运行 Abaqus，也不修改健康脚本或健康数据。
用法::

    python 汇总裂纹局部与全周期.py --results-dir DIR \
      --healthy-csv 数据/准静态/TVMS_S1_健康_10Nm_0.20mm.csv \
      --output-dir DIR --tooth-pitch-deg 12.413793103448276 \
      --window-start-deg -34.13793 --window-end-deg 34.13793 \
      --crack-center-deg 0

结果目录兼容 TVMS_S1_*_P*.csv 与 TVMS_Crack_*_P*.csv，排除 *_曲线.csv。
同名 .csv.json（以及少数兼容的 .json）用于读取负载可达、拟合点数、收敛与退出码。
无效/缺失相位的刚度保持 NaN，同时标记 valid=false、contact_active=false。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

RESULT_GLOBS = ('TVMS_S1_*_P*.csv', 'TVMS_Crack_*_P*.csv')
REQUIRED_COLUMNS = ('phase_deg', 'phase_rad', 'km_N_m', 'ste_rad')
NUMERIC_EXTRA = (
    'valid', 'contact_active', 'converged', 'reached_target_torque',
    'fit_point_count', 'exit_code',
)
FULL_CYCLE_TEETH = 95
CRACK_TOOTH_IDX = 15
N_PER_MN = 1.0e6


def tvms_to_mn(values):
    """N/m 转 MN/m；仅用于绘图，不改变 CSV/NPZ 数据。"""
    return np.asarray(values, dtype=float) / N_PER_MN
# 裂纹局部0=15号齿中心过线；全周期映射到健康坐标15.5个小齿距。
CRACK_CENTER_PINION_PITCH = 15.5


def configure_plot_style() -> None:
    for font_path in ('/System/Library/Fonts/Hiragino Sans GB.ttc',
                      'C:/Windows/Fonts/msyh.ttc'):
        if Path(font_path).is_file():
            font_manager.fontManager.addfont(font_path)
    plt.rcParams['font.sans-serif'] = [
        'Microsoft YaHei', 'SimHei', 'Hiragino Sans GB',
        'PingFang HK', 'STHeiti', 'Arial Unicode MS',
    ]
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 150


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding='utf-8-sig'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def find_quality_json(csv_path: Path) -> Path | None:
    for path in (Path(str(csv_path) + '.json'), csv_path.with_suffix('.json')):
        if path.is_file():
            return path
    return None


def first_value(mapping: dict, keys, default=None):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def as_bool(value, default=False) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return default
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'passed', 'pass', 'ok', 'success'}
    return bool(value)


def finite_number(value) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def load_results(results_dir: Path) -> pd.DataFrame:
    files = sorted({p for pattern in RESULT_GLOBS for p in results_dir.glob(pattern)
                    if '_曲线' not in p.stem})
    if not files:
        raise FileNotFoundError('未找到逐相位结果 CSV（TVMS_S1 或 TVMS_Crack）: %s' % results_dir)
    frames = []
    for path in files:
        frame = pd.read_csv(path, encoding='utf-8-sig')
        crack = {'phase_deg', 'km_N_m', 'ste_rad'} - set(frame.columns)
        if crack:
            raise ValueError('%s 缺少必要列: %s' % (path, sorted(crack)))
        # 允许 exporter 对 invalid 作业只写表头，此时通过 sidecar 恢复相位。
        quality_path = find_quality_json(path)
        quality = read_json(quality_path) if quality_path else {}
        if frame.empty:
            if not finite_number(first_value(quality, ('phase_deg', 'phase'))):
                raise ValueError('%s 是空结果且 sidecar 未提供 phase_deg；不能把作业序号猜作角度' % path)
            phase = float(first_value(quality, ('phase_deg', 'phase')))
            frame = pd.DataFrame([{'phase_deg': phase, 'phase_rad': math.radians(phase),
                                   'km_N_m': np.nan, 'ste_rad': np.nan}])
        frame['result_csv'] = str(path.resolve())
        frame['quality_json'] = str(quality_path.resolve()) if quality_path else ''
        if quality:
            # CSV 是数值真值；仅补充 CSV 中缺失的质量字段。
            for key in sorted(set(quality) - set(frame.columns)):
                frame[key] = [quality[key]] * len(frame)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data['phase_deg'] = pd.to_numeric(data['phase_deg'], errors='coerce')
    data = data[np.isfinite(data['phase_deg'])].copy()
    if data.empty:
        raise ValueError('结果 CSV 中没有有效 phase_deg')
    duplicate = data['phase_deg'].duplicated(keep='last')
    if duplicate.any():
        data['duplicate_phase_ignored'] = duplicate
    data = data.drop_duplicates('phase_deg', keep='last').sort_values('phase_deg').reset_index(drop=True)
    data['phase_rad'] = np.deg2rad(data['phase_deg'])
    return data


def healthy_cycle(healthy_csv: Path, tooth_pitch_deg: float) -> pd.DataFrame:
    data = pd.read_csv(healthy_csv, encoding='utf-8-sig')
    crack = set(REQUIRED_COLUMNS) - set(data.columns)
    if crack:
        raise ValueError('健康 CSV 缺少必要列: %s' % sorted(crack))
    data = data[np.isfinite(pd.to_numeric(data['phase_deg'], errors='coerce'))].copy()
    data['phase_deg'] = pd.to_numeric(data['phase_deg'])
    # 包含 0 与 pitch 两端；插值时去除重复端点。
    cycle = data[(data['phase_deg'] >= -1e-8) &
                 (data['phase_deg'] <= tooth_pitch_deg + 1e-8)].sort_values('phase_deg')
    if len(cycle) < 3:
        raise ValueError('健康正式 CSV 在一个齿距内不足 3 点')
    if cycle['phase_deg'].iloc[0] > 1e-8 or cycle['phase_deg'].iloc[-1] < tooth_pitch_deg - 1e-8:
        raise ValueError('健康 CSV 必须覆盖 0 与一个完整齿距')
    return cycle.drop_duplicates('phase_deg', keep='first').reset_index(drop=True)


def assess_quality(data: pd.DataFrame) -> pd.DataFrame:
    """区分数值缺失、负载不可达、拟合不足和显式 invalid 标记。"""
    data = data.copy()
    explicit_valid = data.get('valid')
    explicit_contact = data.get('contact_active')
    converged = data.get('converged')
    reached = data.get('reached_target_torque')
    fit_count = pd.to_numeric(data.get('fit_point_count', data.get('fit_points', np.nan)), errors='coerce')
    max_reaction = pd.to_numeric(data.get('max_reaction_Nmm', np.nan), errors='coerce')
    torque = pd.to_numeric(data.get('torque_Nmm', 10000.0), errors='coerce').fillna(10000.0)
    exit_code = pd.to_numeric(data.get('exit_code', pd.Series(0, index=data.index)), errors='coerce').fillna(0)
    km = pd.to_numeric(data.get('km_N_m'), errors='coerce')
    ste = pd.to_numeric(data.get('ste_rad'), errors='coerce')
    numeric_valid = np.isfinite(km) & np.isfinite(ste) & (km > 0)
    torque_valid = np.isfinite(max_reaction) & (max_reaction >= torque - 1e-6)
    # 未提供 max_reaction 的旧式结果 CSV 用刚度正值作为可达负载的兼容判据。
    if 'max_reaction_Nmm' not in data:
        torque_valid = numeric_valid
    fit_valid = (~np.isfinite(fit_count)) | (fit_count >= 3)
    conv_valid = converged.isna() if hasattr(converged, 'isna') else np.ones(len(data), dtype=bool)
    if hasattr(converged, 'map'):
        conv_valid = converged.map(lambda x: as_bool(x, True) if pd.notna(x) else True).astype(bool)
    quality_valid = (exit_code == 0) & np.asarray(fit_valid) & np.asarray(conv_valid)
    if explicit_valid is not None:
        quality_valid &= explicit_valid.map(lambda x: as_bool(x, True) if pd.notna(x) else True).astype(bool)
    valid = numeric_valid & torque_valid & quality_valid
    contact = np.asarray(valid).copy()
    if explicit_contact is not None:
        contact &= explicit_contact.map(lambda x: as_bool(x, False) if pd.notna(x) else True).astype(bool)
    valid &= contact
    data['valid'] = valid.astype(bool)
    data['contact_active'] = contact.astype(bool)
    reasons = np.full(len(data), '', dtype=object)
    reasons[~numeric_valid] = 'crack_or_nonpositive_stiffness'
    reasons[numeric_valid & ~torque_valid] = 'target_torque_not_reached'
    reasons[numeric_valid & torque_valid & ~quality_valid] = 'fit_or_convergence_or_exit_code_invalid'
    reasons[np.asarray(valid) & ~contact] = 'explicit_no_contact'
    data['quality_reason'] = reasons
    # 无有效接触时绝不能输出看似真实的零刚度。
    invalid_columns = [c for c in REQUIRED_COLUMNS if c != 'phase_deg'] + [
        'km_secant_N_m', 'ktheta_Nmm_rad', 'ktheta_secant_Nmm_rad']
    for col in invalid_columns:
        if col in data:
            data.loc[~data['valid'], col] = np.nan
    return data


def normalized_phase(phase: np.ndarray, pitch: float) -> np.ndarray:
    target = np.mod(np.asarray(phase, dtype=float), pitch)
    # 浮点余数可能把精确齿距边界映射为 pitch-epsilon，误用CSV末端而非0点。
    target[np.isclose(target, pitch, atol=1e-9, rtol=0)] = 0.0
    target[np.isclose(target, 0.0, atol=1e-9, rtol=0)] = 0.0
    return target


def interpolate_healthy(cycle: pd.DataFrame, phases: np.ndarray, pitch: float,
                        columns: list[str]) -> pd.DataFrame:
    """按一个健康齿距周期插值，不将窗口裂纹外推为健康值。"""
    x = cycle['phase_deg'].to_numpy(dtype=float)
    unique = np.concatenate(([0.0], x[(x > 0) & (x < pitch)], [pitch]))
    result = pd.DataFrame(index=np.arange(len(phases)))
    target = normalized_phase(phases, pitch)
    for col in columns:
        if col == 'phase_deg':
            result[col] = phases
        elif col == 'phase_rad':
            result[col] = np.deg2rad(phases)
        elif col in cycle and pd.api.types.is_numeric_dtype(cycle[col]):
            values = cycle.set_index('phase_deg')[col].reindex(x).interpolate(
                limit_direction='both').to_numpy(dtype=float)
            result[col] = np.interp(target, unique, values)
        else:
            result[col] = cycle[col].iloc[0] if col in cycle and len(cycle) else np.nan
    return result


def union_expected_phases(cycle: pd.DataFrame, start: float, end: float,
                          pitch: float, local: pd.DataFrame) -> np.ndarray:
    base = cycle['phase_deg'].to_numpy(dtype=float)
    base = base[base < pitch - 1e-9]
    expected = [phase for tooth in range(math.floor(start / pitch) - 1,
                                         math.ceil(end / pitch) + 1)
                for phase in tooth * pitch + base
                if start - 1e-9 <= phase <= end + 1e-9]
    return np.unique(np.round(np.concatenate((expected, local['phase_deg'].to_numpy())), 10))


def build_local(local: pd.DataFrame, cycle: pd.DataFrame, columns: list[str],
                start: float, end: float, center: float, pitch: float) -> pd.DataFrame:
    local = local[(local['phase_deg'] >= start - 1e-9) &
                  (local['phase_deg'] <= end + 1e-9)].copy()
    expected = union_expected_phases(cycle, start, end, pitch, local)
    rows = interpolate_healthy(cycle, expected, pitch, columns)
    rows['valid'] = False
    rows['contact_active'] = False
    rows['data_source'] = 'crack_not_calculated'
    rows['reconstructed'] = True
    rows['quality_reason'] = 'no_calculated_result_in_window'
    rows['result_csv'] = ''
    rows['quality_json'] = ''
    for index, row in local.iterrows():
        phase = float(row['phase_deg'])
        target = np.flatnonzero(np.isclose(expected, phase, atol=1e-9, rtol=0))
        if not len(target):
            continue
        pos = int(target[0])
        for col in columns:
            value = row[col] if col in row else np.nan
            if isinstance(value, (str, bool, np.bool_)) and rows[col].dtype != object:
                rows[col] = rows[col].astype(object)
            rows.at[pos, col] = value
        rows.at[pos, 'phase_deg'] = phase
        rows.at[pos, 'phase_rad'] = math.radians(phase)
        for col in ('valid', 'contact_active', 'data_source', 'reconstructed',
                    'quality_reason', 'result_csv', 'quality_json'):
            if col in row:
                rows.at[pos, col] = row[col]
        rows.at[pos, 'data_source'] = ('crack_calculated' if bool(row['valid'])
                                       else 'crack_invalid')
    # 槽内未计算相位显式失效；窗口内其余缺测相位也不伪造结果。
    rows['in_crack_window'] = (rows['phase_deg'] >= start - 1e-9) & (rows['phase_deg'] <= end + 1e-9)
    for col in ('km_N_m', 'ste_rad', 'km_secant_N_m', 'ktheta_Nmm_rad',
                'ktheta_secant_Nmm_rad', 'relative_rotation_rad', 'mesh_deformation_mm'):
        if col in rows:
            rows.loc[~rows['valid'].astype(bool), col] = np.nan
    rows['tooth_id'] = (np.floor(rows['phase_deg'] / pitch).astype(int) % FULL_CYCLE_TEETH) + 1
    rows['crack_tooth_idx'] = CRACK_TOOTH_IDX
    return rows.sort_values('phase_deg').reset_index(drop=True)


def build_full_cycle(local: pd.DataFrame, cycle: pd.DataFrame, columns: list[str],
                     start: float, end: float, center: float, pitch: float) -> pd.DataFrame:
    base_phases = cycle.loc[cycle['phase_deg'] < pitch - 1e-9, 'phase_deg'].to_numpy(dtype=float)
    # 局部窗口以裂纹齿中心为0；映射到健康坐标15.5个齿距。
    phase_offset = CRACK_CENTER_PINION_PITCH * pitch - center
    phases = np.concatenate([(np.arange(FULL_CYCLE_TEETH)[:, None] * pitch +
                              base_phases[None, :]).ravel(),
                             local['phase_deg'].to_numpy(dtype=float) + phase_offset])
    phases = np.unique(np.round(phases, 10))
    rows = interpolate_healthy(cycle, phases, pitch, columns)
    rows['valid'] = True
    rows['contact_active'] = True
    rows['data_source'] = 'healthy_reused'
    rows['reconstructed'] = True
    rows['quality_reason'] = ''
    rows['result_csv'] = ''
    rows['quality_json'] = ''
    in_window = ((phases >= start + phase_offset - 1e-9) &
                 (phases <= end + phase_offset + 1e-9))
    rows.loc[in_window, 'valid'] = False
    rows.loc[in_window, 'contact_active'] = False
    rows.loc[in_window, 'data_source'] = 'crack_not_calculated'
    rows.loc[in_window, 'quality_reason'] = 'no_calculated_result_in_window'
    for _, row in local.iterrows():
        phase = float(row['phase_deg']) + phase_offset
        target = np.flatnonzero(np.isclose(phases, phase, atol=1e-9, rtol=0))
        if not len(target):
            continue
        pos = int(target[0])
        for col in columns:
            value = row[col] if col in row else np.nan
            if isinstance(value, (str, bool, np.bool_)) and rows[col].dtype != object:
                rows[col] = rows[col].astype(object)
            rows.at[pos, col] = value
        rows.at[pos, 'phase_deg'] = phase
        rows.at[pos, 'phase_rad'] = math.radians(phase)
        for col in ('valid', 'contact_active', 'data_source', 'reconstructed',
                    'quality_reason', 'result_csv', 'quality_json'):
            if col in row:
                rows.at[pos, col] = row[col]
    rows['tooth_id'] = (np.floor(rows['phase_deg'] / pitch).astype(int) % FULL_CYCLE_TEETH) + 1
    rows['crack_tooth_idx'] = CRACK_TOOTH_IDX
    rows['in_crack_window'] = in_window
    return rows.sort_values('phase_deg').reset_index(drop=True)


def scalar_metrics(frame: pd.DataFrame) -> dict:
    valid = frame[frame['valid'].astype(bool)]
    return {
        'rows': int(len(frame)),
        'valid_points': int(len(valid)),
        'invalid_points': int(len(frame) - len(valid)),
        'km_mean_N_m': float(valid['km_N_m'].mean()) if len(valid) else None,
        'km_min_N_m': float(valid['km_N_m'].min()) if len(valid) else None,
        'km_max_N_m': float(valid['km_N_m'].max()) if len(valid) else None,
        'ste_mean_rad': float(valid['ste_rad'].mean()) if len(valid) else None,
    }


def boundary_check(local: pd.DataFrame, cycle: pd.DataFrame, pitch: float) -> list[dict]:
    checks = []
    for side, boundary in (('start', float(local['phase_deg'].min())),
                           ('end', float(local['phase_deg'].max()))):
        # 裂纹与健康组相位约定一致，查表无需半齿距偏移。
        healthy = interpolate_healthy(cycle, np.array([boundary + 0.5 * pitch]), pitch,
                                      ['km_N_m', 'ste_rad']).iloc[0]
        nearest_pos = int(np.argmin(np.abs(local['phase_deg'].to_numpy() - boundary)))
        calculated = local.iloc[nearest_pos]
        km_error = (abs(float(calculated['km_N_m']) / float(healthy['km_N_m']) - 1)
                    if calculated['valid'] else None)
        ste_error = (abs(float(calculated['ste_rad']) - float(healthy['ste_rad']))
                     if calculated['valid'] else None)
        checks.append({
            'side': side, 'window_boundary_deg': boundary,
            'nearest_calculated_phase_deg': float(calculated['phase_deg']),
            'healthy_km_N_m': float(healthy['km_N_m']),
            'calculated_km_N_m': float(calculated['km_N_m']) if calculated['valid'] else None,
            'km_relative_error': km_error, 'ste_absolute_error_rad': ste_error,
            'review_required': bool(km_error is not None and km_error >= 0.03),
            'note': '边界仅供人工衔接检查；阈值需结合裂纹几何与扫描窗口审查。',
        })
    return checks


def write_npz(path: Path, frame: pd.DataFrame, metadata: dict) -> None:
    arrays = {}
    boolean_columns = {'valid', 'contact_active', 'reconstructed', 'in_crack_window',
                       'converged', 'reached_target_torque'}
    for col in frame.columns:
        values = frame[col]
        if col in boolean_columns:
            arrays[col] = values.map(lambda x: as_bool(x, False) if pd.notna(x) else False).to_numpy(dtype=bool)
        elif pd.api.types.is_bool_dtype(values):
            arrays[col] = values.to_numpy(dtype=bool)
        elif pd.api.types.is_numeric_dtype(values):
            arrays[col] = pd.to_numeric(values, errors='coerce').to_numpy(dtype=float)
        else:
            arrays[col] = values.fillna('').astype(str).to_numpy(dtype=str)
    arrays['metadata_json'] = np.array(json.dumps(metadata, ensure_ascii=False))
    np.savez_compressed(path, **arrays)


def plot_outputs(local: pd.DataFrame, full: pd.DataFrame, cycle: pd.DataFrame,
                 output_dir: Path, start: float, end: float, pitch: float) -> None:
    configure_plot_style()
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    for ax, col, scale, label in ((axes[0], 'km_N_m', 1.0 / N_PER_MN, '线啮合刚度 $k_m$ (MN/m)'),
                                  (axes[1], 'ste_rad', 1e3, 'STE (mrad)')):
        healthy = interpolate_healthy(cycle, local['phase_deg'].to_numpy() + 0.5 * pitch,
                                      pitch, [col])
        ax.plot(local['phase_deg'], healthy[col] * scale, '--', color='#7f7f7f', label='健康周期复用参考')
        valid = local[local['valid'].astype(bool)]
        invalid = local[~local['valid'].astype(bool)]
        ax.plot(valid['phase_deg'], valid[col] * scale, 'o-', markersize=3, label='裂纹有效计算')
        if len(invalid):
            ax.scatter(invalid['phase_deg'], np.zeros(len(invalid)), marker='x', color='#d62728',
                       label='无效/未计算（非零刚度占位）', s=25)
        ax.axvspan(-pitch / 2, pitch / 2, color='#ff7f0e', alpha=0.10, label='裂纹槽相位区间')
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    axes[1].set_xlabel('小齿轮等效啮合相位 (°)')
    axes[0].set_title('第一级 15 号裂纹：局部 TVMS/STE（健康复用 + 裂纹计算）')
    fig.tight_layout()
    fig.savefig(output_dir / 'TVMS_S1_裂纹_10Nm_局部曲线.png', bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    full_valid = full[full['valid'].astype(bool)]
    axes[0].plot(full['phase_deg'], tvms_to_mn(full['km_N_m']), linewidth=0.7)
    axes[0].scatter(full_valid['phase_deg'], full_valid['km_N_m'] / 1e6, s=2, color='#1f77b4')
    axes[1].plot(full['phase_deg'], full['ste_rad'] * 1e3, linewidth=0.7, color='#d62728')
    phase_offset = CRACK_CENTER_PINION_PITCH * pitch
    for ax in axes:
        ax.axvspan(start + phase_offset, end + phase_offset, color='#ff7f0e', alpha=0.12, label='裂纹局部窗口')
        ax.axvline(phase_offset, color='red', linestyle=':', label='15号裂纹齿中心')
        ax.grid(True, alpha=0.2)
    axes[0].set_ylabel('$k_m$ (MN/m)')
    axes[1].set_ylabel('STE (mrad)')
    axes[1].set_xlabel('小齿轮等效相位 (°)，95 齿')
    axes[0].set_title('全周期 TVMS/STE 重建数据（非 95 齿全部独立有限元计算）')
    fig.tight_layout()
    fig.savefig(output_dir / 'TVMS_S1_裂纹_10Nm_全周期曲线.png', bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    phases = np.linspace(start, end, 1001)
    for ax, col, scale, label in ((axes[0], 'km_N_m', 1.0 / N_PER_MN, '$k_m$ (MN/m)'),
                                  (axes[1], 'ste_rad', 1e3, 'STE (mrad)')):
        ref = interpolate_healthy(cycle, phases + 0.5 * pitch, pitch, [col])
        ax.plot(phases, ref[col] * scale, '--', color='#7f7f7f', label='健康周期参考')
        valid = local[local['valid'].astype(bool)]
        ax.plot(valid['phase_deg'], valid[col] * scale, 'o-', markersize=3, label='裂纹局部')
        for boundary in (start, end):
            ax.axvline(boundary, color='black', linestyle=':', linewidth=1)
        ax.grid(True, alpha=0.25)
        ax.set_ylabel(label)
        ax.legend(fontsize=8)
    axes[1].set_xlabel('小齿轮等效相位 (°)')
    axes[0].set_title('裂纹窗口与健康周期衔接检查（边界需人工复核）')
    fig.tight_layout()
    fig.savefig(output_dir / 'TVMS_S1_裂纹_10Nm_窗口衔接检查.png', bbox_inches='tight')
    plt.close(fig)


def validate_inputs(start: float, end: float, center: float, pitch: float) -> None:
    if not all(finite_number(x) for x in (start, end, center, pitch)) or pitch <= 0:
        raise ValueError('相位参数必须为有限数且 tooth_pitch_deg > 0')
    if end <= start:
        raise ValueError('window_end_deg 必须大于 window_start_deg')
    if not start - 1e-9 <= center <= end + 1e-9:
        raise ValueError('crack_center_deg 必须位于裂纹窗口内')


def run(args: argparse.Namespace) -> dict:
    validate_inputs(args.window_start_deg, args.window_end_deg,
                    args.crack_center_deg, args.tooth_pitch_deg)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = load_results(Path(args.results_dir))
    cycle = healthy_cycle(Path(args.healthy_csv), args.tooth_pitch_deg)
    healthy_columns = list(pd.read_csv(args.healthy_csv, encoding='utf-8-sig', nrows=0).columns)
    data_columns = healthy_columns + [c for c in raw.columns if c not in healthy_columns and
                                      c not in {'duplicate_phase_ignored'}]
    raw = assess_quality(raw)
    local = build_local(raw, cycle, data_columns, args.window_start_deg,
                        args.window_end_deg, args.crack_center_deg, args.tooth_pitch_deg)
    full = build_full_cycle(local, cycle, data_columns, args.window_start_deg,
                            args.window_end_deg, args.crack_center_deg, args.tooth_pitch_deg)
    if len(full) != 5700:
        raise ValueError('全周期点数不是5700（实际%d）；请核对健康CSV为60点/齿距且局部相位对齐' % len(full))
    # 统一附加列顺序；原始健康列始终完整保留在前。
    boundary_checks = boundary_check(local, cycle, args.tooth_pitch_deg)
    boundaries_passed = all(not item['review_required'] for item in boundary_checks)
    metadata = {
        'model': '第一级29/95齿轮副，大齿轮15号齿根贯穿裂纹',
        'load_torque_Nm': 10.0,
        'formal_mesh_mm': 0.20,
        'crack_tooth_idx': CRACK_TOOTH_IDX,
        'crack_geometry': {
            'tooth_idx_zero_based': CRACK_TOOTH_IDX,
            'side': 'ccw_left_flank_global_minus_y_tension_verified_by_healthy_odb',
            'depth_fraction': 0.50,
            'depth_definition': 'slot_axis_length_over_root_chord_thickness',
            'angle_deg_from_tooth_centerline': 45.0,
            'slot_width_mm': 0.20,
            'slot_tip_radius_mm': 0.05,
            'through_width_2d': True,
            'model_width_mm': 15.0,
        },
        'mesh': {
            'tooth_size_mm': 0.20, 'root_size_mm': 0.30,
            'body_size_mm': 2.75, 'crack_tip_size_mm': 0.05,
            'note': 'P145因5个零/负面积单元将槽尖局部网格加密至0.025mm；几何与载荷不变',
            'independence_checks': {
                'phase_0_deg': {'tvms_relative_change': 0.00811829053792934,
                                'ste_absolute_change_mrad': -0.0011320884084},
                'P113_single_tooth_valley_deg': {
                    'phase_deg': 2.89655172413794,
                    'tvms_relative_change': 0.0005826890969631293,
                    'ste_absolute_change_mrad': -0.0001133006728},
            },
        },
        'stiffness_interpretation': (
            'km为齿轮副综合啮合刚度，包含健康小齿轮、赫兹接触与95齿厚轮缘基础柔度；'
            '单齿区P113相对健康参考TVMS下降15.44%、STE增加18.26%，不宜直接与单齿弯曲刚度经验值20%~30%比较。'),
        'tooth_pitch_deg_pinion': args.tooth_pitch_deg,
        'tooth_pitch_deg_gear': 360.0 / FULL_CYCLE_TEETH,
        'phase_convention': '局部为小齿轮等效相位（裂纹中心0°）；全周期按健康几何映射到0~95齿距，裂纹齿中心15.5齿距',
        'full_cycle_phase_offset_deg': CRACK_CENTER_PINION_PITCH * args.tooth_pitch_deg - args.crack_center_deg,
        'crack_slot_center_full_cycle_deg': CRACK_CENTER_PINION_PITCH * args.tooth_pitch_deg,
        'window_start_deg': args.window_start_deg,
        'window_end_deg': args.window_end_deg,
        'crack_center_deg': args.crack_center_deg,
        'crack_center_deg': args.crack_center_deg,
        'reconstructed': True,
        'data_source_definitions': {
            'healthy_reused': '既有健康正式结果按小齿轮一个齿距周期扩展复用',
            'crack_calculated': '本轮裂纹局部有限元逐相位有效结果',
            'crack_invalid': '本轮结果存在但质量不合格',
            'crack_not_calculated': '窗口内无结果；刚度为NaN，valid/contact_active=false',
        },
        'disclaimer': '这是重建数据，不是95齿全部独立有限元计算；缺失相位不以真实零刚度填充。',
        'healthy_csv': str(Path(args.healthy_csv).resolve()),
        'results_dir': str(Path(args.results_dir).resolve()),
        'source_result_files': sorted(raw['result_csv'].unique().tolist()),
        'columns': data_columns,
        'full_cycle_point_count_required': 5700,
        'local': scalar_metrics(local),
        'full_cycle': scalar_metrics(full),
        'data_source_counts': {str(k): int(v) for k, v in full['data_source'].value_counts().items()},
        'boundary_checks': boundary_checks,
        'quality_audit': {
            'phase_rows': int(len(local)),
            'valid_points': int(local['valid'].astype(bool).sum()),
            'fit_point_count_min': int(local['fit_point_count'].min()),
            'fit_point_count_max': int(local['fit_point_count'].max()),
            'max_reaction_min_Nmm': float(local['max_reaction_Nmm'].min()),
            'all_target_torque_reached': bool((local['max_reaction_Nmm'] >= 10000.0).all()),
            'mesh_repaired_phases': local.loc[
                local.get('quality_note', pd.Series('', index=local.index)).astype(str).str.contains(
                    'mesh_repaired', na=False),
                'phase_deg'].tolist(),
        },
        'validation_status': ('局部扫描完成，窗口边界通过3%衔接检查' if boundaries_passed
                              else '局部扫描完成，但窗口边界需复核'),
    }
    extra_columns = ['valid', 'contact_active', 'data_source', 'reconstructed',
                     'quality_reason', 'result_csv', 'quality_json', 'tooth_id',
                     'crack_tooth_idx', 'in_crack_window']
    columns = list(dict.fromkeys(
        healthy_columns + [c for c in extra_columns + data_columns
                           if c not in healthy_columns and c in local.columns]))
    local = local[columns]
    full = full[columns]

    local_csv = output_dir / 'TVMS_S1_裂纹_10Nm_0.20mm.csv'
    full_csv = output_dir / 'TVMS_S1_裂纹_10Nm_全周期.csv'
    local.to_csv(local_csv, index=False, encoding='utf-8-sig')
    full.to_csv(full_csv, index=False, encoding='utf-8-sig')
    write_npz(output_dir / 'TVMS_S1_裂纹_10Nm_0.20mm.npz', local, metadata)
    write_npz(output_dir / 'TVMS_S1_裂纹_10Nm_全周期.npz', full, metadata)
    quality_columns = ['phase_deg', 'valid', 'contact_active', 'quality_reason',
                       'data_source', 'max_reaction_Nmm', 'torque_Nmm',
                       'fit_point_count', 'converged', 'reached_target_torque',
                       'exit_code', 'quality_note',
                       'result_csv', 'quality_json']
    quality = local[[c for c in quality_columns if c in local.columns]]
    quality.to_csv(output_dir / 'TVMS_S1_裂纹_10Nm_质量表.csv', index=False, encoding='utf-8-sig')
    (output_dir / 'TVMS_S1_裂纹_10Nm_摘要.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    plot_outputs(local, full, cycle, output_dir, args.window_start_deg,
                 args.window_end_deg, args.tooth_pitch_deg)
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='汇总裂纹局部 TVMS/STE 并重建95齿全周期数据')
    parser.add_argument('--results-dir', required=True)
    parser.add_argument('--healthy-csv', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--tooth-pitch-deg', type=float, default=360.0 / 29.0)
    parser.add_argument('--window-start-deg', type=float, required=True)
    parser.add_argument('--window-end-deg', type=float, required=True)
    parser.add_argument('--full-cycle-points', type=int, default=5700)
    parser.add_argument('--crack-center-deg', type=float, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    metadata = run(args)
    print(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
