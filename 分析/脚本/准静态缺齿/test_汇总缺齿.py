# -*- coding: utf-8 -*-
"""汇总缺齿模块的合成数据自测；绝不读取真实缺齿结果。"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_PATH = Path(__file__).resolve().parents[3] / '源码/准静态TVMS缺齿/汇总缺齿局部与全周期.py'
SPEC = importlib.util.spec_from_file_location('missing_summary', MODULE_PATH)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class MissingSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='_selftest_', dir=Path(__file__).parent)
        self.root = Path(self.temp.name)
        self.results = self.root / 'results'
        self.output = self.root / 'output'
        self.results.mkdir()
        self.pitch = 12.0
        phases = np.linspace(0.0, self.pitch, 7)
        self.healthy = pd.DataFrame({
            'phase_deg': phases,
            'phase_rad': np.deg2rad(phases),
            'km_N_m': 100e6 + 10e6 * np.sin(2 * np.pi * phases / self.pitch),
            'ste_rad': 1e-4 + 1e-5 * np.cos(2 * np.pi * phases / self.pitch),
            'torque_Nmm': 10000.0,
        })
        self.healthy_csv = self.root / 'healthy.csv'
        self.healthy.to_csv(self.healthy_csv, index=False)

    def tearDown(self):
        self.temp.cleanup()

    def write_result(self, idx, phase, km=120e6, max_reaction=15000.0, sidecar=True):
        path = self.results / ('TVMS_Missing_T15_020mm_P%03d.csv' % idx)
        pd.DataFrame([{
            'phase_deg': phase, 'phase_rad': np.deg2rad(phase), 'km_N_m': km,
            'ste_rad': 2e-4, 'torque_Nmm': 10000.0, 'max_reaction_Nmm': max_reaction,
        }]).to_csv(path, index=False)
        if sidecar:
            Path(str(path) + '.json').write_text(json.dumps({
                'phase_deg': phase, 'fit_point_count': 8, 'converged': True,
                'reached_target_torque': max_reaction >= 10000.0, 'exit_code': 0,
            }), encoding='utf-8')
        return path

    def run_cli(self):
        return module.run(module.build_parser().parse_args([
            '--results-dir', str(self.results), '--healthy-csv', str(self.healthy_csv),
            '--output-dir', str(self.output), '--tooth-pitch-deg', str(self.pitch),
            '--window-start-deg', '-18', '--window-end-deg', '18',
            '--missing-center-deg', '0',
        ]))

    def test_cli_outputs_and_invalid_handling(self):
        self.write_result(0, -18.0)
        self.write_result(1, -6.0)
        self.write_result(2, 0.0, km=0.0, max_reaction=2000.0)
        # 空表 + sidecar：必须恢复 invalid 相位，而不是丢弃。
        empty = self.results / 'TVMS_Missing_T15_020mm_P003.csv'
        pd.DataFrame(columns=['phase_deg', 'km_N_m', 'ste_rad']).to_csv(empty, index=False)
        Path(str(empty) + '.json').write_text(json.dumps({
            'phase_deg': 6.0, 'exit_code': 3, 'fit_point_count': 0,
        }), encoding='utf-8')
        self.write_result(4, 18.0)
        metadata = self.run_cli()
        local = pd.read_csv(self.output / 'TVMS_S1_缺齿_10Nm_0.20mm.csv')
        full = pd.read_csv(self.output / 'TVMS_S1_缺齿_10Nm_全周期.csv')
        quality = pd.read_csv(self.output / 'TVMS_S1_缺齿_10Nm_质量表.csv')
        self.assertTrue((self.output / 'TVMS_S1_缺齿_10Nm_0.20mm.npz').is_file())
        self.assertTrue((self.output / 'TVMS_S1_缺齿_10Nm_全周期.npz').is_file())
        self.assertTrue((self.output / 'TVMS_S1_缺齿_10Nm_窗口衔接检查.png').is_file())
        self.assertEqual(len(quality), len(local))
        self.assertFalse(local.columns.duplicated().any())
        self.assertFalse(full.columns.duplicated().any())
        for check in metadata['boundary_checks']:
            self.assertAlmostEqual(check['healthy_km_N_m'], 100e6)
        center = local[np.isclose(local['phase_deg'], 0.0)].iloc[0]
        self.assertFalse(bool(center['valid']))
        self.assertFalse(bool(center['contact_active']))
        self.assertTrue(np.isnan(center['km_N_m']))
        self.assertEqual(center['data_source'], 'missing_invalid')
        missing = local[np.isclose(local['phase_deg'], 24.0)]
        self.assertTrue(missing.empty)  # 窗口外不生成
        uncomputed = local[np.isclose(local['phase_deg'], -4.0)].iloc[0]
        self.assertFalse(bool(uncomputed['valid']))
        self.assertTrue(np.isnan(uncomputed['km_N_m']))
        self.assertEqual(uncomputed['data_source'], 'missing_not_calculated')
        self.assertIn('missing_tooth_slot_not_calculated', uncomputed['quality_reason'])
        self.assertTrue((full['phase_deg'] >= 0).all())
        self.assertLess(full['phase_deg'].max(), 95 * self.pitch)
        self.assertGreaterEqual(len(full), 95 * 6)
        self.assertTrue((full['reconstructed'] == True).all())
        self.assertTrue((full.loc[full['data_source'] == 'healthy_reused', 'valid']).all())
        self.assertEqual(set(full['data_source']), {
            'healthy_reused', 'missing_calculated', 'missing_invalid', 'missing_not_calculated'})
        offset = 15.5 * self.pitch
        window_invalid = full[(full['phase_deg'] >= offset - 18) &
                              (full['phase_deg'] <= offset + 18) & ~full['valid']]
        self.assertTrue(window_invalid['km_N_m'].isna().all())
        self.assertAlmostEqual(float(metadata['full_cycle_phase_offset_deg']), offset)
        self.assertTrue(bool(full.loc[np.isclose(full['phase_deg'], offset), 'in_missing_slot'].iloc[0]))
        self.assertEqual(int(full.loc[np.isclose(full['phase_deg'], offset), 'tooth_id'].iloc[0]), 16)
        self.assertFalse((full['km_N_m'] == 0).any())
        # 健康周期复用：95齿 * 6个内部点，缺齿窗口内被替换。
        self.assertGreaterEqual(int((full['data_source'] == 'healthy_reused').sum()), 95 * 6 - 20)
        self.assertTrue(metadata['reconstructed'])
        self.assertIn('不是95齿全部独立有限元计算', metadata['disclaimer'])
        npz = np.load(self.output / 'TVMS_S1_缺齿_10Nm_全周期.npz', allow_pickle=False)
        self.assertEqual(npz['phase_deg'].shape, (len(full),))
        self.assertIn('data_source', npz.files)
        self.assertIn('metadata_json', npz.files)
        self.assertEqual(npz['valid'].dtype, np.dtype(bool))
        self.assertEqual(npz['contact_active'].dtype, np.dtype(bool))
        self.assertTrue(np.isnan(npz['km_N_m'][~npz['valid']]).all())
        npz.close()

    def test_actual_cli_subprocess(self):
        self.write_result(0, 0.0)
        command = [sys.executable, str(MODULE_PATH), '--results-dir', str(self.results),
                   '--healthy-csv', str(self.healthy_csv), '--output-dir', str(self.output),
                   '--tooth-pitch-deg', str(self.pitch), '--window-start-deg', '-6',
                   '--window-end-deg', '6', '--missing-center-deg', '0']
        completed = subprocess.run(command, capture_output=True, text=True, timeout=60)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        summary = json.loads((self.output / 'TVMS_S1_缺齿_10Nm_摘要.json').read_text(encoding='utf-8'))
        self.assertTrue(summary['reconstructed'])
        self.assertGreater(summary['full_cycle']['valid_points'], 500)

    def test_duplicate_phase_keeps_last_and_curve_excluded(self):
        self.write_result(1, 0.0, km=110e6)
        self.write_result(2, 0.0, km=130e6)
        curve = self.results / 'TVMS_Missing_T15_020mm_P000_曲线.csv'
        curve.write_text('phase_deg,km_N_m,ste_rad\n999,1,1\n', encoding='utf-8')
        data = module.load_results(self.results)
        self.assertEqual(len(data), 1)
        self.assertEqual(float(data.iloc[0]['km_N_m']), 130e6)
        self.assertNotIn(999.0, data['phase_deg'].tolist())

    def test_nonzero_center_and_legacy_s1_glob(self):
        self.write_result(0, 0.0)
        legacy = self.results / 'TVMS_S1_missing_P001.csv'
        pd.DataFrame([{'phase_deg': 3.0, 'km_N_m': 125e6, 'ste_rad': 2e-4}]).to_csv(legacy, index=False)
        data = module.load_results(self.results)
        local = module.build_local(module.assess_quality(data), self.healthy,
                                   ['phase_deg', 'km_N_m', 'ste_rad'], -18, 18, 3.0, self.pitch)
        self.assertTrue(bool(local.loc[np.isclose(local['phase_deg'], 3.0), 'in_missing_slot'].iloc[0]))
        self.assertFalse(bool(local.loc[np.isclose(local['phase_deg'], -6.0), 'in_missing_slot'].iloc[0]))

    def test_invalid_cli_window_rejected(self):
        with self.assertRaises(ValueError):
            module.validate_inputs(5.0, 4.0, 0.0, self.pitch)
        with self.assertRaises(ValueError):
            module.validate_inputs(-1.0, 1.0, 2.0, self.pitch)


if __name__ == '__main__':
    unittest.main(verbosity=2)
