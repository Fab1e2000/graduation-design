# -*- coding: utf-8 -*-
"""无 Abaqus 的裂纹脚本自测：纯几何、导入、汇总、边界和绘图。"""
from __future__ import annotations
import importlib.util
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / '源码/准静态TVMS裂纹'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


geometry = load('crack_geometry_test', SOURCE / '裂纹几何函数.py')
summary = load('crack_summary_test', SOURCE / '汇总裂纹局部与全周期.py')
boundary = load('crack_boundary_test', Path(__file__).with_name('检查裂纹窗口与健康衔接.py'))
compare = load('crack_compare_test', Path(__file__).with_name('对比健康裂纹缺齿TVMS.py'))


class GeometryTests(unittest.TestCase):
    def test_defaults_and_depth_definition(self):
        result = geometry.crack_slot_geometry()
        info = result['info']
        self.assertEqual(info['crack_tooth_idx'], 15)
        self.assertEqual(info['side'], 'ccw_left_flank')
        self.assertAlmostEqual(info['slot_width_mm'], 0.20)
        self.assertAlmostEqual(info['slot_axis_length_mm'],
                               0.5 * info['root_thickness_chord_mm'])
        self.assertGreater(info['slot_axis_length_mm'], 0.5)
        self.assertTrue(info['through_width_2d'])
        self.assertGreater(len(result['polygon']), 8)

    def test_rotation_and_inward_direction(self):
        offset = math.pi - 15 * 2 * math.pi / 95
        result = geometry.crack_slot_geometry(angle_offset=offset)
        info = result['info']
        a0 = 15 * 2 * math.pi / 95 + offset
        self.assertAlmostEqual(a0, math.pi)
        start = info['start_point_local']
        angle = math.atan2(start[1], start[0]) - a0
        self.assertGreater(math.sin(angle), 0)  # 健康ODB核验：全局-y受拉侧，+theta_root
        radial = start / np.linalg.norm(start)
        axis = (np.array(info['tip_center_local']) - np.array(start))
        self.assertLess(float(np.dot(axis, radial)), 0)

    def test_invalid_parameters(self):
        for config in ({'depth_fraction': 1.2}, {'width_mm': 0.5},
                       {'angle_deg': 0}, {'side': 'cw_right_flank'}):
            with self.assertRaises(ValueError):
                geometry.crack_slot_geometry(config=config)


class AbaqusImportTests(unittest.TestCase):
    """仅导入脚本并调用纯几何入口，不创建模型、不启动求解器。"""
    @classmethod
    def setUpClass(cls):
        constants = types.ModuleType('abaqusConstants')
        for name in ('COUNTERCLOCKWISE', 'TWO_D_PLANAR', 'DEFORMABLE_BODY', 'CARTESIAN',
                     'ON', 'FINITE', 'FRICTIONLESS', 'PENALTY', 'ISOTROPIC', 'OFF',
                     'HARD', 'DEFAULT', 'AUGMENTED_LAGRANGE', 'LINEAR', 'GLOBAL',
                     'SELF', 'KINEMATIC', 'WHOLE_SURFACE', 'STEP', 'FREED', 'UNIFORM',
                     'ANALYSIS', 'CPS4R', 'CPS4', 'CPS3', 'STANDARD', 'QUAD_DOMINATED',
                     'FREE', 'ADVANCING_FRONT', 'FINER'):
            setattr(constants, name, name)
        cae = types.ModuleType('caeModules')
        cae.__dict__.update(constants.__dict__)
        cae.mdb = types.SimpleNamespace(models={}, jobs={})
        sys.modules.update({'abaqusConstants': constants, 'caeModules': cae,
                            'abaqus': types.SimpleNamespace(mdb=cae.mdb),
                            'mesh': types.ModuleType('mesh'),
                            'part': types.SimpleNamespace(EdgeArray=lambda x: x)})
        cls.phase = load('crack_phase_import_test', SOURCE / '构建裂纹准静态啮合刚度_逐相位.py')

    def test_phase_convention_and_import(self):
        self.assertEqual(self.phase.CRACK_TOOTH_IDX, 15)
        self.assertEqual(self.phase.TOOTH_PITCH_DEG, 360 / 29)
        text = (SOURCE / '构建裂纹准静态啮合刚度_逐相位.py').read_text(encoding='utf-8')
        self.assertIn('offset2 = (math.pi - CRACK_TOOTH_IDX * 2.0 * math.pi / Z2', text)
        self.assertIn('offset1 = phase_rad + math.pi / Z1', text)
        self.assertIn("'ccw_left_flank'", text)

    def test_draw_slot_without_abaqus(self):
        class Sketch:
            def __init__(self):
                self.lines = []
            def Line(self, point1, point2):
                self.lines.append((point1, point2))
        sketch = Sketch()
        info = self.phase.base._crack.draw_crack_slot(sketch, angle_offset=0.2)
        self.assertEqual(info['side'], 'ccw_left_flank')
        self.assertEqual(len(sketch.lines), 11)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='_crack_test_', dir=Path(__file__).parent)
        self.root = Path(self.temp.name)
        self.pitch = 360 / 29
        phases = np.linspace(0, self.pitch, 61)
        healthy = pd.DataFrame({
            'phase_deg': phases, 'phase_rad': np.deg2rad(phases),
            'km_N_m': 100e6 + 10e6 * np.sin(2 * np.pi * phases / self.pitch),
            'ste_rad': 1e-4 + 1e-5 * np.cos(2 * np.pi * phases / self.pitch),
            'torque_Nmm': 10000.0,
        })
        self.healthy = self.root / 'healthy.csv'
        healthy.to_csv(self.healthy, index=False)
        self.results = self.root / 'results'
        self.results.mkdir()
        local_phases = np.linspace(-1.65 * self.pitch, 1.65 * self.pitch, 199)
        for i, phase in enumerate(local_phases):
            valid = i != 99
            path = self.results / ('TVMS_S1_Crack_T15_020mm_P%03d.csv' % i)
            pd.DataFrame([{
                'phase_deg': phase, 'phase_rad': math.radians(phase),
                'km_N_m': 80e6 if valid else 0.0, 'ste_rad': 2e-4,
                'valid': valid, 'contact_active': valid, 'torque_Nmm': 10000.0,
                'max_reaction_Nmm': 15000.0 if valid else 2000.0,
                'fit_point_count': 8 if valid else 0,
            }]).to_csv(path, index=False)
            Path(str(path) + '.json').write_text(json.dumps({
                'phase_deg': phase, 'converged': valid, 'exit_code': 0 if valid else 3,
            }), encoding='utf-8')

    def tearDown(self):
        self.temp.cleanup()

    def run_summary(self):
        return summary.run(summary.build_parser().parse_args([
            '--results-dir', str(self.results), '--healthy-csv', str(self.healthy),
            '--output-dir', str(self.root / 'output'), '--tooth-pitch-deg', str(self.pitch),
            '--window-start-deg', str(-1.65 * self.pitch),
            '--window-end-deg', str(1.65 * self.pitch), '--crack-center-deg', '0',
        ]))

    def test_summary_5700_sources_invalid_and_outputs(self):
        metadata = self.run_summary()
        output = self.root / 'output'
        full = pd.read_csv(output / 'TVMS_S1_裂纹_10Nm_全周期.csv')
        local = pd.read_csv(output / 'TVMS_S1_裂纹_10Nm_0.20mm.csv')
        self.assertEqual(len(full), 5700)
        self.assertEqual(len(local), 199)
        self.assertEqual(metadata['data_source_counts']['healthy_reused'], 5501)
        self.assertEqual(metadata['data_source_counts']['crack_calculated'], 198)
        self.assertEqual(metadata['data_source_counts']['crack_invalid'], 1)
        center = local[np.isclose(local.phase_deg, 0)].iloc[0]
        self.assertFalse(bool(center.valid))
        self.assertTrue(np.isnan(center.km_N_m))
        self.assertFalse(full.columns.duplicated().any())
        self.assertEqual(set(full.data_source), {'healthy_reused', 'crack_calculated', 'crack_invalid'})
        for name in ('TVMS_S1_裂纹_10Nm_0.20mm.npz', 'TVMS_S1_裂纹_10Nm_全周期.npz',
                     'TVMS_S1_裂纹_10Nm_摘要.json', 'TVMS_S1_裂纹_10Nm_质量表.csv',
                     'TVMS_S1_裂纹_10Nm_局部曲线.png', 'TVMS_S1_裂纹_10Nm_窗口衔接检查.png'):
            self.assertTrue((output / name).is_file(), name)

    def test_tvms_plot_units_are_mn_per_m(self):
        values = np.array([1.24e8, 1.8e8, 1.98e8])
        expected = np.array([124.0, 180.0, 198.0])
        self.assertTrue(np.allclose(summary.tvms_to_mn(values), expected))
        self.assertTrue(np.allclose(compare.tvms_to_mn(values), expected))
        self.assertEqual(summary.N_PER_MN, 1.0e6)
        self.assertEqual(compare.N_PER_MN, 1.0e6)

    def test_periodic_seam_uses_phase_zero(self):
        phases = np.array([-1e-15, 0.0, self.pitch, self.pitch + 1e-15])
        normalized = summary.normalized_phase(phases, self.pitch)
        self.assertTrue(np.all(normalized == 0.0))
        values = summary.interpolate_healthy(pd.read_csv(self.healthy),
                                             phases, self.pitch, ['km_N_m'])
        expected = float(pd.read_csv(self.healthy).iloc[0].km_N_m)
        self.assertTrue(np.allclose(values.km_N_m, expected))

    def test_phase_mapping_and_boundary_reference(self):
        self.run_summary()
        full = pd.read_csv(self.root / 'output/TVMS_S1_裂纹_10Nm_全周期.csv')
        center = 15.5 * self.pitch
        self.assertTrue(np.isclose(full.phase_deg.min(), 0))
        self.assertTrue(np.isclose(full.phase_deg.max(), 95 * self.pitch - self.pitch / 60))
        self.assertTrue(np.any(np.isclose(full.phase_deg, center)))
        result = boundary.check_boundaries(self.healthy,
            self.root / 'output/TVMS_S1_裂纹_10Nm_0.20mm.csv', self.pitch)
        for item in result['boundaries']:
            expected = float(np.interp((item['phase_deg'] + 0.5 * self.pitch) % self.pitch,
                                       np.linspace(0, self.pitch, 61),
                                       100e6 + 10e6 * np.sin(2 * np.pi * np.linspace(0, self.pitch, 61) / self.pitch)))
            self.assertAlmostEqual(item['healthy_km_N_m'], expected, places=5)

    def test_boundary_checker_detects_3pct_failure(self):
        self.run_summary()
        result = boundary.check_boundaries(self.healthy,
            self.root / 'output/TVMS_S1_裂纹_10Nm_0.20mm.csv', self.pitch)
        self.assertFalse(result['passed'])
        self.assertTrue(all(item['km_relative_error'] > 0.03 for item in result['boundaries']))

    def test_three_condition_plot(self):
        output = self.root / 'output'
        self.run_summary()
        full = pd.read_csv(output / 'TVMS_S1_裂纹_10Nm_全周期.csv')
        full.to_csv(self.root / 'crack.csv', index=False)
        full.to_csv(self.root / 'missing.csv', index=False)
        compare.plot_compare(self.healthy, self.root / 'crack.csv', self.root / 'missing.csv',
                             self.root / 'three.png')
        self.assertTrue((self.root / 'three.png').stat().st_size > 10000)
        full['aligned_phase_deg'] = full.phase_deg - 15.5 * self.pitch
        self.assertTrue(np.any(np.isclose(full.aligned_phase_deg, 0)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
