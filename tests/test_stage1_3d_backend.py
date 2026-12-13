# -*- coding: utf-8 -*-
"""Stage1 2D 兼容与可选 3D 后端回归测试（3D 数据均为临时合成 CSV）。"""
from __future__ import annotations

import hashlib
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "源码" / "集中参数模型"))

from 参数配置 import Stage1Config
import 啮合激励 as excitation
from 啮合激励 import load_stage1_fe_table

ARRAY_FIELDS = (
    "phase_rad", "km_n_m", "ka_n_m", "ste_m", "egap_m",
    "degap_dphi_m_rad", "a1_n_m", "a2_n_m2",
)


def write_3d(path: Path, n: int, case: str = "healthy") -> pd.DataFrame:
    pitches = 1 if case == "healthy" else 95
    period = pitches * 2.0 * math.pi / 29.0
    phase = np.arange(n, dtype=float) * period / n
    idx = np.arange(n, dtype=float)
    # 高频非平滑值用于证明 3D 路径没有 FFT / 低通 / floor。
    km = 8.0e7 + 1.0e6 * np.sin(1.7 * idx) + 17.0 * idx
    ka = 1.05e8 + 2.0e6 * np.cos(1.3 * idx)
    ste_mm = 0.01 + 0.004 * np.sin(2.1 * idx)
    theta = 2.0e-5 * np.sin(0.9 * idx)
    frame = pd.DataFrame({
        "phase_deg": np.degrees(phase), "phase_rad": phase,
        "km_N_m": km, "km_secant_N_m": ka,
        "theta_contact_rad": theta, "ste_mm": ste_mm,
        "valid": True, "contact_active": idx % 3 != 0,
    })
    frame.to_csv(path, index=False)
    return frame


class Stage1BackendTests(unittest.TestCase):
    def test_default_2d_arrays_unchanged(self):
        expected = {
            "healthy": "7479a515941e36a1308f3bbd1d572592c92a6d0c17915d985461fa2a0a4f0612",
            "crack": "2c49f8d5ef58f2d4f973f16fddd3db408c2ffec8089386b9626aa14f44e8723d",
            "missing": "6864fe99ad67f17a3a2b076ad57e7a9f122f9742e423754649b174fcade0ba71",
        }
        for case, digest in expected.items():
            with self.subTest(case=case):
                table = load_stage1_fe_table(case)
                payload = b"".join(getattr(table, key).tobytes() for key in ARRAY_FIELDS)
                self.assertEqual(hashlib.sha256(payload).hexdigest(), digest)
                self.assertEqual((table.backend, table.model_dimension), ("2d_fe", "2d"))

    def test_3d_direct_absolute_values_and_wrap(self):
        for backend, n in (("3d_fe_120", 120), ("3d_fe_60", 60)):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "synthetic.csv"
                frame = write_3d(source, n)
                frame = pd.read_csv(source)  # 比较实际 CSV 往返值，避免文本序列化末位差异。
                table = load_stage1_fe_table(
                    "healthy", Stage1Config(fe_backend=backend, fe_3d_path=source),
                )
                self.assertEqual((table.n_pts, table.n_pts_per_pitch), (n, n))
                self.assertEqual((table.backend, table.model_dimension), (backend, "3d"))
                self.assertEqual(table.mesh_profile_scale, 1.0)
                self.assertEqual(table.source_path, str(source.resolve()))
                self.assertEqual(table.source_sha256, hashlib.sha256(source.read_bytes()).hexdigest())
                np.testing.assert_array_equal(table.km_n_m, frame["km_N_m"].to_numpy())
                np.testing.assert_array_equal(table.ka_n_m, frame["km_secant_N_m"].to_numpy())
                np.testing.assert_array_equal(table.ste_m, frame["ste_mm"].to_numpy() * 1e-3)
                np.testing.assert_array_equal(
                    table.egap_m,
                    frame["theta_contact_rad"].to_numpy() * Stage1Config().g1.base_radius,
                )
                np.testing.assert_allclose(
                    table.a2_n_m2,
                    (table.ka_n_m - table.km_n_m) / np.maximum(0.45 * table.ste_m, 1e-9),
                )
                np.testing.assert_allclose(
                    table.a1_n_m,
                    np.maximum(table.ka_n_m - table.a2_n_m2 * table.ste_m, 0.25 * table.ka_n_m),
                )
                # 样本点、跨周期与负相位均正确回绕，不读取周期终点。
                base = np.arange(n, dtype=float) * table.dphase
                km, ste = table.eval_array(base)
                np.testing.assert_allclose(km, table.km_n_m, rtol=1e-12, atol=1e-6)
                np.testing.assert_allclose(ste, table.ste_m, rtol=1e-12, atol=1e-15)
                for turns in (-3, -1, 1, 4):
                    km2, ste2 = table.eval_array(base + turns * table.period_rad)
                    np.testing.assert_allclose(km2, km, rtol=1e-12, atol=1e-6)
                    np.testing.assert_allclose(ste2, ste, rtol=1e-12, atol=1e-15)
                mid_km, _ = table.eval_scalar(table.period_rad - 0.5 * table.dphase)
                self.assertAlmostEqual(mid_km, 0.5 * (table.km_n_m[-1] + table.km_n_m[0]))

    def test_3d_fault_full_cycle_sizes(self):
        cases = (
            ("crack", "3d_fe_120", 11400), ("missing", "3d_fe_120", 11400),
            ("crack", "3d_fe_60", 5700), ("missing", "3d_fe_60", 5700),
        )
        for case, backend, n in cases:
            with self.subTest(case=case, backend=backend), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "fault.csv"
                write_3d(source, n, case)
                table = load_stage1_fe_table(
                    case, Stage1Config(fe_backend=backend, fe_3d_path=source),
                )
                self.assertEqual(table.n_pts, n)
                self.assertAlmostEqual(table.period_rad, 95.0 * 2.0 * math.pi / 29.0)
                self.assertLess(table.phase_rad[-1], table.period_rad)

    def test_explicit_path_requires_explicit_3d_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "必须显式选择"):
                load_stage1_fe_table(
                    "healthy", Stage1Config(fe_3d_path=Path(tmp) / "x.csv"),
                )

    def test_default_3d_filenames_and_case_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            (data_dir / "准静态3D").mkdir()
            healthy_120 = data_dir / "准静态3D" / "TVMS_S1_3D_健康_10Nm_120pt.csv"
            healthy_60 = data_dir / "准静态3D" / "TVMS_S1_3D_健康_10Nm_60pt.csv"
            crack = data_dir / "准静态3D" / "TVMS_S1_3D_裂纹_10Nm_全周期.csv"
            write_3d(healthy_120, 120)
            write_3d(healthy_60, 60)
            write_3d(crack, 5700, "crack")
            with patch.object(excitation, "DATA_DIR", data_dir):
                self.assertEqual(
                    load_stage1_fe_table("healthy", Stage1Config(fe_backend="3d_fe_120")).n_pts,
                    120,
                )
                self.assertEqual(
                    load_stage1_fe_table("healthy", Stage1Config(fe_backend="3d_fe_60")).n_pts,
                    60,
                )
                table = load_stage1_fe_table(
                    "crack",
                    Stage1Config(fe_backend="3d_fe_60", fe_3d_paths={"crack": crack}),
                )
                self.assertEqual((table.n_pts, table.source_path), (5700, str(crack.resolve())))

    def test_missing_3d_file_never_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "未回退 2D"):
                load_stage1_fe_table(
                    "healthy",
                    Stage1Config(fe_backend="3d_fe_120", fe_3d_path=Path(tmp) / "absent.csv"),
                )

    def test_bad_3d_csv_fails_immediately(self):
        for fault in ("count", "nonuniform", "closed", "nonfinite", "invalid", "bad_bool", "missing_column"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "bad.csv"
                frame = write_3d(source, 120)
                if fault == "count":
                    frame = frame.iloc[:-1]
                elif fault == "nonuniform":
                    frame.loc[5, "phase_rad"] += 1e-4
                    frame.loc[5, "phase_deg"] += math.degrees(1e-4)
                elif fault == "closed":
                    frame.loc[119, "phase_rad"] = 2.0 * math.pi / 29.0
                    frame.loc[119, "phase_deg"] = 360.0 / 29.0
                elif fault == "nonfinite":
                    frame.loc[7, "km_N_m"] = np.inf
                elif fault == "invalid":
                    frame.loc[9, "valid"] = False
                elif fault == "bad_bool":
                    frame["contact_active"] = frame["contact_active"].astype(object)
                    frame.loc[9, "contact_active"] = "unknown"
                elif fault == "missing_column":
                    frame = frame.drop(columns=["ste_mm"])
                frame.to_csv(source, index=False)
                with self.assertRaises(ValueError):
                    load_stage1_fe_table(
                        "healthy", Stage1Config(fe_backend="3d_fe_120", fe_3d_path=source),
                    )


if __name__ == "__main__":
    unittest.main()
