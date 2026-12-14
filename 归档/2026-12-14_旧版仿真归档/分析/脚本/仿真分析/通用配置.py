# -*- coding: utf-8 -*-
"""健康/缺齿仿真分析通用工况配置。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from 数据读取 import (
    SIM_HEALTHY_DATA_DIR,
    SIM_HEALTHY_GRAPH_DIR,
    SIM_IMPACT_CENTERS,
    SIM_MISSING_DATA_DIR,
    SIM_MISSING_GRAPH_DIR,
)

工况配置 = {
    "健康": {
        "数据文件": "仿真_健康_30Hz_12800Hz.csv",
        "表格目录": SIM_HEALTHY_DATA_DIR,
        "图形目录": SIM_HEALTHY_GRAPH_DIR,
        "显示名": "健康",
        "缺齿": False,
        "冲击时刻": [],
        "表": {
            1: "仿真步骤1_健康四通道基础体检表.csv",
            2: "仿真步骤2_健康时域特征表.csv",
            3: "仿真步骤3_健康频域特征基线表.csv",
            4: "仿真步骤4_健康包络特征基线表.csv",
            5: "仿真步骤5_健康时频平稳性基线表.csv",
        },
        "图": {
            1: (
                "仿真步骤1_图1_四通道全时段波形与启动段剔除.png",
                "仿真步骤1_图2_时间步长检查与啮合周期细节.png",
            ),
            2: (
                "仿真步骤2_图1_四通道有量纲与无量纲指标对比.png",
                "仿真步骤2_图2_加速度概率分布与峭度直觉.png",
            ),
            3: (
                "仿真步骤3_图1_四通道全频谱_0至6400Hz.png",
                "仿真步骤3_图2_啮合频率边频带基线放大.png",
            ),
            4: (
                "仿真步骤4_图1_包络解调过程演示_RP2_A2.png",
                "仿真步骤4_图2_四通道健康包络谱基线_0至60Hz.png",
            ),
            5: (
                "仿真步骤5_图1_四通道STFT时频图_0至6400Hz.png",
                "仿真步骤5_图2_主力通道RP2_A2时频与能量演化.png",
            ),
        },
    },
    "缺齿": {
        "数据文件": "仿真_缺齿_30Hz_12800Hz.csv",
        "表格目录": SIM_MISSING_DATA_DIR,
        "图形目录": SIM_MISSING_GRAPH_DIR,
        "显示名": "缺齿",
        "缺齿": True,
        "冲击时刻": SIM_IMPACT_CENTERS,
        "表": {
            1: "仿真步骤1_缺齿四通道基础体检表.csv",
            2: "仿真步骤2_缺齿时域特征表.csv",
            3: "仿真步骤3_缺齿频域特征表.csv",
            4: "仿真步骤4_缺齿包络特征表.csv",
            5: "仿真步骤5_缺齿时频平稳性特征表.csv",
        },
        "图": {
            1: (
                "仿真步骤1_缺齿_图1_四通道全时段波形与启动段剔除.png",
                "仿真步骤1_缺齿_图2_时间步长检查与啮合周期细节.png",
            ),
            2: (
                "仿真步骤2_缺齿_图1_四通道有量纲与无量纲指标对比.png",
                "仿真步骤2_缺齿_图2_加速度概率分布与峭度直觉.png",
            ),
            3: (
                "仿真步骤3_缺齿_图1_四通道全频谱_0至6400Hz.png",
                "仿真步骤3_缺齿_图2_啮合频率边频带放大.png",
            ),
            4: (
                "仿真步骤4_缺齿_图1_包络解调过程演示_RP2_A2.png",
                "仿真步骤4_缺齿_图2_四通道缺齿包络谱_0至60Hz.png",
            ),
            5: (
                "仿真步骤5_缺齿_图1_四通道STFT时频图_0至6400Hz.png",
                "仿真步骤5_缺齿_图2_主力通道RP2_A2时频与能量演化.png",
            ),
        },
    },
}


def 获取工况(名称: str) -> dict:
    try:
        return 工况配置[名称]
    except KeyError as exc:
        raise ValueError(f"未知工况: {名称}") from exc


def 获取命令行工况() -> dict:
    parser = argparse.ArgumentParser(description="选择仿真分析工况：健康 或 缺齿")
    parser.add_argument("--工况", choices=tuple(工况配置), required=True)
    return 获取工况(parser.parse_args().工况)
