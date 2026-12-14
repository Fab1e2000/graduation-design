# -*- coding: utf-8 -*-
"""
Abaqus 2024 啮合区高帧率慢动作应力云图专用作业构建脚本（Job-Missing-Anim）

物理模型与 Job-Missing-V3 100% 一致，仅将分析时长截断至第 1 次稳态缺齿冲击结束（0.1490 s），
并通过 TimePoint 在过啮合核心窗口 [0.1370, 0.1490] s 内以 50 μs 间隔（共 241 帧，等效 20000 fps 高速摄像）
密集输出全场节点位移 U 与单元 Von Mises 应力 S，用于合成“左：啮合应力云图+跟随齿号 | 右：四齿接触力实时轮询”慢动作动画。
"""
import os
import sys
from pathlib import Path

SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import 构建第一级齿轮健康与缺齿模型 as v3
from abaqus import mdb
from abaqusConstants import *

ANIM_WORKDIR = r'D:\Dev\abaSimu\abaSimulation\results_v3_anim'
T_ZOOM_START = 0.1370
T_ZOOM_END = 0.1490
DT_ZOOM = 0.00005  # 50 us -> 241 帧覆盖 12 ms（#13 -> #14 -> #15缺齿 -> #16猛撞 -> #17接手）


def build_anim_job():
    if not os.path.isdir(ANIM_WORKDIR):
        os.makedirs(ANIM_WORKDIR)
    os.chdir(ANIM_WORKDIR)

    # 覆盖时长与工作目录，其余几何/网格/接触/质量缩放/滤波与 v3 严格一致
    v3.WORKDIR = ANIM_WORKDIR
    v3.STEP_TIME = T_ZOOM_END
    v3.TRACKED_TEETH = [12, 13, 14, 15, 16, 17, 18]

    for jname in list(mdb.jobs.keys()):
        del mdb.jobs[jname]

    info_m = v3.build_single_model('Model-Missing-Anim', missing_tooth_idx=15)
    m = mdb.models['Model-Missing-Anim']

    # 生成密集采样时间点表：t=0.0 初始帧 + [0.1370, 0.1490] s 每 50 us 一帧
    pts = [(0.0, )]
    n_frames = int(round((T_ZOOM_END - T_ZOOM_START) / DT_ZOOM)) + 1
    for i in range(n_frames):
        ti = round(T_ZOOM_START + i * DT_ZOOM, 7)
        pts.append((ti, ))

    m.TimePoint(name='TP-Zoom-240', points=tuple(pts))
    m.fieldOutputRequests['F-Output-1'].setValues(
        variables=('S', 'U'),
        timePoint='TP-Zoom-240',
        timeMarks=OFF,
    )

    for old_name in list(mdb.models.keys()):
        if old_name != 'Model-Missing-Anim':
            del mdb.models[old_name]

    jname = 'Job-Missing-Anim'
    j = mdb.Job(
        name=jname,
        model='Model-Missing-Anim',
        description='High-FPS Mises stress animation around steady missing-tooth impact #1 (0.137-0.149 s, dt=50 us)',
        type=ANALYSIS,
        numCpus=v3.NUM_CPUS,
        numDomains=v3.NUM_CPUS,
        multiprocessingMode=DEFAULT,
        explicitPrecision=DOUBLE_PLUS_PACK,
        nodalOutputPrecision=SINGLE,
    )
    j.writeInput(consistencyChecking=OFF)

    cae_path = os.path.join(ANIM_WORKDIR, 'stage1_gearbox_anim.cae')
    mdb.saveAs(pathName=cae_path)
    print('[DONE_ANIM_BUILD]', {'job': jname, 'frames': len(pts), 'info': info_m})


if __name__ == '__main__':
    build_anim_job()
