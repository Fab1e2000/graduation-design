# 第一级 15 号齿根裂纹 TVMS/STE

只在本目录及 `分析/脚本/准静态裂纹/` 内修改；健康、缺齿脚本与数据保持只读。
本组脚本不自动运行 Abaqus，须由 Windows 端按以下顺序执行。

## 几何与相位约定

- 大齿轮 15 号齿，受拉侧 `ccw_left_flank`：健康 ODB 两侧齿根主应力核验后，槽从全局 -y
  侧（局部齿中心角 `+theta_root`）向齿根内部扩展。
- 默认 50% 齿根厚定义为**槽轴长度 / 齿根弦厚 = 0.50**，不是径向深度。
  45° 为槽轴与齿中心线夹角，槽宽 0.20 mm，槽尖圆角 0.05 mm。
- 2D 槽代表 15 mm 全齿宽贯穿 EDM 直槽；非贯穿裂纹不适用本组。
- 局部相位 0°：15 号裂纹齿中心位于连心线。
  `offset1=phi+pi/29`（小齿轮齿槽过线），`offset2=pi-15*2*pi/95-(29/95)*phi`。
- 全周期健康索引映射：`phase_global=phase_local+15.5*360/29`；
  健康周期查表相位为 `(phase_local+0.5*pitch) % pitch`。
- 默认局部窗口 `±1.65*pitch`，199 点，步长 `pitch/60`；核心窗口
  `±1.5*pitch`。与健康 60 点/齿距网格重合，全周期严格 5700 点。

## Windows 执行（仓库根目录 PowerShell）

```powershell
$repo = 'D:\Dev\abaSimu\graduation-design'
$src = Join-Path $repo '源码\准静态TVMS裂纹'
$work = 'D:\Dev\abaSimu\abaSimulation\tvms_s1_crack_t15_020'
$env:TVMS_SCRIPT_DIR = $src
# 建议先用 -20.4827586207;0;20.4827586207 三个代表相位试算。
& 'C:\SIMULIA\Commands\abaqus.bat' cae "noGUI=$(Join-Path $src '批量构建裂纹准静态相位.py')"
& (Join-Path $src '运行裂纹准静态相位并行.ps1') -Workdir $work -RepoDir $repo -Parallel 4 -Cpus 4
```

批量构建保留 `phase_manifest.csv` 与 `phase_manifest.csv.json`，记录输入/ODB
路径、几何、相位、网格、线程和负载。续跑时设置
`TVMS_BATCH_SKIP_EXISTING=1` 会保留旧 manifest 条目。
裂纹槽壁/槽尖局部网格默认 0.05 mm（`TVMS_CRACK_MESH_SIZE_MM`），几何槽尖圆角默认 0.05 mm（`TVMS_CRACK_TIP_RADIUS_MM`），两者解耦；齿面 0.20、常规齿根 0.30、本体 2.75 mm。
GENERAL/GLOBAL SELF 接触覆盖齿面与裂纹槽面；默认无摩擦硬接触。
代表相位必须人工检查：受拉侧、槽口张开、槽尖网格、主应力与刚度下降。

## 199相位四分片执行

正式输入按索引0～49、50～99、100～149、150～198分成4个独立目录并行构建；每个分片设置 `TVMS_BATCH_INDEX_START`、`TVMS_BATCH_LOCAL_COUNT`、`TVMS_BATCH_TOTAL_COUNT=199`。构建完成后，每个分片用 `运行裂纹准静态相位并行.ps1 -Parallel 1 -Cpus 4` 求解，4个分片同时运行即4路×4线程。各分片结果文件名含全局相位索引，不会重名。

## 受拉侧与网格对照

- 受拉侧不是仅靠运动学推测：健康基准P030（等效相位6.2069°）两侧齿根主应力表明，相位0全局-y侧受拉、+y侧受压；裂纹因此开在-y侧。
- `验证相位0裂纹开口与应力.py <odb> <json>` 检查槽口张开与槽周主应力。
- `导出裂纹应力场.py <odb> <npz>` 与 `绘制裂纹应力云图.py` 生成验证云图。
- 网格对照固定 `TVMS_CRACK_TIP_RADIUS_MM=0.05`，仅将 `TVMS_CRACK_MESH_SIZE_MM` 从0.05改为0.025。

## Mac 后处理（不运行 Abaqus）

```bash
.venv/bin/python 源码/准静态TVMS裂纹/汇总裂纹局部与全周期.py \
  --results-dir <Windows回流的results目录> \
  --healthy-csv 数据/准静态/TVMS_S1_健康_10Nm_0.20mm.csv \
  --output-dir 数据/准静态裂纹/正式 \
  --window-start-deg -20.482758620689655 --window-end-deg 20.482758620689655 \
  --crack-center-deg 0
.venv/bin/python 分析/脚本/准静态裂纹/检查裂纹窗口与健康衔接.py
.venv/bin/python 分析/脚本/准静态裂纹/对比健康裂纹缺齿TVMS.py
```

输出局部/全周期 CSV+NPZ、质量表、摘要、局部曲线、窗口边界图及三工况对比图。
无效或未计算相位保持 NaN、`valid=false`，绝不填零刚度。
边界 TVMS 相对偏差须 <3%，否则扩窗补算，不强行截断。

## 无 Abaqus 验证

```bash
.venv/bin/python -m py_compile 源码/准静态TVMS裂纹/*.py 分析/脚本/准静态裂纹/*.py
.venv/bin/python 分析/脚本/准静态裂纹/test_裂纹仿真.py
```
