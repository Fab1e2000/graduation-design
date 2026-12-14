<#
Windows 端阶段 B（方案二：完整 120 点/齿距，三工况合计 735 相位）全自动串跑脚本。
- 健康组（healthy）：133 相位（索引 -6..126，覆盖 1 齿距 + 两端 5% 余量）
- 齿根裂纹组（crack）：301 相位（索引 -120..180，-12.41° ~ +18.62°，完整包住故障区并留足两端 >3° 健康衔接区）
- 单齿缺失组（missing）：301 相位（索引 -120..180，同网格严格对齐）

特性：
1. 固定网格逐相位旋转 + 啮合扇区 ±5.5 齿局部 0.05 mm 加密（零精度损失、提速 ~40%）；
2. 4 路并行 × 4 线程，BelowNormal 优先级（静音模式/后台友好）；
3. 每完一个工况立刻自动导出全部原始 M-θ 曲线到仓库 数据\准静态2D_正式\<case>\原始曲线；
4. 完整断点续跑 + 失败单相位自动重试 1 次 + 实时写入 stageB_status.json 供远程查看进度。
#>
param(
    [string]$RepoRoot = "D:\Dev\abaSimu\graduation-design",
    [string]$WorkRoot = "D:\Dev\abaSimu\abaSimulation\tvms_s1_2d_v2_formal",
    [string]$AbaqusBat = "C:\SIMULIA\Commands\abaqus.bat",
    [int]$MaxParallel = 4,
    [int]$CpusPerJob = 4
)

$ErrorActionPreference = "Stop"
$ScriptDir = Join-Path $RepoRoot "代码\准静态2D"
$OutDataRoot = Join-Path $RepoRoot "数据\准静态2D_正式"
New-Item -ItemType Directory -Force -Path $WorkRoot | Out-Null
New-Item -ItemType Directory -Force -Path $OutDataRoot | Out-Null

$LogFile = Join-Path $WorkRoot "stageB_master.log"
$StatusFile = Join-Path $WorkRoot "stageB_status.json"

function Write-Log([string]$Msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Msg
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

function Test-CompletedJob([string]$Dir, [string]$JobName) {
    $sta = Join-Path $Dir ($JobName + ".sta")
    $odb = Join-Path $Dir ($JobName + ".odb")
    if (-not ((Test-Path $sta) -and (Test-Path $odb))) { return $false }
    $text = Get-Content -Path $sta -Raw -ErrorAction SilentlyContinue
    return ($text -match "THE ANALYSIS HAS (BEEN COMPLETED|COMPLETED SUCCESSFULLY)")
}

function Update-Status([hashtable]$State) {
    $State["updated_at"] = (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
    [System.IO.File]::WriteAllText($StatusFile, ($State | ConvertTo-Json -Depth 5), [System.Text.UTF8Encoding]::new($false))
}

$PitchDeg = 360.0 / 29.0
$StepDeg = $PitchDeg / 120.0

function New-PhaseList([string]$Prefix, [string]$Group, [int]$StartIdx, [int]$EndIdx) {
    $list = @()
    for ($k = $StartIdx; $k -le $EndIdx; $k++) {
        $tag = if ($k -lt 0) { "M{0:D3}" -f [math]::Abs($k) } else { "P{0:D3}" -f $k }
        $list += @{
            job_name = "{0}_{1}" -f $Prefix, $tag
            group = $Group
            phase_index = $k
            phase_deg = [math]::Round($k * $StepDeg, 8)
        }
    }
    return $list
}

$Cases = @(
    @{
        case = "healthy"
        prefix = "S1_2DF_H120"
        start_idx = -6
        end_idx = 126
        refine_g1 = 5.5
        refine_g2 = 5.5
    },
    @{
        case = "crack"
        prefix = "S1_2DF_C120"
        start_idx = -120
        end_idx = 180
        refine_g1 = 5.5
        refine_g2 = 5.5
    },
    @{
        case = "missing"
        prefix = "S1_2DF_M120"
        start_idx = -120
        end_idx = 180
        refine_g1 = 5.5
        refine_g2 = 5.5
    }
)

$TotalAll = 133 + 301 + 301
$GlobalDone = 0
$GlobalFailed = 0
$GlobalStart = Get-Date
$CaseProgress = @{}
foreach ($c in $Cases) { $CaseProgress[$c.case] = "pending" }

Write-Log "=== 启动阶段 B 正式全量高分辨率 2D（120点/齿距，三工况合计 $TotalAll 相位，${MaxParallel}路×${CpusPerJob}核）==="

foreach ($c in $Cases) {
    $caseName = $c.case
    $CaseProgress[$caseName] = "building"
    $caseDir = Join-Path $WorkRoot $caseName
    $rawOutDir = Join-Path $OutDataRoot (Join-Path $caseName "原始曲线")
    New-Item -ItemType Directory -Force -Path $caseDir | Out-Null
    New-Item -ItemType Directory -Force -Path $rawOutDir | Out-Null

    # ASCII 脚本副本
    $asciiBuild = Join-Path $caseDir "_build_2dv2.py"
    $asciiExport = Join-Path $caseDir "_export_2dv2.py"
    Copy-Item -Path (Join-Path $ScriptDir "构建高分辨率2D.py") -Destination $asciiBuild -Force
    Copy-Item -Path (Join-Path $ScriptDir "导出原始曲线.py") -Destination $asciiExport -Force
    Copy-Item -Path (Join-Path $ScriptDir "裂纹几何函数.py") -Destination (Join-Path $caseDir "裂纹几何函数.py") -Force

    $phases = New-PhaseList -Prefix $c.prefix -Group "${caseName}_120" -StartIdx $c.start_idx -EndIdx $c.end_idx
    $manifestObj = @{
        case = $caseName
        tooth_size_mm = 0.05
        root_size_mm = 0.08
        body_size_mm = 2.75
        n_flank = 60
        max_inc = 0.01
        cpus = $CpusPerJob
        refine_half_teeth_g1 = $c.refine_g1
        refine_half_teeth_g2 = $c.refine_g2
        phases = $phases
    }
    $mPath = Join-Path $caseDir "manifest_${caseName}.json"
    [System.IO.File]::WriteAllText($mPath, ($manifestObj | ConvertTo-Json -Depth 6), [System.Text.UTF8Encoding]::new($false))

    # 1. 构建缺失的 INP（固定网格一次划完，再批量旋转写出）
    $missingBuild = @()
    foreach ($p in $phases) {
        if (-not (Test-Path (Join-Path $caseDir ($p.job_name + ".inp")))) {
            $missingBuild += $p
        }
    }

    if ($missingBuild.Count -gt 0) {
        Write-Log "[$caseName] 构建固定网格与 $($missingBuild.Count)/$($phases.Count) 个 INP..."
        $buildManifest = $manifestObj.Clone()
        $buildManifest["phases"] = $missingBuild
        $bmPath = Join-Path $caseDir "manifest_${caseName}_todo.json"
        [System.IO.File]::WriteAllText($bmPath, ($buildManifest | ConvertTo-Json -Depth 6), [System.Text.UTF8Encoding]::new($false))

        $env:TVMS2D_SCRIPT_DIR = $caseDir
        $env:TVMS2D_WORKDIR = $caseDir
        $env:TVMS2D_MANIFEST_JSON = $bmPath
        $pBuild = Start-Process -FilePath $AbaqusBat -ArgumentList @("cae", "noGUI=$asciiBuild") -WorkingDirectory $caseDir -Wait -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $caseDir "build.out.log") -RedirectStandardError (Join-Path $caseDir "build.err.log")

        $stillMissing = 0
        foreach ($p in $missingBuild) {
            if (-not (Test-Path (Join-Path $caseDir ($p.job_name + ".inp")))) { $stillMissing++ }
        }
        if ($stillMissing -gt 0) {
            Write-Log "[$caseName] ERROR: 构建失败，仍缺失 $stillMissing 个 INP，终止该工况"
            $CaseProgress[$caseName] = "build_failed"
            Update-Status @{ current_case=$caseName; global_done=$GlobalDone; global_total=$TotalAll; global_failed=$GlobalFailed; cases=$CaseProgress }
            exit 1
        }
        Write-Log "[$caseName] 固定网格与全部 INP 构建完成！"
    } else {
        Write-Log "[$caseName] 全部 $($phases.Count) 个 INP 已就绪，跳过构建。"
    }

    # 2. 4 路并行求解（含断点续跑与自动重试 1 次）
    $CaseProgress[$caseName] = "solving"
    $Queue = New-Object System.Collections.Queue
    $RetryMap = @{}
    $caseDone = 0
    $caseFailed = 0
    $caseSolveDurations = New-Object System.Collections.Generic.List[double]

    foreach ($p in $phases) {
        if (Test-CompletedJob -Dir $caseDir -JobName $p.job_name) {
            $caseDone++
            $GlobalDone++
        } else {
            $Queue.Enqueue($p.job_name)
        }
    }
    Write-Log "[$caseName] 待求解 $($Queue.Count) / $($phases.Count)（已完成跳过 $caseDone）"

    $Running = @()
    Update-Status @{ current_case=$caseName; case_done=$caseDone; case_total=$phases.Count; global_done=$GlobalDone; global_total=$TotalAll; global_failed=$GlobalFailed; cases=$CaseProgress }

    while ($Queue.Count -gt 0 -or $Running.Count -gt 0) {
        $StillRunning = @()
        foreach ($entry in $Running) {
            if ($entry.Proc.HasExited) {
                $elapsed = [math]::Round(((Get-Date) - $entry.Start).TotalSeconds, 1)
                $ok = Test-CompletedJob -Dir $caseDir -JobName $entry.Job
                if ($ok) {
                    $caseDone++
                    $GlobalDone++
                    $caseSolveDurations.Add($elapsed)
                    if (($caseDone % 10 -eq 0) -or ($Queue.Count -eq 0)) {
                        $avgSec = [math]::Round(($caseSolveDurations | Measure-Object -Average).Average, 1)
                        $remJobs = $TotalAll - $GlobalDone
                        $etaHr = [math]::Round(($remJobs * $avgSec / $MaxParallel) / 3600.0, 2)
                        Write-Log "[$caseName] 进度 $caseDone/$($phases.Count) | 总进度 $GlobalDone/$TotalAll | 单相位均耗 ${avgSec}s | 预计剩余 ~${etaHr}h"
                    }
                    Update-Status @{
                        current_case = $caseName
                        case_done = $caseDone
                        case_total = $phases.Count
                        global_done = $GlobalDone
                        global_total = $TotalAll
                        global_failed = $GlobalFailed
                        avg_job_sec = if ($caseSolveDurations.Count -gt 0) { [math]::Round(($caseSolveDurations | Measure-Object -Average).Average, 1) } else { 0 }
                        cases = $CaseProgress
                    }
                } else {
                    $tries = if ($RetryMap.ContainsKey($entry.Job)) { $RetryMap[$entry.Job] } else { 0 }
                    if ($tries -lt 1) {
                        $RetryMap[$entry.Job] = $tries + 1
                        Write-Log "[$caseName] WARN: $($entry.Job) 未收敛/异常退出（耗时 ${elapsed}s），清理锁文件后自动重试第 1 次"
                        Remove-Item (Join-Path $caseDir ($entry.Job + ".lck")) -Force -ErrorAction SilentlyContinue
                        $Queue.Enqueue($entry.Job)
                    } else {
                        $caseFailed++
                        $GlobalFailed++
                        Write-Log "[$caseName] ERROR: $($entry.Job) 重试后仍失败（耗时 ${elapsed}s）"
                    }
                }
            } else {
                $StillRunning += $entry
            }
        }
        $Running = $StillRunning

        while ($Running.Count -lt $MaxParallel -and $Queue.Count -gt 0) {
            $jn = $Queue.Dequeue()
            Remove-Item (Join-Path $caseDir ($jn + ".lck")) -Force -ErrorAction SilentlyContinue
            $argsList = @("job=$jn", "input=$jn.inp", "cpus=$CpusPerJob", "double=both", "interactive", "ask_delete=OFF")
            $proc = Start-Process -FilePath $AbaqusBat -ArgumentList $argsList -WorkingDirectory $caseDir -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $caseDir "$jn.stdout.log") -RedirectStandardError (Join-Path $caseDir "$jn.stderr.log")
            try { $proc.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::BelowNormal } catch {}
            $Running += [PSCustomObject]@{ Job = $jn; Proc = $proc; Start = (Get-Date) }
            Start-Sleep -Seconds 2
        }

        if ($Running.Count -gt 0) {
            Start-Sleep -Seconds 5
        }
    }

    # 3. 自动导出本工况全部原始 M-θ 曲线
    $CaseProgress[$caseName] = "exporting"
    Write-Log "[$caseName] 求解结束（成功 $caseDone，失败 $caseFailed），开始批量导出原始 M-θ 曲线..."
    $exported = 0
    $exportFailed = 0
    foreach ($p in $phases) {
        $jn = $p.job_name
        $curveCsv = Join-Path $rawOutDir ($jn + "_曲线.csv")
        $summaryJson = Join-Path $rawOutDir ($jn + "_summary.json")
        if ((Test-Path $curveCsv) -and (Test-Path $summaryJson)) {
            $exported++
            continue
        }
        $odbPath = Join-Path $caseDir ($jn + ".odb")
        $metaPath = Join-Path $caseDir ($jn + "_meta.json")
        if (-not (Test-Path $odbPath)) {
            $exportFailed++
            continue
        }
        $tmpCsv = Join-Path $caseDir ($jn + "_curve_tmp.csv")
        $tmpJson = Join-Path $caseDir ($jn + "_summary_tmp.json")
        $pExp = Start-Process -FilePath $AbaqusBat -ArgumentList @("python", $asciiExport, $odbPath, $metaPath, $tmpCsv, $tmpJson) -WorkingDirectory $caseDir -Wait -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $caseDir "$jn.export.out.log") -RedirectStandardError (Join-Path $caseDir "$jn.export.err.log")
        if ($pExp.ExitCode -eq 0 -and (Test-Path $tmpCsv) -and (Test-Path $tmpJson)) {
            Copy-Item -Path $tmpCsv -Destination $curveCsv -Force
            Copy-Item -Path $tmpJson -Destination $summaryJson -Force
            $rawObj = Get-Content -Path $summaryJson -Raw -Encoding UTF8 | ConvertFrom-Json
            $rawObj.curve_csv = ($jn + "_曲线.csv")
            [System.IO.File]::WriteAllText($summaryJson, ($rawObj | ConvertTo-Json -Depth 4), [System.Text.UTF8Encoding]::new($false))
            $exported++
        } else {
            $exportFailed++
        }
    }
    $CaseProgress[$caseName] = if ($caseFailed -eq 0 -and $exportFailed -eq 0) { "completed" } else { "completed_with_errors" }
    Write-Log "[$caseName] 导出完成：成功 $exported / $($phases.Count)，导出失败 $exportFailed"
    Update-Status @{ current_case=$caseName; global_done=$GlobalDone; global_total=$TotalAll; global_failed=$GlobalFailed; cases=$CaseProgress }
}

$TotalHr = [math]::Round(((Get-Date) - $GlobalStart).TotalHours, 2)
Write-Log "=== 阶段 B 全部三工况结束！总成功 $GlobalDone / $TotalAll，失败 $GlobalFailed，总耗时 ${TotalHr} 小时 ==="
Update-Status @{ current_case="all_done"; global_done=$GlobalDone; global_total=$TotalAll; global_failed=$GlobalFailed; total_hours=$TotalHr; cases=$CaseProgress }
