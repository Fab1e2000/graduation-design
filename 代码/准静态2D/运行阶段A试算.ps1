<#
Windows 端阶段 A（17 个关键相位）高分辨率 2D 一键建模、4 路并行求解与原始曲线导出脚本。
严格在独立工作目录 D:\Dev\abaSimu\abaSimulation\tvms_s1_2d_v2_pilot 下运行，不触碰历史归档目录。
#>
param(
    [string]$RepoRoot = "D:\Dev\abaSimu\graduation-design",
    [string]$WorkDir = "D:\Dev\abaSimu\abaSimulation\tvms_s1_2d_v2_pilot",
    [string]$AbaqusBat = "C:\SIMULIA\Commands\abaqus.bat",
    [int]$MaxParallel = 4,
    [int]$CpusPerJob = 4
)

$ErrorActionPreference = "Stop"
$ScriptDir = Join-Path $RepoRoot "代码\准静态2D"
$RawOutDir = Join-Path $RepoRoot "数据\准静态2D_试算\原始曲线"
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
New-Item -ItemType Directory -Force -Path $RawOutDir | Out-Null

# 将脚本复制为纯 ASCII 文件名放入工作目录，规避 Abaqus CLI 对中文路径的兼容性隐患
$AsciiBuild = Join-Path $WorkDir "_build_2dv2.py"
$AsciiExport = Join-Path $WorkDir "_export_2dv2.py"
Copy-Item -Path (Join-Path $ScriptDir "构建高分辨率2D.py") -Destination $AsciiBuild -Force
Copy-Item -Path (Join-Path $ScriptDir "导出原始曲线.py") -Destination $AsciiExport -Force
Copy-Item -Path (Join-Path $ScriptDir "裂纹几何函数.py") -Destination (Join-Path $WorkDir "裂纹几何函数.py") -Force

$LogFile = Join-Path $WorkDir "stageA_master.log"
function Write-Log([string]$Msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Msg
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

function Test-CompletedJob([string]$JobName) {
    $sta = Join-Path $WorkDir ($JobName + ".sta")
    $odb = Join-Path $WorkDir ($JobName + ".odb")
    if (-not ((Test-Path $sta) -and (Test-Path $odb))) { return $false }
    $text = Get-Content -Path $sta -Raw -ErrorAction SilentlyContinue
    return ($text -match "THE ANALYSIS HAS (BEEN COMPLETED|COMPLETED SUCCESSFULLY)")
}

Write-Log "=== 开始阶段 A 高分辨率 2D 试算（固定网格 + 0.05mm + 100步）==="

$ManifestSpecs = @(
    @{
        name = "manifest_healthy_005.json"
        data = @{
            case = "healthy"
            tooth_size_mm = 0.05
            root_size_mm = 0.08
            body_size_mm = 2.75
            n_flank = 60
            max_inc = 0.01
            cpus = $CpusPerJob
            refine_half_teeth_g2 = 7.5
            phases = @(
                @{ job_name = "S1_2DV2_H005_DT01"; group = "healthy_005"; phase_deg = -4.000000 }
                @{ job_name = "S1_2DV2_H005_DT02"; group = "healthy_005"; phase_deg = -3.896552 }
                @{ job_name = "S1_2DV2_H005_DT03"; group = "healthy_005"; phase_deg = -3.793103 }
                @{ job_name = "S1_2DV2_H005_DT04"; group = "healthy_005"; phase_deg = -3.689655 }
                @{ job_name = "S1_2DV2_H005_DT05"; group = "healthy_005"; phase_deg = -3.586207 }
                @{ job_name = "S1_2DV2_H005_DT06"; group = "healthy_005"; phase_deg = -3.482759 }
                @{ job_name = "S1_2DV2_H005_ST01"; group = "healthy_005"; phase_deg =  2.482759 }
                @{ job_name = "S1_2DV2_H005_ST02"; group = "healthy_005"; phase_deg =  2.689655 }
            )
        }
    },
    @{
        name = "manifest_healthy_0035.json"
        data = @{
            case = "healthy"
            tooth_size_mm = 0.035
            root_size_mm = 0.06
            body_size_mm = 2.75
            n_flank = 60
            max_inc = 0.01
            cpus = $CpusPerJob
            refine_half_teeth_g2 = 6.5
            phases = @(
                @{ job_name = "S1_2DV2_H0035_DT03"; group = "healthy_0035"; phase_deg = -3.793103 }
                @{ job_name = "S1_2DV2_H0035_ST01"; group = "healthy_0035"; phase_deg =  2.482759 }
            )
        }
    },
    @{
        name = "manifest_missing_005.json"
        data = @{
            case = "missing"
            tooth_size_mm = 0.05
            root_size_mm = 0.08
            body_size_mm = 2.75
            n_flank = 60
            max_inc = 0.01
            cpus = $CpusPerJob
            refine_half_teeth_g2 = 7.5
            phases = @(
                @{ job_name = "S1_2DV2_M005_P01"; group = "missing_005"; phase_deg = 2.275862 }
                @{ job_name = "S1_2DV2_M005_P02"; group = "missing_005"; phase_deg = 2.482759 }
                @{ job_name = "S1_2DV2_M005_P03"; group = "missing_005"; phase_deg = 2.689655 }
                @{ job_name = "S1_2DV2_M005_P04"; group = "missing_005"; phase_deg = 2.896552 }
                @{ job_name = "S1_2DV2_M005_P05"; group = "missing_005"; phase_deg = 3.103448 }
            )
        }
    },
    @{
        name = "manifest_crack_005.json"
        data = @{
            case = "crack"
            tooth_size_mm = 0.05
            root_size_mm = 0.08
            body_size_mm = 2.75
            n_flank = 60
            max_inc = 0.01
            cpus = $CpusPerJob
            refine_half_teeth_g2 = 7.5
            phases = @(
                @{ job_name = "S1_2DV2_C005_P00";  group = "crack_005"; phase_deg = 0.000000 }
                @{ job_name = "S1_2DV2_C005_ST01"; group = "crack_005"; phase_deg = 2.482759 }
            )
        }
    }
)

$AllJobs = @()
foreach ($spec in $ManifestSpecs) {
    $mPath = Join-Path $WorkDir $spec.name
    $jsonText = $spec.data | ConvertTo-Json -Depth 6
    [System.IO.File]::WriteAllText($mPath, $jsonText, [System.Text.UTF8Encoding]::new($false))

    $needBuild = $false
    foreach ($p in $spec.data.phases) {
        $AllJobs += $p.job_name
        if (-not (Test-Path (Join-Path $WorkDir ($p.job_name + ".inp")))) {
            $needBuild = $true
        }
    }

    if ($needBuild) {
        Write-Log "构建固定网格与 INP: $($spec.name)"
        $env:TVMS2D_SCRIPT_DIR = $WorkDir
        $env:TVMS2D_WORKDIR = $WorkDir
        $env:TVMS2D_MANIFEST_JSON = $mPath
        $outLog = Join-Path $WorkDir ($spec.name + ".build.out.log")
        $errLog = Join-Path $WorkDir ($spec.name + ".build.err.log")
        $pBuild = Start-Process -FilePath $AbaqusBat -ArgumentList @("cae", "noGUI=$AsciiBuild") -WorkingDirectory $WorkDir -Wait -PassThru -WindowStyle Hidden -RedirectStandardOutput $outLog -RedirectStandardError $errLog
        $missingInp = @()
        foreach ($p in $spec.data.phases) {
            if (-not (Test-Path (Join-Path $WorkDir ($p.job_name + ".inp")))) {
                $missingInp += $p.job_name
            }
        }
        if ($pBuild.ExitCode -ne 0 -or $missingInp.Count -gt 0) {
            Write-Log "ERROR: 构建失败 $($spec.name) exit=$($pBuild.ExitCode) 缺失INP=$($missingInp -join ',')"
            exit 1
        }
        Write-Log "构建成功: $($spec.name) ($($spec.data.phases.Count) 个 INP)"
    } else {
        Write-Log "跳过构建（INP 已存在）: $($spec.name)"
    }
}

Write-Log "全部 INP 就绪，共 $($AllJobs.Count) 个作业，开始 $MaxParallel 路并行求解..."

$Running = @()
$Queue = New-Object System.Collections.Queue
foreach ($jn in $AllJobs) {
    if (Test-CompletedJob -JobName $jn) {
        Write-Log "跳过已完成求解: $jn"
    } else {
        $Queue.Enqueue($jn)
    }
}

while ($Queue.Count -gt 0 -or $Running.Count -gt 0) {
    $StillRunning = @()
    foreach ($entry in $Running) {
        if ($entry.Proc.HasExited) {
            $elapsed = [math]::Round(((Get-Date) - $entry.Start).TotalSeconds, 1)
            $ok = Test-CompletedJob -JobName $entry.Job
            Write-Log "求解结束: $($entry.Job) | exit=$($entry.Proc.ExitCode) | sta_ok=$ok | 耗时=${elapsed}s"
        } else {
            $StillRunning += $entry
        }
    }
    $Running = $StillRunning

    while ($Running.Count -lt $MaxParallel -and $Queue.Count -gt 0) {
        $jn = $Queue.Dequeue()
        Write-Log "启动求解: $jn (cpus=$CpusPerJob)"
        $argsList = @("job=$jn", "input=$jn.inp", "cpus=$CpusPerJob", "double=both", "interactive", "ask_delete=OFF")
        $proc = Start-Process -FilePath $AbaqusBat -ArgumentList $argsList -WorkingDirectory $WorkDir -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $WorkDir "$jn.stdout.log") -RedirectStandardError (Join-Path $WorkDir "$jn.stderr.log")
        $Running += [PSCustomObject]@{ Job = $jn; Proc = $proc; Start = (Get-Date) }
        Start-Sleep -Seconds 2
    }

    if ($Running.Count -gt 0) {
        Start-Sleep -Seconds 5
    }
}

Write-Log "开始从 ODB 导出原始 M-θ 曲线..."
$failedExports = 0
foreach ($jn in $AllJobs) {
    $odbPath = Join-Path $WorkDir ($jn + ".odb")
    $metaPath = Join-Path $WorkDir ($jn + "_meta.json")
    $curveCsv = Join-Path $RawOutDir ($jn + "_曲线.csv")
    $summaryJson = Join-Path $RawOutDir ($jn + "_summary.json")
    if (-not (Test-Path $odbPath)) {
        Write-Log "ERROR: 缺少 ODB: $jn"
        $failedExports++
        continue
    }
    # 导出至 ASCII 临时路径再移入中文目录，避免 Abaqus Python 编码差异
    $tmpCsv = Join-Path $WorkDir ($jn + "_curve_tmp.csv")
    $tmpJson = Join-Path $WorkDir ($jn + "_summary_tmp.json")
    $pExp = Start-Process -FilePath $AbaqusBat -ArgumentList @("python", $AsciiExport, $odbPath, $metaPath, $tmpCsv, $tmpJson) -WorkingDirectory $WorkDir -Wait -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $WorkDir "$jn.export.out.log") -RedirectStandardError (Join-Path $WorkDir "$jn.export.err.log")
    $code = $pExp.ExitCode
    if ($code -ne 0 -or -not (Test-Path $tmpCsv)) {
        Write-Log "ERROR: 导出失败: $jn (exit=$code)"
        $failedExports++
    } else {
        Copy-Item -Path $tmpCsv -Destination $curveCsv -Force
        Copy-Item -Path $tmpJson -Destination $summaryJson -Force
        # 修正 summary.json 中的 curve_csv 字段为最终中文文件名
        $rawObj = Get-Content -Path $summaryJson -Raw -Encoding UTF8 | ConvertFrom-Json
        $rawObj.curve_csv = ($jn + "_曲线.csv")
        [System.IO.File]::WriteAllText($summaryJson, ($rawObj | ConvertTo-Json -Depth 4), [System.Text.UTF8Encoding]::new($false))
    }
}

if ($failedExports -gt 0) {
    Write-Log "=== 阶段 A 结束，但有 $failedExports 个作业导出失败 ==="
    exit 1
}

Write-Log "=== 阶段 A 全部 $($AllJobs.Count) 个相位求解与原始曲线导出完成 ==="
