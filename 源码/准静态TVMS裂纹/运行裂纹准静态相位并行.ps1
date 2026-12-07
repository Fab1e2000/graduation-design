param(
    [Parameter(Mandatory=$true)]
    [string]$Workdir,
    [Parameter(Mandatory=$true)]
    [string]$RepoDir,
    [int]$Parallel = 4,
    [int]$Cpus = 4
)

$ErrorActionPreference = "Stop"
$abaqus = "C:\SIMULIA\Commands\abaqus.bat"
$exporter = Join-Path $RepoDir "源码\准静态TVMS裂纹\导出裂纹准静态啮合刚度.py"
$manifestPath = Join-Path $Workdir "phase_manifest.csv"
$resultDir = Join-Path $Workdir "results"
$statusPath = Join-Path $Workdir "run_status.csv"

if (-not (Test-Path $manifestPath)) {
    throw "Manifest not found: $manifestPath"
}
New-Item -ItemType Directory -Force -Path $resultDir | Out-Null
$manifest = Import-Csv -Path $manifestPath | Sort-Object { [int]$_.index }
$status = New-Object System.Collections.Generic.List[object]

function Test-CompletedJob {
    param([string]$JobName)
    $sta = Join-Path $Workdir ($JobName + ".sta")
    if (-not (Test-Path $sta)) { return $false }
    $text = Get-Content -Path $sta -Raw -ErrorAction SilentlyContinue
    return ($text -match "THE ANALYSIS HAS (BEEN COMPLETED|COMPLETED SUCCESSFULLY)")
}

for ($offset = 0; $offset -lt $manifest.Count; $offset += $Parallel) {
    $group = @($manifest | Select-Object -Skip $offset -First $Parallel)
    $running = @()

    foreach ($item in $group) {
        $jobName = $item.job_name
        if (Test-CompletedJob -JobName $jobName) {
            Write-Output "[SKIP COMPLETED] $jobName"
            $status.Add([pscustomobject]@{ job_name=$jobName; phase_deg=$item.phase_deg; exit_code=0; completed=$true; note="already completed" })
            continue
        }

        $stdout = Join-Path $Workdir ($jobName + ".run.out.log")
        $stderr = Join-Path $Workdir ($jobName + ".run.err.log")
        $arguments = @("job=$jobName", "interactive", "cpus=$Cpus")
        $process = Start-Process -FilePath $abaqus -ArgumentList $arguments -WorkingDirectory $Workdir -PassThru -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        $running += [pscustomobject]@{ Item=$item; Process=$process }
        Write-Output ("[START] {0} phase={1} deg pid={2}" -f $jobName, $item.phase_deg, $process.Id)
    }

    foreach ($entry in $running) {
        $entry.Process.WaitForExit()
        $completed = Test-CompletedJob -JobName $entry.Item.job_name
        $exitCode = $entry.Process.ExitCode
        Write-Output ("[DONE] {0} exit={1} completed={2}" -f $entry.Item.job_name, $exitCode, $completed)
        $status.Add([pscustomobject]@{
            job_name=$entry.Item.job_name
            phase_deg=$entry.Item.phase_deg
            exit_code=$exitCode
            completed=$completed
            note=""
        })
    }
}

$status | Export-Csv -Path $statusPath -NoTypeInformation -Encoding UTF8

foreach ($item in $manifest) {
    $jobName = $item.job_name
    $odb = Join-Path $Workdir ($jobName + ".odb")
    $csv = Join-Path $resultDir ($jobName + ".csv")
    if (-not (Test-Path $odb)) {
        Write-Output "[EXPORT SKIP] no ODB: $jobName"
        continue
    }
    if (Test-Path $csv) {
        Write-Output "[EXPORT SKIP] exists: $jobName"
        continue
    }
    $exportLog = Join-Path $resultDir ($jobName + ".export.log")
    & $abaqus python $exporter $odb $csv tvms_disp $item.phase_deg $item.tooth_size_mm *> $exportLog
    if (Test-Path $csv) {
        Write-Output "[EXPORT DONE] $jobName"
    } else {
        Write-Output "[EXPORT FAILED] $jobName"
    }
}

# 将求解退出码/完成状态回填到逐相位 sidecar，供汇总质量表使用。
$statusByJob = @{}
foreach ($entry in $status) { $statusByJob[$entry.job_name] = $entry }
foreach ($item in $manifest) {
    $csv = Join-Path $resultDir ($item.job_name + ".csv")
    $json = $csv + ".json"
    if ((Test-Path $csv) -and (Test-Path $json) -and $statusByJob.ContainsKey($item.job_name)) {
        $row = Get-Content -Path $json -Raw -Encoding UTF8 | ConvertFrom-Json
        $entry = $statusByJob[$item.job_name]
        $row | Add-Member -NotePropertyName exit_code -NotePropertyValue ([int]$entry.exit_code) -Force
        $row | Add-Member -NotePropertyName converged -NotePropertyValue ([bool]$entry.completed) -Force
        $row | Add-Member -NotePropertyName reached_target_torque -NotePropertyValue ([bool]$entry.completed) -Force
        $row | ConvertTo-Json -Depth 10 | Set-Content -Path $json -Encoding UTF8
    }
}
Write-Output "[DONE_PARALLEL_RUN] status=$statusPath results=$resultDir"
