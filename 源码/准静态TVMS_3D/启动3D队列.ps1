param(
    [Parameter(Mandatory=$true)][string]$Manifest,
    [Parameter(Mandatory=$true)][string]$Root,
    [int]$Parallel = 2,
    [int]$Cpus = 4,
    [string]$Deadline = "2026-12-15T17:30:00+08:00",
    [string]$Python = "C:\Users\n015\AppData\Local\Programs\Python\Python311\python.exe"
)
$ErrorActionPreference = "Stop"
$script = Join-Path $PSScriptRoot "运行3D相位.py"
foreach ($path in @($Python, $script, $Manifest, $Root)) {
    if (-not (Test-Path $path)) { throw "Path not found: $path" }
    if ($path -match "\s") { throw "WMI detached mode requires paths without whitespace: $path" }
}
$Root = (Resolve-Path $Root).Path
# WMI provider对含引号的中文路径兼容性较差；本工程路径均不含空格。
$cmd = $Python + ' -u ' + $script + ' --manifest ' + $Manifest + ' --root ' + $Root + ' --parallel ' + $Parallel + ' --cpus ' + $Cpus + ' --deadline ' + $Deadline
$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd; CurrentDirectory=$Root}
if ($result.ReturnValue -ne 0) { throw "WMI process creation failed: $($result.ReturnValue)" }
Write-Output ("QUEUE_PID=" + $result.ProcessId)
Write-Output ("RUNNER_LOG=" + (Join-Path $Root "runner.log"))
