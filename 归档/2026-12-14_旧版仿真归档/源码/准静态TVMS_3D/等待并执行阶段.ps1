param(
    [Parameter(Mandatory=$true)][int]$WaitPid,
    [Parameter(Mandatory=$true)][string]$Config,
    [Parameter(Mandatory=$true)][string]$Python
)
$ErrorActionPreference = "Stop"
Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue
$master = Join-Path $PSScriptRoot "运行阶段序列.py"
& $Python -u $master --config $Config
