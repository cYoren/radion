# Stop and remove the radion scheduled tasks.
#
# The worker is stopped politely first: on Windows a signal is never delivered,
# so `radion worker --stop` writes the stop file the loop checks, and the worker
# finishes its current job before exiting. Killing the task mid-job is the
# fallback, not the method.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Radion,
    [string]$TaskPrefix = "radion",
    [int]$TimeoutSeconds = 120,
    [string]$WorkDir = ""
)

$ErrorActionPreference = "Continue"

# The stop file lives in the worker's work directory. Take it from the generated
# command file when there is one, so a stop issued from a different shell still
# reaches the running worker.
$generated = Join-Path $env:LOCALAPPDATA "radion\windows\run-worker.cmd"
if (-not $WorkDir -and (Test-Path $generated)) {
    $line = Select-String -Path $generated -Pattern 'set "RADION_WORK_DIR=(.*)"' |
        Select-Object -First 1
    if ($line) { $WorkDir = $line.Matches[0].Groups[1].Value }
    $cd = Select-String -Path $generated -Pattern '^cd /d "(.*)"' | Select-Object -First 1
    if (-not $WorkDir -and $cd) { $WorkDir = $cd.Matches[0].Groups[1].Value }
}
if ($WorkDir) { $env:RADION_WORK_DIR = $WorkDir; Write-Output "worker work dir: $WorkDir" }

Write-Output "asking the worker to stop after its current job..."
& $Radion worker --stop
for ($i = 0; $i -lt $TimeoutSeconds / 2; $i++) {
    $running = (Get-ScheduledTask -TaskName "$TaskPrefix-worker" -ErrorAction SilentlyContinue).State -eq "Running"
    if (-not $running) { break }
    Start-Sleep -Seconds 2
}

# `schtasks /end` stops the .cmd that Task Scheduler started, not the radion
# process it spawned, so the child has to be found and stopped by its own
# command line. Matched on the binary path plus the subcommand: never "all
# radion processes", which would kill someone's foreground run.
$subcommands = @{ serve = "serve"; worker = "worker"; mcp = "mcp --transport http" }

foreach ($name in @("serve", "worker", "mcp")) {
    $taskName = "$TaskPrefix-$name"
    $null = schtasks /end /tn $taskName 2>&1
    $null = schtasks /delete /tn $taskName /f 2>&1

    $needle = $subcommands[$name]
    $leftovers = Get-CimInstance Win32_Process -Filter "Name = 'radion.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like "*$needle*" -and $_.CommandLine -like "*$Radion*" }
    foreach ($process in $leftovers) {
        Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue
        Write-Output "stopped pid $($process.ProcessId) ($name)"
    }
    Write-Output "removed $taskName"
}
