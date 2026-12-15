# Windows: run serve, worker and the MCP HTTP endpoint as scheduled tasks.
#
# Task Scheduler rather than a Windows service: a service needs an
# administrator to install and a password for the account it runs as, while a
# scheduled task at logon runs as the user who owns the data. `sc.exe` and
# NSSM both want the same privileges, and NSSM is a third-party binary.
#
#   powershell -ExecutionPolicy Bypass -File deploy\windows\install-service.ps1 `
#       -Radion "C:\Users\me\radion\.venv\Scripts\radion.exe" `
#       -WorkDir "C:\Users\me\radion\var\work" `
#       -Env @{ RADION_DATABASE_URL="postgresql+psycopg://radion:radion@127.0.0.1:55432/radion" }
#
# Each task runs a generated .cmd file that sets the environment and then starts
# radion, so the task definition itself carries no secrets and no quoting.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Radion,
    [string]$WorkDir = "$env:LOCALAPPDATA\radion\work",
    [int]$Port = 8811,
    [int]$McpPort = 8812,
    [hashtable]$Env = @{},
    [string]$TaskPrefix = "radion"
)

# Native commands (schtasks) write to stderr for the ordinary case of "the task
# does not exist yet", and PowerShell 5.1 turns that into a terminating error
# under "Stop". Failures that matter are checked explicitly instead.
$ErrorActionPreference = "Continue"
$installDir = Join-Path $env:LOCALAPPDATA "radion\windows"
New-Item -ItemType Directory -Force -Path $installDir, $WorkDir | Out-Null

$commands = [ordered]@{
    "serve"  = @("serve", "--host", "127.0.0.1", "--port", "$Port")
    "worker" = @("worker")
    "mcp"    = @("mcp", "--transport", "http", "--host", "127.0.0.1", "--port", "$McpPort")
}

foreach ($name in $commands.Keys) {
    $cmdPath = Join-Path $installDir "run-$name.cmd"
    $lines = @("@echo off", "cd /d `"$WorkDir`"")
    foreach ($key in $Env.Keys) { $lines += "set `"$key=$($Env[$key])`"" }
    $lines += "`"$Radion`" $($commands[$name] -join ' ')"
    $lines += "exit /b %ERRORLEVEL%"
    Set-Content -Path $cmdPath -Value $lines -Encoding ascii

    $taskName = "$TaskPrefix-$name"
    $null = schtasks /delete /tn $taskName /f 2>&1
    # at logon, as this user, no password stored: the task inherits the session
    # that owns the data directory.
    schtasks /create /tn $taskName /tr "`"$cmdPath`"" /sc onlogon /rl limited /f | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "schtasks /create failed for $taskName" }
    Write-Output "registered $taskName -> $cmdPath"
}

Write-Output ""
Write-Output "Start now:    schtasks /run /tn $TaskPrefix-serve"
Write-Output "Stop worker:  & '$Radion' worker --stop"
Write-Output "Remove all:   powershell -ExecutionPolicy Bypass -File deploy\windows\uninstall-service.ps1"
