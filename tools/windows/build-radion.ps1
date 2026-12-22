<#
  build-radion.ps1  -  Medhub: Microsoft Store package (.msix) for Radion

  What it does, in order:
    1. Checks for what the build needs and installs only what is missing:
         - Git                 (winget: Git.Git)
         - Node.js 22          (winget: OpenJS.NodeJS.22)   builds the window and the screens
         - uv                  (winget: astral-sh.uv)       fetches the pinned Python packages
         - makeappx.exe        (part of the Windows SDK; the C++ build tools installed by
                                build-games.ps1 usually bring it, otherwise
                                winget: Microsoft.WindowsSDK.10.0.26100)
    2. Downloads Radion (branch chore/windows-store, public) into %USERPROFILE%\medhub-build\radion,
       at the exact commit that passed the installed-app test in CI ($Commit below).
    3. Builds the Store package with the repository's own tool:
         tools\bundle.py --target windows-x86_64 --msix
       It downloads pinned, checksummed copies of Python 3.12, PostgreSQL 17 and
       Electron, so nothing else gets installed on this PC. About 1 GB of downloads
       the first time; the result is about 400 MB.
    4. Starts the unpacked app (Radion.exe) once and checks by itself that its runtime and
       database answer, with a test data folder that it deletes afterwards. No questions.
    5. Copies the package to Desktop\medhub-msix\Radion.msix and opens that folder.
       Then tell Claude it is done.

  Safe to run again: it skips what is already installed and builds the same commit.
  Windows may ask for permission up to three times while it installs Git, Node.js and
  the Windows SDK; answer Yes each time.

  Run:  powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\Downloads\build-radion.ps1"
#>

$ErrorActionPreference = 'Stop'
try {

$Repo     = 'https://github.com/cYoren/radion.git'
$Branch   = 'chore/windows-store'
# The commit whose package passed CI: built, test-signed, installed, started and
# smoke-tested as a standard user. Change it only together with a new CI run.
# (The copy kept in the repository holds a placeholder here; the copy handed out has the id.)
$Commit   = '__COMMIT__'
$WorkRoot = Join-Path $env:USERPROFILE 'medhub-build'
$RepoDir  = Join-Path $WorkRoot 'radion'
# Short output folder: Python packages have deep paths and Windows limits paths to 260 characters.
$BuildOut = Join-Path $env:SystemDrive 'rmx'
$OutDir   = Join-Path ([Environment]::GetFolderPath('Desktop')) 'medhub-msix'

if ($Commit -notmatch '^[0-9a-f]{40}$') { throw "The commit in this script is not a full commit id: $Commit" }

function Say($text)  { Write-Host ''; Write-Host "==> $text" -ForegroundColor Cyan }
function Ok($text)   { Write-Host "    $text" -ForegroundColor Green }
function Warn($text) { Write-Host "    $text" -ForegroundColor Yellow }

function Run([string]$exe, [string[]]$arguments, [int[]]$okCodes = @(0)) {
  & $exe @arguments
  if ($okCodes -notcontains $LASTEXITCODE) { throw "'$exe $($arguments -join ' ')' failed (exit code $LASTEXITCODE)" }
}

function Refresh-Path {
  $machine = [Environment]::GetEnvironmentVariable('Path', 'Machine')
  $user    = [Environment]::GetEnvironmentVariable('Path', 'User')
  $env:Path = "$machine;$user"
  $uvBin = Join-Path $env:USERPROFILE '.local\bin'
  if (Test-Path $uvBin) { $env:Path = "$uvBin;$env:Path" }
}

function Need-Winget {
  if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    throw "winget was not found. Install 'App Installer' from the Microsoft Store, then run this script again."
  }
}

function Winget-Install([string]$id, [string]$label, [string]$command) {
  if (Get-Command $command -ErrorAction SilentlyContinue) { Ok "${label}: already installed"; return }
  Need-Winget
  Warn "${label}: installing (winget $id)"
  Run 'winget' @('install', '--id', $id, '-e', '--source', 'winget',
                 '--accept-package-agreements', '--accept-source-agreements') @(0, 3010)
  Refresh-Path
  if (-not (Get-Command $command -ErrorAction SilentlyContinue)) {
    throw "$label was installed but cannot be found yet. Close PowerShell, open it again and rerun the script."
  }
  Ok "${label}: installed"
}

function Find-MakeAppx {
  $cmd = Get-Command makeappx -ErrorAction SilentlyContinue
  if ($cmd) { return $cmd.Source }
  $kits = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin'
  if (-not (Test-Path $kits)) { return $null }
  $found = Get-ChildItem -Path $kits -Filter makeappx.exe -Recurse -ErrorAction SilentlyContinue |
           Where-Object { $_.Directory.Name -eq 'x64' } |
           Sort-Object { [version]$_.Directory.Parent.Name } -ErrorAction SilentlyContinue |
           Select-Object -Last 1
  if ($found) { return $found.FullName }
  return $null
}

# ---- 1. Prerequisites ----------------------------------------------------------
Say 'Checking what the build needs'
Refresh-Path
Winget-Install 'Git.Git'           'Git'          'git'
Winget-Install 'OpenJS.NodeJS.22'  'Node.js 22'   'npm'
Winget-Install 'astral-sh.uv'      'uv'           'uv'

$makeappx = Find-MakeAppx
if ($makeappx) {
  Ok "makeappx: found ($makeappx)"
} else {
  Need-Winget
  Warn 'makeappx: installing the Windows SDK (winget Microsoft.WindowsSDK.10.0.26100, about 2 GB).'
  Warn 'Windows asks for permission once; answer Yes.'
  Run 'winget' @('install', '--id', 'Microsoft.WindowsSDK.10.0.26100', '-e', '--source', 'winget',
                 '--accept-package-agreements', '--accept-source-agreements') @(0, 3010)
  $makeappx = Find-MakeAppx
  if (-not $makeappx) { throw 'The Windows SDK finished but makeappx.exe was not found. Run the script again.' }
  Ok "makeappx: installed ($makeappx)"
}
$env:MAKEAPPX = $makeappx
# makepri.exe (it indexes the icons for every display scale) ships next to makeappx.exe.
$makepri = Join-Path (Split-Path $makeappx) 'makepri.exe'
if (-not (Test-Path $makepri)) { throw "makepri.exe was not found next to $makeappx. Install the Windows SDK and run the script again." }
$env:MAKEPRI = $makepri

# ---- 2. Download Radion --------------------------------------------------------
Say 'Downloading Radion'
New-Item -ItemType Directory -Force -Path $WorkRoot, $OutDir | Out-Null
if (Test-Path (Join-Path $RepoDir '.git')) {
  Run 'git' @('-C', $RepoDir, 'fetch', 'origin', $Branch)
} else {
  Run 'git' @('-c', 'core.longpaths=true', 'clone', '--branch', $Branch, $Repo, $RepoDir)
}
Run 'git' @('-C', $RepoDir, 'config', 'core.longpaths', 'true')
Run 'git' @('-C', $RepoDir, 'checkout', '--force', '--detach', $Commit)
Run 'git' @('-C', $RepoDir, 'clean', '-fdx', '-e', 'node_modules', '-e', '.bundle-cache')
$head = (git -C $RepoDir rev-parse HEAD).Trim()
if ($head -ne $Commit) { throw "Expected commit $Commit but have $head." }
Ok "Commit $($head.Substring(0, 7))"

# ---- 3. Build ------------------------------------------------------------------
Say 'Installing the build tools for the window and the screens (npm ci)'
$env:ELECTRON_SKIP_BINARY_DOWNLOAD = '1'   # bundle.py fetches its own pinned Electron
Push-Location (Join-Path $RepoDir 'desktop'); try { Run 'npm.cmd' @('ci', '--no-audit', '--no-fund') } finally { Pop-Location }
Push-Location (Join-Path $RepoDir 'client');  try { Run 'npm.cmd' @('ci', '--no-audit', '--no-fund') } finally { Pop-Location }

Say 'Building the Store package (first run downloads about 1 GB; 10 to 20 minutes)'
if (Test-Path $BuildOut) { Remove-Item -Recurse -Force $BuildOut }
Push-Location $RepoDir
try {
  Run 'uv' @('run', '--no-project', '--python', '3.12', 'python', 'tools/bundle.py',
             '--target', 'windows-x86_64', '--msix', '--out', $BuildOut)
} finally { Pop-Location }

$package = Get-ChildItem -Path $BuildOut -Filter 'Radion-*-x64.msix' | Select-Object -First 1
if (-not $package) { throw "The build finished but no .msix was found in $BuildOut." }
Ok "$($package.Name): $([math]::Round($package.Length / 1MB)) MB"

# ---- 4. Start it once ----------------------------------------------------------
$exe = Join-Path $BuildOut 'radion-msix\Radion.exe'
$runtimeDir = Join-Path $BuildOut 'radion-msix\resources\runtime'
$trial = Join-Path $env:TEMP ('radion-check-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
Say 'Starting Radion once to check that it works (up to 3 minutes)'
Warn 'A "Radion" window opens and closes by itself. Nothing to click.'
$started = $false
$env:RADION_DESKTOP_ROOT = $trial
try {
  $proc = Start-Process -FilePath $exe -PassThru
  $state = Join-Path $trial 'run\desktop.json'
  $deadline = (Get-Date).AddSeconds(180)
  $port = $null
  while (-not $port -and (Get-Date) -lt $deadline) {
    Start-Sleep 2
    if (Test-Path $state) { try { $port = (Get-Content $state -Raw | ConvertFrom-Json).http_port } catch {} }
  }
  while ($port -and -not $started -and (Get-Date) -lt $deadline) {
    try { $started = (Invoke-WebRequest "http://127.0.0.1:$port/healthz" -UseBasicParsing -TimeoutSec 5).StatusCode -eq 200 } catch { Start-Sleep 2 }
  }
} finally {
  Remove-Item Env:\RADION_DESKTOP_ROOT -ErrorAction SilentlyContinue
  # Close the window the normal way first, so Radion shuts its database down cleanly.
  Get-Process -Name 'Radion' -ErrorAction SilentlyContinue | ForEach-Object { $_.CloseMainWindow() | Out-Null }
  for ($i = 0; $i -lt 15 -and (Get-Process -Name 'Radion' -ErrorAction SilentlyContinue); $i++) { Start-Sleep 1 }
  Get-Process -Name 'Radion' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
  # The runtime (Python) and its database (PostgreSQL) stop with the window; wait for
  # them, then delete the test data (kept when the check failed, for its logs).
  for ($i = 0; $i -lt 30; $i++) {
    $left = Get-Process -Name python, postgres, pg_ctl -ErrorAction SilentlyContinue |
            Where-Object { $_.Path -and $_.Path.StartsWith($runtimeDir, [StringComparison]::OrdinalIgnoreCase) }
    if (-not $left) { break }
    if ($i -eq 20) { $left | Stop-Process -Force -ErrorAction SilentlyContinue }
    Start-Sleep 1
  }
  if ($started) { Remove-Item -Recurse -Force $trial -ErrorAction SilentlyContinue }
}

# ---- 5. Copy the package -------------------------------------------------------
$target = Join-Path $OutDir 'Radion.msix'
Copy-Item -Force $package.FullName $target
Say 'Done'
Ok "Package: $target"
if ($started) {
  Ok 'Radion started and answered. All done: tell Claude it has finished.'
} else {
  Warn 'Radion did not start within 3 minutes. Tell Claude, and do not upload the package.'
  Warn "The check's logs are kept in $trial\logs"
}
Start-Process explorer.exe $OutDir
} catch {
  Write-Host ''
  Write-Host "Something went wrong: $_" -ForegroundColor Red
  Write-Host 'Tell Claude what this window says.' -ForegroundColor Yellow
} finally {
  Write-Host ''
  Read-Host 'Press Enter to close this window'
}
