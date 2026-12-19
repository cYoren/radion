# Desktop release checklist

No public download link is published for a build that has not passed every box below
on a clean Windows machine and a clean macOS machine. A box is ticked by a
command that was run and its output pasted into the release PR, never by
reading the code. It is the same rule as the store apps' release gate: nobody
ships a build nobody saw running.

"Clean" means: a user account that is **not** an administrator, with no Python,
no PostgreSQL and no previous radion data directory. On a shared test machine,
create a fresh standard user rather than uninstalling anything (that is how
`ricam5` is used: the `radtest` account; `ricar` is an administrator and is not
a valid test user).

## Private Windows x64 test candidate

Use `Radion-Setup-0.1.1-x64.exe` from the private handoff. Setup installs for the
current Windows user under `%LOCALAPPDATA%\Programs\Radion`. Start Radion from the
Start menu. Its bundled Python and PostgreSQL start automatically, and the
Assistant start screen opens in Electron. **Radion → Open in browser** opens the
same assistant in the default browser. OHIF remains a separate viewer for configured
archive installations.

1. Import `radion-synthetic-study.zip` from the worklist. When findings appear,
   switch between the two axial series and back. Select **Distance** and click
   two points in the image. Optionally use **Seed Seg** on a synthetic nodule.
   Use **Download SEG/SR** to save the annotations and **Findings** to accept a
   synthetic finding.
2. To exercise approval, put `core: ask` in `permissions.yaml` under the data
   folder shown in the worklist. Run the Scripted reader, approve its pending
   request, and open its replay. Quit through **Radion → Quit**.
3. Start Radion again and check that the study is still present. Quit before
   running Setup again. Uninstall removes the application, while the study data
   lives separately under `%LOCALAPPDATA%\radion`. Use a fresh account or an
   isolated `RADION_DESKTOP_ROOT` when collecting test evidence on a shared PC.

This is an unsigned private test candidate; SmartScreen behavior must be
observed on a downloaded copy. No certificate or public release is part of
this handoff.

On `ricam5`, `radtest` had no active desktop session. The host denied
registration of a limited S4U task (`0x80070005`), and direct SSH as `radtest`
was unavailable. Standard-user install, uninstall/reinstall persistence, native
Windows window launch, and downloaded-file SmartScreen remain unverified.

### Verification

- `Radion-Setup-0.1.1-x64.exe`: built from
  `82e9544df5c460b9cc926e527f5aaa798fb3ef7a`, 418,005,770 bytes (about 399 MiB),
  SHA-256 `6184c08638f155f5e53d4520fdd5ca3d1243a5b7d0f6ec12038602892ede5bcd`.
  The NSIS setup loader is PE32; the extracted Electron, Python, and PostgreSQL
  executables are PE32+ x64. The extracted `build-commit.txt` and the changed
  runtime files match the source. On `ricam5`, PowerShell confirmed both handoff
  checksums and reported the installer as `NotSigned`.
- The synthetic ZIP has one generated CT study with 120 and 8 slices in its two
  series. It is 35,551,042 bytes, SHA-256
  `673918e3d1af6254bac1d7ee019cc3a15d2ebeda3656874a2bfa965c29c635c2`.
- Headless Chromium and Electron 44.9.3 on Linux imported the ZIP and switched
  between the two series. Each placed a 39.936 mm caliper and grew a nodule
  segmentation. Each downloaded a ZIP that parsed as DICOM SEG and Comprehensive
  3D SR with the correct study UID and distance. Each accepted a finding,
  approved the Scripted reader, and cleared the approval prompt. Chromium opened
  the replay and cancelled a separate run while approval was pending.
- The Reading Room showed **Send to DICOM archive** when the desktop runtime
  had an explicit DICOMweb URL and hid it on an offline install. Local ZIP
  download was available in both cases.
- Electron kept one process group across duplicate launches. On quit the Python
  state file was cleaned up and `pg_ctl status` reported PostgreSQL stopped.
  Relaunch displayed the imported study in the worklist; quitting again stopped
  the runtime. These are Linux runtime results, separate from Windows installer
  inspection.
- A deterministic local model fixture exercised the actual API and PostgreSQL:
  SSE reconnect from a cursor, a hard process restart at an approval question,
  one successful claim under concurrent approvals, cancellation, and replay. It
  verified that recovery did not repeat the model turn or earlier finding write.
  Dropping the first model response left the run interrupted without a scripted
  fallback, finding, or report.
- Local verification: 45 focused tests passed; the final model-disconnect fix
  was followed by another 14 session-restart and permission passes. Ruff, client
  typecheck, and both builds passed. GitHub Actions stopped before execution
  because of the account billing/spending limit.

## 1. Build, from one commit

```sh
python tools/bundle.py --target windows-x86_64
python tools/bundle.py --target windows-x86_64 --installer
python tools/bundle.py --target windows-x86_64 --msix   # on Windows, Microsoft Store
python tools/bundle.py --target macos-arm64
python tools/bundle.py --target linux-x86_64
```

The installer build needs NSIS (`makensis` on `PATH`), Node, and the dependencies
from both `desktop/package-lock.json` and `client/package-lock.json`. It embeds
the exact Git commit in `build-commit.txt` and prints its size and SHA-256.

The Microsoft Store package (`--msix`) is the same tree with
`desktop/msix/AppxManifest.xml` (Partner Center identity `Medhub.Radion`) and
its logos. It needs `makeappx.exe` from the Windows SDK, ships unsigned because
the Store signs it, and leaves the unpacked tree in `dist/radion-msix/` so
`Radion.exe` there can be launched before the package is uploaded.

- [ ] all three builds run from the same commit; paste the last line of each
      (unpacked size and download size)
- [ ] `sha256sum dist/*.zip dist/*.tar.gz` pasted; these are the hashes a
      download page lists

## 2. Clean Windows 11, standard user

Copy `radion-windows-x86_64.zip`, `tools/desktop_smoke.py` and one exam
(`radion phantom --out phantom` zipped, or a real anonymised study) to the
user's `Downloads`.

- [ ] user is not an administrator:
      `([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)`
      is `False`
- [ ] `Get-Command python, psql, pg_ctl` finds nothing (WindowsApps stubs included)
- [ ] `%LOCALAPPDATA%\radion` does not exist
- [ ] unzip, double-click `Radion.cmd`: the assistant opens in the browser; the
      Worklist shows "Stored on this computer in
      C:\Users\<user>\AppData\Local\radion"
- [ ] drop the exam on the drop zone: the reading room opens and the findings
      appear without a reload (or, over SSH: `python\python.exe -I
      desktop_smoke.py http://127.0.0.1:<port> exam.zip` prints the findings)
- [ ] double-click `Radion.cmd` again: the "open the assistant / stop radion"
      dialog appears; "No" stops radion; Task Manager shows no `pythonw` and no
      `postgres` for this user afterwards
- [ ] `Radion doctor.cmd` prints `0 failure(s)` while radion runs
- [ ] SmartScreen behaviour recorded (screenshot) for the downloaded zip, until
      decision 1 (signing) is taken

Over SSH, everything started in the session dies with it, so run the whole
sequence inside one session (and not through WMI: a WMI-started process cannot
reach a localhost Postgres). `Radion.cmd --no-browser` is the double-click
equivalent there; the dialog needs a desktop session and is checked by hand.

## 3. Clean macOS, standard user

Copy `radion-macos-arm64.tar.gz`, `desktop_smoke.py` and the exam.

- [ ] `~/Library/Application Support/radion` does not exist
- [ ] extract, double-click `Radion.app` (or `open Radion.app`): the assistant
      opens; the dialog "radion is running at … / Exams are stored in …" stays
      on screen
- [ ] drop the exam: the findings appear
- [ ] double-click `Radion.app` again: no second copy starts
      (`ps -ax | grep -c "[r]adion.desktop"` is 1)
- [ ] "Stop radion" in the dialog: no `python3` or `postgres` from the bundle
      left running, no dialog left
- [ ] Gatekeeper behaviour recorded for a *downloaded* copy (the quarantine
      attribute is only set by a browser download, not by `scp`), until
      decision 1 (signing and notarisation) is taken

## 4. Linux (tarball)

- [ ] `./radion` from the extracted folder with `env -i HOME=<fresh dir>
      PATH=/usr/bin:/bin`: assistant answers, exam gives findings,
      `./radion --stop` leaves no process

## 5. In the release PR

Paste, not describe: the sizes, the hashes, each run's output, the reading-room
screenshot per OS. Anything not run goes under "not verified, and why".
