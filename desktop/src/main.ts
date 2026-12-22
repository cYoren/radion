import { app, BrowserWindow, dialog, ipcMain, session, shell } from "electron";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { existsSync, mkdirSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { createInterface } from "node:readline";

let runtime: ChildProcessWithoutNullStreams | undefined;
let quitting = false;
let splash: BrowserWindow | undefined;

// Where the runtime's logs really are. A Microsoft Store (MSIX) install
// redirects %LOCALAPPDATA% writes into the package's own LocalCache folder,
// so the plain path would point users at a folder that does not exist.
function logDirectory(): string {
  const local = process.env.LOCALAPPDATA || app.getPath("appData");
  if (process.env.RADION_DESKTOP_ROOT) return join(process.env.RADION_DESKTOP_ROOT, "logs");
  if (process.platform === "win32" && process.windowsStore) {
    // Install folder: ...\WindowsApps\<Name>_<version>_<arch>__<publisherId>\
    const installDir = basename(dirname(process.execPath));
    const match = /^([^_]+)_[^_]+_[^_]*__([a-z0-9]+)$/i.exec(installDir);
    if (match) return join(local, "Packages", `${match[1]}_${match[2]}`, "LocalCache", "Local", "radion", "logs");
  }
  return join(local, "radion", "logs");
}

// Shown at once, so the first start (database set-up can take a minute) never
// looks like nothing happened. Plain HTML, no scripts, no network.
function showSplash() {
  const html = `<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<style>
html,body{margin:0;height:100%;background:#0b0d10;color:#e6e8eb;font:15px "Segoe UI",system-ui,sans-serif;-webkit-user-select:none}
main{height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:14px;-webkit-app-region:drag}
h1{margin:0;font-size:30px;font-weight:600;letter-spacing:.5px}
p{margin:0;color:#9aa3ad;text-align:center;max-width:380px;line-height:1.45}
.bar{width:180px;height:3px;border-radius:2px;background:#1f242b;overflow:hidden}
.bar i{display:block;width:40%;height:100%;background:#5b8def;animation:run 1.2s ease-in-out infinite}
@keyframes run{0%{transform:translateX(-100%)}100%{transform:translateX(250%)}}
small{position:fixed;bottom:16px;color:#6b737c;font-size:12px}
</style></head><body><main><h1>Radion</h1><div class="bar"><i></i></div>
<p>Starting the local runtime. The first start sets up a database on this computer and can take a minute.</p>
<small>For research use only. Not a medical device.</small></main></body></html>`;
  splash = new BrowserWindow({
    width: 520,
    height: 320,
    frame: false,
    resizable: false,
    show: false,
    center: true,
    backgroundColor: "#0b0d10",
    icon: join(__dirname, "..", "assets", "icon.png"),
    webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true, javascript: false },
  });
  splash.once("ready-to-show", () => splash?.show());
  splash.on("closed", () => {
    splash = undefined;
  });
  void splash.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(html)}`);
}

function closeSplash() {
  if (splash && !splash.isDestroyed()) splash.destroy();
  splash = undefined;
}
const singleInstance = app.requestSingleInstanceLock();
if (!singleInstance) app.quit();
app.on("second-instance", () => {
  const [window] = BrowserWindow.getAllWindows().filter((candidate) => candidate !== splash);
  if (!window) {
    splash?.show();
    splash?.focus();
    return;
  }
  if (window.isMinimized()) window.restore();
  window.show();
  window.focus();
  window.moveTop();
  app.focus({ steal: true });
});

function startRuntime(): Promise<URL> {
  const bundle = process.env.RADION_BUNDLE_DIR || join(process.resourcesPath, "runtime");
  const python = process.platform === "win32" ? "python/python.exe" : "python/bin/python3";
  const args = ["-I", "-m", "radion.desktop", "--no-browser", "--supervised"];
  const demoData = process.env.RADION_DEMO_DATA_DIR || join(process.resourcesPath, "demo-data");
  const child = spawn(join(bundle, python), args, {
    cwd: bundle,
    windowsHide: true,
    // Let the supervisor pipe close on a shell crash. Windows otherwise kills
    // Python with the shell's job object before Python can stop PostgreSQL.
    detached: process.platform === "win32",
    env: {
      ...process.env,
      RADION_BUNDLE_DIR: bundle,
      RADION_CONSOLE_PASSWORD: "",
      ...(existsSync(demoData) ? { RADION_DEMO_DATA_DIR: demoData } : {}),
    },
  });
  runtime = child;
  child.stdin.on("error", () => {}); // The runtime may exit before we close the pipe.
  child.stderr.resume();
  child.once("close", () => {
    runtime = undefined;
    if (quitting || BrowserWindow.getAllWindows().some((window) => window !== splash)) app.quit();
  });
  return new Promise((resolve, reject) => {
    const lines = createInterface({ input: child.stdout });
    const stopListening = () => {
      clearTimeout(timer);
      lines.close();
    };
    const logPath = logDirectory();
    const timer = setTimeout(() => {
      stopListening();
      reject(new Error(`The local runtime did not become ready. See ${logPath} for startup logs.`));
    }, 180_000);
    child.once("close", (code) => {
      stopListening();
      reject(new Error(`The local runtime exited (${code ?? "signal"}). See ${logPath} for startup logs.`));
    });
    child.once("error", (error) => {
      stopListening();
      reject(error);
    });
    lines.on("line", (line) => {
      if (!/^http:\/\/127\.0\.0\.1:\d+\/assistant$/.test(line)) return;
      stopListening();
      resolve(new URL(line));
    });
  });
}

async function createWindow() {
  showSplash();
  const home = await startRuntime();
  if (quitting) return;
  const window = new BrowserWindow({
    show: false,
    width: 1440,
    height: 920,
    minWidth: 1024,
    minHeight: 680,
    frame: false,
    titleBarStyle: "hidden",
    backgroundColor: "#0b0d10",
    icon: join(__dirname, "..", "assets", "icon.png"),
    webPreferences: {
      preload: join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  const allowLocalNavigation = (event: Electron.Event, url: string) => {
    if (new URL(url).origin !== home.origin) event.preventDefault();
  };
  window.webContents.on("will-navigate", allowLocalNavigation);
  window.webContents.on("will-redirect", allowLocalNavigation);
  // The shared Reading Room uses local preview tabs. Keep their origin and
  // sandbox constrained too, including subsequent navigations.
  window.webContents.setWindowOpenHandler(({ url }) => ({
    action: new URL(url).origin === home.origin ? "allow" : "deny",
  }));
  window.webContents.on("did-create-window", (preview) => {
    preview.webContents.on("will-navigate", allowLocalNavigation);
    preview.webContents.on("will-redirect", allowLocalNavigation);
    preview.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  });
  window.once("ready-to-show", () => {
    window.show();
    closeSplash();
  });
  await window.loadURL(home.href);
  if (!window.isVisible()) window.show();
  closeSplash();
}

ipcMain.on("window:minimize", (event) => {
  const window = BrowserWindow.fromWebContents(event.sender);
  if (!window) return;
  // On Wayland, Electron's native minimize/maximize can hit Chromium crashes
  // (SIGTRAP on Hyprland). Hide to the launcher instead; reopening from the dock
  // goes through second-instance and shows the same window again.
  if (process.platform === "linux") window.hide();
  else window.minimize();
});
ipcMain.on("window:toggle-maximize", (event) => {
  const window = BrowserWindow.fromWebContents(event.sender);
  if (!window) return;
  if (process.platform === "linux") return;
  if (window.isMaximized()) window.unmaximize();
  else window.maximize();
});
ipcMain.on("window:close", (event) => {
  BrowserWindow.fromWebContents(event.sender)?.close();
});

app.whenReady().then(async () => {
  if (!singleInstance) return;
  session.defaultSession.setPermissionRequestHandler((_webContents, _permission, callback) => callback(false));
  try {
    await createWindow();
  } catch (error) {
    closeSplash();
    if (!quitting) {
      const { response } = await dialog.showMessageBox({
        type: "error",
        title: "Radion failed to start",
        message: "Radion failed to start",
        detail: String(error instanceof Error ? error.message : error),
        buttons: ["Open log folder", "Close"],
        defaultId: 1,
        cancelId: 1,
      });
      if (response === 0) {
        const folder = logDirectory();
        // The runtime may have failed before it wrote its first log.
        try { mkdirSync(folder, { recursive: true }); } catch { /* shown below if it cannot open */ }
        const problem = await shell.openPath(folder);
        if (problem) {
          await dialog.showMessageBox({
            type: "info",
            title: "Radion log folder",
            message: "The log folder could not be opened.",
            detail: folder,
            buttons: ["Close"],
          });
        }
      }
    }
    app.quit();
  }
});

app.on("window-all-closed", () => app.quit());
app.on("before-quit", (event) => {
  if (!runtime) return;
  event.preventDefault();
  quitting = true;
  runtime.stdin.end();
});
