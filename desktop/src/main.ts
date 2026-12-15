import { app, BrowserWindow, dialog, ipcMain, session } from "electron";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { createInterface } from "node:readline";

let runtime: ChildProcessWithoutNullStreams | undefined;
let quitting = false;
const singleInstance = app.requestSingleInstanceLock();
if (!singleInstance) app.quit();
app.on("second-instance", () => {
  const [window] = BrowserWindow.getAllWindows();
  if (!window) return;
  if (window.isMinimized()) window.restore();
  window.show();
  window.focus();
  window.moveTop();
  app.focus({ steal: true });
});

function startRuntime(): Promise<URL> {
  const bundle = process.env.RADION_BUNDLE_DIR || join(process.resourcesPath, "runtime");
  const dataRoot = process.env.RADION_DESKTOP_ROOT || join(process.env.LOCALAPPDATA || app.getPath("appData"), "radion");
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
    if (quitting || BrowserWindow.getAllWindows().length) app.quit();
  });
  return new Promise((resolve, reject) => {
    const lines = createInterface({ input: child.stdout });
    const stopListening = () => {
      clearTimeout(timer);
      lines.close();
    };
    const logPath = join(dataRoot, "logs");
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
      if (!/^http:\/\/127\.0\.0\.1:\d+\/worklist$/.test(line)) return;
      stopListening();
      resolve(new URL(line));
    });
  });
}

async function createWindow() {
  const worklist = await startRuntime();
  if (quitting) return;
  const window = new BrowserWindow({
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
    if (new URL(url).origin !== worklist.origin) event.preventDefault();
  };
  window.webContents.on("will-navigate", allowLocalNavigation);
  window.webContents.on("will-redirect", allowLocalNavigation);
  // The shared Reading Room uses local preview tabs. Keep their origin and
  // sandbox constrained too, including subsequent navigations.
  window.webContents.setWindowOpenHandler(({ url }) => ({
    action: new URL(url).origin === worklist.origin ? "allow" : "deny",
  }));
  window.webContents.on("did-create-window", (preview) => {
    preview.webContents.on("will-navigate", allowLocalNavigation);
    preview.webContents.on("will-redirect", allowLocalNavigation);
    preview.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  });
  await window.loadURL(worklist.href);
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
    if (!quitting) dialog.showErrorBox("Radion failed to start", String(error));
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
