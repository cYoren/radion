import { contextBridge, ipcRenderer } from "electron";

contextBridge.exposeInMainWorld("radionDesktop", {
  minimize: () => ipcRenderer.send("window:minimize"),
  toggleMaximize: () => ipcRenderer.send("window:toggle-maximize"),
  close: () => ipcRenderer.send("window:close"),
});
