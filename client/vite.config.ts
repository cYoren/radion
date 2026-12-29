import { defineConfig } from "vite";
import solid from "@solidjs/vite-plugin";

export default defineConfig({
  plugins: [solid()],
  base: "/client/",
  // Keep the browser's Host: the console refuses writes whose Origin differs from it.
  server: { port: 5174, proxy: { "/ui": { target: "http://127.0.0.1:8000", changeOrigin: false } } },
  build: { target: "es2022" },
});
