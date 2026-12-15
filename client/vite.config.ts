import { defineConfig } from "vite";
import solid from "@solidjs/vite-plugin";

export default defineConfig({
  plugins: [solid()],
  base: "/client/",
  server: { port: 5174, proxy: { "/ui": "http://127.0.0.1:8000" } },
  build: { target: "es2022" },
});
