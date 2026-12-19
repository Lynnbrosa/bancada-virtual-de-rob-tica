import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Em desenvolvimento a API (HTTP e WebSocket) vai para o servidor Python.
// Sem changeOrigin: o servidor recusa WebSocket cujo Origin difere do Host.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://127.0.0.1:8011", ws: true },
    },
  },
  build: { outDir: "dist", chunkSizeWarningLimit: 1500 },
});
