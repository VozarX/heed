import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Built into the Python package, so that whoever runs HEED needs no Node: python3 -m scripts.app serves smartarm/app/web
export default defineConfig({
  plugins: [react(), tailwindcss()],
  base: "/static/",
  build: { outDir: "../smartarm/app/web", emptyOutDir: true, assetsInlineLimit: 0, chunkSizeWarningLimit: 900,
    rollupOptions: { output: { entryFileNames: "assets/app.js", chunkFileNames: "assets/[name].js", assetFileNames: "assets/[name][extname]" } } },
  server: { proxy: { "/api": "http://localhost:8000", "/ws": { target: "ws://localhost:8000", ws: true } } },
});
