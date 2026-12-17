import { defineConfig } from "vitest/config";

// GitHub Pages serves the app from https://<user>.github.io/system-one-chess/
export default defineConfig({
  base: "/system-one-chess/",
  build: { target: "es2022", outDir: "dist", emptyOutDir: true },
  test: { environment: "node", include: ["src/**/__tests__/**/*.test.ts"] },
});
