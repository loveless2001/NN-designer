import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const server = "http://127.0.0.1:8765";

// `npm run build` writes into the Python package, which `nndesigner serve` hosts.
// `npm run dev` proxies the API to a running `nndesigner serve`.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../src/nndesigner/web", emptyOutDir: true },
  server: {
    proxy: {
      // The server only accepts requests from its own origin.
      "/api": { target: server, changeOrigin: true, headers: { origin: server } },
    },
  },
});
