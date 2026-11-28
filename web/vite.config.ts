import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Served from https://srikarbolleddu.github.io/ml-medical-chat/
export default defineConfig({
  base: "./",
  plugins: [react()],
});
