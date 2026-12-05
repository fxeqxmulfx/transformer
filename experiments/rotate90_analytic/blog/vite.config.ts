import marko from "@marko/run/vite";
import staticAdapter from "@marko/run-adapter-static";
import { defineConfig } from "vite";

export default defineConfig(({ command }) => ({
  base: process.env.BASE_URL || (command === "build" ? "/transformer/" : "/"),
  plugins: [marko({ adapter: staticAdapter(), trailingSlashes: "RewriteWith" })],
}));
