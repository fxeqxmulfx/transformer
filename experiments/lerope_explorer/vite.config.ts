import { defineConfig } from 'vite';

// The site is served from the root of a local preview, and from ./ on any static host.
export default defineConfig({
  base: './',
  build: { outDir: 'dist', emptyOutDir: true, target: 'es2022' },
});
