import typegpu from 'unplugin-typegpu/vite';
import { defineConfig } from 'vitest/config';

// Kill tests and before/after timings of lane `rows`: vitest run --config lab/vitest.config.mts (from packages/typegpu-kit-examples) <name>
export default defineConfig({
  root: import.meta.dirname,
  plugins: [typegpu()],
  test: {
    include: ['*.probe.ts'],
    testTimeout: 120_000,
    hookTimeout: 120_000,
    pool: 'forks',
    fileParallelism: false,
    disableConsoleIntercept: true,
  },
});
