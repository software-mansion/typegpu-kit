import type { TgpuRoot } from 'typegpu';
import { expect, onTestFinished } from 'vitest';
import { createDawnRoot, type DawnRootOptions } from './dawnNode.ts';

export type { DawnRootOptions } from './dawnNode.ts';

export interface GpuRoot extends TgpuRoot {
  /**
   * Waits for the queue and returns pending uncaptured WebGPU errors, then clears them. Use this
   * for expected errors in a test.
   */
  takeErrors(): Promise<string[]>;
}

/**
 * Creates a root on a dawn.node device. Call this inside a test. At test completion, it fails on
 * uncaptured WebGPU errors not consumed by `takeErrors` and destroys the device. Calling
 * `root.destroy()` leaves device destruction to this cleanup. The first call creates the Dawn
 * instance. WebGPU globals stay installed until the last test using them finishes.
 *
 * @param options.features features the device must have, which throw when the adapter lacks one
 * @returns a root whose device the test's end destroys
 */
export async function gpuRoot(options: DawnRootOptions = {}): Promise<GpuRoot> {
  const { root, takeErrors, destroy } = await createDawnRoot(options);

  onTestFinished(async () => {
    try {
      expect(await takeErrors(), 'uncaptured WebGPU errors').toEqual([]);
    } finally {
      destroy();
    }
  });

  return Object.assign(root, { takeErrors });
}
