// react-native-webgpu for tests that run on `fake-worklets.ts`, whose display paces its frames

import { vi } from 'vitest';

export { cancelAnimationFrame, requestAnimationFrame } from './fake-worklets.ts';

export const installWebGPU = vi.fn();

export function useMainDevice() {
  throw new Error('No GPUDeviceProvider.');
}
