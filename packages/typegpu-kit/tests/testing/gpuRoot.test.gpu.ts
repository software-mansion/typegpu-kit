import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { expect, it, onTestFinished } from 'vitest';
import { gpuRoot } from '../../src/testing/dawn.ts';

const invalid = () => ({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.STORAGE });

// Inverted: passes only when the error left at the end fails the test.
it.fails('fails a test that leaves an uncaptured error', async () => {
  const root = await gpuRoot();
  root.device.createBuffer(invalid());
  root.destroy();
});

it('passes a test that takes the errors it expects', async () => {
  const root = await gpuRoot();
  root.device.createBuffer(invalid());

  expect(await root.takeErrors()).toEqual([
    expect.stringContaining('Buffer usages (BufferUsage::(MapRead|Storage)) is invalid.'),
  ]);
  expect(await root.takeErrors()).toEqual([]);
  root.destroy();
});

it('destroys its device when the test ends', async () => {
  let device: GPUDevice | undefined;
  // Registered before gpuRoot's, so it runs after it: vitest runs these in reverse.
  onTestFinished(async () => {
    expect((await device!.lost).reason).toBe('destroyed');
  });

  device = (await gpuRoot()).device;
});

it('throws when the adapter lacks a requested feature', async () => {
  const bufferUsage = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage');
  const gpu = Object.getOwnPropertyDescriptor(navigator, 'gpu');
  onTestFinished(() => {
    expect(Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage')).toEqual(bufferUsage);
    expect(Object.getOwnPropertyDescriptor(navigator, 'gpu')).toEqual(gpu);
  });
  await expect(gpuRoot({ features: ['no-such-feature' as GPUFeatureName] })).rejects.toThrow(
    'The adapter lacks no-such-feature.',
  );
});

it('leaves out an optional feature the adapter lacks', async () => {
  const root = await gpuRoot({ optionalFeatures: ['no-such-feature' as GPUFeatureName] });
  expect(root.device.features.has('no-such-feature')).toBe(false);
  root.destroy();
});

it.runIf(process.env.TGPU_GPU_EXPECT)('runs on the pinned adapter', async () => {
  const root = await gpuRoot();
  const { vendor, architecture, device, description } = root.device.adapterInfo;
  expect(`${vendor} ${architecture} ${device} ${description}`.toLowerCase()).toContain(
    process.env.TGPU_GPU_EXPECT!.toLowerCase(),
  );
  root.destroy();
});

it('runs outside a test runner, letting the process exit once the device settles', () => {
  const script = `
    const { createDawnRoot, settleDevice } = await import('./src/testing/dawnNode.ts');
    const { root, takeErrors, destroy } = await createDawnRoot();
    root.device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.STORAGE });
    await settleDevice(root.device);
    console.log((await takeErrors()).length);
    destroy();
    console.log(typeof GPUDevice);
  `;
  const output = execFileSync('node', ['--input-type=module', '-e', script], {
    cwd: join(import.meta.dirname, '../..'),
    encoding: 'utf8',
  });
  // Dawn prints the uncaptured error first
  expect(output).toMatch(/\n1\nundefined\n$/);
});
