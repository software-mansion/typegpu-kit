// Saves consecutive 2560 × 1440 frames of each scene with the WGSL of every shader:
// LAB_SIDE=base LAB=robot-arm pnpm exec vitest run --project 'typegpu-kit-examples (gpu)' lab/shots

import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { offscreenSurface } from '@typegpu/kit/testing';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import type { TgpuRoot } from 'typegpu';
import sharp from 'sharp';
import { describe, it } from 'vitest';
import { chosen, framesOf, OUT, sceneOf, seeded, type Side } from './scenes.ts';

const [width, height] = [2560, 1440];
const CONSECUTIVE = 4;

async function readPixels({ device }: TgpuRoot, texture: GPUTexture) {
  const buffer = device.createBuffer({
    size: width * height * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: width * 4 }, [width, height]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const pixels = Buffer.from(buffer.getMappedRange().slice(0));
  buffer.destroy();
  return pixels;
}

describe.runIf(process.env.LAB_SIDE)('lab shots', () => {
  const side = process.env.LAB_SIDE as Side;
  it.each(chosen())('$name', async (shot) => {
    const root = await gpuRoot({
      optionalFeatures: ['indirect-first-instance', 'float32-filterable'],
    });
    const { device } = root;
    const shaders: { label: string; code: string }[] = [];
    const createShaderModule = device.createShaderModule.bind(device);
    device.createShaderModule = (descriptor) => {
      shaders.push({ label: descriptor.label ?? '', code: descriptor.code });
      return createShaderModule(descriptor);
    };
    const restore = seeded();
    const surface = offscreenSurface(root, { width, height, format: 'rgba8unorm' });
    try {
      const scene = await sceneOf(side, shot, root, surface);
      const loop = (await framesOf(side)).create(root, scene.frame);
      const loading = { done: scene.ready === undefined };
      scene.ready?.then(() => (loading.done = true));
      while (!loading.done) {
        loop.run(0);
        await new Promise((resolve) => setTimeout(resolve, 10));
      }
      const dir = join(OUT, side, shot.name);
      await mkdir(dir, { recursive: true });
      const last = Math.round(shot.at * 60);
      for (let frame = 0; frame < last + CONSECUTIVE; frame++) {
        loop.run(frame / 60);
        if (frame % 20 === 0) {
          await device.queue.onSubmittedWorkDone();
          await new Promise((resolve) => setTimeout(resolve, 0));
        }
        if (frame < last) continue;
        const pixels = await readPixels(root, surface.texture);
        await sharp(pixels, { raw: { width, height, channels: 4 } })
          .removeAlpha()
          .png({ compressionLevel: 3 })
          .toFile(join(dir, `${frame - last}.png`));
      }
      await writeFile(join(dir, 'shaders.json'), JSON.stringify(shaders));
      loop.destroy();
      scene.destroy?.();
    } finally {
      restore();
      surface.destroy();
      root.destroy();
    }
  });
});
