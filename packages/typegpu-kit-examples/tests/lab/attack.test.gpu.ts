// Resizes, discards a frame of and switches the effects of the old and new scenes, and compares:
// LAB_ATTACK=robot-arm,night-market gpu-lock load run lab-light -- \
//   pnpm exec vitest run --project 'typegpu-kit-examples (gpu)' lab/attack --silent=false --disable-console-intercept

import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { offscreenSurface } from '@typegpu/kit/testing';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import sharp from 'sharp';
import type { TgpuRoot } from 'typegpu';
import { describe, it } from 'vitest';
import { chosen, framesOf, OUT, sceneOf, seeded, type Shot, type Side } from './scenes.ts';

const RESIZE = 40;
const DISCARD = 70;
const OFF = 85;
const ON = 95;
const SEEN = {
  41: 'first frame after a resize',
  60: 'settled at the new size',
  71: 'first frame after a discarded one',
  72: 'second frame after it',
  84: 'settled again',
  90: 'every switch off',
  96: 'second frame after they turn on',
  110: 'settled at the end',
};
const SWITCHES = ['taa', 'dof', 'bloom', 'shadows', 'occlusion'];

async function pixelsOf({ device }: TgpuRoot, texture: GPUTexture) {
  const { width, height } = texture;
  const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
  const buffer = device.createBuffer({
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [width, height]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const pixels = new Uint8Array(buffer.getMappedRange().slice(0));
  buffer.destroy();
  return pixels;
}

async function run(root: TgpuRoot, side: Side, shot: Shot) {
  const restore = seeded();
  const surface = offscreenSurface(root, { width: 1280, height: 720, format: 'rgba8unorm' });
  const scene = await sceneOf(side, shot, root, surface);
  const discard = new Error('discarded');
  let index = 0;
  const loop = (await framesOf(side)).create(root, (frame: unknown) => {
    scene.frame(frame);
    if (index === DISCARD) throw discard;
  });
  const values = scene.settings?.values ?? {};
  const turn = async (on: boolean) => {
    for (const name of SWITCHES) if (typeof values[name] === 'boolean') values[name] = on;
    await scene.settings?.write?.();
  };
  const seen: Uint8Array[] = [];
  for (; index <= 110; index++) {
    if (index === RESIZE) surface.setSize({ width: 963, height: 601 });
    if (index === OFF) await turn(false);
    if (index === ON) await turn(true);
    try {
      loop.run(index / 60);
    } catch (error) {
      if (error !== discard) throw error;
    }
    if (index in SEEN) seen.push(await pixelsOf(root, surface.texture));
  }
  loop.destroy();
  scene.destroy?.();
  surface.destroy();
  restore();
  return seen;
}

describe.runIf(process.env.LAB_ATTACK)('lab attack', () => {
  process.env.LAB = process.env.LAB_ATTACK ?? process.env.LAB;
  it.each(chosen())('$name', async (shot) => {
    const root = await gpuRoot({
      optionalFeatures: ['indirect-first-instance', 'float32-filterable'],
    });
    const before = await run(root, 'base', shot);
    const after = await run(root, 'new', shot);
    const dir = join(OUT, 'attack', shot.name);
    await mkdir(dir, { recursive: true });
    for (const [side, images] of Object.entries({ before, after })) {
      for (const [i, frame] of Object.keys(SEEN).entries()) {
        const raw = { width: 1024, height: 601, channels: 4 } as const;
        await sharp(images[i]!, { raw })
          .extract({ left: 0, top: 0, width: 963, height: 601 })
          .removeAlpha()
          .png()
          .toFile(join(dir, `${frame}-${side}.png`));
      }
    }
    const lines = Object.values(SEEN).map((name, i) => {
      const [a, b] = [before[i]!, after[i]!];
      let sum = 0;
      let most = 0;
      let visible = 0;
      for (let k = 0; k < a.length; k++) {
        const off = Math.abs(a[k]! - b[k]!);
        sum += off;
        if (off > most) most = off;
        if (off > 8) visible++;
      }
      const share = ((100 * visible) / a.length).toFixed(3);
      return `  ${name.padEnd(36)} mean ${(sum / a.length).toFixed(3)} worst ${most} over 8: ${share}%`;
    });
    console.log([shot.name ?? shot.key, ...lines].join('\n'));
    root.destroy();
  });
});
