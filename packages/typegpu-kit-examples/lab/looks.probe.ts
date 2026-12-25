// The picture after 180 frames from one seed: old against old for the noise floor, old against new.
// EXAMPLES=platformer gpu-lock load run rows-looks -- npx vitest run --config lab/vitest.config.mts looks
import { mkdirSync } from 'node:fs';
import sharp from 'sharp';
import { it } from 'vitest';
import { play, type Which } from './scenes.ts';
import { dawn } from './timing.ts';

const names = (
  process.env.EXAMPLES ?? 'platformer,fishtank,night-market,fireworks,falling-sand'
).split(',');
const FRAMES = Number(process.env.FRAMES ?? 180);
const size = { width: 640, height: 360 };
const out = `${import.meta.dirname}/looks`;
mkdirSync(out, { recursive: true });

async function picture(which: Which, name: string) {
  const { root } = await dawn();
  const scene = await play(root, which, name, size);
  while (scene.frame() < FRAMES) {
    scene.next();
    if (scene.frame() % 8 === 0) await root.device.queue.onSubmittedWorkDone();
  }
  const { device } = root;
  const bytesPerRow = size.width * 4;
  const staging = device.createBuffer({
    size: bytesPerRow * size.height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer(
    { texture: scene.surface.texture },
    { buffer: staging, bytesPerRow },
    size,
  );
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const pixels = new Uint8Array(staging.getMappedRange().slice(0));
  scene.destroy();
  root.destroy();
  return pixels;
}

const difference = (a: Uint8Array, b: Uint8Array) => {
  let sum = 0;
  let far = 0;
  for (let i = 0; i < a.length; i += 4) {
    const d = Math.max(...[0, 1, 2].map((k) => Math.abs(a[i + k] - b[i + k])));
    sum += d;
    if (d > 24) far++;
  }
  const pixels = a.length / 4;
  return `mean ${(sum / pixels).toFixed(2)}/255, ${((far / pixels) * 100).toFixed(2)} % of pixels past 24`;
};

it.each(names)('%s', async (name) => {
  const old = await picture('before', name);
  const again = await picture('before', name);
  const now = await picture('after', name);
  console.log(
    `${name.padEnd(13)} old/old ${difference(old, again)}   old/new ${difference(old, now)}`,
  );
  const raw = { ...size, channels: 4 as const };
  const both = Buffer.concat([old, now]);
  await sharp(both, { raw: { ...raw, height: size.height * 2 } })
    .removeAlpha()
    .png()
    .toFile(`${out}/${name}.png`);
});
