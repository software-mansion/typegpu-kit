// Compares two sides of the lab's shots: node packages/typegpu-kit-examples/tests/lab/compare.ts [before] [after] [names]
// Writes lab-images/<name>.jpg (before | after | difference × 8), and prints differences, flicker and WGSL sizes

import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import sharp from 'sharp';

const top = join(import.meta.dirname, '../../../..');
const [before = 'base', after = 'new', only] = process.argv.slice(2);
const out = join(top, '.lab-out');
const GAIN = 8;

const load = async (side: string, name: string, frame: number) =>
  sharp(join(out, side, name, `${frame}.png`))
    .raw()
    .toBuffer({ resolveWithObject: true });

const mean = (a: Buffer, b: Buffer) => {
  let sum = 0;
  let worst = 0;
  let changed = 0;
  for (let i = 0; i < a.length; i++) {
    const difference = Math.abs(a[i]! - b[i]!);
    sum += difference;
    worst = Math.max(worst, difference);
    if (difference > 8) changed++;
  }
  return { mean: sum / a.length, worst, changed: (changed / a.length) * 100 };
};

/** How far the middle of three frames strays from the mean of the two around it, which motion alone hardly does. */
const flicker = (frames: Buffer[]) => {
  let sum = 0;
  let count = 0;
  for (let f = 1; f + 1 < frames.length; f++) {
    const [a, b, c] = [frames[f - 1]!, frames[f]!, frames[f + 1]!];
    for (let i = 0; i < b.length; i++) sum += Math.abs(b[i]! - (a[i]! + c[i]!) / 2);
    count += b.length;
  }
  return sum / count;
};

const names = readdirSync(join(out, after)).filter(
  (name) => existsSync(join(out, before, name)) && (!only || only.split(',').includes(name)),
);
for (const name of names) {
  const [one, two] = await Promise.all(
    [before, after].map((side) => Promise.all([0, 1, 2, 3].map((f) => load(side, name, f)))),
  );
  const { width, height } = one![0]!.info;
  const [a, b] = [one![0]!.data, two![0]!.data];
  const difference = Buffer.alloc(a.length);
  for (let i = 0; i < a.length; i++) difference[i] = Math.min(255, Math.abs(a[i]! - b[i]!) * GAIN);
  const raw = { raw: { width, height, channels: 3 as const } };
  const cells = await Promise.all(
    [a, b, difference].map((pixels) => sharp(pixels, raw).resize(1280).png().toBuffer()),
  );
  await sharp({ create: { width: 1280, height: 720 * 3, channels: 3, background: 'black' } })
    .composite(cells.map((input, i) => ({ input, left: 0, top: i * 720 })))
    .jpeg({ quality: 88 })
    .toFile(join(top, 'lab-images', `${name}.jpg`));

  const { mean: average, worst, changed } = mean(a, b);
  const [was, is] = [one!, two!].map((frames) => flicker(frames.map(({ data }) => data)));
  const sizes = [before, after].map((side) => {
    const shaders = JSON.parse(readFileSync(join(out, side, name, 'shaders.json'), 'utf8'));
    return (shaders as { code: string }[]).reduce((sum, { code }) => sum + code.length, 0);
  });
  console.log(
    `${name.padEnd(20)} mean ${average.toFixed(3)} worst ${worst} over 8: ${changed.toFixed(2)}% | flicker ${was!.toFixed(4)} → ${is!.toFixed(4)} | WGSL ${sizes.join(' → ')}`,
  );
}
