import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { describe, it } from 'vitest';
import { examples, highlights } from '../src/index.ts';
import { create } from '../src/hosts.ts';
import { fromDisk } from './utils/examples.ts';
import { decode, render } from './utils/render.ts';

const scene =
  (key: string, options: object): Parameters<typeof render>[0] =>
  (root, surface) =>
    create(key, root, surface, { ...fromDisk, decode }, options);

function chosen(list: string | undefined) {
  const only = list && list !== '1' ? list.split(',') : null;
  return examples.filter(({ key }) => !only || only.includes(key));
}

// Posters are 16:10, rendered larger than they are saved. The featured card crops its poster
// nearly square, about 1440 px tall on a 2× screen
describe.runIf(process.env.POSTERS)('gallery posters', () => {
  it.each(chosen(process.env.POSTERS))(
    'renders $key',
    ({ key, card = {}, poster = {} }) => {
      const featured = key === highlights[0]?.key;
      const width = featured ? 2560 : (poster.width ?? 1280);
      const saved = Math.min(width, featured ? 2304 : 960);
      const size = { width, height: (width * 5) / 8 };
      return render(scene(key, card), size, async ({ until, pixels }) => {
        await until(poster.seconds ?? 4);
        const frame = await pixels();
        // Sharp for the plain gallery, and small for the dithered cells, which print 3 px each
        for (const [wide, name] of [
          [saved, 'poster.webp'],
          [320, 'poster-small.webp'],
        ] as const) {
          await sharp(frame, { raw: { ...size, channels: 4 } })
            .resize(wide, (wide * 5) / 8, { kernel: 'lanczos3' })
            .removeAlpha()
            .webp({ quality: poster.quality ?? 70, effort: 6 })
            .toFile(fileURLToPath(new URL(`../src/${key}/${name}`, import.meta.url)));
        }
      });
    },
    600_000,
  );
});

// Full-size frames for review, at FRAMES_AT seconds (ascending) or two seconds in and the poster's
// moment, then the median and 90th-percentile time of 120 frames that each wait for the GPU
describe.runIf(process.env.FRAMES)('review frames', () => {
  const [width = 2560, height = 1440] = process.env.FRAMES_SIZE?.split('x').map(Number) ?? [];
  const out = process.env.FRAMES_DIR ?? '/tmp/typegpu-kit-frames';
  const at = process.env.FRAMES_AT?.split(',').map(Number);

  it.each(chosen(process.env.FRAMES))(
    'renders $key',
    ({ key, poster = {} }) =>
      render(scene(key, {}), { width, height }, async ({ until, time, pixels }) => {
        const dir = join(out, key);
        await mkdir(dir, { recursive: true });
        for (const seconds of at ??
          [...new Set([2, poster.seconds ?? 4])].toSorted((a, b) => a - b)) {
          await until(seconds);
          await sharp(await pixels(), { raw: { width, height, channels: 4 } })
            .removeAlpha()
            .png()
            .toFile(join(dir, `${seconds}s.png`));
        }
        const times = (await time(120)).toSorted((a, b) => a - b);
        const quantile = (q: number) =>
          Math.round((times[Math.floor(q * (times.length - 1))] ?? 0) * 100) / 100;
        const timing = { width, height, medianMs: quantile(0.5), p90Ms: quantile(0.9) };
        await writeFile(join(dir, 'timing.json'), `${JSON.stringify(timing, null, 2)}\n`);
      }),
    600_000,
  );
});
