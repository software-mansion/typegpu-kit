import { mkdir, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { expect, it } from 'vitest';
import { create } from '../src/hosts.ts';
import { examples } from '../src/index.ts';
import { fromDisk } from './utils/examples.ts';
import { programs } from './utils/programs.ts';
import { decode, render, type Make } from './utils/render.ts';

/**
 * Every program and example on a real device, a fixed number of frames after it is ready, against
 * its picture in `looks/`. After a change of look, `LOOKS=record pnpm test:gpu looks` draws the
 * pictures again, and their diff shows it.
 */
const SIZE = { width: 160, height: 100 };

/** The GPU the pictures are from. Another draws every scene, but its pictures are not compared. */
const GPU = 'apple metal-3';

/** Kernels race for the order of neighbours in these, so their runs drift apart. */
const drifting = ['clip-scarf', 'fishtank', 'open-roads', 'slime-mould', 'stampede'];
/** Streams captures that are not in the repository. */
const offline = 'splat-world';

const scenes: [name: string, make: Make, features?: readonly GPUFeatureName[]][] = [
  ...Object.entries(programs).map(([name, make]): (typeof scenes)[number] => [
    `programs/${name}`,
    make,
  ]),
  ...examples
    .filter(({ key }) => key !== offline)
    .map(({ key, card = {}, features }): (typeof scenes)[number] => [
      key,
      (root, surface) => create(key, root, surface, { ...fromDisk, decode }, card),
      features as readonly GPUFeatureName[],
    ]),
];

/** The mean colour of each 5 × 5 block, which forgives an edge that moves by part of a pixel. */
const blocksOf = async (image: Buffer | string) =>
  sharp(image)
    .resize(SIZE.width / 5, SIZE.height / 5, { kernel: 'cubic', fastShrinkOnLoad: false })
    .raw()
    .toBuffer();

it.for(scenes)('%s looks as it did', async ([name, make, features], { skip }) => {
  const file = fileURLToPath(new URL(`looks/${name}.webp`, import.meta.url));
  const drifts = drifting.includes(name);

  await render(
    make,
    SIZE,
    async ({ root, until, pixels }) => {
      await until(drifts ? 0.1 : 0.75);
      const { vendor, architecture } = root.device.adapterInfo;
      const gpu = `${vendor} ${architecture}`;
      if (gpu !== GPU) {
        // Checked here, since a skipped test drops what fails after it
        expect(await root.takeErrors()).toEqual([]);
        skip(`drew without errors on ${gpu}, but its picture is from ${GPU}`);
      }

      const raw = { ...SIZE, channels: 4 as const };
      const shown = await sharp(await pixels(), { raw })
        .removeAlpha()
        .webp({ quality: 90, effort: 6 })
        .toBuffer();
      if (process.env.LOOKS === 'record') return writeFile(file, shown);

      const then = await blocksOf(file);
      const off = (await blocksOf(shown)).filter((value, i) => Math.abs(value - then[i]!) > 8);
      const now = join(tmpdir(), 'typegpu-kit-looks', `${name}.webp`);
      await mkdir(dirname(now), { recursive: true });
      await writeFile(now, shown);
      expect(
        (100 * off.length) / then.length,
        `percent of the picture that changed: ${file} is now ${now}`,
      ).toBeLessThanOrEqual(drifts ? 10 : 1);
    },
    features,
  );
});
