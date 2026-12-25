import { writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { expect, it } from 'vitest';
import { create } from '../src/hosts.ts';
import { examples } from '../src/index.ts';
import { fromDisk } from './utils/examples.ts';
import { programs } from './utils/programs.ts';
import { decode, render } from './utils/render.ts';

/**
 * Every program and example on a real device, against its picture in `looks/`. After a change of
 * look, `LOOKS=record pnpm test:gpu looks` draws the pictures again, and their diff shows it.
 */
const SIZE = { width: 160, height: 100 };

/** Kernels race for the order of neighbours in these, so their runs drift apart. */
const drifting = ['fishtank', 'open-roads', 'slime-mould', 'stampede'];
/** Streams captures that are not in the repository. */
const offline = 'splat-world';

type Make = Parameters<typeof render>[0];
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

it.each(scenes)('%s looks as it did', async (name, make, features) => {
  const file = fileURLToPath(new URL(`looks/${name}.webp`, import.meta.url));
  const drifts = drifting.includes(name);

  await render(
    make,
    SIZE,
    async ({ until, pixels }) => {
      await until(drifts ? 0.1 : 0.75);
      const raw = { ...SIZE, channels: 4 as const };
      const shown = await sharp(await pixels(), { raw })
        .removeAlpha()
        .webp({ quality: 90, effort: 6 })
        .toBuffer();
      if (process.env.LOOKS === 'record') return writeFile(file, shown);

      const then = await blocksOf(file);
      const off = (await blocksOf(shown)).filter((value, i) => Math.abs(value - then[i]!) > 8);
      const percent = (100 * off.length) / then.length;
      if (percent > (drifts ? 10 : 1)) await writeFile(file.replace('.webp', '.now.webp'), shown);
      expect(percent, 'percent of the picture that changed').toBeLessThanOrEqual(drifts ? 10 : 1);
    },
    features,
  );
});
