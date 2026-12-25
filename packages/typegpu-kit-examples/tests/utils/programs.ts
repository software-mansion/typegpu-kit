import { readFile } from 'node:fs/promises';
import { text, type Frame, type images, type Surface } from '@typegpu/kit';
import * as gltf from '@typegpu/kit/gltf';
import sharp, { type Sharp } from 'sharp';
import type { TgpuRoot } from 'typegpu';
import * as cards from '../../programs/cards-2d.ts';
import * as character from '../../programs/character.ts';
import * as click from '../../programs/click-to-select.ts';
import * as firstPerson from '../../programs/first-person.ts';
import * as flock from '../../programs/flock.ts';
import * as frosted from '../../programs/frosted-glass.ts';
import * as glass from '../../programs/glass-and-sky.ts';
import * as grade from '../../programs/grade-and-screenshot.ts';
import * as bars from '../../programs/health-bars.ts';
import * as labels from '../../programs/labels-and-hud.ts';
import * as lamps from '../../programs/lamps-at-night.ts';
import * as screenEffects from '../../programs/screen-effects.ts';
import * as sparks from '../../programs/sparks.ts';
import * as crowd from '../../programs/sprite-crowd.ts';
import * as trees from '../../programs/tree-cards.ts';
import { fontFromDisk, readFromDisk, white } from './examples.ts';

interface Program {
  frame(frame: Frame): void;
  destroy(): void;
}

const model = async (name: string) => gltf.read(await readFromDisk(`skeletons/models/${name}.glb`));

async function pixelsOf(image: Sharp): Promise<images.DecodedImage> {
  const { data, info } = await image.ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  return { width: info.width, height: info.height, pixels: data };
}

/** Pictures `count` across in a file of `pictures/`, which Kenney (kenney.nl) made and shares as CC0. */
async function sheet(name: string, count: number): Promise<images.DecodedImage[]> {
  const file = sharp(await readFile(new URL(`../pictures/${name}.webp`, import.meta.url)));
  const { width: across, height } = await file.metadata();
  const width = across / count;
  return Promise.all(
    Array.from({ length: count }, (_, i) =>
      pixelsOf(file.clone().extract({ left: i * width, top: 0, width, height })),
    ),
  );
}

const album = ['forest', 'lattice', 'star-map', 'jellies', 'dominoes', 'ocean'];

const poster = async (name: string) =>
  pixelsOf(sharp(await readFromDisk(`${name}/poster-small.webp`)));

/** Every program in `programs/`, with the files it needs. */
export const programs: Record<string, (root: TgpuRoot, surface: Surface) => Promise<Program>> = {
  'click-to-select': click.createScene,
  'cards-2d': async (root, surface) => {
    const { json, atlas } = await fontFromDisk('inter');
    return cards.createScene(root, surface, {
      pictures: await Promise.all(album.map(poster)),
      captions: album.map((name) => `${name}, one of the examples you can open`),
      font: text.read(json as text.FontData, atlas),
    });
  },
  character: async (root, surface) =>
    character.createScene(root, surface, {
      model: await model('minion'),
      moves: await model('skeleton-clips'),
      idle: 'Skeletons_Idle',
      walk: 'Skeletons_Walking',
      decode: white,
    }),
  'first-person': firstPerson.createScene,
  flock: flock.createScene,
  'frosted-glass': frosted.createScene,
  'glass-and-sky': glass.createScene,
  'grade-and-screenshot': grade.createScene,
  'health-bars': async (root, surface) => {
    const { json, atlas } = await fontFromDisk('inter');
    return bars.createScene(root, surface, { font: text.read(json as text.FontData, atlas) });
  },
  'labels-and-hud': async (root, surface) => {
    const { json, atlas } = await fontFromDisk('inter');
    return labels.createScene(root, surface, { font: text.read(json as text.FontData, atlas) });
  },
  'lamps-at-night': lamps.createScene,
  'screen-effects': screenEffects.createScene,
  sparks: sparks.createScene,
  'sprite-crowd': async (root, surface) => {
    const [walk] = await sheet('walk', 1);
    return crowd.createScene(root, surface, { walk: walk!, tiles: await sheet('tiles', 5) });
  },
  'tree-cards': async (root, surface) =>
    trees.createScene(root, surface, { trees: await sheet('trees', 6) }),
};
