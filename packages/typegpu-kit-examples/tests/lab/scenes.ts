// Scenes the light lab renders and times, built from the baseline in `.base` or from this worktree

import { fileURLToPath } from 'node:url';
import type { images } from '@typegpu/kit';
import { mulberry32 } from 'math/random';
import sharp from 'sharp';
import type { TgpuRoot } from 'typegpu';
import { fromDisk } from '../utils/examples.ts';

export type Side = 'base' | 'new';
export interface Shot {
  readonly key: string;
  /** Seconds of the first frame that is saved. */
  readonly at: number;
  readonly values?: Record<string, unknown>;
  /** Names the shot when a scene has several. */
  readonly name?: string;
}

const SHOTS: readonly Shot[] = [
  { key: 'robot-arm', at: 6 },
  { key: 'area-lights', at: 5 },
  { key: 'night-market', at: 5 },
  { key: 'dominoes', at: 5 },
  { key: 'dominoes', at: 3, values: { view: 'occlusion' }, name: 'dominoes-occlusion' },
  { key: 'blockfall', at: 32 },
  { key: 'lit-models', at: 3 },
  { key: 'open-roads', at: 5 },
  { key: 'cloister', at: 4 },
  { key: 'kinetic', at: 4 },
  { key: 'hex-isle', at: 4 },
  { key: 'afterimage', at: 4 },
  { key: 'lattice', at: 3 },
  { key: 'classroom', at: 3 },
];

const here = (path: string) => fileURLToPath(new URL(path, import.meta.url));
const ROOTS = {
  base: { src: here('../../.base/examples/src'), viz: here('../../.base/viz') },
  new: {
    src: here('../../src'),
    viz: here('../../../../apps/typegpu-kit-docs/src/components/viz'),
  },
};

const decode: images.Decode = async ({ bytes }) => {
  const { data, info } = await sharp(bytes).toColourspace('srgb').ensureAlpha().raw().toBuffer({
    resolveWithObject: true,
  });
  return { width: info.width, height: info.height, pixels: data };
};

/** Seeds `Math.random` until the function it returns restores it. */
export function seeded() {
  const unseeded = Math.random;
  const seed = mulberry32.create(1);
  Math.random = () => mulberry32.sample(seed);
  return () => (Math.random = unseeded);
}

export async function sceneOf(side: Side, shot: Shot, root: TgpuRoot, surface: object) {
  const { src, viz } = ROOTS[side];
  const loading = { ...fromDisk, decode };
  if (shot.key === 'lit-models') {
    const figure = await import(/* @vite-ignore */ `${viz}/ModelLook.scene.ts`);
    return figure.createScene(root, surface, await figure.load(loading));
  }
  const { create } = await import(/* @vite-ignore */ `${src}/hosts.ts`);
  const scene = await create(shot.key, root, surface, loading);
  if (shot.values) {
    Object.assign(scene.settings.values, shot.values);
    await scene.settings.write();
  }
  return scene;
}

export const framesOf = (side: Side) =>
  import(
    /* @vite-ignore */ here(
      side === 'base' ? '../../.base/kit/src/frames.ts' : '../../../typegpu-kit/src/frames.ts',
    )
  );

export const chosen = () => {
  const only = process.env.LAB?.split(',');
  return SHOTS.map((shot) => ({ ...shot, name: shot.name ?? shot.key })).filter(
    ({ name }) => !only || only.includes(name),
  );
};

export const OUT = process.env.LAB_DIR ?? here('../../../../.lab-out');
