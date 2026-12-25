import { text, type Frame, type Surface } from '@typegpu/kit';
import * as gltf from '@typegpu/kit/gltf';
import type { TgpuRoot } from 'typegpu';
import * as character from '../../programs/character.ts';
import * as click from '../../programs/click-to-select.ts';
import * as firstPerson from '../../programs/first-person.ts';
import * as flock from '../../programs/flock.ts';
import * as frosted from '../../programs/frosted-glass.ts';
import * as glass from '../../programs/glass-and-sky.ts';
import * as grade from '../../programs/grade-and-screenshot.ts';
import * as labels from '../../programs/labels-and-hud.ts';
import * as lamps from '../../programs/lamps-at-night.ts';
import * as screenEffects from '../../programs/screen-effects.ts';
import * as sparks from '../../programs/sparks.ts';
import { fontFromDisk, readFromDisk, white } from './examples.ts';

interface Program {
  frame(frame: Frame): void;
  destroy(): void;
}

const model = async (name: string) => gltf.read(await readFromDisk(`skeletons/models/${name}.glb`));

/** Every program in `programs/`, with the files it needs. */
export const programs: Record<string, (root: TgpuRoot, surface: Surface) => Promise<Program>> = {
  'click-to-select': click.createScene,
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
  'labels-and-hud': async (root, surface) => {
    const { json, atlas } = await fontFromDisk('inter');
    return labels.createScene(root, surface, { font: text.read(json as text.FontData, atlas) });
  },
  'lamps-at-night': lamps.createScene,
  'screen-effects': screenEffects.createScene,
  sparks: sparks.createScene,
};
