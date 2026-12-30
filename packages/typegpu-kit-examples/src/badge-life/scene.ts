import {
  clock,
  finish,
  passes,
  readback,
  targets,
  text,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { ExampleScene, Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createSounds } from './audio.ts';
import { createBadges } from './badges.ts';
import { APPS, createBoard, planOf } from './board.ts';
import { createEyes } from './eyes.ts';
import { createHome, Sharp } from './home.ts';
import { createLabels } from './labels.ts';
import { createLife, STEP } from './life.ts';
import { createSkin } from './skin.ts';
import { MATRICES, mutate, NAMES, type MatrixName } from './species.ts';
import { createStory } from './story.ts';
import { createTouch } from './touch.ts';

/** Picture pixels per canvas pixel each way, up to 2, while the picture stays below this many. */
const MOST = 4.3e6;
const PICTURE = { format: 'rgba16float', sampled: true } as const;
/** How far Shuffle strays from the matrix it picks. */
const STRAY = 0.16;
/** Seconds between two blinks, and how long one takes. */
const BLINK = { every: 3.3, length: 0.16 };

export interface SceneOptions {
  /** The font of the names and numbers, as `text.font` takes it. */
  readonly font: text.Baked;
  readonly random?: () => number;
}

/** A home screen whose notification badges burst into Particle Life. */
export async function createScene(
  root: Scope,
  surface: Surface,
  { font: baked, random = Math.random }: SceneOptions,
): Promise<ExampleScene> {
  const values = {
    matrix: 'cells' as MatrixName,
    finger: 'food' as 'food' | 'fear',
    energy: 1,
    sound: true,
  };
  let plan = planOf(surface.width, surface.height);
  const gpu = createBoard(root, plan);
  const finer = targets.scaled(surface, () =>
    Math.min(
      2,
      Math.max(1, Math.floor(Math.sqrt(MOST / (surface.width * surface.height)) * 2) / 2),
    ),
  );
  const screen = targets.create(root, finer, {
    home: { format: 'rgba8unorm-srgb', sampled: true },
    field: PICTURE,
    lit: PICTURE,
    shade: { ...PICTURE, scale: 0.25 },
  });
  const sharp = root.createUniform(Sharp, { pixels: screen.width / (2 * plan.half.x) });
  const font = text.font(root, baked);
  const sounds = createSounds(() => values.sound);

  const life = createLife(root, gpu);
  life.setMatrix(MATRICES[values.matrix]);
  const badges = createBadges(root, font, gpu);
  const labels = createLabels(root, font, gpu);
  labels.write(plan);
  const skin = createSkin(root, gpu, {
    life,
    sharp,
    badges: badges.plates,
    home: screen.home,
    field: screen.field,
    shade: screen.shade,
  });
  const eyes = createEyes(root, gpu, life, sharp);
  const touch = createTouch(root, gpu, sharp);

  const home = passes.create(root, { color: screen.home });
  home.add(createHome(root, gpu, sharp).drawing, labels.drawing);
  const field = passes.create(root, { color: screen.field });
  field.add(skin.domes, skin.plates);
  const shade = passes.create(root, { color: screen.shade });
  shade.add(skin.shadows, skin.plateShadows);
  const lit = passes.create(root, { color: screen.lit });
  lit.add(skin.lacquer, skin.halos, eyes.drawing, badges.drawing, touch.drawing);
  const final = finish.create(root, {
    format: surface.format,
    source: screen.lit,
    tone: null,
    settings: { vignette: 0.12 },
  });
  const counts = readback.create(root, life.tally, {
    as: Uint32Array,
    size: APPS.length * 4,
    hz: 30,
  });
  await root.compile();

  const sim = clock.fixedStep({ step: STEP });
  const shuffle = () => {
    values.matrix = NAMES[(NAMES.indexOf(values.matrix) + 1) % NAMES.length];
    life.setMatrix(mutate(MATRICES[values.matrix], STRAY, random));
  };
  const story = createStory({ life, plan: () => plan, values, sounds, shuffle });
  const start = APPS.map(({ unread }) => unread);
  let painted = false;
  let seconds = 0;
  let pull = 0;

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      matrix: { options: NAMES, live: true },
      finger: { options: ['food', 'fear'] },
      energy: { min: 0.3, max: 2, step: 0.05 },
      sound: {},
    },
    write(key) {
      if (key === 'matrix') life.setMatrix(MATRICES[values.matrix]);
    },
    actions: { shuffle, 'mark all as read': story.read },
  };

  const pointing: Pointing = {
    move: story.move,
    leave: story.leave,
    press(x, y) {
      sounds.wake();
      story.press(x, y);
    },
    drag(x, y) {
      sounds.wake();
      story.drag(x, y);
    },
    end: story.end,
  };

  return {
    settings,
    pointing,
    destroy: sounds.destroy,

    frame(frame: Frame) {
      if (screen.fit() || !painted) {
        plan = planOf(surface.width, surface.height);
        gpu.board.write(plan);
        sharp.write({ pixels: screen.width / (2 * plan.half.x) });
        labels.write(plan);
        home.record(frame);
        painted = true;
      }
      const steps = sim.update(frame.dt);
      const elapsed = steps * STEP;
      seconds += elapsed;
      const births = story.update(elapsed);
      life.record(frame, steps, births);
      counts.capture(frame);
      badges.update(elapsed, plan, counts.latest ?? start, story.twitchOf);

      const blinking = seconds % BLINK.every;
      const { finger } = story;
      pull += ((finger ? 1 : 0) - pull) * clock.ease(frame.dt, 9);
      eyes.gaze.write({
        at: finger ?? d.vec2f(),
        pull,
        blink: Math.max(
          story.nerves,
          blinking < BLINK.length ? Math.sin((blinking / BLINK.length) * Math.PI) : 0,
        ),
      });
      touch.write(story.touch);

      field.record(frame);
      shade.record(frame);
      lit.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
