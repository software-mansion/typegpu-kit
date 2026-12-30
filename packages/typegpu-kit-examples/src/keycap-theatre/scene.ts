import {
  bloom,
  cameras,
  dof,
  finish,
  passes,
  targets,
  tone,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { Board, TALL, WIDE } from './board.ts';
import { createBones } from './bones.ts';
import { createCapMeshes, createCaps } from './caps.ts';
import { createCells } from './cells.ts';
import { createGaze } from './gaze.ts';
import { createKeys } from './keys.ts';
import { createLegends } from './legends.ts';
import { createMatching } from './matching.ts';
import { COLOURWAY_NAMES, Palette, paletteOf, type Colourway } from './palette.ts';
import { createPicture } from './picture.ts';
import { ACTS, createShow, LENS, type Act } from './show.ts';
import { createStudio } from './studio.ts';
import { createSweep } from './sweep.ts';
import { createTouch } from './touch.ts';

const HDR = 'rgba16float';
const SAMPLES = 4;
/** Keys farther than this from the eye are drawn with the plain mesh. */
const SIMPLER = 58;
/** Where the window's middle row is for the row the camera looks at, since it sees farther ahead. */
const AHEAD = 0.55;
/** The lens opening over the ordinary keyboard, in keys, which closes as the camera draws back. */
const APERTURE = 0.75;

/** A keyboard without an edge, whose caps and legends play the scene under them. */
export async function createScene(root: Scope, surface: Surface) {
  const values = {
    act: 'all' as Act,
    colourway: 'studio' as Colourway,
    relief: 1,
    legends: 'by shape' as 'by shape' | 'by brightness',
    sound: true,
  };

  const screen = targets.create(root, surface, {
    color: { format: HDR, samples: SAMPLES },
    depth: { format: 'depth24plus', samples: SAMPLES },
    hdr: { format: HDR, sampled: true },
    near: { format: 'depth24plus', sampled: true },
  });
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0, 0],
    distance: 30,
    fov: LENS,
    near: 2,
    far: 1200,
    damping: Infinity,
  });

  const board = root.createUniform(Board);
  const palette = root.createUniform(Palette, paletteOf(values.colourway));
  const bones = createBones(root);
  const cells = createCells(root, board);
  const legends = createLegends(root);
  const picture = createPicture(root, board, bones);
  const matching = createMatching({ board, palette, picture, legends });
  const touch = createTouch(root, { board, cells, picture });
  const meshes = createCapMeshes(root);
  const keys = createKeys(root, {
    board,
    palette,
    cells,
    matching,
    touch,
    camera: view,
    draws: meshes.draws,
    simpler: SIMPLER,
  });
  const studio = createStudio({ board, palette, cells });
  const caps = createCaps({ meshes, keys, cells, legends, studio });
  const sweep = createSweep(root, { board, palette, studio });

  const scene = passes.create(root, {
    color: screen.color,
    resolve: screen.hdr,
    depth: screen.depth,
    camera: view,
  });
  scene.add(...caps, sweep.casing, sweep.floor);
  const prepass = passes.create(root, { depth: screen.near, camera: view, label: 'prepass' });
  prepass.add(...caps, sweep.casing, sweep.floor);

  let close = 1;
  const blur = dof.create(root, {
    source: screen.hdr,
    camera: view,
    depth: screen.near,
    enabled: () => close > 0.12,
    settings: { focus: 30, aperture: APERTURE, limit: 0.012 },
  });
  const glow = bloom.create(root, { source: blur, settings: { threshold: 1.15 } });
  const final = finish.create(root, {
    format: surface.format,
    source: blur,
    tone: tone.neutral,
    glow,
    settings: { exposure: 1.06, vignette: 0.25, glowIntensity: 0.05 },
  });
  await root.compile();

  const audio = root.add(createAudio());
  const gaze = createGaze(view);
  const show = createShow(bones, {
    onKey(loud) {
      if (values.sound) audio.key(loud);
    },
  });

  const feel = (x: number, y: number, start: boolean) => {
    audio.wake();
    if (start && values.sound) audio.key(0.9);
    touch.move(x, y, true, start);
    show.touch();
  };
  /** Seconds that a tap still holds its key down. */
  let tapped = 0;
  /** Where on the surface a finger draws. */
  let finger: readonly [number, number] | undefined;
  const pointing: Pointing = {
    move(x, y) {
      if (tapped <= 0 && !finger) touch.move(x, y, false);
    },
    leave() {
      if (tapped <= 0) touch.lift();
    },
    press(x, y) {
      // A host may have begun the tap as a drag
      feel(x, y, !finger);
      tapped = 0.14;
    },
    drag(x, y, start) {
      tapped = 0;
      finger = [x, y];
      feel(x, y, start);
    },
    end() {
      finger = undefined;
      if (tapped <= 0) touch.lift();
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      act: { options: ACTS },
      colourway: { options: COLOURWAY_NAMES },
      relief: { min: 0, max: 2, step: 0.05 },
      legends: { options: ['by shape', 'by brightness'] },
      sound: {},
    },
    write(key) {
      if (key === undefined || key === 'colourway') palette.write(paletteOf(values.colourway));
    },
  };

  let baked = false;
  /** The window's shape in the last frame. */
  let shown: typeof WIDE | typeof TALL | undefined;
  const { now } = show;

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.05);
      const aspect = surface.width / surface.height;
      show.update(dt, aspect, values.act);
      close = now.close;
      gaze.follow(now.stand, finger, (1 - close) * (1 - now.dive * 0.6), dt);

      const size = aspect >= 1 ? WIDE : TALL;
      board.write({
        origin: [
          Math.floor(now.stand.target[0] - size[0] / 2),
          Math.floor(now.stand.target[2] - size[1] * AHEAD),
        ],
        size,
        home: now.home,
        source: now.source,
        reach: now.reach,
        stage: now.stage,
        time: now.time,
        dt,
        shore: now.shore,
        breaker: now.breaker,
        drowns: now.drowns,
        run: now.run,
        pressing: now.pressing,
        enter: now.enter,
        figure: bones.bounds,
        casing: Math.min(now.casing, 1),
        fresh: size === shown ? 0 : 1,
        relief: values.relief,
        byShape: values.legends === 'by shape' ? 1 : 0,
        ripples: now.ripples,
      });

      shown = size;

      const compute = frame.encoder.beginComputePass();
      if (!baked) {
        legends.bake(compute);
        frame.onSettle((outcome) => {
          baked ||= outcome === 'submitted';
        });
      }
      // The first frame paints too, so that the loop creates nothing when the board opens
      if (now.reach > 0 || !baked) picture.paint(compute, size);
      touch.step(compute, view, now.typist);
      keys.step(compute);
      compute.end();
      if (values.sound && audio.playing) {
        keys.moved.capture(frame);
        const strokes = keys.moved.take();
        if (strokes) audio.crowd(strokes.strokes + strokes.typed * 9);
      }
      if (tapped > 0) {
        tapped -= dt;
        if (tapped <= 0) touch.lift();
      }

      if (blur.enabled) {
        blur.settings.patch({ focus: now.stand.distance * 0.985, aperture: APERTURE * close });
        prepass.record(frame);
      }
      scene.record(frame);
      blur.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
