import {
  bloom,
  cameras,
  finish,
  passes,
  targets,
  text,
  tone,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createBoard, gridFor } from './board.ts';
import { createDirector } from './director.ts';
import { createFlaps, Look } from './flaps.ts';
import { createHall } from './hall.ts';
import { createReel } from './reel.ts';
import { createShows, createStage } from './shows.ts';
import { createSound } from './audio.ts';

const HDR = 'rgba16float';

export interface SceneOptions {
  /** What the flaps and the sign are printed with. */
  readonly font: Baked;
  /** Modules on the board, about. Default 3 300. */
  readonly modules?: number;
}

/** How far the surface's shape may change before the board is laid out anew. */
const GIVE = 0.08;

/** A departures board whose falling flaps show its flights, and then the places they go. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const { modules = 3300 } = options;
  const values = {
    /** Flaps a second each reel turns. */
    pace: 28,
    contrast: 1.6,
    /** How much falling flaps flash in the lamps. */
    flash: 1,
    draught: 1,
    sound: true,
  };

  const inter = root.add(text.font(root, options.font));
  const reel = createReel(root, inter);
  const layout = { grid: gridFor(surface, modules), aspect: surface.width / surface.height };
  const stage = createStage(root, () => layout.grid);
  const board = createBoard(root, reel, stage.scene);
  const shows = createShows(root, stage.scene, board.modules, () => layout.grid);
  const look = root.createUniform(Look);
  const hall = createHall(root, inter, board.glow, board.glowSize);
  const count = () => layout.grid.columns * layout.grid.rows;

  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0, 0],
    distance: 60,
    pitch: 0,
    fov: 0.5,
    near: 1,
    far: 400,
    pitchRange: [-0.6, 0.6],
    distanceRange: [2, 300],
    damping: 3,
  });
  const screen = targets.create(root, surface, {
    color: { format: HDR, samples: 4, transient: true },
    depth: { format: 'depth24plus', samples: 4, transient: true },
    hdr: { format: HDR, sampled: true },
  });
  const pass = passes.create(root, {
    color: screen.color,
    resolve: screen.hdr,
    depth: screen.depth,
    camera: view,
  });
  pass.add(hall.room, hall.letters, createFlaps(reel, board.modules, look, count), hall.people);

  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.1, knee: 0.6 } });
  const moment = root.createUniform(d.f32);
  const filmed = (color: d.v3f, uv: d.v2f) => {
    'use gpu';
    randf.seed3(d.vec3f(uv, moment.$));
    return color * (1 + (randf.sample() - 0.5) * 0.05);
  };
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: tone.aces,
    grade: filmed,
    settings: { vignette: 0.35, glowIntensity: 0.16, exposure: 1.15 },
  });

  const sound = root.add(createSound());
  const director = createDirector({ board, shows, view, surface, sound });

  const lay = () => {
    const { columns, rows } = layout.grid;
    board.lay(layout.grid);
    hall.fit(columns, rows);
    look.patch({ size: d.vec2u(columns, rows) });
    director.lay();
  };
  lay();
  await root.compile();

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      pace: { min: 6, max: 40, step: 1, label: 'flaps a second' },
      contrast: { min: 1, max: 4, step: 0.1, label: 'edge contrast' },
      flash: { min: 0, max: 3, step: 0.1, label: 'flash' },
      draught: { min: 0, max: 2, step: 0.1, label: 'draught' },
      sound: {},
    },
    write() {
      look.patch({ flash: values.flash });
      sound.muted = !values.sound;
    },
    actions: { 'next departure': () => director.next() },
  };

  const pointing: Pointing = {
    move: (x, y) => director.move(x, y),
    drag: (x, y, start) => director.drag(x, y, start),
    end: () => director.leave(),
    leave: () => director.leave(),
    press: (x, y) => director.press(x, y),
    zoom: (by) => director.zoom(by),
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      if (screen.fit()) {
        const aspect = surface.width / surface.height;
        if (Math.abs(aspect / layout.aspect - 1) > GIVE) {
          Object.assign(layout, { grid: gridFor(surface, modules), aspect });
          lay();
        }
      }
      director.update(frame, values);
      view.update(frame.dt);
      moment.write(frame.time % 1);
      hall.update(frame.time, director.sign, director.awe);

      shows.record(frame);
      board.record(frame, values, { tempo: director.tempo, listening: sound.listening });
      pass.record(frame, { discard: ['depth'] });
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
