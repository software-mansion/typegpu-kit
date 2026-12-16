import { cameras, pipelines, type Frame, type Surface } from '@typegpu/kit';
import type { Inject } from '@typegpu/kit/inject';
import { d, type TgpuRoot } from 'typegpu';
import type { Loaded } from '../assets.ts';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import type { assets } from './assets.ts';
import { across, board } from './board.ts';
import { createCollapse } from './collapse.ts';
import { createLook } from './look.ts';
import { clock } from './palette.ts';
import { createPieces, SETTLES } from './pieces.ts';
import { rulesOf } from './rules.ts';

const SIZES = [32, 64, 96, 128, 192, 256];
/** Share of the camera's distance per cell across the map that shows most of it. */
const FRAMING = 0.45;
/** Seconds without an open cell after which the solver rests, long enough for a count to arrive. */
const QUIET = 0.5;
/** The height the pointer tears at, that of the lowest ground. */
const GROUND = 0.18;

export const defaults = {
  /** Cells along each side of the map. */
  size: 128,
  /** Cells a second the wave spreads over a new map. */
  spread: 16,
  /** Times a frame that every cell narrows and decides. */
  passes: 2,
  /** How much the climate asks for roads, for water, and for hills. */
  town: 0,
  water: 0,
  hills: 1,
  /** How far around the pointer a stroke tears the map, in cells. */
  brush: 4,
  /** Starts a new map this many seconds after the last one settled, or never at 0. */
  again: 0,
};

/**
 * Solves a town of road, river, coast and hill tiles with wave function collapse, every cell at
 * once on the GPU. Tap to start a new map from there, or drag to tear it up and watch it heal.
 */
export async function createScene(
  root: TgpuRoot,
  surface: Surface,
  options: Loaded<typeof assets> & Partial<typeof defaults>,
) {
  const { models, ...chosen } = options;
  const values = { ...defaults, ...chosen };

  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0, 0],
    distance: values.size * FRAMING,
    yaw: 0.7,
    pitch: 0.62,
    pitchRange: [0.15, 1.5],
    distanceRange: [6, 420],
    near: 0.5,
    far: 900,
  });

  const rules = rulesOf((tile) => models[tile].meshes[0]);
  const wave = createCollapse(root, rules);
  const pieces = createPieces(root, { models, rules, wave, camera: view });
  const time = root.createUniform(d.f32);
  const width = root.createUniform(d.f32, values.size);
  const fills: Inject = (cfg) => cfg.with(clock, time).with(across, width);
  const look = createLook(root, surface, view, fills);
  look.add(board);
  for (const drawing of pieces.drawings) look.add(drawing);
  for (const caster of pieces.casters) look.cast(caster);
  await pipelines.compile([wave, pieces, look]);

  let size = 0;
  let seed = 0;
  let now = 0;
  let reach = 0;
  /** How far the farthest corner lies from where the wave started. */
  let corner = 0;
  /** When a cell was last open, or could have been. */
  let stirredAt = 0;
  let settledAt = Infinity;
  const origin: [number, number] = [0, 0];

  /** Starts a new map from a cell, which sweeps over the one that is there. */
  const restart = (x: number, y: number) => {
    origin[0] = x;
    origin[1] = y;
    seed++;
    reach = 0;
    corner = Math.hypot(Math.max(x, size - x), Math.max(y, size - y)) + 1;
    wave.map.patch({ seed, origin });
    stirredAt = now;
  };

  const resize = () => {
    size = values.size;
    wave.map.patch({ size });
    wave.reset();
    width.write(size);
    look.light.shadow.setExtent(size * 1.5);
    view.goal.distance = size * FRAMING;
    restart(size / 2, size / 2);
  };

  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  const hit = [0, 0, 0];
  /** The cell under a point of the surface, or undefined more than `margin` cells off the map. */
  const cellAt = (x: number, y: number, margin = 0) => {
    view.rayAt(x, y, ray);
    if (!cameras.hitHeight(ray, GROUND, hit)) return undefined;
    const cell: [number, number] = [hit[0] + size / 2 - 0.5, hit[2] + size / 2 - 0.5];
    const over = cell.every((along) => along >= -0.5 - margin && along <= size - 0.5 + margin);
    return over ? cell : undefined;
  };

  // The stroke since the last frame, held open while the pointer is down
  let held = false;
  const from: [number, number] = [0, 0];
  const to: [number, number] = [0, 0];
  const pointing: Pointing = {
    press(x, y) {
      const cell = cellAt(x, y);
      if (cell) restart(cell[0], cell[1]);
    },
    drag(x, y, start) {
      const cell = cellAt(x, y, values.brush);
      if (!cell) return;
      [to[0], to[1]] = cell;
      if (start || !held) [from[0], from[1]] = cell;
      held = true;
    },
    end() {
      held = false;
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      size: { label: 'cells a side', options: SIZES },
      spread: { label: 'cells a second', min: 4, max: 60, step: 1 },
      passes: { label: 'passes a frame', min: 1, max: 16, step: 1 },
      town: { label: 'roads', folder: 'climate', min: -2, max: 2, step: 0.1 },
      water: { folder: 'climate', min: -2, max: 2, step: 0.1 },
      hills: { folder: 'climate', min: 0, max: 1.5, step: 0.05 },
      brush: { label: 'tear radius', min: 1, max: 16, step: 0.5 },
      again: { label: 'new map after', min: 0, max: 30, step: 1 },
    },
    write(key) {
      wave.map.patch({ town: values.town, wet: values.water, hills: values.hills });
      if (size !== values.size) resize();
      else if (key === 'town' || key === 'water' || key === 'hills') restart(size / 2, size / 2);
    },
    actions: { 'new map': () => restart(size / 2, size / 2) },
    readouts: {
      'open cells': () => Math.round((wave.counts.latest?.open ?? 0) / values.passes),
      contradictions: () => wave.counts.latest?.repairs ?? 0,
    },
  };

  return {
    view,
    settings,
    pointing,

    frame(frame: Frame) {
      now = frame.time;
      time.write(now);
      view.update(frame.dt);

      const spreading = reach < corner;
      if (spreading) reach = Math.min(reach + frame.dt * values.spread, corner);
      if (spreading || held || (wave.counts.latest?.open ?? 1) > 0) stirredAt = now;
      const solving = now - stirredAt < QUIET;
      const stirred = now - stirredAt < QUIET + SETTLES;

      const compute = frame.encoder.beginComputePass();
      if (solving) {
        wave.map.patch({
          now,
          reach,
          strokeFrom: from,
          strokeTo: to,
          strokeRadius: held ? values.brush : 0,
        });
        [from[0], from[1]] = to;
        wave.step(compute, size, values.passes);
      } else if (stirred) wave.map.patch({ now });
      if (stirred) pieces.lay(compute, size);
      pieces.cull(compute);
      compute.end();
      if (solving) wave.counts.capture(frame);

      look.record(frame, stirred);

      if (stirred) settledAt = now;
      else if (values.again > 0 && now - settledAt > values.again) restart(size / 2, size / 2);
    },

    destroy() {
      for (const made of [look, pieces, wave]) made.destroy();
    },
  };
}
