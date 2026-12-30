import {
  bloom,
  cameras,
  clock,
  finish,
  passes,
  targets,
  text,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createDirector } from './director.ts';
import { createGlaze } from './glaze.ts';
import { layoutOf } from './layout.ts';
import { createLetters } from './letters.ts';
import { createRelief } from './relief.ts';
import { createSheet } from './sheet.ts';
import { createWater, STEP } from './water.ts';

export interface SceneOptions {
  /** The type of the form, as `text.font` takes it. */
  readonly font: Baked;
}

const FOV = 0.36;
/** How far the reader looks up the page from its foot, in radians. */
const PITCH = -0.3;

export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = { tension: 1, ripples: 1, story: true, sound: true };
  let layout = layoutOf(surface);

  const screen = targets.create(root, surface, { hdr: { format: 'rgba16float', sampled: true } });
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0, 0],
    distance: 2,
    yaw: 0,
    pitch: PITCH,
    fov: FOV,
    near: 0.05,
    far: 20,
    damping: Infinity,
  });
  const font = text.font(root, options.font);
  const sheet = createSheet(root);
  const relief = createRelief(root, font, sheet);
  const water = createWater(root, { sheet, relief });
  const letters = createLetters(root, font, { sheet, relief, water });
  const glaze = createGlaze(root, { sheet, relief, water, letters });
  const scene = passes.create(root, { color: screen.hdr, camera: view, label: 'page' });
  scene.add(glaze.drawing);
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.6, knee: 0.5 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    settings: { exposure: 0.62, glowIntensity: 0.05, vignette: 0.12 },
  });
  await root.compile();

  const director = createDirector({ font, letters, relief });
  const sim = clock.fixedStep({ step: STEP, steady: true });

  let fitted = 0;
  const fit = () => {
    const aspect = surface.width / Math.max(surface.height, 1);
    if (aspect === fitted) return;
    fitted = aspect;
    const next = layoutOf(surface);
    layout = next;
    sheet.fit(layout);
    water.clear();
    director.restart(layout);
    const [width, height] = layout.size;
    const tan = Math.tan(FOV / 2);
    view.goal.distance = Math.max((height * 0.52) / tan, (width * 0.525) / (tan * aspect)) + 0.03;
    view.goal.target = [0, -0.012, 0];
  };

  const seen = { origin: [0, 0, 0], direction: [0, 0, 0] };
  /** The page point under a surface point. */
  const pageAt = (x: number, y: number): [number, number] => {
    view.rayAt(x, y, seen);
    const t = -seen.origin[2]! / Math.min(seen.direction[2]!, -1e-3);
    return [
      seen.origin[0]! + seen.direction[0]! * t + layout.size[0] / 2,
      layout.size[1] / 2 - seen.origin[1]! - seen.direction[1]! * t,
    ];
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      tension: { label: 'surface tension', min: 0, max: 2, step: 0.05 },
      ripples: { min: 0, max: 2, step: 0.05 },
      story: { label: 'play by itself' },
      sound: {},
    },
  };

  const pointing: Pointing = {
    drag(x, y, start) {
      director.drag(pageAt(x, y), [x, y], start);
    },
    end() {
      director.release();
    },
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      fit();
      const steps = sim.update(frame.dt);
      const span = steps * STEP;
      const { lean, weather } = director.update(span, values);
      view.goal.yaw = -lean[0] * 0.9;
      view.goal.pitch = PITCH + lean[1] * 0.75;
      view.update(frame.dt);
      sheet.move(lean[0], lean[1], sim.time, STEP);
      water.weather.write(weather);
      // The sun stays in the room as the page tips under it
      const sun = [-0.52 - lean[0], 0.5 + lean[1], 0.72];
      const long = Math.hypot(...sun);
      glaze.look.write({
        sun: d.vec3f(sun[0]! / long, sun[1]! / long, sun[2]! / long),
        ripples: values.ripples,
        time: sim.time,
        lid: 0,
        bulge: 0,
      });
      letters.write({ dt: span / 2, ...director.letters });

      relief.record(frame);
      const compute = frame.encoder.beginComputePass();
      water.step(compute, steps);
      if (steps > 0) {
        letters.step(compute);
        letters.step(compute);
      }
      compute.end();
      letters.draw(frame.encoder);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
