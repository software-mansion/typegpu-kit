import {
  bloom,
  cameras,
  clock,
  finish,
  passes,
  post,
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
import { createAudio } from './audio.ts';
import { createDirector } from './director.ts';
import { createGlaze } from './glaze.ts';
import { layoutOf, type Layout } from './layout.ts';
import { createLetters } from './letters.ts';
import { createRelief } from './relief.ts';
import { createSheet } from './sheet.ts';
import { ERASE, SEND, ui } from './ui.ts';
import { createWater, STEP } from './water.ts';

export interface SceneOptions {
  /** The type of the form, as `text.font` takes it. */
  readonly font: Baked;
}

const FOV = 0.36;
/** How far the reader looks up the page from its foot, in radians. */
const PITCH = -0.4;
/** How far they look along it from close by the field's rim. */
const LOW = -1.08;
/** Seconds after the last touch for which the story sounds. */
const LISTENS = 30;

export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = { tension: 1, ripples: 1, story: true, sound: true };
  let layout!: Layout;

  const screen = targets.create(root, surface, {
    hdr: { format: 'rgba16float', sampled: true },
    ldr: { format: 'rgba8unorm', sampled: true },
  });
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
    format: screen.ldr.format,
    source: screen.hdr,
    glow,
    settings: { exposure: 0.62, glowIntensity: 0.05, vignette: 0.12 },
  });
  const smooth = post.fxaa(root, { format: surface.format, source: screen.ldr });
  await root.compile();

  const audio = root.add(createAudio());
  const director = createDirector({
    font,
    letters,
    relief,
    hear(sound) {
      if (director.alone < LISTENS) audio.play(sound);
    },
  });
  const sim = clock.fixedStep({ step: STEP, steady: true, maxSteps: 16 });

  let fitted = 0;
  /** How far the camera stands to see the whole page. */
  let far = 2;
  const fit = () => {
    const aspect = surface.width / Math.max(surface.height, 1);
    if (aspect === fitted) return false;
    fitted = aspect;
    const next = layoutOf(surface);
    const [width, height] = next.size;
    const tan = Math.tan(FOV / 2);
    far = Math.max((height * 0.52) / tan, (width * 0.525) / (tan * aspect)) + 0.03;
    if (next === layout) return false;
    layout = next;
    sheet.fit(layout);
    director.restart(layout);
    return true;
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
    write(key) {
      if (key === 'sound') audio.volume(values.sound ? 1 : 0);
    },
  };

  const pointing: Pointing = {
    drag(x, y, start) {
      if (start) audio.wake();
      director.drag(pageAt(x, y), [x, y], start);
    },
    end() {
      director.release();
    },
  };

  const keyboard = Object.fromEntries(
    Object.keys(ui.keyboard.buttons).map((name) => [
      name,
      {
        press() {
          audio.wake();
          if (name === ERASE) director.erase();
          else if (name === SEND) director.send();
          else director.write(name);
        },
      },
    ]),
  );

  fit();

  return {
    settings,
    pointing,
    ui: { keyboard },

    frame(frame: Frame) {
      if (fit()) water.clear(frame.encoder);
      const steps = sim.update(frame.dt * director.pace);
      const span = steps * STEP;
      const { lean, close, weather } = director.update(span, values);
      // From the rim, where it dips and the water will come over, back to the whole page
      const [width, height] = layout.size;
      const rim = [
        layout.dips[0]!.x - width / 2,
        height / 2 - layout.field.at[1] - layout.field.half[1],
      ] as const;
      const wide = width > height;
      view.goal.yaw = 0.07 * close - lean[0] * 0.8;
      view.goal.pitch = PITCH + (LOW - PITCH) * close * (wide ? 1 : 0.7) + lean[1] * 0.75;
      view.goal.target = [
        (rim[0] + (wide ? 0.05 : -0.07)) * close,
        (rim[1] - (wide ? 0 : 0.06)) * close - 0.012,
        0,
      ];
      view.goal.distance = far * (1 - close * (wide ? 0.6 : 0.38));
      view.update(frame.dt);
      sheet.move(lean[0], lean[1]);
      water.weather.write(weather);
      // The sun stays in the room as the page tips under it
      const sun = [-0.52 - lean[0], 0.5 + lean[1], 0.72];
      const long = Math.hypot(...sun);
      glaze.look.write({
        sun: d.vec3f(sun[0]! / long, sun[1]! / long, sun[2]! / long),
        ripples: values.ripples,
        time: sim.time,
        lid: director.lid.closed,
        bulge: director.lid.bulge,
        field: weather.field,
      });
      letters.write({
        dt: span / 2,
        ...director.letters,
        shut: director.lid.closed > 0.5 ? 1 : 0,
        field: weather.field,
      });

      relief.record(frame);
      const compute = frame.encoder.beginComputePass();
      if (steps > 0) water.update(compute);
      for (let i = 0; i < steps; i++) water.step(compute);
      water.prepare(compute);
      if (steps > 0) {
        letters.step(compute);
        letters.step(compute);
      }
      compute.end();
      letters.record(frame.encoder);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, screen.ldr);
      smooth.record(frame, surface.view(frame));
      if (director.alone < LISTENS) audio.flow(director.flow);
    },
  };
}
