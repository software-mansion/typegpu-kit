import {
  bloom,
  cameras,
  finish,
  post,
  targets,
  text,
  tone,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std, tgpu } from 'typegpu';
import type { Loaded } from '../assets.ts';
import type { ExampleScene } from '../contract.ts';
import type { Settings } from '../settings.ts';
import type { assets } from './assets.ts';
import { createAtmosphere } from './atmosphere.ts';
import { createAudio } from './audio.ts';
import { createIron } from './iron.ts';
import { createPan } from './pan.ts';
import { filming, posing } from './pose.ts';
import { createRun } from './run.ts';
import { PAN, Shot } from './shot.ts';
import { createSign } from './sign.ts';
import { createSparks } from './sparks.ts';
import { createTimer, reading } from './timer.ts';
import { createWhite } from './white.ts';

const HDR = 'rgba16float';
/** Display-space target for FXAA after the final pass. */
const LDR = 'rgba8unorm';
/** Rays a frame, which a larger screen spreads out. */
const MOST_PIXELS = 2_300_000;
/** Saturation after the tone curve, which greys a bright sky. */
const RICHNESS = 1.18;
/** How near the yolk a click has to land to break it, in units of floor. */
const YOLK_REACH = 0.42;

/**
 * An egg timer. The yolk is the sun of the pan's own air, and dragging it up or down sets the
 * minutes and the hour of the day together.
 */
export async function createScene(
  root: Scope,
  surface: Surface,
  options: Loaded<typeof assets>,
): Promise<ExampleScene> {
  const values = {
    /** Haze in the air, as a multiple of a clear day's. */
    haze: 1,
    /** How far the crust browns. */
    crispness: 0.9,
    glow: 0.1,
    sound: true,
  };
  const screen = targets.create(
    root,
    surface,
    { hdr: { format: HDR, sampled: true }, ldr: { format: LDR, sampled: true } },
    { resolution: () => Math.min(1, Math.sqrt(MOST_PIXELS / (surface.width * surface.height))) },
  );
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0.06, 0.1],
    distance: 2,
    pitch: 0.2,
    fov: 0.7,
    damping: 5,
  });
  const shot = root.createUniform(Shot);
  const timer = createTimer();
  const audio = root.add(createAudio());

  const air = createAtmosphere(root, { haze: values.haze, venus: 0 });
  const run = createRun(root, shot);
  const white = createWhite(root, shot, run);
  const iron = createIron(shot);
  const sign = createSign(root, text.font(root, options.font));
  const eye = finish.exposure(root, {
    source: screen.hdr,
    settings: { key: 0.085, lowest: 0.03, highest: 26, rise: 1.8, fall: 10 },
  });
  const pan = createPan(root, {
    camera: view,
    format: HDR,
    shot,
    air,
    white,
    iron,
    run,
    ink: sign.ink,
    exposure: eye,
  });
  const sparks = createSparks(root, { camera: view, format: HDR, shot, air });
  // What glows is what the eye finds bright, at any hour
  const bright = tgpu.fn(
    [d.vec3f],
    d.vec3f,
  )((color) => {
    'use gpu';
    return bloom.threshold(color * finish.current.$) / finish.current.$;
  });
  const glow = bloom.create(root, {
    source: screen.hdr,
    bright: bright.pipe(eye.inject()),
    settings: { threshold: 1.1 },
  });
  const final = finish.create(root, {
    format: LDR,
    source: screen.hdr,
    glow,
    exposure: eye,
    tone: tone.aces,
    grade: (color) => {
      'use gpu';
      const grey = std.dot(color, d.vec3f(0.2126, 0.7152, 0.0722));
      return std.saturate(std.mix(d.vec3f(grey), color, RICHNESS));
    },
    settings: { vignette: 0.3, glowIntensity: values.glow },
  });
  const smooth = post.fxaa(root, { format: surface.format, source: screen.ldr });
  await root.compile();

  let time = 0;
  let placed = false;
  let egg = 0;
  let rung = false;
  let broke = false;
  let zoom = 1;
  const at = [0, 0, 0];
  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      haze: { min: 0, max: 6, step: 0.05 },
      crispness: { min: 0, max: 1.4, step: 0.01 },
      glow: { min: 0, max: 0.4, step: 0.01 },
      sound: {},
    },
    write() {
      final.settings.patch({ glowIntensity: values.glow });
    },
  };

  return {
    settings,

    pointing: {
      drag(_x, y, start) {
        audio.wake();
        timer.drag(y, start);
      },
      end() {
        timer.letGo();
      },
      press(x, y) {
        audio.wake();
        view.rayAt(x, y, ray);
        if (cameras.hitHeight(ray, 0.12, at) && Math.hypot(at[0]!, at[2]!) < YOLK_REACH) {
          timer.pierce();
        } else {
          timer.spit();
        }
      },
      zoom(by) {
        zoom = Math.min(1.5, Math.max(0.6, zoom * by));
      },
    },

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.05);
      time += dt;
      const moment = timer.update(dt);
      if (moment.egg !== egg) {
        egg = moment.egg;
        run.clear();
      }
      if (moment.lifting > 0 && !rung) audio.bell();
      rung = moment.lifting > 0;
      if (moment.broken && !broke) audio.glug();
      broke = moment.broken;
      audio.update(dt, Math.min(1, Math.max(0, moment.sun / 0.4)), values.sound);

      const lens = filming(moment, surface.width / surface.height);
      Object.assign(view.goal, {
        pitch: lens.pitch,
        distance: lens.distance * zoom,
        fov: lens.fov,
      });
      if (placed) view.update(dt);
      else view.jump();
      placed = true;
      const { pitch, distance, target } = view.pose;
      const up = Math.sin(pitch) * distance + target[1] - PAN.height;
      const far = Math.cos(pitch) * distance + target[2] + PAN.rim - PAN.middle.y;

      shot.write({
        ...posing(moment, values),
        time,
        // The horizon lies just under the far rim
        tilt: Math.atan2(up, far) - 0.012,
      });
      air.setAir({ haze: values.haze, venus: moment.venus });
      const { time: minutes, word } = reading(moment.sun);
      sign.record(frame, minutes, moment.broken ? 'oops' : word);

      const compute = frame.encoder.beginComputePass();
      air.bake(compute, Math.sin(Math.atan2(moment.sun, 0.6) - 0.1));
      if (moment.runs) run.step(compute, dt);
      white.prepare(compute);
      compute.end();
      const pass = frame.encoder.beginRenderPass({ colorAttachments: { view: screen.hdr.view } });
      const { width, height } = screen.hdr.region;
      pass.setViewport(0, 0, width, height, 0, 1);
      pan.draw(pass);
      sparks.draw(pass);
      pass.end();
      glow.record(frame);
      eye.record(frame);
      final.record(frame.encoder, screen.ldr);
      smooth.record(frame.encoder, surface.view(frame));
    },
  };
}
