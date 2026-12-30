import {
  bloom,
  clock,
  finish,
  passes,
  targets,
  tone,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createBar } from './bar.ts';
import { createCaustics } from './caustics.ts';
import { createNoise, SEA, TOP, World } from './glass.ts';
import { createLight } from './light.ts';
import { createMilk, STEP } from './milk.ts';
import { createShow, DROP } from './show.ts';
import { createThings } from './things.ts';
import { createTumbler } from './tumbler.ts';

const LOOK = { exposure: 1, vignette: 0.35, glowIntensity: 0.1 };

export interface SceneOptions {
  /** The menu's font. */
  readonly font?: Baked;
}

/** A glass with a drop of milk in it, and the sunset that a torch makes there. */
export async function createScene(root: Scope, surface: Surface, _options: SceneOptions = {}) {
  const values = { fat: 0.1 };
  const screen = targets.create(root, surface, { hdr: targets.HDR });
  const world = root.createUniform(World);
  const noise = createNoise(root);
  const milk = createMilk(root, noise);
  const things = createThings(world, noise);
  const light = createLight(root, { world, milk, things: things.distance });
  const caustics = createCaustics(root, { world, milk, noise });
  const bar = createBar(world, noise);
  const tumbler = createTumbler({ world, noise, milk, light, things, bar, caustics });

  const picture = passes.drawing({
    ...passes.fullScreen,
    draw(pass) {
      pass.setBindGroup(milk.layout, milk.group);
      pass.setBindGroup(light.layout, light.group);
      pass.draw(3);
    },
    label: 'milk sunset',
    pixelOf: ({ position, uv }) => {
      'use gpu';
      const clip = d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2);
      return d.vec4f(tumbler.pixel(clip, position.xy), 1);
    },
  });
  const scene = passes.create(root, { color: screen.hdr });
  scene.add(picture);
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.6, knee: 0.6 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: tone.agx,
    settings: LOOK,
  });
  await root.compile();

  const show = createShow();
  const sim = clock.fixedStep({ step: STEP, maxSteps: 2 });
  let started = false;

  const mix = (a: number, b: number, t: number) => a + (b - a) * t;
  const place = () => {
    const { state } = show;
    const aspect = surface.height / surface.width;
    const z = state.zoom;
    // Wide enough for the glass and the counter before it, whatever the picture's shape
    const tall = Math.max(4.15, 2.75 * aspect);
    const away = mix(8.2, 4.1, z);
    const tan = mix(tall / 2 / 8.2, Math.min(0.27, 0.27 * Math.max(1, aspect * 1.05)), z);
    const eye = d.vec3f(0, mix(1.72, SEA + 0.36, z), away);
    const look = d.vec3f(0, mix(1.66, SEA + 0.52, z), 0);
    const forward = d.vec3f(0, look.y - eye.y, -eye.z);
    const length = Math.hypot(forward.y, forward.z);
    const f = d.vec3f(0, forward.y / length, forward.z / length);
    world.write({
      eye,
      time: state.time,
      right: d.vec3f(1, 0, 0),
      aspect,
      up: d.vec3f(0, -f.z, f.y),
      tan,
      forward: f,
      milk: state.milk,
      torch: d.vec3f(...show.torch()),
      fat: values.fat,
      drop: d.vec4f(state.drop.x, state.drop.y, state.drop.z, state.drop.radius),
      boat: d.vec4f(state.boat.x, SEA + 0.02, state.boat.z, state.boat.heading),
      shift: d.vec2f(aspect < 1 ? mix(0.26, 0, z) : 0, 0),
      ripple: state.since,
      swell: state.swell,
      olive: state.olive,
      gain: 1,
    });
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: { fat: { label: 'fog', min: 0, max: 0.6, step: 0.01 } },
  };
  const pointing: Pointing = {};

  return {
    settings,
    pointing,
    frame(frame: Frame) {
      const { state } = show;
      const compute = frame.encoder.beginComputePass();
      if (!started) {
        started = true;
        noise.bake(compute);
      }
      for (let steps = sim.update(frame.dt); steps > 0; steps--) {
        show.update(STEP);
        const landed = show.take();
        milk.params.write({
          drop: d.vec4f(state.drop.x, TOP - 0.13, state.drop.z, DROP * 1.7),
          dropMilk: landed * 7,
          dropSpeed: state.since < 0.12 ? 1.5 : 0,
          milk: state.milk,
          settling: show.settling,
          stir: d.vec3f(...state.stir.at),
          time: state.time,
          push: d.vec3f(...state.stir.push),
          keep: state.keep,
        });
        milk.step(compute);
      }
      place();
      light.record(compute);
      compute.end();
      caustics.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
