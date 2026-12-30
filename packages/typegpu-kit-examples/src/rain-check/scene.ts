import {
  ao,
  bloom,
  cameras,
  clock,
  finish,
  lighting,
  meshPool,
  passes,
  readback,
  targets,
  text,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { ExampleScene, Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createLake } from './lake.ts';
import { Body, createMeetings } from './meetings.ts';
import { createPrint } from './print.ts';
import { createBlocks, createTray } from './stage.ts';
import { createStory } from './story.ts';
import { createWater, TICK } from './water.ts';
import { COUNT } from './week.ts';

const HDR = 'rgba16float';
const SAMPLES = 4;

/** The light over the week: in the sun, and under the cloud. */
const FAIR = {
  sunDirection: [-0.62, 1, 0.42],
  sunColor: [1, 0.86, 0.66],
  sunIntensity: 1.05,
  skyTop: [0.42, 0.5, 0.66],
  skyBottom: [0.4, 0.32, 0.27],
} as const;
const FOUL = {
  sunColor: [0.72, 0.8, 1],
  sunIntensity: 0.5,
  skyTop: [0.3, 0.35, 0.48],
  skyBottom: [0.13, 0.14, 0.2],
} as const;
/** The air behind the tray, from its bottom to its top. */
const AIR = {
  fair: [d.vec3f(0.98, 0.48, 0.25), d.vec3f(1, 0.72, 0.42)],
  foul: [d.vec3f(0.1, 0.12, 0.22), d.vec3f(0.2, 0.25, 0.4)],
} as const;

/** The camera: a long lens high over the front edge. */
const SHOT = { fov: 0.42, pitch: 0.92, target: [0, 0.1, -0.5], wide: 9.3, tall: 6.9 } as const;

export interface SceneOptions {
  /** The font of the calendar, as `text.font` takes it. */
  readonly font: Baked;
}

const mixed = (a: readonly number[], b: readonly number[], t: number) =>
  a.map((from, i) => from + (b[i]! - from) * t) as [number, number, number];

/** A calendar's week that a cloud rains off: meetings are blocks that float away on the water. */
export async function createScene(
  root: Scope,
  surface: Surface,
  options: SceneOptions,
): Promise<ExampleScene> {
  const values = { rain: 1, storm: 1.35, importance: 1 };
  const screen = targets.create(root, surface, {
    color: { format: HDR, samples: SAMPLES, transient: false },
    depth: { format: 'depth24plus', samples: SAMPLES, transient: false },
    dry: { format: HDR, sampled: true },
    hdr: { format: HDR, sampled: true },
    far: { format: 'depth32float', sampled: true },
  });
  const view = cameras.orbit(root, {
    size: surface,
    target: SHOT.target,
    distance: 20,
    pitch: SHOT.pitch,
    fov: SHOT.fov,
    near: 4,
    far: 60,
    damping: 3,
  });
  /** Stands far enough back for the week to fit the picture's narrower side. */
  const frameShot = () => {
    const aspect = surface.width / surface.height;
    const half = Math.tan(SHOT.fov / 2);
    view.goal.distance = Math.max(SHOT.wide / 2 / (half * aspect), SHOT.tall / 2 / half);
  };
  frameShot();
  view.jump();

  const meetings = createMeetings(root);
  const water = createWater(root, meetings.standing);
  const stepMeetings = meetings.stepper(water);
  const print = createPrint(root, text.font(root, options.font));
  const Air = d.struct({ low: d.vec3f, high: d.vec3f });
  const air = root.createUniform(Air);
  const skyOf = (direction: d.v3f) => {
    'use gpu';
    // The water mirrors a paler sky than the air behind the tray
    const up = std.saturate(direction.y);
    const soft = std.mix(air.$.low, air.$.high, up);
    return std.mix(soft, d.vec3f(std.dot(soft, d.vec3f(0.33))), 0.55) * d.vec3f(0.9, 1, 1.12);
  };

  const pool = meshPool.create(root);
  const tray = createTray(root, pool, water, print);
  const blocks = createBlocks(root, { pool, box: tray.box, meetings, water, print });
  const solids = [...tray.drawings, blocks];

  const light = lighting.create(root, {
    settings: { ...FAIR, skyReflection: 0.5 },
    shadow: { size: 2048, extent: 11, center: [0, 0, 0], filter: 9 },
  });
  const early = passes.create(root, { camera: view, depth: screen.far, label: 'depth' });
  early.add(...solids);
  light.shadow.add(...solids);
  const occlusion = ao.create(root, {
    camera: view,
    depth: screen.far,
    settings: { radius: 0.55, power: 1.9 },
  });
  const opaque = passes
    .create(root, {
      camera: view,
      color: screen.color,
      depth: screen.depth,
      resolve: screen.dry,
      shared: [occlusion, print.sheet, print.banner],
      label: 'week',
    })
    .pipe(light.inject());
  opaque.add(
    passes.drawing({
      ...passes.fullScreen,
      label: 'air',
      only: 'color',
      depthStencil: { depthWriteEnabled: false, depthCompare: 'always' },
      pixelOf: ({ uv }) => {
        'use gpu';
        const across = std.length((uv - d.vec2f(0.42, 0.25)) * d.vec2f(1.1, 0.9));
        const color = std.mix(air.$.high, air.$.low, std.smoothstep(0, 1, across));
        return d.vec4f(color, 1);
      },
    }),
    ...solids,
  );
  const lake = createLake(root, { water, behind: screen.dry, far: screen.far, sky: skyOf });
  const wet = passes
    .create(root, {
      camera: view,
      color: screen.color,
      depth: screen.depth,
      resolve: screen.hdr,
      shared: [screen.dry, screen.far],
      label: 'water',
    })
    .pipe(light.inject());
  wet.add(lake.surface, lake.falls);

  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.6 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    settings: { vignette: 0.22, glowIntensity: 0.1 },
  });

  const sim = clock.fixedStep({ step: TICK, maxSteps: 3 });
  const story = createStory();
  /** Words a body takes, and where its height, float and life are among them. */
  const words = d.sizeOf(Body) / 4;
  const { afloat, life } = { afloat: 14, life: 20 };
  const told = readback.create(root, meetings.buffer, {
    bytes: true,
    hz: 20,
    decode: (bytes) => {
      const floats = new Float32Array(bytes);
      const whole = new Uint32Array(bytes);
      let floating = 0;
      let here = 0;
      for (let i = 0; i < COUNT; i++) {
        if (whole[i * words + life] !== 0) continue;
        here++;
        if (floats[i * words + afloat]! > 0.6) floating++;
      }
      return { afloat: floating, here };
    },
  });

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      rain: { label: 'downpour', min: 0.3, max: 2, step: 0.05 },
      storm: { label: 'cloud size', min: 0.7, max: 2.4, step: 0.05 },
      importance: { label: 'weight of meetings', min: 0.4, max: 1.8, step: 0.05 },
    },
  };

  const pointing: Pointing = {};

  await root.compile();

  return {
    view,
    settings,
    pointing,
    frame(frame: Frame) {
      frameShot();
      view.update(frame.dt);
      const steps = sim.update(frame.dt);
      story.update(steps * TICK, told.latest ?? { afloat: 0, here: COUNT }, true);
      const { now } = story;
      print.record(frame, now.mood);

      const { sun } = now;
      light.settings.patch({
        sunColor: mixed(FOUL.sunColor, FAIR.sunColor, sun),
        sunIntensity: FOUL.sunIntensity + (FAIR.sunIntensity - FOUL.sunIntensity) * sun,
        skyTop: mixed(FOUL.skyTop, FAIR.skyTop, sun),
        skyBottom: mixed(FOUL.skyBottom, FAIR.skyBottom, sun),
      });
      air.write({
        low: std.mix(AIR.foul[0], AIR.fair[0], sun),
        high: std.mix(AIR.foul[1], AIR.fair[1], sun),
      });
      water.weather.write({
        at: d.vec2f(now.cloud[0], now.cloud[1]),
        radius: values.storm,
        rain: now.rain * values.rain,
        finger: d.vec2f(99),
        push: d.vec2f(),
        pour: 0,
        open: now.open,
        drying: now.drying,
        seconds: sim.time,
      });
      meetings.orders.write({
        origin: d.vec3f(),
        holding: 0,
        direction: d.vec3f(0, -1, 0),
        weight: values.importance,
        reach: d.vec2f(),
        grab: 0,
        cue: now.cue,
      });

      const compute = frame.encoder.beginComputePass();
      for (let i = 0; i < steps; i++) {
        water.step(compute);
        stepMeetings(compute);
        water.shape(compute);
      }
      compute.end();
      told.capture(frame);

      light.shadow.record(frame);
      early.record(frame);
      occlusion.record(frame);
      opaque.record(frame);
      wet.record(frame, { clear: false });
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
