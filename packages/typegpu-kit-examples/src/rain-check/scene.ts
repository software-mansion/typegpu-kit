import {
  ao,
  bloom,
  cameras,
  clock,
  finish,
  lighting,
  meshPool,
  passes,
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
import { createSounds } from './audio.ts';
import { createCrew } from './crew.ts';
import { createLake } from './lake.ts';
import { createContacts } from './contacts.ts';
import { createFloating } from './floating.ts';
import { createMeetings } from './meetings.ts';
import { createNews } from './news.ts';
import { createPrint } from './print.ts';
import { CLOUD_HEIGHT, createShower } from './shower.ts';
import { createBlocks, createTray } from './stage.ts';
import { createStory } from './story.ts';
import { TICK } from './cells.ts';
import { createWater } from './water.ts';
import { COUNT, MEETINGS, PAGE } from './week.ts';

const HDR = 'rgba16float';
const SAMPLES = 4;

/** The light over the week: in the sun, and under the cloud. */
const FAIR = {
  sunDirection: [-0.6, 1, -0.42],
  sunColor: [1, 0.86, 0.66],
  sunIntensity: 1.05,
  skyTop: [0.42, 0.5, 0.66],
  skyBottom: [0.4, 0.32, 0.27],
} as const;
const FOUL = {
  sunColor: [0.7, 0.86, 1],
  sunIntensity: 0.62,
  skyTop: [0.26, 0.4, 0.62],
  skyBottom: [0.1, 0.16, 0.28],
} as const;
/** The air behind the tray, from its bottom to its top. */
const AIR = {
  fair: [d.vec3f(0.98, 0.48, 0.25), d.vec3f(1, 0.72, 0.42)],
  foul: [d.vec3f(0.03, 0.09, 0.26), d.vec3f(0.08, 0.24, 0.52)],
} as const;

/** The camera: a long lens high over the front edge. */
const SHOT = {
  fov: 0.42,
  pitch: 0.92,
  steep: 1.12,
  push: 0.15,
  tallPush: 0.38,
  first: [0.6, 0.1, -0.9],
  target: [0, 0.1, -0.2],
  wide: 9.3,
  tall: 7.5,
} as const;

export interface SceneOptions {
  /** The font of the calendar, as `text.font` takes it. */
  readonly font: Baked;
}

/** How much of a cloud at `x` hangs over the page. */
const overPage = (x: number) => std.saturate((PAGE.width / 2 - Math.abs(x)) / 0.5);

const mixed = (a: readonly number[], b: readonly number[], t: number) =>
  a.map((from, i) => from + (b[i]! - from) * t) as [number, number, number];

const kept = ([x, z]: readonly [number, number]) =>
  [
    Math.min(Math.max(x, -PAGE.width / 2 - 0.3), PAGE.width / 2 + 0.3),
    Math.min(Math.max(z, -PAGE.depth / 2 - 0.4), PAGE.depth / 2),
  ] as const;

const Air = d.struct({ low: d.vec3f, high: d.vec3f });

/** A calendar's week that a cloud rains off: meetings are blocks that float away on the water. */
export async function createScene(
  root: Scope,
  surface: Surface,
  options: SceneOptions,
): Promise<ExampleScene> {
  const values = { rain: 1, storm: 1.35, importance: 1, sound: true };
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
    distanceRange: [8, 58],
    pitch: SHOT.pitch,
    fov: SHOT.fov,
    near: 4,
    far: 70,
    damping: 3,
  });
  const shot = { distance: 20, pitch: SHOT.pitch as number };
  /**
   * Stands far enough back for the week to fit the picture's narrower side, `close` by up to 1 to
   * the first meeting that lifts. It moves the goal by what has changed, so a viewer's own turn
   * and zoom stay.
   */
  const frameShot = (close: number) => {
    const aspect = surface.width / surface.height;
    const half = Math.tan(SHOT.fov / 2);
    const fits = Math.max(SHOT.wide / 2 / (half * aspect), SHOT.tall / 2 / half);
    const tall = std.saturate((1.1 - aspect) * 2);
    const distance = fits * (1 - close * std.mix(SHOT.push, SHOT.tallPush, tall));
    // A tall picture has room to look further down into the week
    const pitch = SHOT.pitch + (SHOT.steep - SHOT.pitch) * tall;
    view.goal.distance *= distance / shot.distance;
    view.goal.pitch += pitch - shot.pitch;
    shot.distance = distance;
    shot.pitch = pitch;
    SHOT.target.forEach((from, a) => {
      view.goal.target[a] = from + (SHOT.first[a]! - from) * close * 0.5;
    });
  };
  frameShot(0);
  view.jump();

  const meetings = createMeetings(root);
  const water = createWater(root, meetings.standing, meetings.held);
  const float = createFloating(root, meetings, water);
  const part = createContacts(root, meetings, water);
  const print = createPrint(root, text.font(root, options.font));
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
  const crew = createCrew(root, { pool, meetings, water });
  const shower = createShower(root, pool, water);
  const solids = [...tray.drawings, blocks, ...crew.drawings, shower.cloud];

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
  wet.add(lake.surface, lake.falls, shower.rain);

  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.6 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    settings: { vignette: 0.22, glowIntensity: 0.1 },
  });

  const sim = clock.fixedStep({ step: TICK, maxSteps: 2 });
  const story = createStory();
  const sounds = createSounds();
  const told = createNews(root, meetings);

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      rain: { label: 'downpour', min: 0.3, max: 2, step: 0.05 },
      storm: { label: 'cloud size', min: 0.7, max: 2.4, step: 0.05 },
      importance: { label: 'weight of meetings', min: 0.4, max: 1.8, step: 0.05 },
      sound: {},
    },
  };

  const ray = { origin: [0, 0, 0], direction: [0, -1, 0] };
  const spot = [0, 0, 0];
  /** The ray of a press or of a stroke's first point, kept until a tick has heard it. */
  const aim = { origin: d.vec3f(), direction: d.vec3f(0, -1, 0) };
  let beat = 0;
  const hand = {
    /** What the stroke holds: the cloud, or the week. */
    holds: undefined as 'cloud' | 'week' | undefined,
    grab: 0,
    /** Where the finger meets the water, and how it moves there. */
    at: [99, 99] as [number, number],
    push: [0, 0] as [number, number],
    /** How far it went since the last tick. */
    moved: [0, 0] as [number, number],
  };
  /** Points the ray and finds where it meets a height, on the page. */
  const reach = (x: number, y: number, height: number) => {
    view.rayAt(x, y, ray);
    return cameras.hitHeight(ray, height, spot) ? ([spot[0]!, spot[2]!] as const) : undefined;
  };

  const order = (grab: number) => {
    hand.grab = grab;
    aim.origin = d.vec3f(ray.origin[0]!, ray.origin[1]!, ray.origin[2]!);
    aim.direction = d.vec3f(ray.direction[0]!, ray.direction[1]!, ray.direction[2]!);
  };

  const pointing: Pointing = {
    press(x, y) {
      sounds.open();
      if (!reach(x, y, 0.35)) return;
      story.touch();
      order(2);
    },
    drag(x, y, start) {
      sounds.open();
      if (start) {
        const { cloud } = story.now;
        const near = reach(x, y, CLOUD_HEIGHT);
        const far = near ? Math.hypot(near[0] - cloud[0], (near[1] - cloud[1]) * 0.8) : 9;
        hand.holds = far < 0.95 ? 'cloud' : 'week';
        if (hand.holds === 'week') {
          reach(x, y, 0.35);
          order(1);
        }
      }
      if (hand.holds === 'cloud') {
        const at = reach(x, y, CLOUD_HEIGHT);
        if (at) story.hold(kept(at));
        return;
      }
      story.touch();
      const at = reach(x, y, 0.35);
      if (!at) return;
      if (!start) {
        hand.moved[0] += at[0] - hand.at[0];
        hand.moved[1] += at[1] - hand.at[1];
      }
      hand.at = [...at];
    },
    end() {
      if (hand.holds === 'cloud') story.hold(undefined);
      hand.holds = undefined;
    },
  };

  await root.compile();

  return {
    view,
    settings,
    pointing,
    destroy: sounds.close,
    frame(frame: Frame) {
      const steps = sim.update(frame.dt);
      const news = told.take();
      for (const event of news) {
        const weight = event.meeting === undefined ? 0 : MEETINGS[event.meeting]!.draft * 3;
        if (event.kind === 'loose') sounds.pop(1 - weight);
        else if (event.kind === 'gone') sounds.gone();
        else sounds.land(weight);
      }
      if (hand.holds === 'week') story.touch();
      if (steps > 0) {
        // Eased, since pointers report less often than the water steps
        const eased = clock.ease(steps * TICK, 24);
        for (const a of [0, 1] as const) {
          hand.push[a] += (hand.moved[a] / (steps * TICK) - hand.push[a]) * eased;
          hand.moved[a] = 0;
        }
      }
      const falling = story.now.rain * overPage(story.now.cloud[0]);
      story.update(steps * TICK, { ...told.latest, wet: falling > 0.6 });
      const { now } = story;
      frameShot(now.close);
      view.update(frame.dt);
      print.record(frame, now.mood, now.week);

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
        rain: now.rain * values.rain * overPage(now.cloud[0]),
        finger: hand.holds === 'week' ? d.vec2f(...hand.at) : d.vec2f(99),
        push: d.vec2f(...hand.push),
        pour: hand.holds === 'week' ? 0.12 : 0,
        open: now.open,
        drying: now.drying,
        still: now.still,
        seconds: sim.time,
      });
      shower.state.write({
        at: d.vec3f(now.cloud[0], CLOUD_HEIGHT, now.cloud[1]),
        scale: (0.62 + 0.3 * now.full) * (0.75 + values.storm * 0.2),
        dark: 0.25 * std.saturate(now.full * 2 - 1.1) + 0.75 * Math.min(now.rain / 1.5, 1),
        lean: -now.drift * 0.05,
      });
      meetings.orders.write({
        origin: aim.origin,
        holding: hand.holds === 'week' ? 1 : 0,
        direction: aim.direction,
        beat,
        weight: values.importance,
        reach: d.vec2f(...hand.at),
        grab: hand.grab,
        cue: now.cue,
      });

      const compute = frame.encoder.beginComputePass();
      for (let i = 0; i < steps; i++) {
        float.listen(compute);
        water.step(compute);
        float.step(compute);
        part(compute);
        crew.step(compute);
        water.shape(compute);
      }
      compute.end();
      if (steps > 0) {
        hand.grab = 0;
        beat++;
      }
      if (now.cue === 2) sounds.quack();
      sounds.follow({
        rain: Math.min(now.rain / 3, 1),
        spill: Math.min(told.latest.afloat / COUNT + now.open, 1),
        loud: values.sound,
      });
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
