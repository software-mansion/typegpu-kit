import {
  bloom,
  clock,
  finish,
  passes,
  pipelines,
  targets,
  text,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createFalls } from './falls.ts';
import { createFish } from './fish.ts';
import { createGround } from './ground.ts';
import { createLand } from './land.ts';
import { createLook } from './look.ts';
import { createMarket } from './market.ts';
import { createPanel } from './panel.ts';
import { BREAKS, createPlay } from './play.ts';
import { createPointer } from './pointer.ts';
import { createSkin } from './skin.ts';
import { type Box, createStage, DEPTH, FLARE, LAYER } from './stage.ts';
import { createSpray } from './spray.ts';
import { createSwimmer } from './swimmer.ts';
import { createWhale } from './whale.ts';
import { createWater, STEP } from './water.ts';

const HDR = 'rgba16float';
const SAMPLES = 4;
/** Steps of the water a frame takes at most. */
const MOST_STEPS = 4;
/** Depth that falls in a second of the heaviest rain. */
const RAIN = 0.07;

/** The interface keeps its colours; what shines brighter than its white rolls off. */
const KNEE = 0.72;
const plainly = (colour: d.v3f) => {
  'use gpu';
  const over = std.max(colour - KNEE, d.vec3f());
  return std.min(colour, d.vec3f(KNEE)) + (1 - std.exp(over * (-1 / (1 - KNEE)))) * (1 - KNEE);
};

export interface SceneOptions {
  readonly font: Baked;
  /** Cells of the solver along the chart, half as many away from it, in
   * steps of 32. Default 1024. */
  readonly columns?: number;
}

/** A trading terminal whose chart is a mountain range, and whose liquidity is water. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const { font } = options;
  const columns = Math.max(Math.round((options.columns ?? 1024) / 32), 2) * 32;
  const values = { pace: 1, rain: 0, sound: true };

  const stage = createStage(root, surface);
  const market = createMarket();
  const screen = targets.create(root, surface, {
    color: { format: HDR, samples: SAMPLES },
    depth: { format: 'depth24plus', samples: SAMPLES },
    ui: { format: 'rgba8unorm-srgb', sampled: true },
    hdr: { format: HDR, sampled: true },
  });
  const sans = text.font(root, font);
  const ground = createGround(root, stage, { columns, rows: columns / 2 });
  const water = createWater(root, stage, ground);
  const skin = createSkin(root, stage, ground, water);
  const look = createLook(stage, ground, skin);
  const land = createLand(stage, ground, skin, look);
  const audio = createAudio();
  root.add(audio);
  const spray = createSpray(root, stage, skin, water, ground);
  const swimmer = createSwimmer(root, stage, skin, sans);
  const whale = createWhale(root, stage, ground, skin, sans);
  const play = createPlay(stage, market, swimmer.dropAt, audio.play);
  const fish = createFish(root, stage, ground, sans);
  const pointer = createPointer(root, stage);
  const falls = createFalls(root, stage, ground, water, skin, screen.ui);

  const flat = passes.create(root, { color: screen.ui, label: 'terminal' });
  const panel = createPanel(root, stage, ground, sans, flat);
  const scene = passes.create(root, {
    color: screen.color,
    resolve: screen.hdr,
    depth: screen.depth,
    camera: stage.camera,
    shared: [screen.ui],
    label: 'landscape',
  });
  scene.add(
    land.sky,
    land.near,
    land.far,
    whale.body,
    land.face,
    passes.drawing({
      ...passes.fullScreen,
      label: 'terminal over the land',
      only: 'color',
      depthStencil: LAYER,
      blend: pipelines.blend.over,
      pixelOf: ({ position }) => {
        'use gpu';
        return std.textureLoad(screen.ui.$, d.vec2i(position.xy), 0);
      },
    }),
    falls.drawing,
    swimmer.wake,
    swimmer.figure,
    spray.drops.drawing,
    panel.notice(screen.ui),
    ...whale.caption.drawings,
    ...swimmer.caption.drawings,
    ...fish.drawings,
    pointer.drawing,
  );
  const glow = bloom.create(root, {
    source: screen.hdr,
    settings: { threshold: 1.1, knee: 0.4 },
  });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: plainly,
    settings: { dither: 1, glowIntensity: 0.1 },
  });

  const sim = clock.fixedStep({ step: STEP, maxSteps: MOST_STEPS });
  await root.compile();
  const encoder = root.createCommandEncoder();
  ground.bake(encoder);
  encoder.submit();
  ground.shrink();
  panel.fit();
  falls.fit();

  const sway: [number, number] = [0, 0];
  const lean: [number, number] = [0, 0];
  let dragging: 'support' | 'pour' | 'key' | undefined;
  const ray = { origin: [0, 0, 0], direction: [0, 0, 1] };

  /** Where the ray through a point of the surface meets the land, along the grid. */
  const landUnder = (x: number, y: number) => {
    stage.camera.rayAt(x, y, ray);
    const [ox, oy, oz] = ray.origin as [number, number, number];
    const [dx, dy, dz] = ray.direction as [number, number, number];
    // The land rises to the back; near enough to a tilted plane
    const far = Math.min(Math.max((1.6 - oz * 0.3 - oy) / (dy + 0.3 * dz), -oz / dz), 60);
    const z = Math.min(Math.max(-(oz + dz * far), 0.55), DEPTH - 0.4);
    const wx = ox + ((-z - oz) / dz) * dx;
    return [wx / (1 + z * FLARE), z] as const;
  };
  const inside = (x: number, y: number, [left, top, width, height]: Box) => {
    const px = x * stage.layout.width;
    const py = y * stage.layout.height;
    return px >= left && px <= left + width && py >= top && py <= top + height;
  };
  const key = (x: number, y: number) => {
    if (inside(x, y, stage.layout.buy)) play.buy();
    else if (inside(x, y, stage.layout.sell)) play.sell();
    else return false;
    return true;
  };
  const onSupport = (x: number, y: number) => {
    const { support, broken } = stage.state;
    const { unit, scale } = stage.layout;
    if (broken > 0.5) return false;
    const off = Math.abs(stage.chartAt(0, y)[1] - support);
    return off < 24 * unit * scale || inside(x, y, panel.tagAt(support));
  };

  const pointing: Pointing = {
    move(x, y) {
      lean[0] = (x - 0.5) * 3.2;
      lean[1] = (0.5 - y) * 1.6;
    },
    leave() {
      lean[0] = 0;
      lean[1] = 0;
    },
    drag(x, y, start) {
      play.touch();
      if (start) {
        audio.open();
        if (key(x, y)) dragging = 'key';
        else dragging = onSupport(x, y) ? 'support' : 'pour';
      }
      if (dragging === 'support') play.support(stage.chartAt(x, y)[1]);
      else if (dragging === 'pour') play.pour(...landUnder(x, y));
    },
    end() {
      dragging = undefined;
      play.release();
    },
  };

  /** Does what someone asks for by a button beside the scene. */
  const take = (order: () => void) => {
    audio.open();
    play.touch();
    order();
  };
  const settings: Settings<typeof values> = {
    values,
    knobs: {
      pace: { label: 'market pace', min: 0.2, max: 4, step: 0.1 },
      rain: { min: 0, max: 1, step: 0.02 },
      sound: {},
    },
    actions: {
      buy: () => take(play.buy),
      sell: () => take(play.sell),
      whale: () => take(play.surfaceWhale),
      crash: () => take(play.crash),
    },
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, STEP * MOST_STEPS);
      if (screen.fit()) {
        stage.fit();
        panel.fit();
        falls.fit();
      }
      const gauge = spray.read();
      const { springs, keep } = play.update(dt, values.pace, gauge);
      const idle = play.idle ? 1 : 0;
      const time = stage.state.time;
      for (const i of [0, 1] as const) {
        const own = i === 0 ? Math.sin(time * 0.35) * 0.9 : Math.sin(time * 0.27) * 0.4;
        sway[i] += (lean[i] + own * idle - sway[i]) * (1 - Math.exp(-dt * 3));
      }
      stage.look(sway);
      ground.write(market, stage.state.crash);
      water.pour(springs, keep, values.rain * RAIN);
      audio.set(values.sound);
      audio.flow(play.pouring, Math.min(gauge.leaving / 9, 1));
      const { banner } = play;
      panel.update(dt, market, stage.state.support, {
        banner: banner.line,
        alarm: banner.alarm,
        shown: banner.left > 0 ? 1 : 0,
        pressed: play.pressed,
        litres: gauge.litres,
      });
      fish.update(play);
      pointer.update(play);
      swimmer.caption.say(play.says);
      whale.caption.say(play.holds);

      const steps = sim.update(dt);
      if (play.sinceCrash < 0 && play.whaleSince > 0.7 && (play.whaleSince - 0.7) % 2.6 < 1)
        spray.spout(steps);
      if (play.poured && stage.state.lift > 0.5) spray.fall(play.poured.x, play.poured.z, steps);
      ground.keep(frame.encoder, water.front);
      const compute = frame.encoder.beginComputePass();
      ground.record(compute);
      if (stage.state.lift === 1 && stage.state.crash < 0.001) water.carry(compute);
      for (let i = 0; i < steps; i++) water.step(compute);
      skin.record(compute, dt);
      const since = play.sinceCrash - BREAKS;
      falls.record(compute, dt, since > 0 && since < 0.5 ? since * 9 : 0);
      swimmer.record(compute, dt);
      if (steps > 0) spray.toss(compute, steps, time, values.rain);
      for (let i = 0; i < steps; i++) spray.step(compute);
      spray.finish(compute, frame, sim.ahead);
      compute.end();
      spray.capture(frame);

      flat.record(frame);
      scene.record(frame, { discard: ['depth'] });
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
