import {
  bloom,
  cameras,
  clock,
  finish,
  lighting,
  passes,
  shading,
  targets,
  text,
  tone,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import * as coroutines from '@typegpu/kit/coroutines';
import { perlin2d, perlin3d } from '@typegpu/noise';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createActing } from './acting.ts';
import { createAudio } from './audio.ts';
import { createBeaver, TALL } from './beaver.ts';
import { createGauge } from './gauge.ts';
import { createLand } from './land.ts';
import { createLogs, type Log } from './logs.ts';
import { createModels, DONE } from './models.ts';
import { carve, courseAt, DAM, FRONT, sampler, SOURCE } from './relief.ts';
import { createReport } from './report.ts';
import { createSigns } from './signs.ts';
import { createSpray } from './spray.ts';
import { createStage, DIALOG } from './stage.ts';
import { createStory } from './story.ts';
import { createWater, STEP } from './water.ts';

type Vec3 = [number, number, number];

/** The cloud at home over the source: its place and the size of its rain. */
const CLOUD = { x: SOURCE.x + 0.12, y: 2.18, z: SOURCE.z + 0.1, rain: 0.32 } as const;
/** World units of water a second in the middle of the usual rain, and in the spring below it. */
const RAIN = 0.62;
const SPRING = 0.3;
/** What that brings in all: a parabola's volume over its disc. */
const INFLOW = (RAIN + SPRING) * Math.PI * CLOUD.rain ** 2 * 0.5;
/** How far along the river stands when the scene opens. */
const OPENS = 0.1;
/** Steps run before the first frame, so the river is on its way when the scene opens. */
const AHEAD = 60;
const FOV = 0.44;

export interface SceneOptions {
  /** The font the dialog is set in. */
  readonly font: text.Baked;
}

/** A progress bar that is a river, and the beaver who keeps it at 99 %. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const { heights, map } = carve();
  const height = sampler(heights);
  const water = createWater(root, heights, map);
  const time = root.createUniform(d.f32);
  const flat = perlin2d.staticCache({ root, size: d.vec2u(256, 256) });
  const deep = perlin3d.staticCache({ root, size: d.vec3u(48, 48, 48) });
  root.add(flat);
  root.add(deep);

  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 1, 0],
    distance: 18,
    pitch: 0.46,
    fov: FOV,
    near: 1,
    far: 120,
    damping: 5,
  });
  const light = lighting.create(root, {
    shadow: { extent: 13.5, size: 2048, center: [0, 0.6, 0] },
    shading: { sunShadow: shading.softSun(0.045, 16) },
    settings: {
      sunDirection: [-0.62, 0.95, 0.66],
      sunIntensity: 4.3,
      sunColor: [1, 0.92, 0.79],
      skyIntensity: 0.55,
      skyTop: [0.74, 0.86, 1],
      skyBottom: [0.5, 0.4, 0.34],
    },
  });

  const land = createLand(root, { water, time, noise: flat });
  const beaver = createBeaver(root, { noise: deep });
  const models = createModels(root, {
    noise: (cfg) => cfg.pipe(flat.inject()).pipe(deep.inject()),
    height,
  });
  const signs = createSigns(root, text.font(root, options.font));
  const spray = createSpray(root, { time, noise: flat.inject() });
  const stage = createStage(root);
  const gauge = createGauge(root, water);
  const acting = createActing(beaver);
  const logs = createLogs(models, water, height);
  const audio = createAudio();

  const values = { rain: 1, sound: true, slow: 1 };
  const report = createReport(signs);
  const story = createStory({
    scheduler: root.add(coroutines.create()),
    acting,
    logs,
    gauge,
    spray,
    report,
    height,
    hear: (sound, at) => values.sound && audio.play(sound, at),
  });

  const screen = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: 'rgba16float', sampled: true },
  });
  const scene = passes
    .create(root, {
      color: screen.color,
      resolve: screen.hdr,
      depth: screen.depth,
      camera: view,
    })
    .pipe(light.inject());
  scene.add(
    land.surface,
    land.sides,
    models.drawing,
    stage.tray,
    stage.wall,
    ...signs.drawings,
    spray.fall,
    beaver.drawing,
    spray.drops,
    spray.rain,
  );
  light.shadow.add(land.surface, land.sides, stage.tray, models.drawing, beaver.drawing);
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.5, knee: 0.4 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: tone.neutral,
    settings: { glowIntensity: 0.1, vignette: 0.12 },
  });
  await root.compile();

  const sim = clock.fixedStep({ step: STEP });
  const cloud: { x: number; y: number; z: number; dark: number } = {
    x: CLOUD.x,
    y: CLOUD.y,
    z: CLOUD.z,
    dark: 0,
  };
  /** The rain that has had time to reach the dam, over the usual. */
  let pouring = 1;
  let opened = false;
  let laid = '';
  let taller = 0;
  /** A slap on the water that waits for the next step. */
  let slap = d.vec4f();

  // What the pointer holds: the cloud, a log or the spade
  type Grip = 'cloud' | 'spade' | 'nothing' | Log;
  let grip: Grip = 'nothing';
  const spade = { from: d.vec2f(9, 9), to: d.vec2f(9, 9), down: 0, deep: 0 };
  const moved: Vec3 = [0, 0, 0];
  const ray = { origin: new Float32Array(3), direction: new Float32Array(3) };

  const aim = (x: number, y: number) => view.rayAt(x, y, ray);
  /** Where the ray crosses the upright plane at `z`. */
  const atDepth = (z: number): Vec3 => {
    const t = (z - ray.origin[2]!) / ray.direction[2]!;
    return [0, 1, 2].map((k) => ray.origin[k]! + ray.direction[k]! * t) as Vec3;
  };
  const near = (x: number, y: number, z: number, radius: number) => {
    const to = [x - ray.origin[0]!, y - ray.origin[1]!, z - ray.origin[2]!];
    const ahead =
      to[0]! * ray.direction[0]! + to[1]! * ray.direction[1]! + to[2]! * ray.direction[2]!;
    return to[0]! ** 2 + to[1]! ** 2 + to[2]! ** 2 - ahead ** 2 < radius ** 2;
  };
  const onLand = () => {
    const at = new Float32Array(3);
    return cameras.hitHeight(ray, height, at, { reach: 60 }) === undefined ? undefined : at;
  };

  const take = (): Grip => {
    if (near(cloud.x, cloud.y, cloud.z, 0.6)) return 'cloud';
    if (near(DONE.x, DONE.y + DONE.tall, DONE.z, 0.5)) {
      story.refuse();
      return 'nothing';
    }
    const log = logs.under(ray.origin, ray.direction, 0.06);
    if (log) return log;
    const { x, y, z } = acting.now;
    if (!story.riding && (near(x, y + TALL * 0.75, z, 0.42) || near(x, y + TALL * 0.4, z, 0.4))) {
      story.tickle();
      return 'nothing';
    }
    return 'spade';
  };

  const pull = (log: Log) => {
    const [x, y] = atDepth(DAM.z + 0.55);
    for (const [k, to] of [x, y, DAM.z + 0.55].entries()) {
      moved[k] = moved[k]! * 0.6 + (to - log.position[k]!) * 60 * 0.4 * 0.35;
      log.position[k] = log.position[k]! + (to - log.position[k]!) * 0.35;
    }
    log.roll = Math.max(Math.min(moved[0]! * -0.12, 0.7), -0.7);
  };

  const pointing: Pointing = {
    move(x, y) {
      aim(x, y);
      story.watch(atDepth(DAM.z + 0.9));
    },
    leave() {
      story.watch(undefined);
    },
    press(x, y) {
      audio.wake();
      aim(x, y);
      const hit = take();
      if (typeof hit === 'object') {
        logs.free(hit, [0.4, 2.8, 1.5], 3.5);
        audio.play('pat');
      } else if (hit === 'spade') {
        const at = onLand();
        if (!at) return;
        spade.from = d.vec2f(at[0]!, at[2]!);
        spade.to = d.vec2f(at[0]!, at[2]!);
        spade.down = 3;
        spade.deep = 0.05;
        spray.splash([at[0]!, at[1]! + 0.05, at[2]!], [0, 1.1, 0.3], 0.7, 0.012, 1);
      }
    },
    drag(x, y, start) {
      audio.wake();
      aim(x, y);
      story.watch(atDepth(DAM.z + 0.9));
      if (start) {
        grip = take();
        moved.fill(0);
        if (typeof grip === 'object') grip.state = 'pulled';
      }
      if (grip === 'cloud') {
        const to = atDepth(cloud.z);
        cloud.x = Math.min(Math.max(to[0], -4.6), 4.6);
        cloud.y = Math.min(Math.max(to[1], 1.9), 3.4);
      } else if (grip === 'spade') {
        const at = onLand();
        if (!at) return;
        const to = d.vec2f(at[0]!, at[2]!);
        spade.from = start ? to : spade.to;
        spade.to = to;
        spade.down = 3;
        spade.deep = 0.12;
      } else if (typeof grip === 'object') pull(grip);
    },
    end() {
      if (typeof grip === 'object' && grip.state === 'pulled') {
        logs.free(grip, [moved[0]! * 0.7, Math.max(moved[1]! * 0.7, 0.4), 1], moved[0]! * -1.5);
      }
      grip = 'nothing';
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      rain: { min: 0.3, max: 3, step: 0.05 },
      slow: { label: 'time', min: 0.1, max: 1.5, step: 0.05 },
      sound: {},
    },
    write() {
      if (!values.sound) audio.hush();
    },
    actions: { tickle: () => story.tickle() },
  };

  /** Frames the whole bar on a wide surface and the dam on a tall one, nearer as the story asks. */
  const frameShot = (dt: number) => {
    const aspect = surface.width / Math.max(surface.height, 1);
    const wide = Math.min(Math.max((aspect - 0.5) / 0.95, 0), 1);
    const { close, shake } = story.stage;
    const across = (5.55 + wide * 7.25) * (1 - close * 0.42 * wide);
    const middle = (1 - wide) * 3.25 + wide * close * 2.5;
    const { goal } = view;
    goal.distance = across / (2 * Math.tan(FOV / 2) * Math.min(Math.max(aspect, 0.42), 1.62));
    const trembling = Math.sin(sim.time * 71) * shake;
    goal.target = [
      middle + trembling * 0.03,
      1.42 + (1 - wide) * 1.2 + close * wide * 0.3 + Math.sin(sim.time * 53) * shake * 0.035,
      0,
    ];
    goal.pitch = 0.46 + Math.sin(sim.time * 0.23) * 0.012;
    goal.yaw = Math.sin(sim.time * 0.17) * 0.035;
    if (!opened) view.jump();
    view.update(dt);

    const shape = wide < 0.6 ? 'tall' : 'wide';
    if (shape === laid) return;
    laid = shape;
    const tall = shape === 'tall';
    taller = tall ? 2.6 : 0;
    signs.lay({
      left: tall ? 0.95 : -5.45,
      right: 5.45,
      top: DIALOG.y + DIALOG.half.y + taller,
      tall,
    });
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const { stage: now } = story;
      const still = now.hold > 0 ? 0.08 : now.tempo;
      now.hold -= frame.dt;
      const dt = Math.min(frame.dt, 0.1) * values.slow * still;
      pouring += (story.stage.rain - pouring) * clock.ease(dt, 0.9);
      gauge.update(INFLOW * values.rain * Math.max(pouring, 1), logs.standing > 0);
      story.update(dt);
      const steps = sim.update(dt);
      time.write(sim.time);
      frameShot(frame.dt);

      if (grip !== 'cloud' && now.fresh) Object.assign(cloud, { x: CLOUD.x, y: CLOUD.y });
      cloud.dark += ((now.rain > 1.3 ? 1 : 0) - cloud.dark) * clock.ease(dt, 1.5);
      models.placeCloud(cloud.x, cloud.y, cloud.z, sim.time, cloud.dark);
      models.placeButton(now.button, now.lit);
      signs.press(now.button, now.lit);
      stage.panel.write({
        filled: FRONT.from + (FRONT.to - FRONT.from) * (report.percent / 100),
        taller,
      });
      logs.update(dt, (_x, z) => gauge.levelAt(z), 1.5);
      spray.update(dt);
      spray.air.write({
        cloud: d.vec4f(cloud.x, cloud.y - 0.1, cloud.z, Math.min(now.rain * values.rain * 0.5, 1)),
        ground: height(cloud.x, cloud.z),
        fall: Math.min(Math.max(gauge.out, 0) * 0.45, 1.8),
        button: Math.max(now.button, 0),
      });
      audio.flow(values.sound ? gauge.out : 0, now.rain);

      if (now.push[3] > 0) slap = d.vec4f(...now.push);
      now.push[3] = 0;
      const pour = values.rain * now.rain;
      water.edits.write({
        rain: [
          d.vec4f(cloud.x, cloud.z, CLOUD.rain, RAIN * pour),
          d.vec4f(SOURCE.x + 0.12, courseAt(SOURCE.x + 0.12), CLOUD.rain, SPRING * pour),
        ],
        dig: d.vec4f(spade.from, spade.to),
        spade: d.vec2f(0.16, spade.down > 0 ? spade.deep : 0),
        push: steps > 0 ? d.vec4f(slap.xyz, slap.w / steps) : d.vec4f(),
        heal: now.heal,
        dry: now.dry,
      });

      const compute = frame.encoder.beginComputePass();
      if (!opened) {
        water.reset(compute, OPENS);
        for (let k = 0; k < AHEAD; k++) water.step(compute);
      }
      if (opened && now.fresh) water.reset(compute, -9);
      opened = true;
      for (let k = 0; k < steps; k++) water.step(compute);
      water.finish(compute);
      compute.end();
      if (steps > 0) {
        slap = d.vec4f();
        spade.down -= steps;
        spade.from = spade.to;
      }
      gauge.capture(frame);

      light.shadow.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },

    destroy() {
      audio.close();
    },
  };
}
