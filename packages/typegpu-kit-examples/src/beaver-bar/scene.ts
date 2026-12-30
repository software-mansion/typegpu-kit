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
import type { Settings } from '../settings.ts';
import { createActing } from './acting.ts';
import { createAudio } from './audio.ts';
import { createBeaver } from './beaver.ts';
import { createGauge } from './gauge.ts';
import { createHands } from './hands.ts';
import { createLand } from './land.ts';
import { createLogs } from './logs.ts';
import { createModels } from './models.ts';
import { carve, courseAt, FARM, FRONT, sampler, SOURCE } from './relief.ts';
import { createReport } from './report.ts';
import { createRoof } from './roof.ts';
import { createSigns } from './signs.ts';
import { createSpray } from './spray.ts';
import { createStage, DIALOG } from './stage.ts';
import { createStory } from './story.ts';
import { createWater, STEP } from './water.ts';

/** The cloud at home over the source: its place and the size of its rain. */
const CLOUD = { x: SOURCE.x + 0.12, y: 2.18, z: SOURCE.z + 0.1, rain: 0.32 } as const;
/** World units of water a second in the middle of the usual rain, and in the spring below it. */
const RAIN = 0.62;
const SPRING = 0.3;
/** What that brings in all: a parabola's volume over its disc. */
const INFLOW = (RAIN + SPRING) * Math.PI * CLOUD.rain ** 2 * 0.5;
/** How far along the river stands when the scene opens. */
const OPENS = 0.3;
/** And when it starts again, still up among the trees. */
const AGAIN = -2.9;
/** Steps run before the first frame, so the river is on its way when the scene opens. */
const AHEAD = 24;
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
  const roof = createRoof(models, height);
  const logs = createLogs({
    models,
    water,
    height,
    onSplash: (x, y, z) => spray.splash([x, y, z], [0, 1.9, 0.2], 1, 0.022),
  });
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
    hear: (sound, at) => audio.play(sound, at),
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
    beaver.drawing,
    spray.fall,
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
  /** Where the words start for the shape of the surface, and how much taller the dialog is. */
  let left = 0;
  let taller = 0;
  /** Whether the cloud is on its way home. */
  let homing = false;
  /** Seconds since the floating roof last sent out a ring. */
  let sinceRipple = 0;
  let pressed = '';
  let filled = '';
  /** A slap on the water that waits for the next step. */
  let slap = d.vec4f();

  const hands = createHands({ view, cloud, story, logs, acting, spray, audio, height });

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      rain: { min: 0.3, max: 3, step: 0.05 },
      slow: { label: 'time', min: 0.1, max: 1.5, step: 0.05 },
      sound: {},
    },
    write() {
      audio.mute(!values.sound);
    },
    actions: { tickle: () => story.tickle() },
  };

  /** Frames the whole bar on a wide surface and the dam on a tall one, nearer as the story asks. */
  const frameShot = (dt: number) => {
    const aspect = surface.width / Math.max(surface.height, 1);
    const wide = Math.min(Math.max((aspect - 0.5) / 0.95, 0), 1);
    const { close, shake } = story.stage;
    const whole = 5.55 + wide * 7.25;
    const across = whole * (1 - close * 0.36 * wide);
    const middle = (1 - wide) * 3.25 + wide * close * 2.5;
    const { goal } = view;
    goal.distance = across / (2 * Math.tan(FOV / 2) * Math.min(Math.max(aspect, 0.42), 1.62));
    const trembling = Math.sin(sim.time * 71) * shake;
    goal.target = [
      middle + trembling * 0.03,
      1.42 +
        Math.max((1 - wide) * 0.95, taller * 0.3) +
        close * wide * 0.22 +
        Math.sin(sim.time * 53) * shake * 0.035,
      0,
    ];
    goal.pitch = 0.46 + Math.sin(sim.time * 0.23) * 0.012;
    goal.yaw = Math.sin(sim.time * 0.17) * 0.035;
    if (!opened) view.jump();
    view.update(dt);

    const from = Math.max((1 - wide) * 3.25 - whole / 2 + 0.475, -5.45);
    if (from === left) return;
    left = from;
    // Side by side once the words and the number both fit
    const tall = from > -4.5;
    taller = tall ? 1.6 : 0;
    signs.lay({
      left,
      right: 5.45,
      top: DIALOG.y + DIALOG.half.y + taller,
      tall,
    });
  };

  return {
    settings,
    pointing: hands.pointing,

    frame(frame: Frame) {
      const { stage: now } = story;
      const still = now.hold > 0 ? 0.08 : now.tempo;
      now.hold -= frame.dt;
      // No more than the water can step through in a frame
      const dt = Math.min(frame.dt * values.slow * still, STEP * 4);
      pouring += (story.stage.rain - pouring) * clock.ease(dt, 0.9);
      gauge.update(INFLOW * values.rain * Math.max(pouring, 1));
      story.update(dt);
      const steps = sim.update(dt);
      time.write(sim.time);
      frameShot(frame.dt);

      hands.carry(frame.dt);
      homing = !hands.raining && (homing || now.fresh || now.heal > 0);
      if (homing) {
        const near = clock.ease(frame.dt, 6);
        cloud.x += (CLOUD.x - cloud.x) * near;
        cloud.y += (CLOUD.y - cloud.y) * near;
        homing = Math.hypot(CLOUD.x - cloud.x, CLOUD.y - cloud.y) > 0.01;
      }
      cloud.dark += ((now.rain > 1.3 ? 1 : 0) - cloud.dark) * clock.ease(dt, 1.5);
      models.placeCloud(cloud.x, cloud.y, cloud.z, sim.time, cloud.dark);
      const button = `${now.button} ${now.lit}`;
      if (button !== pressed) {
        pressed = button;
        models.placeButton(now.button, now.lit);
        signs.press(now.button, now.lit);
      }
      const panel = {
        start: Math.max(left - 0.2, FRONT.from),
        share: report.percent / 100,
        taller,
      };
      const bar = `${panel.start} ${panel.share} ${taller}`;
      if (bar !== filled) {
        filled = bar;
        stage.panel.write(panel);
      }
      logs.update(dt, (x, z) => gauge.besideAt(x, z));
      if (now.fresh || now.heal > 0.05) roof.mend();
      roof.update(dt, gauge.besideAt(roof.now.x, FARM.z));
      sinceRipple += dt;
      if (roof.afloat && sinceRipple > 0.45 && now.push[3] === 0) {
        sinceRipple = 0;
        now.push = [roof.now.x, roof.now.z, 0.3, 0.02];
      }
      spray.update(dt);
      spray.set({
        cloud: d.vec4f(cloud.x, cloud.y - 0.1, cloud.z, Math.min(now.rain * values.rain * 0.5, 1)),
        ground: height(cloud.x, cloud.z),
        fall: Math.min(Math.max(gauge.out, 0) * 0.45, 1.8),
        button: Math.max(now.button, 0),
      });
      audio.flow(gauge.out, now.rain);

      if (now.push[3] > 0) slap = d.vec4f(...now.push);
      now.push[3] = 0;
      const pour = values.rain * now.rain;
      water.edits.write({
        rain: [
          d.vec4f(cloud.x, cloud.z, CLOUD.rain, RAIN * pour),
          d.vec4f(SOURCE.x + 0.12, courseAt(SOURCE.x + 0.12), CLOUD.rain, SPRING * pour),
        ],
        ...hands.dig(steps),
        push: steps > 0 ? d.vec4f(slap.xyz, slap.w / steps) : d.vec4f(),
        heal: now.heal,
        dry: now.dry,
      });

      const compute = frame.encoder.beginComputePass();
      if (!opened) {
        water.reset(compute, OPENS);
        for (let k = 0; k < AHEAD; k++) water.step(compute);
      }
      if (opened && now.fresh) water.reset(compute, AGAIN);
      for (let k = 0; k < steps; k++) water.step(compute);
      if (steps > 0 || !opened || now.fresh) water.finish(compute);
      compute.end();
      opened = true;
      if (steps > 0) slap = d.vec4f();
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
