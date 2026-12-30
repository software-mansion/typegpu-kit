import {
  bloom,
  finish,
  passes,
  post,
  targets,
  text,
  tone,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Settings } from '../settings.ts';
import { createAir } from './air.ts';
import { createAudio } from './audio.ts';
import { Bird, createBird } from './bird.ts';
import { createControls } from './controls.ts';
import { clockOf, hourOf, moodAt, verdictOf } from './day.ts';
import { createFar } from './far.ts';
import { createPlay } from './play.ts';
import { createPrints } from './prints.ts';
import { createSitter } from './sitter.ts';
import { createStage, Shot } from './stage.ts';
import { viewOf } from './view.ts';

const HDR = 'rgba16float';
const LDR = 'rgba8unorm';
/** The most pixels that the viewfinder is drawn with, on a desktop and on a phone. */
const PIXELS = { wide: 1_700_000, dense: 1_000_000 };

export interface SceneOptions {
  readonly font: Baked;
}

/** The colours of a phone's portrait mode, a little fuller than life. */
const rich = (color: d.v3f) => {
  'use gpu';
  const grey = std.dot(color, d.vec3f(0.2126, 0.7152, 0.0722));
  return std.max(std.mix(d.vec3f(grey), color, 1.28), d.vec3f());
};

/** How far the camera opens beyond the light it meters, for the sun at an angle, as a factor. */
function openAt(angle: number) {
  const stops: readonly (readonly [number, number])[] = [
    [-13, 0.78],
    [-9, 0.78],
    [-5, 0.34],
    [-1.6, 0.27],
    [0.6, 0.46],
    [5, 0.68],
    [12, 0.85],
    [30, 1.12],
  ];
  const k = stops.findIndex(([at]) => at > angle);
  if (k < 1) return stops[k < 0 ? stops.length - 1 : 0]![1];
  const [a0, v0] = stops[k - 1]!;
  const [a1, v1] = stops[k]!;
  return v0 + ((v1 - v0) * (angle - a0)) / (a1 - a0);
}

/** How much of the gold a phone adds to a low sun, 0 to 1. */
const goldAt = (angle: number) =>
  Math.min(Math.max((13 - angle) / 6, 0), 1) * Math.min(Math.max((angle + 3) / 3, 0), 1);

/** A camera app whose exposure slider is the sun, and a sitter who waits for the right light. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const screen = targets.create(
    root,
    surface,
    { hdr: { format: HDR, sampled: true }, ldr: { format: LDR, sampled: true } },
    // The viewfinder is marched, so a large screen gets it enlarged under sharp controls
    {
      resolution: () => {
        const most = surface.pixelRatio > 2 ? PIXELS.dense : PIXELS.wide;
        return Math.min(Math.sqrt(most / (surface.width * surface.height)), 1);
      },
    },
  );
  const values = { haze: 1.5, pace: 1, flare: 1, sound: true };
  const audio = root.add(createAudio());
  const sitter = createSitter((count) => audio.pose(count));
  const shot = root.createUniform(Shot);
  const pose = root.createUniform(Bird, sitter.pose());
  const air = createAir(root);
  const stage = createStage({ shot, pose, bird: createBird(pose), air, far: createFar(air) });
  const scene = passes.create(root, { color: screen.hdr, label: 'viewfinder' });
  scene.add(stage);
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.3 } });
  const final = finish.create(root, {
    format: LDR,
    source: screen.hdr,
    tone: tone.aces,
    glow,
    grade: rich,
    settings: { vignette: 0.16, glowIntensity: 0.12 },
  });
  const smooth = post.fxaa(root, { format: surface.format, source: screen.ldr });
  const font = text.font(root, options.font);
  const prints = createPrints(root, font, screen.ldr);
  const controls = createControls(root, font);
  const app = passes.create(root, { color: surface, shared: prints.shared, label: 'camera app' });
  app.add(...controls.drawings, prints.drawing);
  await root.compile();

  let view = viewOf(surface.width, surface.height);
  /** What is left of the flash. */
  let flash = 0;
  /** Whether the frame that comes next is the picture. */
  let taking = false;
  /** How far the camera has closed in while the shutter is held. */
  let zoom = 1;
  const shoot = () => {
    taking = true;
    audio.shutter();
  };
  const play = createPlay({ shoot, restart: () => prints.clear() });

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      haze: { min: 0.3, max: 8, step: 0.1 },
      pace: { label: 'speed of time', min: 0, max: 3, step: 0.1 },
      flare: { min: 0, max: 2, step: 0.05 },
      sound: {},
    },
  };
  const points = (x: number, y: number) => [x * view.size.x, y * view.size.y] as const;
  let time = 0;
  let ticks = 0;
  /** What the air's tables were last baked for. */
  let haze = -1;
  let angle = -99;
  let shape = '';

  return {
    settings,
    pointing: {
      drag(x: number, y: number, start: boolean) {
        audio.wake();
        play.drag(view, ...points(x, y), start);
      },
      press(x: number, y: number) {
        audio.wake();
        play.press(view, ...points(x, y));
      },
      end: () => play.end(),
    },

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.05);
      time += dt;
      const size = `${surface.width} ${surface.height}`;
      const resized = shape !== size;
      shape = size;
      const close = play.held > 0.12 ? 1.09 : 1;
      zoom += (close - zoom) * (1 - Math.exp(-dt * 3.2));
      view = viewOf(surface.width, surface.height, zoom);
      audio.on = values.sound;
      play.update(dt, view, values.pace);
      const tick = Math.round(hourOf(play.angle) * 6);
      if (tick !== ticks) audio.tick();
      ticks = tick;

      const mood = moodAt(play.angle);
      if (taking && mood === 'asleep') sitter.wake();
      sitter.update(dt, play.angle);
      const posed = sitter.pose();
      pose.write(posed);
      if (taking) {
        taking = false;
        const { angle: at } = play;
        const height = Math.abs(Math.asin(view.sunAt(at).y) * (180 / Math.PI));
        prints.take(verdictOf(at, sitter.blinks), [
          `${clockOf(at)}   sun ${height.toFixed(1)}`,
          at < 0 ? 'below' : 'up',
        ]);
        prints.closer = mood === 'asleep';
        controls.state.flash = 1;
        // The flash fires by itself in the dark
        flash = at < 0 ? 1 : 0;
      }
      const sun = view.sunAt(play.angle);
      const { aspect, tan, shift, eye, pixel } = view;
      const ahead = Math.max(-sun.z, 1e-3) * tan;
      shot.write({
        eye,
        tan,
        aspect,
        shift,
        pixel: pixel * (surface.height / screen.hdr.region.height),
        time: time % 3600,
        open: openAt(play.angle),
        gold: goldAt(play.angle),
        sun: d.vec2f(sun.x / ahead / aspect, sun.y / ahead + shift),
        flare: values.flare,
        flash,
      });
      const { head } = posed;
      const face = view.project(head.x, head.y, head.z);
      controls.update(
        dt,
        view,
        play,
        face,
        mood === 'gold',
        mood === 'asleep' && !sitter.awake,
        view.scale / surface.pixelRatio,
      );
      prints.update(dt, view);

      const hazier = haze !== values.haze;
      if (hazier || resized || angle !== play.angle) {
        air.place(sun, values.haze);
        const compute = frame.encoder.beginComputePass();
        if (hazier) air.bake(compute);
        air.look(compute);
        compute.end();
      }
      ({ haze } = values);
      ({ angle } = play);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, screen.ldr);
      prints.record(frame, view, face);
      smooth.record(frame, surface.view(frame));
      app.record(frame, { clear: false });
      flash *= Math.exp(-dt * 4);
    },
  };
}
