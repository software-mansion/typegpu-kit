import {
  cameras,
  lighting,
  passes,
  targets,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createBuilder } from './builder.ts';
import { createDither } from './dither.ts';
import { createDrawings } from './drawings.ts';
import { createInks, INKS, type InkName } from './inks.ts';
import { createMechanism } from './mechanism.ts';
import { createMotion } from './motion.ts';
import { createPaint } from './paint.ts';
import { BALL, buildBall, buildSwitch, CENTRE, RIDE, TRAVEL } from './switchgear.ts';
import { buildSky, buildTown } from './town.ts';

/** The view as it rests: `wide` and `tall` world units fit into it at the switch. */
const LANDSCAPE = { fov: 0.66, pitch: 0.34, height: 5.7, wide: 35 };
/** The same on an upright phone, which looks down a longer avenue. */
const PORTRAIT = { fov: 0.95, pitch: 0.44, height: 1.5, wide: 27 };
const TALL = 26.6;
/** The slow drift that shows the dots stuck to the walls: radians to each side, and its pace. */
const DRIFT = { yaw: 0.085, pitch: 0.012, pace: (Math.PI * 2) / 9 };
/** Pixels a picture has for each at the scale of a 1280 × 800 one. */
const STANDARD = Math.sqrt(1280 * 800);

/** A dark mode switch as big as a building: its ball is the sun, and flipping it turns day to night. */
export async function createScene(root: Scope, surface: Surface) {
  const values = {
    /** Pixels between dots at half tone, on a 1280 × 800 picture. */
    dots: 4.6,
    /** 0 adds dots with tone, 1 grows them. */
    growth: 0.55,
    /** Sticks dots to surfaces rather than the screen. */
    glued: true,
    inks: 'poster' as InkName,
    sound: true,
  };

  const audio = createAudio(() => values.sound);
  const mechanism = createMechanism({
    hit: (strength, night, latched) => audio.clunk(strength, night, latched),
  });
  const motion = createMotion(root);
  const dither = createDither(root);
  const noise = perlin3d.staticCache({ root, size: d.vec3u(16) });

  const solids = createBuilder();
  buildSwitch(solids);
  const glows = buildTown(solids);
  const others = createBuilder();
  buildBall(others);
  buildSky(others);

  const paint = createPaint(root, motion, glows);
  const screen = targets.create(root, surface, {
    ink: { format: 'r8unorm', sampled: true },
    smooth: { format: 'r8unorm', samples: 4, transient: true },
    depth: { format: 'depth24plus', samples: 4, transient: true },
  });
  const fitted = () => {
    const aspect = surface.width / surface.height;
    const upright = Math.min(1, Math.max(0, (1.3 - aspect) / 0.8));
    const mix = (key: keyof typeof LANDSCAPE) =>
      LANDSCAPE[key] + (PORTRAIT[key] - LANDSCAPE[key]) * upright;
    const fov = mix('fov');
    const half = Math.tan(fov / 2) * 2;
    const distance = Math.max(TALL / half, mix('wide') / (half * aspect));
    return { aspect, fov, distance, pitch: mix('pitch'), height: mix('height') };
  };
  let rest = fitted();
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, rest.height, 0],
    distance: rest.distance,
    pitch: rest.pitch,
    pitchRange: [0.04, 0.95],
    distanceRange: [9, 150],
    fov: rest.fov,
    near: 1,
    far: 700,
    damping: 6,
  });
  const shadow = lighting.pointShadow(root, () => motion.light, { size: 1024, filter: 4 });
  shadow.cast([0]);

  const drawings = createDrawings(root, { solids, others, motion, paint, dither });
  shadow.add(drawings.solids);
  const world = passes
    .create(root, {
      camera: view,
      color: screen.smooth,
      resolve: screen.ink,
      depth: screen.depth,
      label: 'night switch',
    })
    .pipe(shadow.inject())
    .pipe(noise.inject());
  world.add(drawings.solids, drawings.land, drawings.others);

  const inks = createInks(root, surface, screen.ink);
  await root.compile();

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      dots: { label: 'dot spacing', min: 3, max: 14, step: 0.1 },
      growth: { label: 'more dots ↔ bigger dots', min: 0, max: 1, step: 0.01 },
      glued: { label: 'dots stick to surfaces' },
      inks: { options: INKS },
      sound: {},
    },
    write() {
      resize();
      inks.choose(values.inks);
    },
    actions: { flip: () => mechanism.flip() },
  };

  const resize = () => {
    const scale = Math.sqrt(surface.width * surface.height) / STANDARD;
    dither.look.write({
      spacing: Math.max(3, values.dots * scale),
      growth: values.growth,
      glued: values.glued ? 1 : 0,
    });
    drawings.line.write(Math.max(0.8, 1.15 * scale));
  };
  resize();

  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  /** Where on the ball's plane a pointer is, along the track and above its middle. */
  const onTrack = (x: number, y: number) => {
    view.rayAt(x, y, ray);
    const [ox, oy, oz] = ray.origin as [number, number, number];
    const [dx, dy, dz] = ray.direction as [number, number, number];
    const far = (RIDE + BALL * 0.5 - oz) / dz;
    return { along: ox + dx * far, above: oy + dy * far - CENTRE, ahead: far > 0 };
  };
  const inside = (x: number, y: number) => {
    const { along, above, ahead } = onTrack(x, y);
    return ahead && Math.hypot(Math.max(0, Math.abs(along) - TRAVEL), above) < BALL * 1.45;
  };

  /** What the stroke moves: the ball, held off its middle by `offset`, or the view. */
  let stroke: { offset: number } | { x: number; y: number } | undefined;
  let quiet = Infinity;
  const pointing: Pointing = {
    press() {
      audio.wake();
      mechanism.flip();
    },
    drag(x, y, start) {
      audio.wake();
      if (start) {
        stroke = inside(x, y)
          ? { offset: onTrack(x, y).along - (mechanism.place * 2 - 1) * TRAVEL }
          : { x, y };
      }
      if (!stroke) return;
      if ('offset' in stroke) {
        // Grabbed away from the ball, it comes to the finger
        const offset = Math.max(-BALL, Math.min(BALL, stroke.offset));
        mechanism.hold(((onTrack(x, y).along - offset) / TRAVEL + 1) / 2);
      } else {
        quiet = 0;
        cameras.turn(view.goal, (x - stroke.x) * 420, (y - stroke.y) * 300);
        stroke.x = x;
        stroke.y = y;
      }
    },
    end() {
      if (stroke && 'offset' in stroke) mechanism.release();
      stroke = undefined;
    },
  };

  /** Drifts, and brings a view someone turned home once they leave it alone. */
  let swing = 0;
  const steer = (frame: Frame) => {
    const again = fitted();
    if (again.aspect !== rest.aspect) {
      view.goal.distance *= again.distance / rest.distance;
      view.goal.fov = again.fov;
      view.goal.target[1] = again.height;
      rest = again;
    }
    quiet += frame.dt;
    const next = Math.sin(frame.time * DRIFT.pace) * DRIFT.yaw;
    view.goal.yaw += next - swing;
    swing = next;
    if (quiet > 5) {
      const home = 1 - Math.exp(-frame.dt * 0.9);
      view.goal.yaw += (swing - view.goal.yaw) * home;
      view.goal.pitch += (rest.pitch - view.goal.pitch) * home;
    }
    view.update(frame.dt);
  };

  root.add(audio);

  return {
    view,
    settings,
    pointing,

    frame(frame: Frame) {
      if (screen.fit()) resize();
      mechanism.update(frame.dt, { performing: stroke === undefined });
      motion.write(mechanism, frame.time);
      audio.update(frame.dt, Math.abs(mechanism.speed), mechanism.night === 1);
      steer(frame);
      inks.write(mechanism);

      shadow.record(frame);
      world.record(frame);
      inks.record(frame);
    },
  };
}
