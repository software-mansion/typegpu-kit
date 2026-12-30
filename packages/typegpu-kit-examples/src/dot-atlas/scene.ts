import { clock, passes, type Baked, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { d, std } from 'typegpu';
import { vec3d } from 'wgpu-matrix';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createDive, DEPTH, DOT, rayThrough, viewed, type Stop } from './dive.ts';
import type { Vec } from './geodesic.ts';
import { createHud } from './hud.ts';
import { createInk, SWELL } from './ink.ts';
import { grouped, lengthAt, nameOf, numberOf } from './names.ts';
import { createSteering } from './steering.ts';
import { createTerrain } from './terrain.ts';

/** Tangent of half the view across the surface's shorter side. */
export const VIEW = 0.42;
/** Past this ratio of its sides, a longer surface sees no more along them. */
const LONGEST = 1.9;
/** Dots across the surface's shorter side at a dot size of 1. */
const DOTS = 56;
/** Pixels between dots at least, under which they would beat with the pixels. */
const CLOSEST = 6.5;
/** Width of the rim round a light world's night, as a share of the shorter side. */
const RIM = 0.0024;
/** Its least width in points, under which it would break up. */
const THINNEST = 1.2;
/** The sun, from the ground under the camera: right, up and towards it. */
const SUN = vec3d.normalize(vec3d.create(-0.62, 0.42, 0.62));
const COLORS = {
  dark: hexToRgb('#14121a'),
  light: hexToRgb('#f3ead8'),
  accent: hexToRgb('#ff4326'),
};

/** Where the dive goes by itself. After two worlds it is back where it began. */
export const TOUR: readonly Stop[] = [
  { world: 0, at: [28.5, -18.5] },
  { world: 9, at: [-4, -14] },
];

/** Seconds from one world to the next, left alone. */
export const PACE = 4.8;
/** Heights over the goal, in its radii, between which the dots round it draw back out of view. */
const ALONE = { from: 2.4, to: 1.05, size: 0.55 };
/** How far a plate jumps as its words change, and the scale as it is back at the first. */
const POP = { words: 0.12, wrap: 0.4 };
/** Heights over the goal, in its radii, between which its dot goes down to its true size. */
const SWOLLEN = d.vec2f(6, 24);

/** Radius of the pin's shadow, in points. */
const SHADOW = 7;
/** Points the pin rises on its hop from one goal to the next. */
const HOP = 70;
/** Seconds a newly chosen dot takes to its size. */
const CHOOSING = 0.18;
/** Notes of a dive from one world to the next. */
const STEPS = 11;
/**
 * Height over its dot, in radii of it, from which the address gives the dot, and at which the pin
 * lands on what turns out to be a world. Before that it hovers so many points above.
 */
const LANDING = { near: 170, over: 10, hover: 8 };

export interface SceneOptions {
  /** The map's font. */
  readonly font: Baked;
  /** How far down the first dive the scene starts, from 0 at the world to 1 at its dot. */
  readonly start?: number;
}

const vec = (v: Vec) => d.vec3f(v[0], v[1], v[2]);

/**
 * A map to pinch for ever. A world is drawn in dots that keep their size, by splitting as the
 * ground nears. The last of them are worlds themselves, and the dive goes on into one of those.
 */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const { start = 0 } = options;
  const dive = createDive({ tour: TOUR, start: start * DEPTH });
  const ink = createInk(root, createTerrain(root));
  const hud = createHud(root, surface, { font: options.font, colors: COLORS });
  const screen = passes.create(root, { color: surface });
  screen.add(ink.drawing, ...hud.drawings);
  const sound = root.add(createAudio());
  await root.compile();

  const values = {
    pace: PACE,
    /** Size of the dots, and with them the space between. */
    dots: 1,
    /** How far the camera leans to the horizon on the way down, from 0 to 1. */
    lean: 1,
    /** Height of the mountains. */
    relief: 1,
    sound: true,
  };
  const settings: Settings<typeof values> = {
    values,
    knobs: {
      pace: { label: 'seconds a world', min: 2, max: 20, step: 0.1 },
      dots: { label: 'dot size', min: 0.5, max: 2.5, step: 0.05 },
      lean: { min: 0, max: 1, step: 0.01 },
      relief: { min: 0, max: 2, step: 0.01 },
      sound: {},
    },
    write() {
      sound.on = values.sound;
      dive.lean = values.lean;
    },
  };

  /** Pixels the view's shorter side would take. */
  const short = () =>
    Math.max(
      Math.min(surface.width, surface.height),
      Math.max(surface.width, surface.height) / LONGEST,
    );

  /** Tangents of half the view across and down the surface. */
  const spread = (): [number, number] => {
    const small = short();
    return [(VIEW * surface.width) / small, (VIEW * surface.height) / small];
  };

  const rayAt = (x: number, y: number) => {
    const place = dive.place();
    const [across, down] = spread();
    return { eye: place.eye, ray: rayThrough(place, (x * 2 - 1) * across, (1 - y * 2) * down) };
  };

  const steering = createSteering(dive, {
    buttonAt: hud.buttonAt,
    rayAt,
    spread,
    touched: sound.wake,
  });

  const [dark, light] = [srgbToLinear(COLORS.dark), srgbToLinear(COLORS.light)];

  // A new goal's dot takes a moment to grow, or shrink, to the size a dive counts on
  let current = dive.level.goal.direction;
  let last = current;
  let on = dive.level.depth;
  let chosen = 1;

  const writeWorlds = (dt: number) => {
    if (dive.level.goal.direction !== current) {
      // On another world its goal was there all along
      chosen = dive.level.depth === on ? 0 : 1;
      last = current;
      current = dive.level.goal.direction;
      on = dive.level.depth;
    }
    chosen = Math.min(chosen + dt / CHOOSING, 1);

    const { eye, eyeward, upward, right, over } = dive.place();
    const [across, down] = spread();
    const turn = dive.turnNow();
    const into = (v: Vec) => vec3d.transformMat3(v, turn);
    const sun = vec3d.scale(right, SUN[0]);
    vec3d.addScaled(sun, upward, SUN[1], sun);
    vec3d.addScaled(sun, eyeward, SUN[2], sun);
    const { level, inner } = dive;
    const within = into(vec3d.scale(vec3d.sub(eye, level.goal.direction), 1 / DOT));
    const swapped = Math.abs(level.depth % 2);
    ink.look.write({
      ahead: vec(vec3d.negate(eyeward)),
      pixel: (2 * VIEW) / short(),
      right: vec(vec3d.scale(right, across)),
      spacing: Math.max(((2 * VIEW) / DOTS) * values.dots, CLOSEST * ((2 * VIEW) / short())),
      up: vec(vec3d.scale(upward, down)),
      relief: values.relief,
      goal: vec(level.goal.direction),
      chosen,
      last: vec(last),
      arriving: over < 5 && chosen >= 1 ? 1 : 0,
      turn: d.mat3x3f(
        d.vec3f(turn[0], turn[1], turn[2]),
        d.vec3f(turn[4], turn[5], turn[6]),
        d.vec3f(turn[8], turn[9], turn[10]),
      ),
      outer: {
        eye: vec(eye),
        gap: vec3d.dot(eye, eye) - 1,
        sun: vec(sun),
        number: level.world,
        ink: swapped,
      },
      inner: {
        eye: vec(within),
        gap: vec3d.dot(within, within) - 1,
        sun: vec(into(sun)),
        number: inner.world,
        ink: 1 - swapped,
      },
      dark,
      light,
      swell: std.mix(1, SWELL, std.smoothstep(SWOLLEN.x, SWOLLEN.y, over)),
      others: ALONE.size + (1 - ALONE.size) * std.smoothstep(ALONE.to, ALONE.from, over),
      rim: Math.max(short() * RIM, THINNEST * surface.pixelRatio),
    });
  };

  const lift = clock.spring({ stiffness: 420, damping: 20, value: 0 });
  const pops = [0, 1].map(() => clock.spring({ stiffness: 500, damping: 16, value: 0 }));
  let titled = '';
  let measured = '';
  let landed = true;
  let arrived = true;
  let step = Math.floor((dive.zoomed / DEPTH) * STEPS);

  const writeHud = (dt: number) => {
    const { level, over } = dive;
    const goal = level.goal.direction;

    const { tip, hop } = dive.pin();
    const [x, y] = viewed(dive.place(), tip);
    const focal = short() / (2 * VIEW);

    const settled = chosen >= 1;
    const low = over < LANDING.near;
    const down = over < LANDING.over && settled;
    if (down && !landed) sound.land();
    landed = down;
    lift.step(down ? 0 : LANDING.hover, dt);

    const now = Math.floor((dive.zoomed / DEPTH) * STEPS);
    if (now !== step) sound.split(now);
    step = now;
    const here = over < 2.5;
    if (here && !arrived) sound.arrive();
    arrived = here;

    // The world in the dot has its name from when the pin lands on it
    const world = landed ? dive.inner : level;
    const passed = world.depth;
    const outer = nameOf(landed ? level.world : dive.outer.world);
    const flying = low && !landed;
    const title = flying ? `Dot ${grouped(numberOf(goal))}` : nameOf(world.world);
    const { unit, growth } = lengthAt(dive.zoomed / DEPTH);
    if (title !== titled && titled !== '' && landed) pops[0].value = POP.words;
    if (unit !== measured && measured !== '') {
      pops[1].value = unit === lengthAt(0).unit ? POP.wrap : POP.words;
    }
    [titled, measured] = [title, unit];
    for (const each of pops) each.step(0, dt);

    let place = `a dot on ${outer}`;
    if (flying) place = `on ${nameOf(level.world)}`;
    else if (steering.steered && passed !== 0) {
      const count = Math.abs(passed);
      place = `${count} ${count > 1 ? 'worlds' : 'world'} ${passed > 0 ? 'down' : 'up'}`;
    }
    hud.write({
      title,
      place,
      unit,
      growth,
      pops: [pops[0].value, pops[1].value],
      pin: [x * focal, y * focal],
      lift: Math.max(lift.value, 0) + Math.sin(hop * Math.PI) * HOP,
      // Gone before the dot under it shows what it is
      shadow: SHADOW * std.smoothstep(LANDING.near / 2, LANDING.near, over),
      squash: Math.min(Math.max(-lift.value, 0) * 0.05, 0.3),
    });
  };

  return {
    dive,
    settings,
    pointing: steering.pointing,

    frame(frame: Frame) {
      steering.update(frame.dt, values.pace);
      writeWorlds(frame.dt);
      writeHud(frame.dt);
      screen.record(frame);
    },
  };
}
