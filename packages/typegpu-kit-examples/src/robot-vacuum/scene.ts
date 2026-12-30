import { passes, text, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Loaded } from '../assets.ts';
import type { ExampleScene, Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import type { assets } from './assets.ts';
import { createAudio } from './audio.ts';
import { count, createHud, layoutOf, LINES } from './hud.ts';
import { createMap } from './map.ts';
import {
  between,
  carry,
  compose,
  distance,
  fromDisk,
  home,
  neighbour,
  ORIGIN,
  pull,
  SIDES,
  straighten,
  wayTo,
  type Frame as Isometry,
  type Vec,
} from './plane.ts';
import { createRobot } from './robot.ts';

/** Rooms on the map before the robot leaves the first ones. */
const KNOWN = 12;
/** How much farther the map reaches for each length driven. */
const GROWTH = 0.65;
/** How fast the view catches up with the robot, per second. */
const FOLLOW = 1.5;
/** Seconds the view stays where a drag left it. */
const REST = 1.1;
/** The farthest the robot gets from the view. Coordinates grow as e^distance, and doubles run out. */
const LEASH = 9;
/** Share of the way a slower point follows the finger each frame, so a glide outlives a still one. */
const GRASP = 0.35;
/** What the app says of itself, whatever the numbers. */
const BOASTS = ['Almost done', 'Nearly there', 'Just one more room'];
/** How far out in the disk a finger still holds the floor. */
const GRIP = 0.96;

export interface SceneOptions extends Loaded<typeof assets> {
  /** Picks the doors it leaves by. Defaults to `Math.random`. */
  readonly random?: () => number;
}

/** A robot vacuum's map of a flat in the hyperbolic plane, where there is always more to clean. */
export async function createScene(
  root: Scope,
  surface: Surface,
  options: SceneOptions,
): Promise<ExampleScene> {
  const values = { speed: 1.15, cat: true, follow: true, sound: true };
  const map = createMap(root);
  const hud = createHud(root, text.font(root, options.font));
  const audio = createAudio();
  const screen = passes.create(root, { color: surface });
  screen.add(map.drawing, ...hud.drawings);
  await root.compile();

  const robot = createRobot(options.random ?? Math.random);
  /** The room in the middle of the view, from which the shader counts. */
  let middle = home();
  // It starts on its last few metres of the first room, with the rooms round it done
  for (let i = 0; i < SIDES; i++) robot.know(neighbour(middle, i), map.polish);
  while (robot.driven < 5.85) robot.drive(1 / 60, 1, map.polish);

  let now = 0;
  let outside: number | undefined;
  let done = robot.cleaned;
  let doneAt = -9;
  let progress = 0.5;
  let tail = 0;
  let swing = 0;
  let heading = robot.heading;
  /** The floor under the finger, and its last frame's step, which carries on for a moment. */
  let held: Vec | undefined;
  let glide = { from: ORIGIN, to: ORIGIN, left: 0 };
  let before: Vec | undefined;
  /** The room the robot was in, and the count the news of new rooms starts from. */
  let inside = robot.room;
  let known = KNOWN;
  let newsUntil = 0;
  let released = -9;

  const shift = (by: Isometry) => {
    robot.shift(by);
    middle.frame = straighten(compose(by, middle.frame));
    leash();
  };
  const leash = () => {
    const away = distance(robot.at, ORIGIN);
    if (away > LEASH) shift(pull(robot.at, away - LEASH + 0.01));
  };

  /** The floor at a point of the surface, or undefined off the disk unless `clamped`. */
  const floorUnder = (x: number, y: number, clamped: boolean) => {
    const { centre, radius } = layoutOf(surface);
    const u = (x * surface.width - centre[0]) / radius;
    const w = (centre[1] - y * surface.height) / radius;
    const r = Math.hypot(u, w);
    if (r > 1 && !clamped) return undefined;
    const k = Math.min(1, GRIP / Math.max(r, 1e-6));
    return fromDisk(u * k, w * k);
  };

  const pointing: Pointing = {
    press(x, y) {
      audio.wake();
      const p = floorUnder(x, y, false);
      if (!p) return;
      robot.send(p);
      released = -9;
      audio.sent();
    },
    drag(x, y, start) {
      audio.wake();
      const p = floorUnder(x, y, !start);
      if (start) held = p;
      if (!p || !held) return;
      // In short steps, as a long one would lose digits
      const steps = Math.ceil(distance(held, p) / 2);
      for (let i = 0; i < steps; i++) {
        shift(carry(between(held, p, i / steps), between(held, p, (i + 1) / steps)));
      }
      held = p;
    },
    end() {
      if (held) released = now;
      held = undefined;
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      speed: { min: 0.2, max: 4, step: 0.05, label: 'speed' },
      cat: { label: 'cat on board' },
      follow: { label: 'follow the robot' },
      sound: { label: 'sound' },
    },
    write() {
      audio.on = values.sound;
    },
  };

  return {
    settings,
    pointing,
    destroy: () => audio.destroy(),

    frame(frame: Frame) {
      // A tab that slept wakes with a long frame, which would drive out of reach
      const dt = Math.min(frame.dt, 0.1);
      now += dt;
      const page = layoutOf(surface);

      robot.drive(dt, values.speed, map.polish);
      leash();
      if (robot.cleaned > done) {
        done = robot.cleaned;
        doneAt = now;
        audio.done();
        outside ??= robot.driven;
      }

      if (held) {
        before = between(before ?? held, held, GRASP);
        glide = { from: before, to: held, left: GRASP / (1 - GRASP) };
      } else {
        before = undefined;
        if (glide.left > 0.02) {
          glide.left *= Math.exp(-dt * 4.5);
          shift(carry(glide.from, between(glide.from, glide.to, glide.left)));
        }
      }
      if (!held && values.follow && now - released > REST) {
        const ease = 1 - Math.exp(-dt * FOLLOW * Math.min(1, (now - released - REST) * 1.6));
        shift(pull(robot.at, distance(robot.at, ORIGIN) * ease));
      }
      for (const side of wayTo(middle, ORIGIN)) middle = neighbour(middle, side);

      // The tail and head lag behind each turn like a damped spring
      const turn = robot.heading - heading;
      heading = robot.heading;
      swing += (-tail * 40 - swing * 5) * dt - turn * 1.4;
      tail = Math.max(-1, Math.min(1, tail + swing * dt));

      const reach = Math.acosh(KNOWN / 2 + 1);
      const beyond = outside === undefined ? 0 : Math.max(0, robot.driven - outside) * GROWTH;
      // Rooms of area π in a circle of this radius, which grows as e^distance
      const rooms = 2 * (Math.cosh(Math.min(700, reach + beyond)) - 1);
      progress += (robot.cleaned / rooms - progress) * (1 - Math.exp(-dt * 7));

      const since = now - doneAt;
      const peek = Math.min(1, since * 6, Math.max(0, (1.5 - since) * 5));
      const { points, pin, next, sent } = robot.ahead();
      const stamp = Math.min(1, since * 5) * Math.min(1, Math.max(0, 1.7 - since) * 5);
      const { finished } = robot;
      map.write({
        middle,
        robot: carry(ORIGIN, robot.at),
        trail: robot.trail,
        ahead: points,
        pin,
        tick: {
          at: carry(ORIGIN, finished?.frame[2] ?? ORIGIN),
          size: finished ? stamp * (1 + 0.25 * Math.sin(Math.min(1, since * 3) * Math.PI)) : 0,
        },
        pose: {
          heading: robot.heading,
          tail: tail * 0.7 + 0.16 * Math.sin(now * 1.7),
          peek,
          dust: robot.dusty ? 1 : 0,
          time: now,
          breath: Math.sin(now * 2.4) * 0.5 + 0.5,
          cat: values.cat ? 1 : 0,
        },
      });
      const { left, top, unit, width } = page;
      map.page.write({
        centre: d.vec2f(...page.centre),
        radius: page.radius,
        bar: d.vec3f(
          left + 7 * unit,
          top + LINES.bar * unit,
          Math.min(width, 380 * unit) - 14 * unit,
        ),
        endless: d.vec2f(left + 55 * unit, top + (LINES.endless + 14) * unit),
        unit,
        progress: Math.min(1, progress),
        time: now,
      });
      const cat = !values.cat ? 'Cat  at home' : peek > 0.15 ? 'Cat  one eye open' : 'Cat  asleep';
      if (robot.room !== inside || doneAt === now) {
        inside = robot.room;
        newsUntil = now + 2.2;
      }
      const found = Math.floor(rooms - known);
      if (now > newsUntil) known = rooms;
      const news =
        now < newsUntil && found > 0
          ? `+${count(found)} rooms found`
          : BOASTS[robot.cleaned % BOASTS.length]!;
      const status = sent ? 'On my way' : news;
      hud.write(page, {
        cleaned: robot.cleaned,
        rooms,
        room: robot.room,
        status,
        cat,
      });
      hud.name(page, middle, next ? [robot.room, next] : [robot.room]);

      screen.record(frame);
    },
  };
}
