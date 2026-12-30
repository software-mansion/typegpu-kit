import {
  cameras,
  clock,
  passes,
  readback,
  targets,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createSound } from './audio.ts';
import { BIGGEST, createBeads, NOTHING, RUB, SPILL, STARE, STEP, Touch } from './beads.ts';
import { LIGHT, Look, PATCH } from './dots.ts';
import { createDrawing } from './drawing.ts';
import { act, blink, createFinger, pose, RESUME, SHOW, shut } from './finger.ts';
import { distanceAt, type Vec } from './form.ts';
import { spread } from './points.ts';

/** Ink and paper, in display values: nothing else is ever on screen. */
const INKS = {
  'iron gall': { ink: d.vec3f(0.07, 0.075, 0.22), paper: d.vec3f(0.953, 0.937, 0.902) },
  ultramarine: { ink: d.vec3f(0.12, 0.13, 0.72), paper: d.vec3f(0.957, 0.941, 0.918) },
  vermilion: { ink: d.vec3f(0.84, 0.19, 0.1), paper: d.vec3f(0.965, 0.945, 0.906) },
  chalk: { ink: d.vec3f(0.945, 0.93, 0.89), paper: d.vec3f(0.085, 0.09, 0.13) },
};
/** What a visitor's orbiting and zooming change. */
const KEPT = ['distance', 'pitch', 'yaw'] as const;
type Point = [number, number, number];
type Ink = keyof typeof INKS;
const TAU = Math.PI * 2;

/** The camera's distance in a landscape picture. */
const DISTANCE = 7;
/** Below this width to height, the camera steps back to keep the heap in view. */
const NARROW = 0.72;
/** A loose bead's radius beside its printed dot's. */
const SWELL = 1.85;
/** Seconds the beads lie in the show. */
const REST = 3.1;
/** When the eyes blink at a tap, as a part of the time they stay. */
const LOOK = 0.55;
/** Seconds without a touch before the show goes on. */
const PATIENCE = 7;
/** Reach of a tap's blow and of a rub, in world units. */
const BLOW = 0.6;
const RUBBER = 0.15;
/** How far from the form's axis a stroke on the paper still ploughs the heap. */
const HEAPED = 1.9;
/** Reach of a stroke through the heap, and its height over the paper, in world units. */
const PLOUGH = 0.36;
const DEEP = 0.16;
/** How far a stroke goes before it rubs, as a part of the picture's height, so that a tap doesn't. */
const SLOP = 0.012;
/** The longest a frame counts for, in seconds, as for the simulation's steps. */
const LONGEST = 1 / 15;
/** The form's turn as the show begins, in radians. */
const START = -0.42;

export interface SceneOptions {
  /** Places for dots on the form and its shadow. Default 131,072. */
  readonly dots?: number;
}

/**
 * A rabbit shaded by nothing but ink dots that keep to its surface. A tap knocks the shading off:
 * each dot is a bead that falls, heaps up and climbs back to its place.
 */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions = {}) {
  const values = {
    ink: 'iron gall' as Ink,
    /** A printed dot's radius, in thousandths of a landscape picture's height. */
    dot: 3.2,
    /** How dark the shading is. */
    shading: 1,
    /** How far the form turns during the show, 1 as directed. */
    turning: 1,
    /** Seconds the beads lie before they climb. */
    rest: REST,
    sound: true,
  };
  const points = spread(options.dots ?? 1 << 17, PATCH);

  const view = cameras.orbit(root, {
    size: surface,
    target: [0.08, 1.06, 0],
    distance: DISTANCE,
    pitch: 0.21,
    fov: 0.46,
    pitchRange: [0.04, 1.2],
    distanceRange: [2.2, 40],
  });
  const look = root.createUniform(Look);
  const touch = root.createUniform(Touch);
  const colours = root.createUniform(d.struct({ ink: d.vec3f, paper: d.vec3f }), INKS[values.ink]);
  const counts = readback.counters(root, ['struck', 'placed'], { hz: 60 });
  const sound = createSound();

  const beads = createBeads(root, {
    places: points.places,
    look,
    touch,
    struck: () => {
      'use gpu';
      counts.add.struck(1);
    },
    placed: () => {
      'use gpu';
      counts.add.placed(1);
    },
  });
  const picture = createDrawing(root, { beads, look, colours, triangles: points.triangles });
  const finger = createFinger(root, colours);

  const screen = targets.create(root, surface, {
    color: { format: surface.format, samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
  });
  const scene = passes.create(root, {
    color: screen.color,
    resolve: surface,
    depth: screen.depth,
    camera: view,
  });
  scene.add(picture.paper, picture.form, picture.ink, finger.drawing);
  await root.compile();

  const first = root.createCommandEncoder();
  const measuring = first.beginComputePass();
  beads.measure(measuring);
  measuring.end();
  first.submit();

  const sim = clock.fixedStep({ step: STEP });
  let turn = START;
  /** Radians a visitor's drag turned the form since the last frame, and those a second it left. */
  let dragged = 0;
  let spin = 0;
  /** Seconds into the show, and since a visitor last touched. */
  let shown = 0;
  let idle = Infinity;
  /** How far back a narrow picture puts the camera, 1 in a wide one. */
  let fitted = 1;
  /** Where the show put the camera, to notice that a visitor moved it. */
  const directing = { distance: view.goal.distance, pitch: view.goal.pitch, yaw: 0 };
  /** Whether the show moves the camera, until a visitor touches. */
  let directed = true;
  /** When the last beads start back. */
  let spilled = -Infinity;
  let tapped = -Infinity;
  let pending: d.InferInput<typeof Touch> | undefined;

  const ray = { origin: [0, 0, 0] as Point, direction: [0, 0, 0] as Point };
  /** The place a point of the picture shows, on the form or `high` over the paper. */
  const hit = (x: number, y: number, high = 0): { at: Vec; form: boolean } | undefined => {
    view.rayAt(x, y, ray);
    const [ox, oy, oz] = ray.origin;
    const [dx, dy, dz] = ray.direction;
    const [c, s] = [Math.cos(turn), Math.sin(turn)];
    let far = 0;
    for (let k = 0; k < 96 && far < 30; k++) {
      const [px, py, pz] = [ox + dx * far, oy + dy * far, oz + dz * far];
      const gap = distanceAt(c * px - s * pz, py, c * pz + s * px);
      if (gap < 0.004) return { at: [px, py, pz], form: true };
      if (py < high) break;
      far += Math.max(gap * 0.8, 0.004);
    }
    if (dy > -0.02) return undefined;
    const down = (high - oy) / dy;
    return { at: [ox + dx * down, high, oz + dz * down], form: false };
  };

  const spill = (x: number, y: number, rest: number) => {
    const found = hit(x, y);
    if (!found) return;
    const [dx, , dz] = ray.direction;
    pending = {
      start: d.vec3f(...found.at),
      end: d.vec3f(...found.at),
      kind: SPILL,
      reach: BLOW,
      blow: 1.6,
      push: found.form ? d.vec3f(dx * -0.7, 0.9, dz * -0.7) : d.vec3f(0, 2.6, 0),
      hold: rest,
    };
    spilled = sim.time + rest + 2;
    tapped = sim.time;
  };

  /** The last place of a stroke that rubs, or `turn` for one that turns the form. */
  let stroke: Vec | 'turn' | undefined;
  let last = { x: 0, y: 0 };
  /** Where a stroke went down, until it has moved. */
  let still: { x: number; y: number } | undefined;
  const rub = (x: number, y: number, start: boolean) => {
    const found = hit(x, y, sim.time < spilled ? DEEP : 0);
    if (start) {
      const heaped = found && sim.time < spilled && Math.hypot(found.at[0], found.at[2]) < HEAPED;
      stroke = found && (found.form || heaped) ? found.at : 'turn';
      still = { x, y };
    }
    if (still && Math.hypot((x - still.x) * (surface.width / surface.height), y - still.y) < SLOP)
      return;
    still = undefined;
    // A tap that no frame has drawn yet goes first
    if (stroke === 'turn' || !stroke || !found || pending?.kind === SPILL) return;
    const by = found.at.map((v, n) => v - (stroke as Vec)[n]!);
    const pace = Math.min(20, (found.form ? 0.9 : 3) / Math.max(Math.hypot(...by), 1e-3));
    const [dx, , dz] = ray.direction;
    pending = {
      // Carries on from a move that no frame has drawn yet
      start: pending?.kind === RUB ? pending.start : d.vec3f(...stroke),
      end: d.vec3f(...found.at),
      kind: RUB,
      reach: found.form ? RUBBER : PLOUGH,
      // Beads in the heap splash up and to the sides, which opens a furrow
      blow: found.form ? 0.4 : 2.4,
      push: d.vec3f(
        by[0] * pace - dx * 0.4,
        by[1] * pace + (found.form ? 0.3 : 1.8),
        by[2] * pace - dz * 0.4,
      ),
      hold: 0.8,
    };
    spilled = Math.max(spilled, sim.time + 1.8);
    stroke = found.at;
  };

  const touched = () => {
    idle = 0;
    directed = false;
    shown = RESUME;
    if (values.sound) sound.wake();
  };
  const pointing: Pointing = {
    press(x, y) {
      touched();
      spill(x, y, values.rest);
    },
    drag(x, y, start) {
      touched();
      rub(x, y, start);
      if (stroke === 'turn' && !start) {
        dragged += (x - last.x) * (surface.width / surface.height) * 3.4;
        view.goal.pitch = Math.min(1.2, Math.max(0.04, view.goal.pitch + (y - last.y) * 1.6));
      }
      last = { x, y };
    },
    end() {
      stroke = undefined;
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      ink: { options: Object.keys(INKS) as Ink[] },
      dot: { label: 'dot size', min: 1.6, max: 6, step: 0.1 },
      shading: { min: 0.4, max: 1.6, step: 0.01 },
      turning: { min: 0, max: 3, step: 0.05 },
      rest: { label: 'seconds on the floor', min: 0.5, max: 8, step: 0.1 },
      sound: {},
    },
    write() {
      colours.write(INKS[values.ink]);
    },
    actions: {
      spill() {
        touched();
        spill(0.5, 0.4, values.rest);
      },
    },
  };

  /** Plays the show's next moment with the hand, as a visitor's touches would. */
  const show = (dt: number) => {
    const before = shown;
    shown = (shown + dt) % SHOW;
    const goal = pose(shown);
    const off = START + values.turning * goal.turn - turn;
    turn += (off - Math.round(off / TAU) * TAU) * clock.ease(dt, 6);
    // A visitor's own zoom and angle stay until the hand is back at the nose
    if (before > shown) directed = true;
    else if (KEPT.some((key) => view.goal[key] !== directing[key])) directed = false;
    if (directed) {
      // A narrow picture has less room beside the form to come closer
      const closer = (1 - goal.near) * (fitted > 1 ? 0.3 : 1);
      directing.distance = DISTANCE * fitted * (1 - closer);
      directing.pitch = goal.pitch;
      Object.assign(view.goal, directing);
      view.goal.target[0] = goal.x;
      view.goal.target[1] = goal.y;
    }
    const now = act(before, shown, turn);
    const at: number[] = [0, 0, 0];
    if (!now || !view.projectAt([...now.at], at)) {
      finger.place(undefined, surface);
      return;
    }
    const [x, y] = at;
    finger.place({ x, y }, surface);
    if (now.tap) spill(x, y, REST);
    if (now.rub) rub(x, y, now.rub === 'start');
    if (now.rub === 'end') stroke = undefined;
  };

  let begun = false;
  /** Steps back in a narrow picture, keeping what a visitor zoomed. */
  const fit = () => {
    const back = Math.max(1, NARROW / (surface.width / surface.height));
    if (back === fitted) return back;
    view.goal.distance *= back / fitted;
    fitted = back;
    directing.distance = view.goal.distance;
    view.jump();
    return back;
  };

  return {
    view,
    settings,
    pointing,

    frame(frame: Frame) {
      // A late frame slows the show down as much as the beads
      const dt = Math.min(frame.dt, LONGEST);
      idle += dt;
      if (stroke === 'turn' && dt > 0) spin += (dragged / dt - spin) * 0.4;
      else spin *= Math.exp(-dt * 2.5);
      turn += stroke === 'turn' ? dragged : spin * dt;
      dragged = 0;
      const steps = sim.update(dt);
      const back = fit();
      view.update(dt);
      if (idle > PATIENCE) show(dt);
      else finger.place(undefined, surface);

      const { yaw, pitch, distance, target, fov } = view.pose;
      const flat = Math.cos(pitch) * distance;
      const pixel = (2 * Math.tan(fov / 2)) / surface.height;
      const dot = Math.max(((values.dot / 1000) * surface.height) / back, 1.1);
      look.write({
        eye: d.vec3f(
          target[0] + Math.sin(yaw) * flat,
          target[1] + Math.sin(pitch) * distance,
          target[2] + Math.cos(yaw) * flat,
        ),
        pixel,
        light: LIGHT,
        dot,
        turn: d.vec2f(Math.cos(turn), Math.sin(turn)),
        bead: Math.min(BIGGEST, Math.max(dot * pixel * DISTANCE * back * SWELL, 0.009)),
        depth: values.shading,
        density: points.density,
        chalk: values.ink === 'chalk' ? 1 : 0,
        blink: Math.max(blink(sim.time - tapped - STARE * LOOK), idle > PATIENCE ? shut(shown) : 0),
        time: sim.time,
        // Every dot is there in the first frame
        dt: begun ? dt : 1,
      });
      begun = true;
      touch.write(
        pending ?? {
          start: d.vec3f(),
          end: d.vec3f(),
          kind: NOTHING,
          reach: 1,
          push: d.vec3f(),
          blow: 0,
          hold: 0,
        },
      );
      pending = undefined;

      const compute = frame.encoder.beginComputePass();
      beads.prepare(compute);
      for (let k = 0; k < steps; k++) beads.step(compute);
      compute.end();
      counts.capture(frame);
      const heard = counts.take();
      if (heard && values.sound) {
        sound.fall(heard.struck);
        sound.place(heard.placed, Math.min(1, Math.max(0, (sim.time - spilled + 2) / 3)));
      }
      scene.record(frame);
    },

    destroy() {
      sound.destroy();
    },
  };
}
