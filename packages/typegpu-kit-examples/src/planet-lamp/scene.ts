import {
  bloom,
  finish,
  passes,
  post,
  targets,
  text,
  tone,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createActs } from './acts.ts';
import { createAir } from './air.ts';
import { createSounds } from './audio.ts';
import { createGlobe } from './globe.ts';
import { createLand } from './land.ts';
import { createLook } from './look.ts';
import { createPanel } from './panel.ts';
import { PLANETS } from './planets.ts';
import { createRoom } from './room.ts';
import { GLOBE, Stage } from './stage.ts';

const HDR = 'rgba16float';
const LDR = 'rgba8unorm';
/** Most pixels the room is marched at; a larger surface scales it up under a sharp app. */
const MOST = 1920 * 1200;
/** Where the eye stands and looks, and half the view's height at one unit ahead. */
const EYE = [0.1, 2.7, 6.9] as const;
const TARGET = [0.02, 1.36, 0] as const;
const LENS = 0.33;
/** Least width in view at the globe, so a phone sees the lamp and the cat's face. */
const WIDTH = 3.7;
/** A ball round the cat, for taps. */
const CAT_AT = d.vec3f(-2.2, 0.85, -0.6);
const CAT_ROUND = 1.25;
/** Radians the world turns for a swipe across the whole surface. */
const SWIPE = 5;

export interface Options {
  /** `text.read` of the kit's Inter. */
  readonly font: text.Baked;
}

/** A direction in the globe's sky, `turn` radians from straight behind and `rise` up. */
const place = (turn: number, rise: number) =>
  d.vec3f(Math.sin(turn) * Math.cos(rise), Math.sin(rise), -Math.cos(turn) * Math.cos(rise));

/** A bedside lamp whose light scenes are the sunsets of other planets, and the cat that swats it. */
export async function createScene(root: Scope, surface: Surface, options: Options) {
  const values = {
    /** Lets the cat go through the planets while nobody touches the lamp. */
    cat: true,
    /** Exposure of the room. */
    exposure: 1,
    glow: 0.16,
    sound: true,
  };

  const stage = root.createUniform(Stage);
  const air = createAir(root);
  const land = createLand(root, stage);
  const globe = createGlobe({ stage, air, land });
  const room = createRoom(stage);
  const look = createLook({ stage, air, globe, room });
  const sounds = root.add(createSounds());
  let fresh = true;
  const acts = createActs({
    planet(index) {
      air.write(PLANETS[index]!.air);
      land.renew();
      fresh = true;
    },
    click: () => sounds.click(),
  });

  const screen = targets.create(
    root,
    surface,
    { hdr: { format: HDR, sampled: true }, ldr: { format: LDR, sampled: true } },
    { resolution: () => Math.min(1, Math.sqrt(MOST / (surface.width * surface.height))) },
  );
  const bedroom = passes.create(root, { color: screen.hdr });
  bedroom.add(look);
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 0.9, knee: 0.7 } });
  const final = finish.create(root, {
    format: LDR,
    source: screen.hdr,
    glow,
    tone: tone.aces,
    settings: { vignette: 0.28, glowIntensity: values.glow },
  });
  const smooth = post.fxaa(root, { format: surface.format, source: screen.ldr });
  const panel = createPanel(root, surface, text.font(root, options.font));
  const over = passes.create(root, { color: surface });
  over.add(panel.plates, panel.names);
  await root.compile();

  /** The eye leans towards the pointer, or drifts while nobody touches it. */
  const lean = { x: 0, y: 0, toX: 0, toY: 0 };
  /** The view as last written, for taps. */
  const shot = { eye: d.vec3f(), right: d.vec3f(), up: d.vec3f(), ahead: d.vec3f(0, 0, -1) };

  const write = (dt: number) => {
    const { state } = acts;
    const planet = PLANETS[state.planet]!;
    const [turn2, rise2] = planet.beside;
    const middle = -turn2 / 2;
    const [a, b] = planet.suns;
    air.shine({
      first: place(middle, state.sun),
      firstLight: d.vec3f(a[0]!, a[1]!, a[2]!),
      second: place(middle + turn2, state.sun + rise2),
      secondLight: d.vec3f(b[0]!, b[1]!, b[2]!),
      dt: fresh ? -1 : dt,
    });
    fresh = false;

    const drift = acts.idle ? 1 : 0;
    const x = lean.x * 0.55 + Math.sin(state.time * 0.35) * 0.22 * drift;
    const y = -lean.y * 0.3 + Math.sin(state.time * 0.27 + 1) * 0.08 * drift;
    const aspect = surface.width / surface.height;
    const back = Math.max(1, WIDTH / (2 * LENS * aspect * EYE[2]));
    // A narrow view steps aside to keep the cat in it
    const aside = (back - 1) * 0.8;
    const eye = d.vec3f(
      EYE[0] - aside + x,
      TARGET[1] + (EYE[1] - TARGET[1] + y) * back,
      EYE[2] * back,
    );
    const ahead = [
      TARGET[0] - aside - eye.x,
      TARGET[1] + (back - 1) * 0.45 - eye.y,
      TARGET[2] - eye.z,
    ];
    const far = Math.hypot(...ahead);
    const [ax, ay, az] = ahead.map((value) => value / far) as [number, number, number];
    const flat = Math.hypot(ax, az);
    const right = d.vec3f(-az / flat, 0, ax / flat);
    shot.eye = eye;
    shot.right = right;
    shot.up = d.vec3f(-right.z * ay, right.z * ax - right.x * az, right.x * ay);
    shot.ahead = d.vec3f(ax, ay, az);
    /** A sun low in the globe lights the room from low, so shadows climb the walls. */
    const lampAt = (turn: number, rise: number) => {
      const ox = Math.sin(turn + state.spin) * 0.6;
      const oy = Math.min(Math.max(-0.35 + rise * 2.4, -0.55), 0.7);
      const oz = 0.3 + Math.cos(turn + state.spin) * 0.5;
      // Always inside the glass
      const pull = Math.min(1, 0.88 / Math.hypot(ox, oy, oz));
      return d.vec3f(
        GLOBE.x + state.rock * GLOBE.y + ox * pull,
        GLOBE.y + oy * pull,
        GLOBE.z + oz * pull,
      );
    };
    const [hx, hy, hz, turn, nod] = state.head as [number, number, number, number, number];
    stage.write({
      ...shot,
      lens: d.vec2f(LENS * aspect, LENS),
      near: eye.z - 2.2,
      time: state.time,
      power: state.power * values.exposure,
      inner: state.inner * values.exposure,
      even: planet.even,
      spin: state.spin,
      planet: state.planet,
      rock: state.rock,
      hop: state.hop,
      first: lampAt(middle, state.sun),
      second: lampAt(middle + turn2, state.sun + rise2),
      pair: b[0]! > 0 ? 1 : 0,
      radii: d.vec2f(planet.radii[0], planet.radii[1]),
      head: d.vec3f(hx, hy + Math.sin(state.time * 1.5) * 0.008, hz),
      turn,
      nod,
      paw: d.vec3f(...state.paw),
      eyes: d.vec2f(...state.eyes),
      gaze: acts.idle
        ? d.vec2f(0.5 * (1 - state.glance), 0.1)
        : d.vec2f(lean.x + 0.6 * (1 - state.glance), -lean.y),
      breath: Math.sin(state.time * 1.5),
      ear: state.ear,
      tail: state.tail,
    });
  };

  /** Whether a point on the surface lies over a ball in the room. */
  const near = (x: number, y: number, at: d.v3f, radius: number) => {
    const { eye, right, up, ahead } = shot;
    const [vx, vy, vz] = [at.x - eye.x, at.y - eye.y, at.z - eye.z];
    const along = (way: d.v3f) => vx * way.x + vy * way.y + vz * way.z;
    const depth = along(ahead) * LENS;
    const across = (x * 2 - 1) * (surface.width / surface.height) - along(right) / depth;
    return Math.hypot(across, 1 - y * 2 - along(up) / depth) < radius / depth;
  };

  let stroke: 'dim' | 'swipe' | 'sun' | 'tile' | undefined;
  let begun = { x: 0, y: 0, level: 0 };
  /** Whether a pointer is down, which may rest without a call. */
  let held = false;
  const pointing: Pointing = {
    move(x, y) {
      lean.toX = x * 2 - 1;
      lean.toY = y * 2 - 1;
    },
    leave() {
      lean.toX = lean.toY = 0;
    },
    press(x, y) {
      acts.touch();
      sounds.wake();
      const part = panel.at(x, y);
      if (part?.kind === 'tile') acts.choose(part.index);
      else if (part) acts.dim(panel.levelAt(y));
      else if (near(x, y, CAT_AT, CAT_ROUND)) acts.poke();
      else if (near(x, y, GLOBE, 1.1)) acts.step(1);
    },
    drag(x, y, start) {
      acts.touch();
      sounds.wake();
      if (start) {
        held = true;
        begun = { x, y, level: acts.level };
        const part = panel.at(x, y);
        // A press chooses a tile, so a stroke from one does nothing
        stroke = part && (part.kind === 'tile' ? 'tile' : 'dim');
      }
      const dx = x - begun.x;
      const dy = y - begun.y;
      // The first few points say whether a stroke turns the world or lifts the sun
      const across = (dx * surface.width) / surface.height;
      if (!stroke && Math.hypot(across, dy) > 0.012)
        stroke = Math.abs(across) > Math.abs(dy) ? 'swipe' : 'sun';
      if (stroke === 'dim') acts.dim(panel.levelAt(y));
      else if (stroke === 'sun') acts.dim(begun.level - dy * 1.6);
      else if (stroke === 'swipe') acts.pull(dx * SWIPE);
    },
    end() {
      acts.touch();
      acts.release();
      held = false;
      stroke = undefined;
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      cat: { label: 'cat changes planets' },
      exposure: { min: 0.3, max: 2, step: 0.01 },
      glow: { min: 0, max: 0.5, step: 0.01 },
      sound: {},
    },
    write() {
      final.settings.patch({ glowIntensity: values.glow });
      sounds.level(values.sound);
    },
    actions: { 'poke the cat': () => acts.poke() },
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.1);
      const ease = 1 - Math.exp(-dt * 4);
      lean.x += (lean.toX - lean.x) * ease;
      lean.y += (lean.toY - lean.y) * ease;
      if (held) acts.touch();
      acts.update(dt, values.cat);
      write(dt);
      panel.update(dt, acts.state.planet, acts.level, (acts.state.sun * 180) / Math.PI);

      air.record(frame);
      land.record(frame);
      bedroom.record(frame);
      glow.record(frame);
      final.record(frame.encoder, screen.ldr);
      smooth.record(frame.encoder, surface.view(frame));
      over.record(frame, { clear: false });
    },
  };
}
