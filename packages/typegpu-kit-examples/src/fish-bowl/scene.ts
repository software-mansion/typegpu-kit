import {
  bloom,
  finish,
  targets,
  text,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createSound } from './audio.ts';
import { createBowl, DROPS, FEEDERS } from './bowl.ts';
import { createFeeding } from './feeding.ts';
import { createTag } from './tag.ts';
import {
  ahead,
  apply,
  bearing,
  carry,
  chain,
  CORNER,
  inverse,
  lane,
  nearestSide,
  settle,
  SIDE,
  slide,
  type Complex,
  type Move,
  type Tile,
} from './plane.ts';

const HDR = 'rgba16float';
/** The bowl's radius as a share of the surface's shorter side. */
const FILL = 0.45;
/** Seconds from one meal to the next, and how fast and long the bowl rushes along before each. */
const ROUND = 7;
const DASH = { speed: 2.6, seconds: 1.9 };
/** Seconds after a touch until the bowl drifts and feeds itself again. */
const REST = 3.5;
/** A whole number of every fin's strokes, so the count can start over. */
const BEATS = 20 * Math.PI;
const packed = ({ a, b }: Move) => d.vec4f(a[0], a[1], b[0], b[1]);

export interface SceneOptions {
  /** The tag's font. */
  readonly font: Baked;
}

/** A goldfish bowl with a hyperbolic plane of goldfish in it. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = { speed: 0.5, drift: 0.44, lanes: 0.6, meals: true, sound: true };
  const screen = targets.create(root, surface, { hdr: { format: HDR, sampled: true } });
  const tag = createTag(root, text.font(root, options.font));
  const bowl = createBowl(root, { format: HDR, tag });
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.1, knee: 0.4 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    settings: { glowIntensity: 0.07, vignette: 0.22 },
  });
  const sound = root.add(createSound());
  const feeding = createFeeding({ fish: FEEDERS, drops: DROPS });
  await root.compile();

  let radius = 1;
  let centre: Complex = [0, 0];
  const fit = () => {
    const { width, height } = screen;
    radius = Math.min(width, height) * (height > width ? FILL - 0.02 : FILL);
    const wide = width / height > 1.45;
    const tall = height / width > 1.35;
    // The tag lies beside the bowl on a wide surface, below it on a tall one
    centre = [width * (wide ? 0.595 : 0.5), height * (tall ? 0.41 : 0.5)];
    const free = (wide ? centre[0] : height - centre[1]) / radius - 1.07;
    const half = wide ? Math.min(free * 0.47, 0.52) : Math.min(free * 0.6, 0.62);
    const at = wide ? d.vec2f(-1.06 - free / 2, -0.5) : d.vec2f(-0.26, -1.2 - half * 0.7);
    bowl.layout.write({
      size: d.vec2f(width, height),
      centre: d.vec2f(...centre),
      radius,
      tag: d.vec3f(at, wide || tall ? half : 0),
    });
  };
  fit();

  // Opens where the red-capped lane crosses the gold one, and swims along with the red caps
  const corner = (5 * Math.PI) / 6;
  let tile: Tile = {
    move: slide([CORNER * Math.cos(corner), CORNER * Math.sin(corner)]),
    sides: 0,
  };
  /**
   * The lane the idle view follows, along the real axis. It steers back onto it all the time, since
   * geodesics part exponentially and rounding alone would lose the lane within a minute.
   */
  let rail: Move | undefined = lane(tile, 3);
  let time = 0;
  let beat = 0;
  let swum = 0;
  let rested = REST;
  let meal = 1.7;
  let held: Complex | undefined;
  /** How far a released drag still carries the water, a second. */
  let coast: Complex = [0, 0];

  const glide = (move: Move) => {
    tile = settle({ move: chain(inverse(move), tile.move), sides: tile.sides }, [0, 0]);
    if (rail) rail = chain(inverse(move), rail);
    feeding.carry(move);
  };

  /** How far to carry the water to swim `distance` along the rail, and closer to it. */
  const follow = (distance: number, dt: number): Complex => {
    rail ??= lane(tile, nearestSide(tile));
    const [x, y] = apply(rail, [0, 0]);
    rail = chain(rail, ahead(-Math.atanh((2 * x) / (1 + x * x + y * y))));
    const aside = apply(rail, [0, 0])[1] * Math.min(1, dt * 1.6);
    const angle = bearing(rail);
    const along = -Math.tanh(distance / 2);
    return [
      along * Math.cos(angle) - aside * Math.sin(angle),
      along * Math.sin(angle) + aside * Math.cos(angle),
    ];
  };

  /** A point of the surface on the disk, held inside the rim. */
  const diskAt = (x: number, y: number): Complex => {
    const at: Complex = [
      (x * screen.width - centre[0]) / radius,
      (centre[1] - y * screen.height) / radius,
    ];
    const far = Math.hypot(...at);
    const most = Math.min(1, 0.94 / Math.max(far, 1e-6));
    return [at[0] * most, at[1] * most];
  };

  /** Whether a point of the surface is on the water, rather than the table. */
  const wet = (x: number, y: number) =>
    Math.hypot(x * screen.width - centre[0], y * screen.height - centre[1]) < radius * 1.02;

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      speed: { label: 'swimming', min: 0, max: 1.2, step: 0.01 },
      drift: { min: 0, max: 0.6, step: 0.01 },
      lanes: { min: 0, max: 1, step: 0.01 },
      meals: { label: 'feeds itself' },
      sound: {},
    },
    actions: { feed: () => feeding.drop([0, 0]) },
  };

  let pulled: Complex = [0, 0];
  const pointing: Pointing = {
    press(x, y) {
      if (!wet(x, y)) return;
      rested = 0;
      coast = [0, 0];
      if (values.sound) sound.plop();
      feeding.drop(diskAt(x, y));
    },
    drag(x, y, start) {
      if (start ? !wet(x, y) : !held) return;
      const to = diskAt(x, y);
      rail = undefined;
      if (!start && held) {
        const move = carry(held, to);
        const middle = apply(move, [0, 0]);
        glide(move);
        pulled = [pulled[0] + middle[0], pulled[1] + middle[1]];
      }
      held = to;
      rested = 0;
    },
    end() {
      held = undefined;
    },
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      if (screen.fit()) fit();
      const { dt } = frame;
      time += dt;
      const stroke = dt * (4 + values.speed * 12);
      beat = (beat + stroke) % BEATS;
      swum = (swum + dt * values.speed) % SIDE;
      const finished = feeding.update(dt, dt * values.speed, beat, stroke);
      if (finished && values.sound) sound.nibble();

      if (held || pulled[0] !== 0 || pulled[1] !== 0) {
        if (dt > 0) {
          const ease = 1 - Math.exp(-dt * 14);
          coast = [
            coast[0] + (pulled[0] / dt - coast[0]) * ease,
            coast[1] + (pulled[1] / dt - coast[1]) * ease,
          ];
        }
        pulled = [0, 0];
      } else {
        rested += dt;
        const slow = Math.exp(-dt * 2.2);
        coast = [coast[0] * slow, coast[1] * slow];
        const wake = Math.min(1, Math.max(0, rested - REST * 0.4));
        // It rushes along the lane before a meal, then goes with the fish
        const dash = Math.min(1, Math.max(0, 1 - Math.max(0, meal) / DASH.seconds));
        const rush = values.drift * (1 + DASH.speed * 2 * Math.sin(dash * Math.PI) ** 2);
        const on: Complex = wake > 0 && rush > 0 ? follow(rush * wake * dt, wake * dt) : [0, 0];
        const go: Complex = [coast[0] * dt + on[0], coast[1] * dt + on[1]];
        const most = Math.min(1, 0.2 / Math.max(Math.hypot(...go), 1e-9));
        glide(slide([go[0] * most, go[1] * most]));
        meal = Math.max(meal, rested < REST ? DASH.seconds : 0) - dt;
        if (rested > REST && meal <= 0) {
          meal = ROUND;
          // Into the open water in the middle of the tile, with lanes all round it
          if (values.meals) feeding.drop(apply(inverse(tile.move), [0, 0]));
        }
      }

      feeding.call(tile, swum, beat);

      const blank = { now: d.vec4f(), home: d.vec4f(), name: 0, beat: 0 };
      bowl.water.write({
        view: packed(tile.move),
        sides: tile.sides,
        feeders: feeding.fish.length,
        swum,
        beat,
        time,
        lanes: values.lanes,
        drops: Array.from({ length: DROPS }, (_, i) => {
          const drop = feeding.drops[i];
          return drop ? d.vec4f(drop.at[0], drop.at[1], drop.age, drop.size) : d.vec4f(0, 0, 99, 0);
        }),
        fish: Array.from({ length: FEEDERS }, (_, i) => {
          const one = feeding.fish[i];
          if (!one) return blank;
          const { name, now } = one;
          return { now: packed(now), home: packed(feeding.home(one)), name, beat: one.beat };
        }),
      });

      tag.record(frame);
      const pass = frame.encoder.beginRenderPass({ colorAttachments: { view: screen.hdr.view } });
      bowl.draw(pass);
      pass.end();
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
