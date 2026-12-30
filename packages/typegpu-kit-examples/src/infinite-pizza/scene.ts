import { finish, passes, targets, text, type Frame, type Scope, type Surface } from '@typegpu/kit';
import type { Loaded } from '../assets.ts';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { d } from 'typegpu';
import type { assets } from './assets.ts';
import { createAudio } from './audio.ts';
import { createBill } from './bill.ts';
import { createPizza, HOLES, nowhere, OUTER } from './pizza.ts';
import { PRIME, type Point, type Word } from './plane.ts';
import { createPulls, poseOf, PULLS, STRINGS, stringsOf } from './pulls.ts';
import { chartOf } from './tiling.ts';
import { createView } from './view.ts';

const HDR = 'rgba16float';
/** Half a cut's width at rest, and what a fast drag adds, in hyperbolic length. */
const CUT = 0.012;
const PULLED_OPEN = 0.042;
/** Seconds between pairs of slices nobody in particular takes, within a pair, and to the first. */
const HELPING = 2.2;
const SECOND = 0.75;
const FIRST = 0.45;
/** Seconds a hole takes to bake over. */
const BAKING = 1.6;

/** A slice's name: its word applied to a vector no mirror leaves alone, as `toppings.ts` does. */
const nameOf = ([a, b, c]: Word) =>
  d.vec3u((a[0] + b[0] + c[0]) % PRIME, (a[1] + b[1] + c[1]) % PRIME, (a[2] + b[2] + c[2]) % PRIME);

/** A pizza cut along the lines of the hyperbolic plane, so it never runs out of equal slices. */
export async function createScene(root: Scope, surface: Surface, options: Loaded<typeof assets>) {
  const values = {
    /** How fast the pizza wanders by itself. */
    wander: 0.2,
    /** How far a drag opens the cuts. */
    stretch: 1,
    /** Seconds until a taken slice grows back. */
    regrow: 4,
    sound: true,
  };
  const screen = targets.create(root, surface, { hdr: { format: HDR, sampled: true } });
  const pizza = createPizza(root);
  const bill = createBill(root, text.font(root, options.font), surface);
  const picture = passes.create(root, { color: screen.hdr });
  picture.add(pizza.drawing, bill.drawing);
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    settings: { vignette: 0.35, exposure: 1.2 },
  });
  await root.compile();

  const audio = root.add(createAudio());
  const view = createView(values.wander);
  const pulls = createPulls({ snap: () => audio.snap() });
  const holes = Array.from({ length: HOLES }, () => ({ name: d.vec3u(PRIME), age: 0, baked: 1 }));
  let hole = 0;
  let open = 0;
  let untilNext = FIRST;
  let turn = 0;
  let helped = 0;

  const take = (at: Point) => {
    // Holes stay until they bake over, so with every mark in use the pizza keeps its slices
    if (pulls.flying.length === PULLS || holes[hole]!.baked < 1) return false;
    const { map, word } = view.sliceAt(at);
    const name = nameOf(word);
    const gone = holes.some(
      (h) => h.name.x === name.x && h.name.y === name.y && h.name.z === name.z && h.baked < 1,
    );
    if (gone) return false;
    holes[hole] = { name, age: 0, baked: 0 };
    hole = (hole + 1) % HOLES;
    pulls.add(map, word, bill.side);
    bill.take();
    audio.lift();
    return true;
  };

  const toDisk = (x: number, y: number): Point => [
    (x * surface.width - bill.centre.x) / bill.radius,
    (y * surface.height - bill.centre.y) / bill.radius,
  ];

  const pointing: Pointing = {
    press(x, y) {
      const at = toDisk(x, y);
      audio.wake();
      if (Math.hypot(...at) > 0.97) return;
      view.touch();
      untilNext = HELPING;
      take(at);
    },
    drag(x, y, start) {
      audio.wake();
      view.drag(toDisk(x, y), start);
      untilNext = HELPING;
    },
    end() {
      view.release();
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      wander: { min: 0, max: 1, step: 0.01 },
      stretch: { label: 'cheese stretch', min: 0, max: 2, step: 0.05 },
      regrow: { label: 'grows back after (s)', min: 2, max: 30, step: 1 },
      sound: {},
    },
    write() {
      audio.set(values.sound);
    },
  };

  /** Uploads the slices in the air and their cheese. */
  const place = () => {
    const posed = pulls.flying.map((pull) => ({ pull, pose: poseOf(pull) }));
    pizza.pulled.write(
      Array.from({ length: PULLS }, (_, i) => {
        const item = posed[i];
        if (!item) return nowhere;
        const { pull, pose } = item;
        return {
          chart: chartOf(pull.map, pull.word),
          anchor: d.vec2f(...pose.anchor),
          shift: d.vec2f(...pose.shift),
          turn: d.vec2f(Math.cos(pose.turn), Math.sin(pose.turn)),
          scale: pose.scale,
          height: pose.height,
          size: pose.size,
        };
      }),
    );
    const strings = posed.flatMap(({ pull, pose }) => stringsOf(pull, pose));
    pizza.strands.write(
      Array.from({ length: PULLS * STRINGS }, (_, i) => {
        const string = strings[i];
        return string
          ? {
              root: d.vec2f(...string.from),
              end: d.vec2f(...string.to),
              bend: d.vec2f(...string.bend),
              holds: string.holds,
            }
          : { root: d.vec2f(), end: d.vec2f(), bend: d.vec2f(), holds: 0 };
      }),
    );
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const { dt } = frame;
      if (view.idle) {
        untilNext -= dt;
        if (untilNext <= 0) {
          // Round the middle, a different way each time
          const angle = 2.2 + turn * 2.4;
          const taken = take([Math.cos(angle) * 0.3, Math.sin(angle) * 0.3]);
          if (taken) helped++;
          untilNext = taken ? (helped % 2 === 1 ? SECOND : HELPING) : 0.2;
          turn++;
        }
      }
      bill.lay(OUTER);
      const move = view.update(dt, values.wander);
      pulls.update(dt, move);
      for (const h of holes) {
        h.age += dt;
        // Once it starts to grow back it does so, whatever the setting becomes
        if (h.baked > 0 || h.age > values.regrow) h.baked = Math.min(h.baked + dt / BAKING, 1);
      }
      const goal =
        Math.max(view.pace - values.wander / view.fast - 0.02, 0) * PULLED_OPEN * values.stretch;
      open += (goal - open) * (1 - Math.exp(-dt * (goal > open ? 14 : 9)));

      pizza.frame.write({
        centre: bill.centre,
        radius: bill.radius,
        cut: CUT + open,
        view: chartOf(view.map, view.word),
        signs: bill.signs,
        pulls: pulls.flying.length,
      });
      pizza.holes.write(
        holes.map(({ name, baked }) => ({ name, depth: 1 - baked * baked * (3 - 2 * baked) })),
      );
      if (pulls.flying.length > 0) place();

      picture.record(frame);
      final.record(frame.encoder, surface.view(frame));
    },
  };
}
