// Every key of the board. A kernel reads the nine regions of the picture in each key's cell, puts on
// the legend whose own nine regions are nearest them, and moves the cap on its spring

import { cameras, lists, readback, rows } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { Board, CAP, CAPACITY, middleOf } from './board.ts';
import { Key, type Cells } from './cells.ts';
import { COLUMNS, columnOf, homeKeys, ROWS } from './layout.ts';
import { FULL, LEAST, type Matching } from './matching.ts';
import { lightnessOf, Matter, MATTERS, Palette } from './palette.ts';
import { LEGENDS, legendOf } from './strokes.ts';
import { Stroke, type Touch } from './touch.ts';

const Home = d.struct({ left: d.f32, right: d.f32, legend: d.i32, plastic: d.i32 });

/** Springs of a cap's travel and of its lean, and the longest step they take. */
const SPRING = { stiff: 420, damp: 15, step: 1 / 120 };
const LEAN = { stiff: 300, damp: 9 };
/** What `Key.worn` counts from, past the shades of the matters: the plastics, and typed legends. */
const WORN = { plastic: MATTERS * 3, typed: MATTERS * 3 + 10 };
/** Downward speeds of a key that puts on another cap, and of one that only changes its legend. */
const STROKES = { cap: 7, legend: 2 };
const REST = { home: 0.36, open: 0.26, hidden: -1.25 };
/** The row's own height and lean on the ordinary keyboard, as its caps are sculpted. */
const SCULPT = tgpu.const(d.arrayOf(d.vec2f, ROWS), [
  d.vec2f(0.12, -0.13),
  d.vec2f(0.05, -0.07),
  d.vec2f(0, 0),
  d.vec2f(0.02, 0.06),
  d.vec2f(0.05, 0.09),
]);
/** Below this difference in lightness a cap keeps its own letter, printed faintly. */
const QUIET = 0.09;
/** Keys over which the board opens at its front. */
const FRONT = 5;
/** What a finger does: the radius it presses, and the trench it draws through the picture. */
const FINGER = { radius: 1.05, travel: 0.42, trench: 3.4, hover: 2.4, stays: 3.2 };
/** Rings of travel, from hooves and from fingers. */
const RINGS = { speed: 15, length: 3.4, fade: 1.5 };

/** What a finger types over each matter. */
const NAMES: Record<keyof typeof Matter, string> = {
  field: 'WIND',
  body: 'HORSE',
  hair: 'MANE',
  dark: 'HOOF',
  ground: 'GRASS',
  water: 'SEA',
  foam: 'FOAM',
  skin: 'HAND',
  nail: 'NAIL',
  sun: 'SUN',
};
const WORDS = (Object.keys(Matter) as (keyof typeof Matter)[]).map((matter) => NAMES[matter]);
/** A word's places, with the blank cap after it. */
const LONGEST = 6;
const BLANK = LEGENDS.length;
/** How Enter lies in the open board: keys it covers, and its height. */
const ENTERED = { left: -1.125, right: 1.875, height: 2.6 };

/** The place of a whole number, of either sign, in a row that repeats after `length`. */
const placeOf = (at: number, length: number) => {
  'use gpu';
  const over = at % d.i32(length);
  return d.u32((over + d.i32(length)) % d.i32(length));
};

export function createKeys(
  root: TgpuRoot,
  options: {
    readonly board: TgpuUniform<typeof Board>;
    readonly palette: TgpuUniform<typeof Palette>;
    readonly cells: Cells;
    readonly matching: Matching;
    readonly touch: Touch;
    readonly camera: cameras.View;
    /** The draws of a cap near the eye and of a simpler one, and how far away that begins. */
    readonly draws: readonly [lists.IndirectDraw, lists.IndirectDraw];
    readonly simpler: number;
  },
) {
  const { board, palette, cells, touch, camera, draws, simpler } = options;
  const { keys, heights, slotOf, cellOf } = cells;
  const { read, nearestTo } = options.matching;
  const seen = lists.create(root, { capacity: CAPACITY }, { groups: 2, draws, label: 'caps' });
  const moved = readback.counters(root, ['strokes', 'typed'], { hz: 30 });

  const table = Array.from({ length: ROWS * 16 }, () => ({
    left: 0,
    right: 0,
    legend: -1,
    plastic: -1,
  }));
  for (const { row, from, to, legend, plastic } of homeKeys()) {
    table[row * 16 + columnOf(row, from, to)] = { left: from, right: to, legend, plastic };
  }
  const homes = tgpu.const(d.arrayOf(Home, ROWS * 16), table);
  /** Letters that an idle cap wears, row by row, as the ordinary keyboard's go on for ever. */
  const idle = tgpu.const(
    d.arrayOf(d.u32, 40),
    [...'1234567890QWERTYUIOPASDFGHJKL;ZXCVBNM,./'].map((c) =>
      legendOf(c as (typeof LEGENDS)[number]),
    ),
  );
  const words = tgpu.const(
    d.arrayOf(d.u32, WORDS.length * LONGEST),
    WORDS.flatMap((word) =>
      Array.from({ length: LONGEST }, (_, i) =>
        i < word.length ? legendOf(word[i] as (typeof LEGENDS)[number]) : BLANK,
      ),
    ),
  );
  const lengths = tgpu.const(
    d.arrayOf(d.u32, WORDS.length),
    WORDS.map((word) => word.length),
  );

  /** How far a point of the board is open, from 0 on the ordinary keyboard to 1. */
  const openAt = (at: d.v2f) => {
    'use gpu';
    randf.seed2(at);
    const jitter = randf.sample() * 2.5;
    return std.smoothstep(0, FRONT, board.$.reach - std.distance(at, board.$.source) - jitter);
  };

  const play = rows.each(
    root.pipe(camera.inject()),
    { capacity: CAPACITY },
    (slot) => {
      'use gpu';
      const size = board.$.size;
      if (d.i32(slot) >= size.x * size.y) return;
      const dt = board.$.dt;
      const cell = cellOf(slot);
      const middle = middleOf(cell);
      const key = Key(keys.$[slot]);
      const open = openAt(middle);

      // On the ordinary keyboard a key is as wide as its cap, or hidden under one that is wider
      const inside = middle - board.$.home;
      const spot = d.vec2i(d.i32(std.floor(inside.x)), cell.y - d.i32(board.$.home.y));
      let home = Home({ left: 0, right: 0, legend: -1, plastic: -1 });
      if (spot.x >= 0 && spot.x < COLUMNS && spot.y >= 0 && spot.y < ROWS) {
        home = Home(homes.$[spot.y * 16 + spot.x]);
      }
      const kept = home.plastic >= 0;

      const wanted = read(middle, key.worn);
      const touching = Stroke(touch.stroke.$);

      let legend = d.u32(key.legend);
      let cap = d.vec3f();
      let ink = d.vec3f();
      let shown = d.f32(0);
      let worn = d.u32(key.worn);
      if (open > 0.35) {
        worn = wanted.matter * 3 + wanted.level;
        cap = d.vec3f(palette.$.ramps[worn]);
        const lighter = wanted.way > 0;
        ink = d.vec3f(palette.$.ramps[wanted.other * 3 + std.select(d.u32(0), 2, lighter)]);
        const plain = std.select(palette.$.ink, palette.$.pale, lightnessOf(cap) < 0.5);
        // Enough contrast to read, whatever the two matters are
        const near = std.smoothstep(0.34, 0.16, std.abs(lightnessOf(ink) - lightnessOf(cap)));
        ink = std.mix(ink, plain, near * 0.8);
        if (wanted.most > QUIET) {
          if (key.change >= 1) legend = nearestTo(wanted, key.legend, cell);
          shown = std.smoothstep(QUIET * 0.5, FULL * 0.45, wanted.most);
          // Swell and grass stay quieter than an outline
          const calm = wanted.matter === Matter.water || wanted.matter === Matter.ground;
          if (calm && wanted.other === wanted.matter) shown *= 0.55;
        } else {
          legend = idle.$[(d.u32(cell.y) & 3) * 10 + placeOf(cell.x, 10)];
          shown = std.select(d.f32(0.2), 0.55, wanted.matter === Matter.field);
        }
      } else if (kept) {
        cap = d.vec3f(palette.$.plastics[home.plastic]);
        ink = std.select(palette.$.ink, palette.$.pale, lightnessOf(cap) < 0.6);
        worn = WORN.plastic + d.u32(home.plastic);
        if (home.legend >= 0) {
          legend = d.u32(home.legend);
          shown = 1;
        }
      } else {
        cap = d.vec3f(palette.$.plastics[0]);
      }

      const way = touching.here - touching.last;
      const along = std.saturate(std.dot(middle - touching.last, way) / (std.dot(way, way) + 1e-5));
      const away = std.distance(middle, touching.last + way * along);
      let push = d.f32(0);
      if (touching.state === 2) {
        const edge = (key.right - key.left) * 0.5 - 0.5;
        const reached = std.max(std.abs(middle.x - (touching.last + way * along).x) - edge, 0);
        const off = std.length(d.vec2f(reached, middle.y - (touching.last + way * along).y));
        if (off < FINGER.radius) {
          push = FINGER.travel * std.smoothstep(FINGER.radius, 0.35, off);
          if (open > 0.5 && key.typed <= 0) {
            const word = wanted.matter;
            // By its place in the row, so that a word reads from the left whichever way it is typed
            const letter = placeOf(cell.x + cell.y * 2, lengths.$[word] + 1);
            key.worn = WORN.typed + words.$[word * LONGEST + letter];
            key.typed = FINGER.stays;
            key.speed -= STROKES.cap;
            moved.add.typed(1);
          }
        }
        // The trench has steep walls, and throws up a rim
        const depth = std.smoothstep(FINGER.trench, FINGER.trench * 0.5, away) * open;
        key.dent = std.max(key.dent, depth);
        const rim = (away - FINGER.trench - 0.9) / 1.1;
        key.speed += std.exp(-rim * rim) * open * dt * 130;
      } else if (touching.state === 1) {
        push = 0.1 * std.smoothstep(FINGER.hover, 0.2, away) * open;
      }
      const held = board.$.source - middle;
      const onEnter = held.x > key.left && held.x < key.right && std.abs(held.y) < 0.5;
      if (onEnter) push = std.max(push, board.$.pressing * FINGER.travel);
      key.dent *= std.exp(-dt * 0.9);
      if (key.dent < 0.004) key.dent = 0;
      if (key.typed > 0) {
        key.typed -= dt;
        worn = d.u32(key.worn);
        cap = d.vec3f(palette.$.typed);
        ink = d.vec3f(palette.$.typedInk);
        shown = 0;
        if (worn !== WORN.typed + BLANK) {
          legend = worn - WORN.typed;
          shown = 1;
        }
        push = std.max(push, 0.16);
      }

      let swell = d.f32(0);
      let crest = d.f32(0);
      let lean = d.vec2f(0, SCULPT.$[std.clamp(spot.y, 0, ROWS - 1)].y * (1 - open));
      const waves = std.smoothstep(0.2, 1, open);
      for (let i = d.u32(0); i < 13; i++) {
        let from = d.vec2f();
        let age = d.f32(-1);
        let strength = d.f32(0);
        if (i === 12) {
          from = d.vec2f(touching.began);
          age = touching.age;
          strength = 0.62;
        } else {
          from = d.vec2f(board.$.ripples[i].at);
          age = board.$.ripples[i].age;
          strength = board.$.ripples[i].strength;
        }
        if (age < 0 || age > RINGS.fade) continue;
        const out = middle - from;
        const far = std.length(out);
        const behind = age * RINGS.speed - far;
        if (behind < 0 || behind > RINGS.length * 2) continue;
        const fade = (1 - age / RINGS.fade) * strength * waves;
        const phase = (behind / RINGS.length) * Math.PI;
        swell += std.sin(phase) * fade * 0.8;
        if (strength > 1) crest = std.max(crest, std.sin(phase) * fade);
        lean -= (out / std.max(far, 0.3)) * std.cos(phase) * fade * 0.16;
      }

      // A great wave breaks into foam, and so does what a finger leaves in the sea
      const wake = key.dent > 0.03 && key.dent < 0.42;
      if (wanted.matter === Matter.water && open > 0.5 && (crest > 0.42 || wake)) {
        if (key.typed <= 0) {
          worn = Matter.foam * 3 + 2;
          cap = d.vec3f(palette.$.ramps[worn]);
          shown = 0;
        }
      }

      // Enter comes back into the picture for the hand to press, and hides the keys it covers
      const entering = board.$.enter * std.smoothstep(0.3, 0.9, open);
      const covered =
        std.abs(held.y) < 0.5 && held.x < -ENTERED.left + 0.4 && -held.x < ENTERED.right + 0.4;
      const isEnter = home.plastic === 2 && covered;
      if (isEnter && entering > 0.01) {
        worn = WORN.plastic + 2;
        cap = d.vec3f(palette.$.plastics[2]);
        ink = d.vec3f(palette.$.pale);
        legend = d.u32(home.legend);
        shown = 1;
      }

      // Another cap or legend takes a keystroke
      if (legend !== key.legend) {
        key.before = key.legend;
        key.legend = legend;
        key.change = 0;
        if (wanted.most > LEAST * 2) key.speed -= STROKES.legend * open;
      }
      if (worn !== key.worn && open > 0.9) {
        key.speed -= STROKES.cap * 0.6;
        moved.add.strokes(1);
      }
      key.worn = worn;
      key.change = std.min(key.change + dt * 9, 1);
      const quick = std.max(1 - std.exp(-dt * 170), board.$.fresh);
      key.cap = std.mix(key.cap, cap, quick);
      key.ink = std.mix(key.ink, ink, quick);
      key.shown = std.mix(key.shown, shown, quick);
      key.bold = std.mix(key.bold, open, std.max(1 - std.exp(-dt * 9), board.$.fresh));

      let rest = d.f32(REST.hidden);
      if (kept) rest = REST.home + SCULPT.$[std.clamp(spot.y, 0, ROWS - 1)].x;
      const raised = REST.open + wanted.height * board.$.relief * (1 - key.dent * 0.8);
      rest = std.mix(rest, raised, open) - push + swell;
      if (isEnter) {
        rest = std.mix(rest, ENTERED.height - board.$.pressing * 1.1, entering);
      } else if (covered && entering > 0.5) {
        rest = REST.hidden;
      }

      // Neighbours that stand at other heights lean the cap towards the slope between them
      const left = heights.$[slotOf(cell - d.vec2i(1, 0))];
      const right = heights.$[slotOf(cell + d.vec2i(1, 0))];
      lean.x += std.clamp((right - left) * 0.045, -0.12, 0.12) * open;

      const steps = d.u32(std.clamp(std.ceil(dt / SPRING.step), 1, 6));
      const step = dt / d.f32(steps);
      for (let i = d.u32(0); i < steps; i++) {
        key.speed += ((rest - key.height) * SPRING.stiff - key.speed * SPRING.damp) * step;
        key.height += key.speed * step;
        key.turn += ((lean - key.tilt) * LEAN.stiff - key.turn * LEAN.damp) * step;
        key.tilt += key.turn * step;
      }
      key.height = std.max(key.height, std.min(rest, 0) - 0.05);
      if (board.$.fresh > 0) {
        key.height = rest;
        key.speed = 0;
        key.tilt = d.vec2f(lean);
        key.turn = d.vec2f();
        key.change = 1;
      }

      // A wide cap comes apart into keys one wide
      let from = d.f32(-0.5);
      let to = d.f32(0.5);
      if (kept) {
        const back = 1 - std.smoothstep(0.05, 0.6, open);
        from = std.mix(from, board.$.home.x + home.left - middle.x, back);
        to = std.mix(to, board.$.home.x + home.right - middle.x, back);
      }
      if (isEnter) {
        from = std.mix(from, held.x + ENTERED.left, entering);
        to = std.mix(to, held.x + ENTERED.right, entering);
      }
      key.left = from;
      key.right = to;

      keys.$[slot] = Key(key);
      // Where a wide cap covers this cell, that cap is what stands here
      const under =
        home.plastic < 0 && std.abs(inside.x - 7.5) < 7.5 && std.abs(inside.y - 2.5) < 2.5;
      heights.$[slot] = std.select(
        key.height,
        std.mix(d.f32(REST.home), key.height, std.saturate(open * 3)),
        under,
      );

      const at = d.vec3f(middle.x + (from + to) * 0.5, key.height + CAP * 0.5, middle.y);
      if (key.height > -CAP && cameras.sees(cameras.current.$, at, (to - from) * 0.5 + 0.8)) {
        const far = std.distance(cameras.current.$.position, at);
        seen.append(std.select(d.u32(0), 1, far > simpler), slot);
      }
    },
    { label: 'keys' },
  );

  return {
    /** The caps in view, those near the eye and those that a simpler mesh draws. */
    seen,
    moved,

    /** Plays a frame on every key, in the open pass. */
    step(pass: TgpuComputePass) {
      play.dispatch(pass);
      seen.finish(pass);
    },
  };
}

export type Keys = ReturnType<typeof createKeys>;
