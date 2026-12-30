// Who has the page: the story, or a reader who types, pours, tips it, dams it with a finger and
// tries its controls. Turns either into springs, drains, a lean and letters

import { clock, type Font } from '@typegpu/kit';
import { d } from 'typegpu';
import { LIMIT, LIP, within, type Layout, type Mode, type Point } from './layout.ts';
import type { Letters } from './letters.ts';
import type { Relief } from './relief.ts';
import { SLOPE } from './sheet.ts';
import { ANSWER, createStory, KEPT, TIPS } from './story.ts';
import { RIDGE, SPOTS, type Weather } from './water.ts';

type Spot = d.InferInput<typeof Weather>['spots'][number];

/** How far water must stand over a dry spot to wet it, at a tension of 1. */
const TENSION = 0.02;
/** How far the field's water stands over its rim as the story opens. */
const BRIM = 0.0112;
/** Seconds without a touch until the story goes on. */
const PATIENCE = 9;
/** Water a letter brings, and one past the limit. */
const DROP = 0.0001;
const SURGE = 0.001;
/** Water a second under a finger. */
const POUR = 0.003;
/** Most water the lid keeps in, over a brimming field. */
const SHUT = 0.011;
/** Seconds between letters while a finger holds the field. */
const PACE = 0.17;
/** Seconds a finger rests before it dams, and how far it may drift till then. */
const REST = 0.28;
const DRIFT = 0.015;
/** Most the page tips by a finger. */
const STEEPEST = 0.34;

export type Sound = 'key' | 'plop' | 'spill' | 'click' | 'glass' | 'whoosh';

/** A tilt within what the page can take. */
const most = (value: number) => Math.min(Math.max(value, -STEEPEST), 0.6);

export function createDirector(parts: {
  font: Font;
  letters: Letters;
  relief: Relief;
  hear(sound: Sound): void;
}) {
  const { font, letters, relief, hear } = parts;
  let layout!: Layout;
  let typed = '';
  let mode: Mode = 'visible';
  let drained = false;
  let filling = 0;
  /** Water on its way into the field, in cubic units. */
  let surge = 0;
  let alone = PATIENCE;
  /** Seconds until letters past the limit let go. */
  let loosens = Infinity;
  let sending = 0;
  /** Water shut in under the lid since it closed. */
  let shut = 0;
  let gateAt = 0;
  /** Whether the answer is the story's, which a reader's first key replaces. */
  let told = true;
  let flow = 0;
  const landing: { at: Point; wait: number }[] = [];
  const floats = { held: 1, shrink: 0, pinned: 1 };
  let close = 0;
  const lean: [number, number] = [0, SLOPE];
  const tips = [0, 1].map(() => clock.spring({ stiffness: 30, damping: 9 }));
  const lid = clock.spring({ stiffness: 90, damping: 15 });
  const bulge = clock.spring({ stiffness: 120, damping: 9 });
  const opening = clock.spring({ stiffness: 160, damping: 20 });

  let finger:
    | {
        does: 'pour' | 'gate' | 'tip' | 'dam' | 'press';
        at: Point;
        from: Point;
        last: Point;
        start: Point;
        lean: Point;
        since: number;
      }
    | undefined;

  /** How far the rim has risen as a lock. */
  const lock = clock.spring({ stiffness: 140, damping: 24 });

  const label = () =>
    relief.lay(layout, {
      mode,
      count: `${typed.length}/${LIMIT}`,
      over: typed.length > LIMIT,
      open: Math.round(opening.value * 8) / 8,
      lock: Math.round(lock.value * 10) / 10,
      gateAt,
    });

  /** The pen after a text, in em. */
  const penAfter = (text: string) => {
    let pen = 0;
    for (let i = 0; i < text.length; i++) {
      const glyph = font.glyphOf(text.codePointAt(i)!);
      pen += font.advance(glyph) - 0.012;
      if (i > 0) pen += font.kerning(font.glyphOf(text.codePointAt(i - 1)!), glyph);
    }
    return pen;
  };

  /** Height of the field's water at `y`, when it stands `over` the foot of its rim. */
  const levelAt = (y: number, over: number) => {
    const { at, half } = layout.field;
    return LIP + over - SLOPE * (at[1] + half[1] - y);
  };

  /** Types a character, or one that is `set` there already. One without room falls `beside`. */
  const type = (character: string, how?: 'set' | 'pinned', beside?: Point) => {
    const { field } = layout;
    const { em } = field;
    const set = how === 'set';
    const glyph = font.glyphOf(character.codePointAt(0)!);
    const plane = font.data.glyphs[character]?.plane;
    const room = field.half[0] * 2 - 0.09;
    const pen = penAfter(typed) * em;
    const fits = pen < room - em * 0.35;
    typed += character;
    if (typed.length > LIMIT) {
      surge += SURGE;
      if (loosens === Infinity) loosens = 1;
    }
    if (!set) hear('key');
    if (!plane || !font.inked(glyph)) return;
    // The atlas leaves a tenth of an em free around each glyph
    const middle: Point = [(plane[0] + plane[2]) / 2, (plane[1] + plane[3]) / 2];
    const size = fits ? em : em * 0.62;
    const half: Point = [
      ((plane[2] - plane[0]) / 2 - 0.1) * size,
      ((plane[3] - plane[1]) / 2 - 0.1) * size,
    ];
    let at: Point = [
      field.at[0] - field.half[0] + 0.05 + pen + middle[0] * em,
      field.at[1] + em * 0.3 - middle[1] * em,
    ];
    if (!fits) {
      const [x, y] = beside ?? [layout.dips[0]!.x, field.at[1] + field.half[1] * 0.4];
      const turn = typed.length * 2.4;
      at = [x + Math.cos(turn) * 0.07, y + Math.sin(turn) * 0.03];
    }
    let held: 'pinned' | 'free' | undefined;
    if (how && typed.length <= KEPT) held = 'pinned';
    if (!fits) held = 'free';
    letters.add({
      glyph,
      at,
      em: size,
      half,
      middle,
      z: set ? levelAt(at[1], BRIM) : 0.055,
      set,
      held,
    });
    if (!set) landing.push({ at, wait: 0.3 });
  };

  const empty = () => {
    typed = '';
    loosens = Infinity;
    floats.held = 1;
    floats.shrink = 0;
    floats.pinned = 1;
    drained = false;
    label();
  };
  const choose = (to: Mode) => {
    if (to === mode) return;
    if (mode === 'hidden' && shut > 0) hear('spill');
    mode = to;
    shut = 0;
    hear(to === 'hidden' ? 'glass' : 'click');
    label();
  };

  const story = createStory({
    type(character) {
      type(character, typed.length < KEPT ? 'pinned' : undefined);
      label();
      // The story's flood comes from its own swell
      surge = 0;
      loosens = Infinity;
    },
    loosen() {
      floats.held = 0;
      hear('spill');
    },
    sweep: () => (floats.shrink = 1),
    empty,
    mode(to) {
      floats.pinned = 0;
      choose(to);
    },
  });

  /** Gives the page to the reader. */
  const interrupt = () => {
    alone = 0;
    floats.pinned = 0;
    if (floats.shrink) empty();
  };

  const write = (character: string) => {
    interrupt();
    if (told) {
      letters.clear();
      empty();
      told = false;
    }
    type(character);
    label();
  };

  return {
    letters: floats,
    write,
    /** Seconds since the last touch. */
    get alone() {
      return alone;
    },
    /** How much water is on the move, from 0 to 1, for the ear. */
    get flow() {
      return flow;
    },
    get lid() {
      return { closed: lid.value, bulge: bulge.value };
    },
    erase() {
      interrupt();
      if (!typed) return;
      const last = typed.at(-1)!;
      if (typed.length > LIMIT) surge -= SURGE;
      typed = typed.slice(0, -1);
      if (typed.length <= LIMIT) loosens = Infinity;
      told = false;
      if (font.inked(font.glyphOf(last.codePointAt(0)!))) letters.removeLast();
      label();
    },
    restart(to: Layout) {
      layout = to;
      letters.clear();
      told = true;
      gateAt = to.field.at[0] + to.field.half[0] * 0.45;
      typed = '';
      surge = 0;
      filling = BRIM;
      mode = 'visible';
      floats.held = 1;
      floats.shrink = 0;
      floats.pinned = 1;
      loosens = Infinity;
      story.from(0);
      alone = PATIENCE;
      close = 0;
      for (const letter of ANSWER) type(letter, 'set');
      label();
    },

    /** Moves a finger to page point `at`, which is `screen` on the surface. */
    drag(at: Point, screen: Point, start: boolean) {
      interrupt();
      if (start) {
        const { field, segments, check, send } = layout;
        let does: NonNullable<typeof finger>['does'] = 'tip';
        const foot = field.at[1] + field.half[1];
        const chosen = Object.entries(segments).find(([, rect]) => within(rect, at, 0.008));
        if (
          mode === 'scroll' &&
          Math.abs(at[1] - foot) < 0.045 &&
          Math.abs(at[0] - gateAt) < 0.12
        ) {
          does = 'gate';
        } else if (within(field, at)) {
          does = 'pour';
        } else if (chosen) {
          does = 'press';
          choose(chosen[0] as Mode);
        } else if (within(check, at, 0.02)) {
          does = 'press';
          drained = !drained;
          hear(drained ? 'spill' : 'click');
        } else if (within(send, at, 0.01)) {
          does = 'press';
          sending = 1.6;
          choose('visible');
          hear('whoosh');
        }
        const from: Point = [tips[0]!.value, tips[1]!.value];
        finger = { does, at, from: at, last: at, start: screen, lean: from, since: 0 };
        return;
      }
      if (!finger) return;
      finger.at = at;
      if (finger.does === 'gate') {
        const { field } = layout;
        const reach = field.half[0] - 0.09;
        gateAt = Math.min(Math.max(at[0], field.at[0] - reach), field.at[0] + reach);
        label();
      }
      if (finger.does === 'tip') {
        finger.lean = [(screen[0] - finger.start[0]) * 1.1, (screen[1] - finger.start[1]) * 1.1];
      }
    },
    release() {
      finger = undefined;
    },

    /** Moves `dt` seconds on and says what the water, the page and its lean do. */
    update(dt: number, values: { tension: number; story: boolean }) {
      const spots: Spot[] = [];
      const { field, check, plug } = layout;
      const spring = (at: Point, radius: number, volume: number, push = 0) =>
        spots.push({
          at: d.vec2f(...at),
          radius,
          rate: volume / (Math.PI * radius * radius),
          push,
        });
      let swell = 0;
      let dry = 0.0014;
      const wants: [number, number] = [0, 0];
      let near = 0;
      let grip = 1;
      let hang = 0;

      if (finger) alone = 0;
      else alone += dt;
      if (values.story && alone >= PATIENCE) {
        // A page someone played with is tipped empty first
        if (alone - dt < PATIENCE && story.time < TIPS) story.from(TIPS - 0.01);
        told = true;
        const now = story.update(dt);
        grip = now.grip;
        hang = now.hang;
        // A small field takes less to stand as high
        const share = (field.half[0] * field.half[1]) / 0.091;
        swell = now.swell * (now.near > 0 ? share : Math.sqrt(share));
        wants[1] = now.tip;
        dry = now.dry;
        near = now.near;
      } else if (dt > 0) {
        loosens -= dt;
        if (loosens < 0) floats.held = 0;
        const flows = surge * Math.min(dt * 1.6, 1);
        surge -= flows;
        swell = flows / dt;
        if (Math.abs(surge) < 1e-6) surge = 0;
      }

      // Under the lid there is room for only so much
      const full = mode === 'hidden' && shut >= SHUT;
      if (full) swell = 0;
      let stroke: readonly [Point, Point] | undefined;
      if (finger) {
        const before = finger.since;
        finger.since += dt;
        const drift = Math.hypot(finger.at[0] - finger.from[0], finger.at[1] - finger.from[1]);
        if (finger.does === 'tip' && before < REST && finger.since >= REST && drift < DRIFT) {
          finger.does = 'dam';
          hear('click');
        }
        if (finger.does === 'tip') {
          wants[0] = finger.lean[0];
          wants[1] = finger.lean[1];
        }
        if (finger.does === 'dam') stroke = [finger.last, finger.at];
        if (finger.does === 'pour' && dt > 0) {
          if (Math.floor(finger.since / PACE) > Math.floor(before / PACE)) {
            type(`${ANSWER} `[typed.length % (ANSWER.length + 1)]!, undefined, finger.at);
            label();
          }
          spring(finger.at, 0.05, full ? 0 : POUR, -0.0004);
        }
        if (dt > 0) finger.last = finger.at;
      }
      if (sending > 0) {
        sending -= dt;
        wants[1] = 0.6;
        dry = 0.012;
        if (sending <= 0) {
          letters.clear();
          landing.length = 0;
          surge = 0;
          empty();
        }
      }

      for (const drop of landing) {
        drop.wait -= dt;
        if (drop.wait <= 0 && dt > 0) {
          spring(drop.at, 0.055, DROP / dt, -0.0009);
          hear('plop');
        }
      }
      while (landing[0] && landing[0].wait <= 0) landing.shift();
      // Ticking the box pulls the plug: the field empties there, and pools into the box
      const was = opening.value;
      opening.step(drained ? 1 : 0, dt);
      const stood = lock.value;
      lock.step(mode === 'scroll' ? 1 : 0, dt);
      if (
        Math.round(was * 8) !== Math.round(opening.value * 8) ||
        Math.round(stood * 10) !== Math.round(lock.value * 10)
      ) {
        label();
      }
      if (drained) {
        spring(plug, 0.03, -0.02);
        spring(check.at, 0.03, -0.004);
      }
      if (mode === 'hidden') {
        shut = Math.min(shut + (swell + (finger?.does === 'pour' ? POUR : 0)) * dt, SHUT);
      }
      lid.step(mode === 'hidden' ? 1 : 0, dt);
      bulge.step(mode === 'hidden' ? shut * 6 : 0, dt);
      while (spots.length < SPOTS) spots.push({ at: d.vec2f(-9), radius: 0.1, rate: 0, push: 0 });

      lean[0] = tips[0]!.step(most(wants[0]), dt);
      lean[1] = SLOPE + tips[1]!.step(most(wants[1]), dt);
      const moves =
        (mode === 'hidden' ? 0.1 : 1) * swell * 160 +
        (finger?.does === 'pour' ? 0.5 : 0) +
        Math.hypot(tips[0]!.velocity, tips[1]!.velocity) * 0.3 +
        (drained ? 0.35 : 0);
      flow += (Math.min(moves, 1) - flow) * clock.ease(dt, 2.5);
      const fill = dt > 0 && filling > 0 ? LIP + filling : -1;
      if (dt > 0) filling = 0;

      close += (near - close) * clock.ease(dt, near > close ? 5 : 2.4);

      return {
        lean,
        close,
        weather: {
          spots: spots.slice(0, SPOTS),
          strokeFrom: d.vec2f(...(stroke?.[0] ?? ([-9, -9] as const))),
          strokeTo: d.vec2f(...(stroke?.[1] ?? ([-9, -9] as const))),
          ridge: stroke ? RIDGE : 0,
          width: 0.03,
          tension: TENSION * values.tension,
          grip,
          hang,
          field: d.vec4f(...field.at, ...field.half),
          wall: mode === 'hidden' || lid.value > 0.4 ? 0.09 : 0,
          dry,
          whirl: d.vec3f(...plug, drained ? 26 : 0),
          span: dt,
          fill,
          swell: swell / (field.half[0] * field.half[1] * 4),
        },
      };
    },
  };
}

export type Director = ReturnType<typeof createDirector>;
