// What happens on the page: who types, where water comes from and which way the page leans

import { clock, type Font } from '@typegpu/kit';
import { d } from 'typegpu';
import { LIMIT, LIP, type Layout, type Mode, type Point } from './layout.ts';
import type { Letters } from './letters.ts';
import type { Relief } from './relief.ts';
import { SLOPE } from './sheet.ts';
import { SPOTS, type Weather } from './water.ts';

type Spot = d.InferInput<typeof Weather>['spots'][number];

const ANSWER = "i'm fine";
/** How far water must stand over a dry spot to wet it, at a tension of 1. */
const TENSION = 0.017;
/** How far the field's water stands over its rim as the story opens. */
const BRIM = 0.01;

export function createDirector(parts: { font: Font; letters: Letters; relief: Relief }) {
  const { font, letters, relief } = parts;
  let layout!: Layout;
  let typed = '';
  const mode: Mode = 'visible';
  /** Letters still falling: water that comes when they land. */
  const landing: { at: Point; wait: number; volume: number }[] = [];

  const dry = (): Spot => ({ at: d.vec2f(-1), radius: 0.1, rate: 0, push: 0 });

  const label = () =>
    relief.lay(layout, {
      mode,
      count: `${typed.length}/${LIMIT}`,
      over: typed.length > LIMIT,
      open: 0,
    });

  /** The pen's x after `text`, from the field's left. */
  const penAfter = (text: string) => {
    let pen = 0;
    for (let i = 0; i < text.length; i++) {
      const glyph = font.glyphOf(text.codePointAt(i)!);
      pen += font.advance(glyph) - 0.012;
      if (i > 0) pen += font.kerning(font.glyphOf(text.codePointAt(i - 1)!), glyph);
    }
    return pen;
  };

  const type = (character: string, set = false) => {
    const { field } = layout;
    const { em } = field;
    const left = field.at[0] - field.half[0] + 0.05;
    const pen = penAfter(typed) * em;
    typed += character;
    const glyph = font.glyphOf(character.codePointAt(0)!);
    const plane = font.data.glyphs[character]?.plane;
    if (!plane || !font.inked(glyph)) return;
    // The atlas pads each glyph by a tenth of an em
    const pad = 0.1;
    const middle: Point = [(plane[0] + plane[2]) / 2, (plane[1] + plane[3]) / 2];
    const half: Point = [
      ((plane[2] - plane[0]) / 2 - pad) * em,
      ((plane[3] - plane[1]) / 2 - pad) * em,
    ];
    const baseline = field.at[1] + em * 0.29;
    const at: Point = [left + pen + middle[0] * em, baseline - middle[1] * em];
    letters.add({ glyph, at, em, half, middle, z: set ? levelAt(at[1], BRIM) : 0.16, set });
    if (!set) landing.push({ at, wait: 0.3, volume: 0.0011 });
  };

  /** The story's place, in seconds, and what it has done. */
  let story = 0;
  let filling = 0;
  let told = 0;
  const lean = [0, SLOPE] as [number, number];
  const tip = clock.spring({ value: 0, stiffness: 26, damping: 9 });
  const state = { held: 1, shrink: 0 };

  const begin = () => {
    story = 0;
    told = 0;
    typed = '';
    state.held = 1;
    state.shrink = 0;
  };

  /** Level of the field's water over the page at `y`, when it stands `over` its rim's foot. */
  const levelAt = (y: number, over: number) => {
    const { at, half } = layout.field;
    return LIP + over - SLOPE * (at[1] + half[1] - y);
  };

  return {
    letters: state,
    restart(to: Layout) {
      layout = to;
      begin();
      filling = BRIM;
      for (const letter of ANSWER) type(letter, true);
      label();
    },
    drag(_at: Point, _screen: Point, _start: boolean) {},
    release() {},

    update(dt: number, values: { tension: number; story: boolean }) {
      const spots: Spot[] = [];
      const { field } = layout;
      story += dt;
      const beat = (at: number, act: () => void) => {
        if (story < at || told >= at) return;
        told = at;
        act();
      };
      let pour = 0;
      let dryness = 0.0004;
      let slope = 0;
      beat(0.55, () => {
        type('.');
        label();
      });
      if (story > 0.9 && story < 6) pour = 0.0016;
      beat(1.5, () => (state.held = 0));
      if (story > 10 && story < 12.4) slope = 0.55;
      if (story > 11 && story < 14) dryness = 0.02;
      beat(11.8, () => (state.shrink = 1));
      beat(12.8, () => {
        begin();
        story = 13;
        told = 13;
        label();
      });
      for (let i = 0; i < ANSWER.length; i++) {
        beat(14.2 + i * 0.16, () => {
          type(ANSWER[i]!);
          label();
        });
      }
      if (story > 16.4) {
        story = 0;
        told = 0;
      }

      for (const drop of landing) {
        drop.wait -= dt;
        if (drop.wait <= 0 && dt > 0) {
          const radius = 0.035;
          const rate = drop.volume / (Math.PI * radius * radius) / dt;
          spots.push({ at: d.vec2f(...drop.at), radius, rate, push: -0.003 });
        }
      }
      while (landing[0] && landing[0].wait <= 0) landing.shift();
      if (pour > 0) {
        const radius = 0.1;
        spots.push({
          at: d.vec2f(field.at[0] + field.half[0] * 0.55, field.at[1]),
          radius,
          rate: pour / (Math.PI * radius * radius),
          push: 0,
        });
      }
      while (spots.length < SPOTS) spots.push(dry());
      lean[1] = SLOPE + tip.step(slope, dt);
      const fill = dt > 0 && filling > 0 ? LIP + filling : -1;
      if (dt > 0) filling = 0;

      return {
        lean,
        weather: {
          spots: spots.slice(0, SPOTS),
          strokeFrom: d.vec2f(-1),
          strokeTo: d.vec2f(-1),
          ridge: 0,
          width: 0.03,
          tension: TENSION * values.tension,
          field: d.vec4f(...field.at, ...field.half),
          wall: 0,
          gate: 0,
          gateAt: field.at[0],
          dry: dryness,
          whirl: d.vec3f(-1, -1, 0),
          span: dt,
          fill,
        },
      };
    },
  };
}

export type Director = ReturnType<typeof createDirector>;
