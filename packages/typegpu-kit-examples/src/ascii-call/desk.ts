// What the call app draws over its people: name tags with a mic, the title, captions and buttons

import type { Font, Scope } from '@typegpu/kit';
import { d, type TgpuUniform } from 'typegpu';
import type { Call } from './call.ts';
import { BO, CAST, OLIVE, PAGE, YOU, type Rgb } from './cast.ts';
import type { Layout, Rect } from './layout.ts';
import type { Page } from './page.ts';
import {
  createPlates,
  GRID,
  LEAVE,
  MIC,
  MUTED,
  Plate,
  PLATES,
  SCREEN,
  type PlateInput,
} from './plates.ts';
import { createSigns } from './signs.ts';

export type Action = 'mute' | 'share' | 'grid' | 'leave';
const ACTIONS: readonly Action[] = ['mute', 'share', 'grid', 'leave'];
/** A button's radius and the way from one to the next, in points. */
const BUTTON = 24;
const PITCH = 60;
/** The largest a caption is set, in points per em, and about how wide a capital is in em. */
const CAPTION = 40;
const CAPITAL = 0.66;

/** Seconds a mic that was switched shows large. */
const SWITCHED = 0.9;

const DIM: Rgb = [0.17, 0.165, 0.21];

const inside = (r: Rect, x: number, y: number) =>
  x > r.x && x < r.x + r.w && y > r.y && y < r.y + r.h;

const plate = (
  rect: readonly [number, number, number, number],
  color: Rgb,
  mark: Rgb,
  icon: number,
  size: number,
  leans = false,
): PlateInput => ({
  rect: d.vec4f(...rect),
  color: d.vec4f(...color, 1),
  mark: d.vec4f(...mark, 1),
  lift: 0,
  leans: leans ? 1 : 0,
  icon,
  size,
});

/** The colour of a muted mic, dark where red would be lost on a red tile. */
const alarmOn = (who: number) => (CAST[who]!.paper[0] < 0.9 ? PAGE.alarm : PAGE.back);

/** A tag's words, with whatever else there is to know of a member. */
const tagOf = (call: Call, who: number) => {
  const { name, status } = CAST[who]!;
  const { muted, act } = call.people[who]!;
  // Bo talks on mute, and Olive's hands come down
  const told = who === BO ? muted : who === OLIVE ? act > 0.5 : status !== '';
  return told ? `${name}, ${status}` : name;
};

/** The words under the call: what the last to speak has said so far. */
const caption = (call: Call) => {
  if (call.left >= 0) return 'YOU LEFT. NOBODY NOTICED.';
  const person = call.people[call.speaker];
  if (!person) return '';
  if (person.muted) {
    const name = CAST[call.speaker]!.name.toUpperCase();
    return `${name} ${call.speaker === YOU ? 'ARE' : 'IS'} ON MUTE`;
  }
  return person.words.slice(0, person.said).join(' ');
};

export function createDesk(root: Scope, font: Font, page: TgpuUniform<typeof Page>) {
  const plates = root.createUniform(d.arrayOf(Plate, PLATES));
  const signs = createSigns(root, font, page);
  let count = 0;
  /** Each button's middle on the screen, and each mic's box on the page, in pixels. */
  let buttons: { x: number; y: number; r: number }[] = [];
  let mics: Rect[] = [];
  /** Whose mic shows large, and where on the page. */
  let badge = { who: -1, x: 0, y: 0, r: 0 };

  return {
    drawings: [createPlates({ plates, page, count: () => count }), ...signs.drawings],

    /** The button at a pixel of the screen, if any. */
    buttonAt(x: number, y: number): Action | undefined {
      return ACTIONS[buttons.findIndex((b) => Math.hypot(x - b.x, y - b.y) < b.r * 1.15)];
    },
    /** The member whose mic is at a pixel of the page, or -1. */
    micAt: (x: number, y: number) =>
      Math.hypot(x - badge.x, y - badge.y) < badge.r * 1.1
        ? badge.who
        : mics.findIndex((m) => inside(m, x, y)),

    lay(call: Call, layout: Layout, rects: readonly Rect[], width: number, height: number) {
      const { unit, wide } = layout;
      const list: PlateInput[] = [];
      mics = CAST.map((member, who) => {
        const rect = rects[who]!;
        const em = unit * (rect.h > 300 * unit ? 17 : 13);
        const high = em * 0.95;
        const x = rect.x + 10 * unit;
        const y = rect.y + rect.h - 10 * unit - high;
        const { muted } = call.people[who]!;
        // A tile that grows over this one hides its tag
        const hidden = rects.some(
          (r, i) => i !== who && r.w * r.h > rect.w * rect.h && inside(r, x + high, y),
        );
        if (hidden) {
          signs.tag(who, '', [x, y, 0], em, PAGE.type);
          return { x: 0, y: 0, w: 0, h: 0 };
        }
        const words = signs.tag(
          who,
          rect.w > 200 * unit ? tagOf(call, who) : member.name,
          [x + high * 2.1, y + em * 0.35, 1],
          em,
          PAGE.type,
        );
        const half = (words + high * 3) / 2;
        const color = muted ? alarmOn(who) : PAGE.back;
        list.push(
          plate(
            [x + half, y, half, high],
            color,
            muted && color === PAGE.back ? PAGE.alarm : PAGE.type,
            muted ? MUTED : MIC,
            high * 0.52,
            true,
          ),
        );
        return { x: x - 6 * unit, y: y - high * 1.4, w: half * 2 + 12 * unit, h: high * 2.8 };
      });

      const { mic } = call;
      const over = rects[mic.who];
      badge = { who: -1, x: 0, y: 0, r: 0 };
      if (over && (mic.stuck || mic.since < SWITCHED)) {
        const off = call.people[mic.who]!.muted;
        const r = Math.min(over.w, over.h) * 0.1 * (1 + 0.5 * Math.exp(-mic.since * 9));
        const shake = mic.stuck ? Math.sin(mic.since * 55) * r * 0.16 : 0;
        const [x, y] = [over.x + over.w * 0.86 + shake, over.y + over.h * 0.18];
        badge = { who: mic.who, x, y, r };
        const color = off ? alarmOn(mic.who) : PAGE.live;
        const face = plate(
          [x, y, r, r],
          color,
          off ? (color === PAGE.back ? PAGE.alarm : PAGE.type) : PAGE.back,
          off ? MUTED : MIC,
          r * 0.5,
          true,
        );
        const shown = mic.stuck ? 1 : Math.min((SWITCHED - mic.since) * 6, 1);
        list.push({ ...face, color: d.vec4f(...color, shown) });
      }

      const bare = layout.foot < 40 * unit;
      const margin = 16 * unit;
      const base = layout.top * 0.64;
      signs.over(0, bare ? '' : 'Quarterly migration', [margin, base, 0], 21 * unit, PAGE.type);
      const seconds = Math.floor(call.time) + 41 * 60;
      const clocked = `${Math.floor(seconds / 60)} min`;
      signs.over(1, bare ? '' : clocked, [width - margin, base, 0], 21 * unit, PAGE.soft, 'right');

      const row = ACTIONS.length * PITCH * unit;
      const words = caption(call);
      const room = wide ? width - margin * 3 - row : width - margin * 2;
      const em = Math.min(CAPTION * unit, room / (words.length * CAPITAL));
      const line = wide ? height - layout.foot / 2 + em * 0.36 : height - layout.foot + em * 1.2;
      const quiet = call.people[call.speaker]?.muted || call.left >= 0;
      signs.over(2, bare ? '' : words, [margin, line, 0], em, quiet ? PAGE.soft : PAGE.type);

      const [r, step] = [BUTTON * unit, PITCH * unit];
      const start = wide ? width - margin - row + step / 2 : (width - row) / 2 + step / 2;
      const y = wide ? height - layout.foot / 2 : height - 36 * unit;
      buttons = bare ? [] : ACTIONS.map((_, i) => ({ x: start + i * step, y, r }));
      buttons.forEach(({ x }, i) => {
        const { muted } = call.people[YOU]!;
        const icon = [muted ? MUTED : MIC, SCREEN, GRID, LEAVE][i]!;
        const lit = [muted, call.shared, call.hero < 0, true][i]!;
        const color = lit ? (i === 1 || i === 2 ? PAGE.type : PAGE.alarm) : DIM;
        const mark = lit && (i === 1 || i === 2) ? PAGE.back : PAGE.type;
        list.push(plate([x, y, r, r], color, mark, icon, r * 0.44));
      });

      count = list.length;
      const none = plate([0, 0, 0, 0], PAGE.back, PAGE.back, 0, 1);
      while (list.length < PLATES) list.push(none);
      plates.write(list);
    },
  };
}
