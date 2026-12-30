import { text, type Font } from '@typegpu/kit';
import { linearToSrgb } from '@typegpu/color';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { PAD, ROWS, STRIPS, type Box, type Layout } from './layout.ts';
import { GREEN, hexOf, INKS, type Mix } from './mix.ts';
import type { Sheet } from './sheet.ts';
import type { Air } from './story.ts';

const DEGREE = Math.PI / 180;
/** Degrees the sun sinks in a minute near the horizon, 40° from the equator. */
const SINKS = 0.19;
/** Minutes past midnight of this sunset and sunrise. */
const SETS = 21 * 60 + 4;
const RISES = 5 * 60 + 12;

/** Between the title's lines, in em: enough for the p to clear the i. */
const LEADING = 1.02;

/** The ink each label takes from `Mixed.inks`, and how strong it is. */
const LABELS = {
  hex: [0, 1],
  hour: [0, 0.94],
  made: [0, 0.72],
  dust: [0, 0.94],
  ozone: [0, 0.94],
  altitude: [0, 0.94],
  dustValue: [0, 0.72],
  ozoneValue: [0, 0.72],
  altitudeValue: [0, 0.72],
  open: [1, 1],
  air: [1, 1],
  place: [2, 1],
  date: [2, 1],
  who: [0, 0.72],
  wish: [0, 1],
  face: [3, 1],
  you: [0, 0.72],
  reply: [0, 1],
  yourFace: [3, 1],
} as const;
type Label = keyof typeof LABELS;
const NAMES = Object.keys(LABELS) as Label[];
const OPEN = NAMES.indexOf('open');
/** Em from the label's anchor. */
const BURR = d.vec2f(1.676, -0.5);
const NOTE = NAMES.indexOf('who');
const ANSWER = NAMES.indexOf('you');
const INK_OF = NAMES.map((name) => d.vec2f(LABELS[name][0], LABELS[name][1]));

/** The answer to what the green is: its code, and when the sky has it. */
const ONLY = `${hexOf(GREEN)}, only at 21:04`;

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;

/** When the sky looks like this, `under` radians after its sun has set or before it rises. */
function hourOf(under: number, morning: boolean) {
  const past = Math.round(under / DEGREE / SINKS) * (morning ? -1 : 1);
  const event = morning ? 'sunrise' : 'sunset';
  const clock = (morning ? RISES : SETS) + past;
  const time = `${String(Math.floor(clock / 60)).padStart(2, '0')}:${String(Math.round(clock) % 60).padStart(2, '0')}`;
  if (past === 0) return { name: `The moment of ${event}`, time };
  const side = past > 0 ? 'after' : 'before';
  const away = Math.abs(past);
  const long = away < 60 ? plural(away, 'minute') : plural(Math.round(away / 60), 'hour');
  return { name: `${long} ${side} ${event}`, time };
}

/** What the air is made of, in words. */
function madeOf({ dust, ozone, altitude }: Air) {
  const parts = [
    dust < 0.3
      ? 'air washed by rain'
      : dust < 1.7
        ? 'clean air off the sea'
        : dust < 3.6
          ? 'haze off the land'
          : dust < 7
            ? 'dust from the south'
            : 'a dust storm passing',
  ];
  if (ozone < 5) parts.push('no ozone');
  else if (ozone < 150) parts.push('thin ozone');
  if (ozone > 650) parts.push('deep ozone');
  if (altitude >= 0.5) parts.push(`${Math.round(altitude)} km up`);
  return parts.join(', ');
}

/** The sheet's text, in inks the mix chose to read on their ground. */
export function createWords(
  root: TgpuRoot,
  font: Font,
  mix: Mix,
  sheet: TgpuUniform<typeof Sheet>,
) {
  const mixed = mix.mixed;
  const inks = tgpu.const(d.arrayOf(d.vec2f, NAMES.length), INK_OF);

  const set = text.create(root, font, {
    capacity: NAMES.length,
    length: 48,
    label: 'air picker words',
    place: (position, offset) => {
      'use gpu';
      const at = (position.xy + d.vec2f(offset.x, -offset.y) - sheet.$.origin) / sheet.$.size;
      return d.vec4f(at * d.vec2f(2, -2) + d.vec2f(-1, 1), 0, 1);
    },
    shade: (fragment) => {
      'use gpu';
      // The plain distance holds the sharp one near it, which has specks at the title's size
      const slack = std.max(0.5, fragment.reach * 0.06);
      let edge = std.clamp(fragment.distance, fragment.round - slack, fragment.round + slack);
      // The atlas has a burr under the bar of the title's e
      const at = fragment.local;
      if (
        fragment.label === OPEN &&
        std.abs(at.x - BURR.x) < 0.045 &&
        std.abs(at.y - BURR.y) < 0.03
      ) {
        edge = std.min(edge, (at.y - BURR.y) * fragment.reach * 10);
      }
      const ink = inks.$[fragment.label];
      const row = d.u32(ink.x);
      let color = d.vec3f(mixed.$.panel);
      let strong = d.f32(1);
      if (row < INKS) {
        color = d.vec3f(mixed.$.inks[row].xyz);
        // A quiet label is quiet only where contrast is to spare
        strong = std.mix(1, ink.y, mixed.$.inks[row].w);
      }
      if (fragment.label >= ANSWER) {
        strong *= sheet.$.answered;
      } else if (fragment.label >= NOTE) {
        strong *= sheet.$.noted;
      }
      const alpha = std.saturate(edge + 0.5) * strong * fragment.color.w;
      return d.vec4f(linearToSrgb(color) * alpha, alpha);
    },
  });

  const written = new Map<Label, string>();
  type Style = Parameters<typeof set.write>[2];
  const write = (name: Label, words: string, x: number, y: number, style: Style) => {
    const key = `${words}|${x}|${y}|${style.em}`;
    if (written.get(name) === key) return;
    written.set(name, key);
    const label = NAMES.indexOf(name);
    set.write(label, words, style);
    set.labels.patch({ [label]: { position: d.vec3f(x, y, 0), color: d.vec4f(1) } });
  };

  const metrics = text.typesetter(8);
  return {
    drawing: set.drawing,

    /** Where the full stop goes in a layout: after the title's second line. */
    stopOf({ poster, title, upright }: Layout) {
      metrics.set(font, 'Air', { em: title, tracking: -0.035 });
      const inset = upright ? 32 : 18;
      const r = title * 0.122;
      const capital = font.data.capHeight * title;
      return {
        r,
        at: [
          poster[0] + inset + metrics.width + r * 1.75,
          poster[1] + inset + title * LEADING + capital - r,
        ] as const,
      };
    },

    update(now: {
      layout: Layout;
      note: Box;
      answer: Box;
      hex: string;
      morning: boolean;
      under: number;
      green: boolean;
      caught: boolean;
      air: Air;
    }) {
      const { panel, field, poster, title, upright } = now.layout;
      const [x, y] = [panel[0], panel[1] + field];
      const from = x + PAD + 60;
      const left = { align: 'left', baseline: 'middle' } as const;
      const hour = hourOf(now.under, now.morning);
      const named = now.green ? `The green flash, ${hour.time}` : hour.name;
      write('hex', now.hex, from, y + 30, { ...left, em: 25, tracking: -0.01 });
      write('hour', named, from, y + 53, { ...left, em: 13 });
      write('made', madeOf(now.air), from, y + 69, { ...left, em: 13 });

      const strips: readonly (readonly [Label, Label, string, string])[] = [
        ['dust', 'dustValue', 'Dust', `${Math.round(now.air.dust * 100)} %`],
        ['ozone', 'ozoneValue', 'Ozone', `${Math.round(now.air.ozone)} DU`],
        ['altitude', 'altitudeValue', 'Altitude', `${now.air.altitude.toFixed(1)} km`],
      ];
      for (let i = 0; i < STRIPS; i++) {
        const [name, value, called, shown] = strips[i]!;
        const row = y + ROWS.strips + i * ROWS.apart;
        write(name, called, x + PAD, row, { ...left, em: 13 });
        write(value, shown, x + panel[2] - PAD, row, {
          align: 'right',
          baseline: 'middle',
          em: 13,
        });
      }

      const inset = upright ? 32 : 18;
      const top = { align: 'left', baseline: 'cap', em: title, tracking: -0.035 } as const;
      // Its round O hangs into the margin
      write('open', 'Open', poster[0] + inset - title * 0.02, poster[1] + inset, top);
      write('air', 'Air', poster[0] + inset, poster[1] + inset + title * LEADING, top);
      const em = upright ? 17 : 13;
      const foot = poster[1] + poster[3] - (upright ? 26 : 14);
      const line = { align: 'left', baseline: 'alphabetic', em } as const;
      const where = upright ? 'Concerts on the harbour wall' : '';
      write('place', where, poster[0] + inset, foot - em * 1.35, line);
      const when = upright ? `21 June, from ${hour.time}` : `Harbour wall, 21 June, ${hour.time}`;
      write('date', when, poster[0] + inset, foot, line);

      const wish = now.caught ? 'Perfect. What is the hex?' : 'Can we get this dot in green?';
      const said = [
        ['who', 'wish', 'face', 'Nora', wish, now.note],
        ['you', 'reply', 'yourFace', 'You', ONLY, now.answer],
      ] as const;
      for (const [name, words, face, who, says, [atX, atY, , high]] of said) {
        const after = atX + high * 0.8;
        write(name, who, after, atY + high * 0.31, { ...left, em: upright ? 13 : 11 });
        write(words, says, after, atY + high * 0.65, { ...left, em: upright ? 17 : 12.5 });
        const middle = { align: 'center', baseline: 'middle', em: high * 0.23 } as const;
        write(face, who.slice(0, 1), atX + high * 0.44, atY + high / 2, middle);
      }
    },
  };
}
