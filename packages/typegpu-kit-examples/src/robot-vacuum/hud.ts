// The app's words: progress that runs backwards, and the names of the rooms on the map

import { passes, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import {
  apply,
  carry,
  distance,
  hash,
  neighbour,
  ORIGIN,
  polar,
  SIDES,
  type Room,
} from './plane.ts';

/** In the order of `FLOORS` in `flat.ts`. */
const NAMES = ['Bedroom', 'Bathroom', 'Kitchen', 'Living room', 'Garden room', 'Hall', 'Study'];
/** Room labels on the map, and how far from the middle they reach. */
const LABELS = 16;
const FAR = 2.7;
/** Label height, in lengths of the plane. */
const EM = 0.17;

const INK = d.vec4f(0.17, 0.19, 0.33, 1);
const SOFT = d.vec4f(0.37, 0.36, 0.48, 1);
const GREEN = d.vec4f(0.06, 0.58, 0.45, 1);

const grouped = (n: number) => String(n).replace(/\B(?=(\d{3})+$)/g, ' ');
const LARGE = ['million', 'billion', 'trillion', 'quadrillion', 'quintillion', 'sextillion'];
/** A count of rooms: in full, then in words, then as a power of ten. */
export const count = (n: number) => {
  if (n < 1e7) return grouped(Math.floor(n));
  const word = Math.floor(Math.log10(n) / 3) - 2;
  if (word >= LARGE.length) return `10^${Math.floor(Math.log10(n))}`;
  return `${Math.min(999, n / 1000 ** (word + 2)).toPrecision(3)} ${LARGE[word]}`;
};
/** A share that gains zeros as it shrinks. */
const percent = (share: number) => {
  const zeros = Math.max(0, Math.ceil(-Math.log10(share * 100)));
  if (zeros > 9) return `10^-${zeros} %`;
  const [whole, part] = (share * 100).toFixed(share > 0.1 ? 0 : zeros + 1).split('.');
  return part ? `${whole}.${part.replace(/(\d{3})(?=\d)/g, '$1 ')} %` : `${whole} %`;
};
export const nameOf = (room: Room) => {
  const id = hash(room.name);
  return `${NAMES[id % NAMES.length]} ${grouped(id >>> 12)}`;
};

/** Heavier than the font: the glyphs grow by a share of their distance range. */
const heavy = (fragment: text.Fragment) => {
  'use gpu';
  const alpha = fragment.color.w * std.saturate(fragment.distance + 0.5 + fragment.reach * 0.07);
  return d.vec4f(fragment.color.xyz * alpha, alpha);
};
const plain = (fragment: text.Fragment) => {
  'use gpu';
  const alpha = fragment.color.w * std.saturate(fragment.distance + 0.5 + fragment.reach * 0.03);
  return d.vec4f(fragment.color.xyz * alpha, alpha);
};
/** Dark on a paper outline, over any floor. */
const sticker = (fragment: text.Fragment) => {
  'use gpu';
  const grow = fragment.reach * 0.32;
  const inside = std.saturate(fragment.distance + 0.5 + fragment.reach * 0.05);
  const alpha = fragment.color.w * std.saturate(fragment.round + 0.5 + grow);
  // The number, on the second line, is softer than the name
  const soft = std.select(d.f32(0), d.f32(0.32), fragment.local.y < 0);
  const ink = std.mix(fragment.color.xyz, d.vec3f(1), soft);
  return d.vec4f(std.mix(d.vec3f(1), ink, inside) * alpha, alpha);
};
/** Places a label at `position.xy` in pixels, with `position.z` pixels an em. */
const scaled = (position: d.v3f, offset: d.v2f) => {
  'use gpu';
  const pixel = position.xy + offset * d.vec2f(1, -1) * position.z;
  return d.vec4f((pixel / passes.viewport.$.size) * d.vec2f(2, -2) + d.vec2f(-1, 1), 0, 1);
};

export interface Layout {
  centre: readonly [number, number];
  radius: number;
  /** Left edge and top of the words, the width they may take, and pixels per unit. */
  left: number;
  top: number;
  width: number;
  unit: number;
  /** Pixels per point. */
  pixelRatio: number;
  /** Where the last two lines start: under the endless time, or beside it on a tall screen. */
  aside: readonly [number, number];
}

interface Size {
  readonly width: number;
  readonly height: number;
  readonly pixelRatio: number;
}

/** Places the disk beside the words, or under them on a tall screen. */
export const layoutOf = ({ width, height, pixelRatio }: Size): Layout => {
  const wide = width / height > 0.9;
  if (wide) {
    const radius = Math.min(height * 0.455, width * 0.315);
    const unit = Math.min(height / 800, width / 1280);
    const right = width - radius - Math.min(height * 0.05, width * 0.035);
    const left = 60 * unit;
    return {
      centre: [right, height / 2],
      radius,
      left,
      top: height / 2 - 215 * unit,
      width: right - radius * 1.04 - left - 24 * unit,
      unit,
      pixelRatio,
      aside: [0, 352],
    };
  }
  const unit = Math.min(width / 460, height / 980);
  const top = height * 0.055;
  const under = top + 335 * unit;
  const radius = Math.min(width * 0.47, (height - under) * 0.46);
  return {
    centre: [width / 2, (under + height) / 2],
    radius,
    left: width / 2 - radius * 0.95,
    top,
    width: radius * 1.9,
    unit,
    pixelRatio,
    aside: [150, 260],
  };
};

/** Tops of the lines, in units below the words' top. */
export const LINES = { status: 0, number: 38, unit: 116, bar: 176, left: 210, endless: 262 };

export function createHud(root: TgpuRoot, font: Font) {
  const big = text.create(root, font, { capacity: 1, length: 32, place: scaled, shade: heavy });
  const small = text.create(root, font, { capacity: 5, length: 40, place: scaled, shade: plain });
  const tags = text.create(root, font, {
    capacity: LABELS,
    length: 24,
    place: scaled,
    shade: sticker,
    label: 'room names',
  });
  const written: string[] = [];
  const widths: number[] = [];
  const say = (line: number, words: string) => {
    if (written[line] === words) return;
    written[line] = words;
    const set = line === 0 ? big : small;
    const slot = line === 0 ? 0 : line - 1;
    const style = { em: 1, align: 'left', baseline: 'top' } as const;
    widths[line] = set.write(slot, words, { ...style, tracking: line === 0 ? -0.025 : 0 }).width;
  };

  /** The room each label shows, by hash. */
  const shown = Array.from({ length: LABELS }, () => -1);

  return {
    drawings: [tags.drawing, big.drawing, small.drawing],

    write(
      page: Layout,
      state: { cleaned: number; rooms: number; room: Room; status: string; cat: string },
    ) {
      const { left, top, unit, width } = page;
      say(0, `${grouped(state.cleaned)} of ${count(state.rooms)}`);
      say(1, state.status);
      say(2, `rooms cleaned, ${percent(state.cleaned / state.rooms)}`);
      say(3, 'Time left');
      say(4, `Now in  ${nameOf(state.room)}`);
      say(5, state.cat);
      const fit = (line: number, em: number) =>
        Math.min(em * unit, width / Math.max(widths[line]!, 1));
      const at = (y: number, em: number) => d.vec3f(left, top + y * unit, em);
      const aside = (y: number) =>
        d.vec3f(left + page.aside[0] * unit, top + (page.aside[1] + y) * unit, 20 * unit);
      const em = fit(0, 68);
      big.labels.patch({
        0: { position: at(LINES.number + (68 - em / unit) * 0.8, em), color: INK },
      });
      small.labels.patch({
        0: { position: at(LINES.status, 22 * unit), color: GREEN },
        1: { position: at(LINES.unit, fit(2, 28)), color: SOFT },
        2: { position: at(LINES.left, 22 * unit), color: SOFT },
        3: { position: aside(0), color: SOFT },
        4: { position: aside(32), color: SOFT },
      });
    },

    /** Names the rooms near the middle, but not those in `skip`, whose floors the robot needs. */
    name(page: Layout, middle: Room, skip: readonly Room[]) {
      const found = new Map<number, Room>([[hash(middle.name), middle]]);
      for (const room of found.values()) {
        for (let i = 0; i < SIDES; i++) {
          const next = neighbour(room, i);
          if (distance(ORIGIN, next.frame[2]) < FAR) {
            const key = hash(next.name);
            if (!found.has(key)) found.set(key, next);
          }
        }
      }
      for (const room of skip) found.delete(hash(room.name));
      const near = [...found].map(([key, room]) => ({
        key,
        room,
        far: distance(ORIGIN, room.frame[2]),
      }));
      near.sort((a, b) => a.far - b.far);
      near.length = Math.min(near.length, LABELS);
      const kept = new Set(near.map(({ key }) => key));
      const changes: Record<number, { position: d.v3f; color: d.v4f }> = {};
      shown.forEach((key, i) => {
        if (key >= 0 && !kept.has(key)) {
          shown[i] = -1;
          changes[i] = { position: d.vec3f(), color: d.vec4f() };
        }
      });
      for (const { key, room } of near) {
        let slot = shown.indexOf(key);
        if (slot < 0) {
          slot = shown.indexOf(-1);
          shown[slot] = key;
          const [, first, number] = nameOf(room).match(/^(\D+) (.*)$/)!;
          tags.write(slot, `${first}\n${number}`, { em: 1, leading: 1.05 });
        }
        const [x, y, t] = apply(carry(ORIGIN, room.frame[2]), polar(0.47, -Math.PI / 2));
        const [cx, cy] = page.centre;
        const place = [x / (1 + t), y / (1 + t)] as const;
        const scale = ((1 - place[0] ** 2 - place[1] ** 2) / 2) * page.radius * EM;
        // Names too small to read stay away
        const alpha = Math.max(0, Math.min(1, scale / page.pixelRatio / 2 - 4.5));
        changes[slot] = {
          position: d.vec3f(cx + place[0] * page.radius, cy - place[1] * page.radius, scale),
          color: d.vec4f(INK.x, INK.y, INK.z, alpha),
        };
      }
      tags.labels.patch(changes);
    },
  };
}
