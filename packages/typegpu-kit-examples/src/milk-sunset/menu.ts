// The bar's menu beside the glass: drinks as swatches of the skies they make, and three buttons

import { passes, pipelines, text, type Baked, type Surface } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { DRINKS } from './drinks.ts';
import { EXTENT } from './glass.ts';
import { Bands, FATTY, FINE, seen, through } from './light.ts';
import { SETTLED } from './milk.ts';

export type Action = 'drop' | 'stir' | 'olive';

const BUTTONS: readonly {
  readonly action: Action;
  readonly label: string;
  readonly wide: number;
}[] = [
  { action: 'drop', label: 'Drop of milk', wide: 148 },
  { action: 'stir', label: 'Stir', wide: 76 },
  { action: 'olive', label: 'Olive', wide: 84 },
];
const COUNT = DRINKS.length + BUTTONS.length;

const SWATCH = 0;
const FILLED = 1;
const OUTLINED = 2;
/** What the labels hold, in order; the drinks' names and the buttons follow. */
const LABEL = {
  bar: 0,
  motto: 1,
  title: 2,
  line: 3,
  clock: 4,
  drinks: 5,
  buttons: 5 + DRINKS.length,
};
const LABELS = 5 + COUNT;

const BRASS = d.vec4f(0.78, 0.5, 0.22, 1);
const CREAM = d.vec4f(0.86, 0.82, 0.74, 1);
const DIM = d.vec4f(0.33, 0.31, 0.29, 1);
const INK = d.vec4f(0.012, 0.012, 0.018, 1);

const Item = d.struct({
  /** Middle in pixels from the top left, and size. */
  box: d.vec4f,
  /** Milk, fat, how chosen it is and its opacity. */
  look: d.vec4f,
  /** Crème de violette in a swatch's drink. */
  violet: d.f32,
  kind: d.u32,
});

const Spot = d.struct({
  position: d.vec4f,
  local: d.vec2f,
  item: d.u32,
});

const toClip = (pixel: d.v2f) => {
  'use gpu';
  return d.vec4f((pixel / passes.viewport.$.size) * d.vec2f(2, -2) + d.vec2f(-1, 1), 0, 1);
};

/** A swatch: the light a glass with this much milk scatters, at a height above its horizon. */
const skyOf = (height: number, milk: number, fat: number, violet: number) => {
  'use gpu';
  const depth = milk * SETTLED.depth * 0.8 * EXTENT * std.exp((-height * 1.75) / SETTLED.height);
  const left = through(depth, fat, violet * 0.9, d.f32(0));
  return seen(
    Bands({
      low: left.low * (FINE[0] + FATTY[0] * fat) * depth,
      high: left.high * (FINE[1] + FATTY[1] * fat) * depth,
    }),
  );
};

export function createMenu(root: TgpuRoot, surface: Surface, baked: Baked) {
  const font = text.font(root, baked);
  const items = root.createUniform(d.arrayOf(Item, COUNT));
  const boxes = Array.from({ length: COUNT }, () => ({ x: 0, y: 0, w: 0, h: 0 }));

  const labels = text.create(root, font, {
    capacity: LABELS,
    length: 40,
    place: (position, offset) => {
      'use gpu';
      return toClip(position.xy + offset * d.vec2f(1, -1));
    },
  });

  const shapes = passes.drawing({
    label: 'milk sunset menu',
    Vertex: Spot,
    draw: (pass) => pass.draw(6, COUNT),
    at: (vertex, instance) => {
      'use gpu';
      const right = d.f32(vertex === 1 || vertex === 2 || vertex === 4);
      const up = d.f32(vertex === 2 || vertex === 4 || vertex === 5);
      const box = items.$[instance].box;
      const local = (d.vec2f(right, up) - 0.5) * (box.zw + box.w * 0.4);
      return Spot({ position: toClip(box.xy + local), local, item: instance });
    },
    interpolate: { item: 'flat' },
    blend: pipelines.blend.over,
    pixelOf: ({ local, item }) => {
      'use gpu';
      const box = items.$[item].box;
      const look = items.$[item].look;
      const kind = items.$[item].kind;
      const half = box.zw * 0.5;
      const edge = sdRoundedBox2d(local, half, half.y);
      const fill = std.saturate(0.5 - edge);
      if (kind === SWATCH) {
        const inner = std.saturate(0.5 - edge - half.y * 0.2);
        const height = 0.42 - local.y / (half.y * 1.6);
        const sea = d.vec3f(0.004, 0.018, 0.024);
        const sky = skyOf(std.max(height, 0), look.x, look.y, items.$[item].violet) * 1.7;
        const sun = std.smoothstep(
          half.y * 0.17,
          half.y * 0.17 - 1.5,
          std.length(local - d.vec2f(half.y * 0.18, half.y * 0.42)),
        );
        const lit = sky + d.vec3f(1, 0.5, 0.16) * (sun * 0.9);
        const color = std.mix(sea, lit, std.saturate(height * half.y * 1.6));
        // The one being served wears a brass ring
        const ring = std.saturate(1.1 - std.abs(edge + 1)) * look.z;
        const alpha = std.max(inner, ring) * look.w;
        return d.vec4f(std.mix(color * inner, BRASS.xyz, ring), 1) * alpha;
      }
      if (kind === FILLED) {
        const lit = 0.72 + 0.12 * (local.y / -half.y) + look.z * 0.3;
        return d.vec4f(d.vec3f(0.95, 0.9, 0.82) * lit, 1) * (fill * look.w);
      }
      const line = std.saturate(1 - std.abs(edge + 0.7));
      const glow = d.vec3f(0.4, 0.33, 0.24) * line + BRASS.xyz * (fill * look.z * 0.35);
      return d.vec4f(glow, fill * 0.35) * look.w;
    },
  });

  let shown = '';
  let hour = '';
  let looks = '';
  /** Lays everything out for the surface's shape. */
  const lay = (state: {
    drink: number;
    clock: string;
    /** Opacity of the buttons and swatches, of the names, and of the line and clock under them. */
    fade: number;
    title: number;
    caption: number;
    pressed: readonly number[];
  }) => {
    const { width, height } = surface;
    const tall = height > width;
    const unit = tall ? Math.min(width / 390, height / 780) : Math.min(width / 1280, height / 800);
    const drink = DRINKS[state.drink]!;
    const key = `${width}:${height}:${state.drink}`;

    const left = tall ? width / 2 : 84 * unit;
    const rows = tall
      ? {
          bar: 44,
          motto: 0,
          title: 92,
          line: 122,
          clock: 143,
          buttons: height / unit - 128,
          drinks: height / unit - 58,
        }
      : { bar: 92, motto: 118, title: 400, line: 432, clock: 464, buttons: 530, drinks: 664 };
    const align = tall ? 'center' : 'left';
    if (key !== shown || hour !== state.clock) {
      hour = state.clock;
      const em = (tall ? 14 : 20) * unit;
      labels.write(LABEL.clock, `${hour} in the glass`, { em, align, tracking: 0.01 });
    }
    if (key !== shown) {
      shown = key;
      const write = (
        label: number,
        words: string,
        em: number,
        tracking = 0,
        baseline: 'alphabetic' | 'middle' = 'alphabetic',
      ) => labels.write(label, words, { em: em * unit, align, tracking, baseline });
      write(LABEL.bar, 'THE LOW SUN', tall ? 12 : 15, 0.34);
      write(LABEL.motto, tall ? '' : 'Skies by the glass', 15);
      write(LABEL.title, drink.name, tall ? 34 : 60, -0.035);
      write(LABEL.line, drink.line, tall ? 13.5 : 18);

      let x = tall
        ? left - (BUTTONS.reduce((sum, { wide }) => sum + wide, 0) + 20) * 0.5 * unit
        : left;
      BUTTONS.forEach(({ label, wide }, i) => {
        const w = wide * unit;
        boxes[DRINKS.length + i] = { x: x + w / 2, y: rows.buttons * unit, w, h: 44 * unit };
        labels.write(LABEL.buttons + i, label, { em: 15 * unit, baseline: 'middle' });
        x += w + 10 * unit;
      });
      const gap = (tall ? 84 : 96) * unit;
      const first = tall ? left - gap * 1.5 : left + 25 * unit;
      DRINKS.forEach(({ name }, i) => {
        const size = 50 * unit;
        boxes[i] = { x: first + i * gap, y: rows.drinks * unit, w: size, h: size };
        labels.write(LABEL.drinks + i, name.replace(' at Night', ''), {
          em: 11.5 * unit,
          baseline: 'middle',
        });
      });
    }

    const look = `${key}:${state.fade.toFixed(3)}:${state.title.toFixed(3)}:${state.caption.toFixed(3)}:${state.pressed.map((p) => p.toFixed(2)).join()}`;
    if (look === looks) {
      return;
    }
    looks = look;
    const at = (label: number, x: number, y: number, color: d.v4f, fade = state.fade) =>
      labels.labels.patch({
        [label]: {
          position: d.vec3f(x, y, 0),
          color: d.vec4f(color.x, color.y, color.z, color.w * fade),
        },
      });
    at(LABEL.bar, left, rows.bar * unit, BRASS, state.title);
    at(LABEL.motto, left, rows.motto * unit, DIM, state.title);
    at(LABEL.title, left, rows.title * unit, CREAM, state.title);
    at(LABEL.line, left, rows.line * unit, CREAM, 0.55 * state.caption);
    at(LABEL.clock, left, rows.clock * unit, BRASS, 0.9 * state.caption);
    items.write(
      boxes.map(({ x, y, w, h }, i) => {
        const drinkAt = DRINKS[i];
        const button = i - DRINKS.length;
        if (drinkAt) {
          at(LABEL.drinks + i, x, y + 40 * unit, i === state.drink ? CREAM : DIM);
        } else {
          at(LABEL.buttons + button, x, y, button === 0 ? INK : CREAM);
        }
        return {
          box: d.vec4f(x, y, w, h),
          look: d.vec4f(
            drinkAt ? drinkAt.drops * drinkAt.dose : 0,
            drinkAt?.fat ?? 0,
            drinkAt ? Number(i === state.drink) : (state.pressed[button] ?? 0),
            state.fade,
          ),
          violet: drinkAt?.violet ?? 0,
          kind: drinkAt ? SWATCH : button === 0 ? FILLED : OUTLINED,
        };
      }),
    );
  };

  return {
    shapes,
    text: labels.drawing,
    lay,
    /** The drink or button at x and y from 0 to 1, or undefined. */
    hit(x: number, y: number): number | Action | undefined {
      const px = x * surface.width;
      const py = y * surface.height;
      const found = boxes.findIndex(
        (box) =>
          Math.abs(px - box.x) < box.w * 0.5 + box.h * 0.2 &&
          py - box.y > -box.h * 0.65 &&
          py - box.y < box.h * (box.w === box.h ? 1.05 : 0.65),
      );
      if (found < 0) {
        return undefined;
      }
      return found < DRINKS.length ? found : BUTTONS[found - DRINKS.length]!.action;
    },
  };
}
export type Menu = ReturnType<typeof createMenu>;
