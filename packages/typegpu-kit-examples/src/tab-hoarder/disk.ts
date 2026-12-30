import { passes } from '@typegpu/kit';
import { linearToSrgb } from '@typegpu/color';
import { randf } from '@typegpu/noise';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot, type TgpuTexture } from 'typegpu';
import { PAGE } from './pages.ts';
import { CELLS, KLEIN_X, KLEIN_Y } from './plane.ts';

/** Reflections a pixel folds through at most; the picture has faded to its mean before that. */
const FOLDS = 20;
/** The pin on the music: its radius in points and how far in from the page's place it
 * sits, and how far out the page is when it shows. */
export const PIN = { radius: 19, inset: 0.95, from: 0.78 } as const;
const EDGE = d.vec2f(KLEIN_X, KLEIN_Y);
const LAST_LEVEL = 8;

// Linear colours
const DESK = d.vec3f(0.9, 0.8, 0.66);
const GAP = d.vec3f(0.02, 0.014, 0.045);
const MEAN = d.vec3f(0.42, 0.3, 0.33);
const LOUD = d.vec3f(0.42, 1, 0.12);
const INK = d.vec3f(0.011, 0.009, 0.03);

/** A page that is opening or closing. */
const Hole = d.struct({
  at: d.vec2f,
  id: d.vec2i,
  /**
   * How far its neighbours have closed in, as a hyperbolic distance, and the page's size, from 0
   * to 1.
   */
  state: d.vec4f,
});

export const DiskView = d.struct({
  /** Pixels: the whole picture. */
  size: d.vec2f,
  /** Pixels: the disk's middle and radius. */
  middle: d.vec2f,
  radius: d.f32,
  pixelRatio: d.f32,
  /** The move from the screen back to the page in the middle. */
  back: d.vec4f,
  /** The middle page's exact address, by columns. */
  column0: d.vec3i,
  column1: d.vec3i,
  column2: d.vec3i,
  music: d.vec2f,
  musicId: d.vec2i,
  loud: d.f32,
  time: d.f32,
  ripples: d.f32,
  gap: d.f32,
  holes: d.arrayOf(Hole, 2),
  /** The cursor's tip in pixels, how far it is pressed and how opaque it is. */
  cursor: d.vec4f,
});

/** (z - c) / (1 - c̄z): the translation of the disk that takes `c` to its middle. */
const shift = (z: d.v2f, c: d.v2f) => {
  'use gpu';
  const n = z - c;
  const m = d.vec2f(1 - c.x * z.x - c.y * z.y, c.y * z.x - c.x * z.y);
  return d.vec2f(n.x * m.x + n.y * m.y, n.y * m.x - n.x * m.y) / std.dot(m, m);
};

const distanceTo = (z: d.v2f, c: d.v2f) => {
  'use gpu';
  const r = std.min(std.length(shift(z, c)), 0.999999);
  return std.log((1 + r) / (1 - r));
};

/** A page's cell from its address, as `cellOf` on the CPU mixes it, bit for bit. */
const cellAt = (id: d.v2i) => {
  'use gpu';
  let h = d.u32(id.x) * d.u32(0x1e3779b1) + d.u32(id.y) * d.u32(0x35ebca77);
  h = (h ^ (h >>> 15)) * d.u32(0x2c1b3c6d);
  return h >>> 20;
};

/** Distance to the cursor's arrow grown by `grow`, `p` in points from its tip, y down. */
const arrow = (p: d.v2f, grow: number) => {
  'use gpu';
  const left = -p.x;
  const right = std.dot(p, d.vec2f(Math.SQRT1_2, -Math.SQRT1_2));
  const foot = std.dot(p - d.vec2f(0, 25), d.vec2f(0.39, 0.92));
  const head = std.max(std.max(left, right), foot);
  const q = p - d.vec2f(9.5, 23);
  const tail = sdRoundedBox2d(
    d.vec2f(q.x * 0.92 - q.y * 0.39, q.x * 0.39 + q.y * 0.92),
    d.vec2f(3, 9),
    1,
  );
  return std.min(head, tail) - grow;
};

type Pages = TgpuTexture<{ size: [number, number, number]; format: 'rgba8unorm-srgb' }> & {
  usableAsSampled: true;
};

/** The desk and, on it, the glass disk that holds every page. */
export function createDisk(root: TgpuRoot, pages: Pages, format: GPUTextureFormat) {
  const view = root.createUniform(DiskView);
  /** The page each cell shows. */
  const shown = root.createReadonly(d.arrayOf(d.u32, CELLS));
  const prints = pages.createView(d.texture2dArray(d.f32));
  const smooth = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
  });
  const encoded = !format.endsWith('-srgb');

  /** A page's card at Klein coordinates `at`, `foot` wide per pixel. */
  const card = (at: d.v2f, foot: number, id: d.v2i) => {
    'use gpu';
    let size = d.f32(1);
    for (const hole of view.$.holes) {
      if (hole.id.x === id.x && hole.id.y === id.y) size = std.min(size, hole.state.y);
    }
    const playing = view.$.musicId.x === id.x && view.$.musicId.y === id.y;
    const beat = std.exp(-std.fract(view.$.time * 1.867) * 5) * view.$.loud;
    if (playing) size *= 1 + beat * 0.045;
    const local = at / std.max(size, 1e-3);
    const width = foot / std.max(size, 1e-3);

    const half = EDGE - view.$.gap;
    const edge = sdRoundedBox2d(local, half, 0.05);
    const cover = std.saturate(0.5 - edge / width) * std.step(0.02, size);

    // The page casts a soft shadow into the gap
    let color = GAP * (0.55 + 0.45 * std.smoothstep(0, 0.09, edge));
    const uv = d.vec2f(local.x, -local.y) / half / 2 + 0.5;
    const level = std.log2(std.max((width / (half.x * 2)) * PAGE.width, 1e-3)) - 0.35;
    const layer = shown.$[cellAt(id)];
    let page = std.textureSampleLevel(
      prints.$,
      smooth.$,
      uv,
      layer,
      std.clamp(level, 0, LAST_LEVEL),
    ).xyz;

    if (playing) {
      // An equaliser over the page's foot, and a lime frame that still reads at the rim
      const bars = d.f32(9);
      const across = (local.x / (half.x - 0.05)) * 0.5 + 0.5;
      const bar = std.floor(across * bars);
      const wave =
        std.sin(view.$.time * (7 + bar * 1.3) + bar * 2.1) * std.sin(view.$.time * 3.1 + bar);
      const high = (0.1 + 0.2 * std.abs(wave) + 0.1 * beat) * view.$.loud;
      const from = d.vec2f(
        ((std.fract(across * bars) - 0.5) / bars) * (half.x - 0.05) * 2,
        local.y + half.y - 0.055 - high / 2,
      );
      const lit = std.saturate(0.5 - sdRoundedBox2d(from, d.vec2f(0.048, high / 2), 0.02) / width);
      const dim = std.smoothstep(0.1, -half.y, local.y) * 0.75 * view.$.loud;
      page = std.mix(page, INK, dim);
      const counted = std.step(0, bar) * std.step(bar, bars - 1);
      page = std.mix(page, LOUD, lit * counted);
      const frame = std.saturate(0.5 + (edge + 0.035) / width);
      page = std.mix(page, LOUD, frame * view.$.loud);
    }
    color = std.mix(color, page, cover);
    // Past a pixel a page, every page is the same grey-rose crowd
    return std.mix(color, MEAN, std.smoothstep(0.2, 0.9, foot));
  };

  /** The tiled plane at a point of the disk. */
  const plane = (z: d.v2f) => {
    'use gpu';
    let at = d.vec2f(z);
    // Closing a page draws the plane in along the geodesics that meet at its middle
    for (const hole of view.$.holes) {
      if (hole.state.x !== 0) {
        const local = shift(at, hole.at);
        const r = std.clamp(std.length(local), 1e-5, 0.999999);
        const far = std.log((1 + r) / (1 - r));
        const from = std.max(far + hole.state.x * std.exp(-far * 0.75), 0);
        at = shift(local * (std.tanh(from / 2) / r), hole.at * -1);
      }
    }

    // Back to the middle page's frame, then fold: step across an edge while outside it, and take
    // the same step in the address. In the Klein disk the page is a plain rectangle
    const a = view.$.back.xy;
    const b = view.$.back.zw;
    const n = d.vec2f(a.x * at.x - a.y * at.y, a.x * at.y + a.y * at.x) + b;
    const m = d.vec2f(b.x * at.x + b.y * at.y + a.x, b.x * at.y - b.y * at.x - a.y);
    let p = d.vec2f(n.x * m.x + n.y * m.y, n.y * m.x - n.x * m.y) / std.dot(m, m);
    let column0 = d.vec3i(view.$.column0);
    let column1 = d.vec3i(view.$.column1);
    let column2 = d.vec3i(view.$.column2);
    let klein = d.vec2f();
    for (let i = 0; i < FOLDS; i++) {
      klein = p * (2 / (1 + std.dot(p, p)));
      const over = std.abs(klein) / EDGE;
      if (std.max(over.x, over.y) <= 1) break;
      const time = d.vec3i(column2);
      if (over.x > over.y) {
        const way = d.i32(std.sign(p.x));
        p = shift(p, d.vec2f(d.f32(way) * KLEIN_X, 0));
        column2 = column0 * way + time * 3;
        column0 = column0 * 3 + time * (8 * way);
      } else {
        const way = d.i32(std.sign(p.y));
        p = shift(p, d.vec2f(0, d.f32(way) * KLEIN_Y));
        column2 = column1 * way + time * 2;
        column1 = column1 * 2 + time * (3 * way);
      }
    }

    // A pixel's width here: isometries keep hyperbolic length, 2 / (1 - |z|²) per unit of disk
    const s = std.dot(p, p);
    const hyperbolic = 2 / std.max(1 - std.dot(z, z), 1e-4) / view.$.radius;
    const foot = ((hyperbolic * (1 - s)) / (1 + s)) * std.sqrt((1 - s) / (1 + s));
    let color = card(klein, foot, column2.xy);

    // Sound spreads in hyperbolic circles, which the disk also shows as circles
    const far = distanceTo(z, view.$.music);
    const phase = std.fract(far * 0.62 - view.$.time * 0.9335) - 0.5;
    const ring =
      std.exp(-phase * phase * 420) * std.exp(-far * 0.22) * std.smoothstep(0.5, 1.1, far);
    return std.mix(color, LOUD, std.saturate(ring * view.$.ripples * view.$.loud * 0.5));
  };

  const drawing = passes.drawing({
    label: 'disk',
    ...passes.fullScreen,
    pixelOf: ({ uv }) => {
      'use gpu';
      const position = uv * view.$.size;
      // Pixels per point of the pin and the cursor, smaller on a small disk
      const points =
        view.$.pixelRatio * std.clamp(view.$.radius / view.$.pixelRatio / 340, 0.55, 1.5);
      const from = (position - view.$.middle) / view.$.radius;
      const z = d.vec2f(from.x, -from.y);
      const r = std.length(z);

      // The desk, lit from the top left, with the disk's shadow on it
      const lit = std.saturate(1.08 - std.length(from - d.vec2f(-1.2, -0.9)) * 0.09);
      const shadow = std.smoothstep(1.35, 0.9, std.length(from - d.vec2f(0.05, 0.1)));
      let color = DESK * lit * (1 - 0.55 * shadow * shadow);

      // Inside, the glass darkens toward its rim and catches the light along it
      const inside = std.saturate((1 - r) * view.$.radius + 0.5);
      if (inside > 0) {
        let glass = plane(z * std.min(1, 0.9995 / std.max(r, 1e-4)));
        glass *= 1 - 0.55 * std.smoothstep(0.86, 1, r);
        const facing = std.dot(z / std.max(r, 1e-4), d.vec2f(-0.62, 0.785));
        const rim = std.smoothstep(0.955, 0.985, r) * std.smoothstep(1, 0.99, r);
        glass += d.vec3f(1, 0.93, 0.85) * (rim * (0.05 + 0.55 * std.max(facing, 0) ** 4));
        glass += d.vec3f(1, 0.55, 0.4) * (rim * 0.35 * std.max(-facing, 0) ** 6);
        color = std.mix(color, glass, inside);
      }

      // A pin on the music, which a page near the middle no longer needs
      const pinned = std.smoothstep(0.7, 0.86, std.length(view.$.music)) * view.$.loud;
      if (pinned > 0) {
        const beat = std.exp(-std.fract(view.$.time * 1.867) * 5);
        const spot =
          d.vec2f(view.$.music.x, -view.$.music.y) * (view.$.radius * PIN.inset) + view.$.middle;
        const q = (position - spot) / points / (1 + beat * 0.14) / std.max(pinned, 0.05);
        const badge = std.length(q) - PIN.radius;
        color = std.mix(color, INK, std.saturate(0.5 - (badge - 3) * points) * pinned);
        color = std.mix(color, LOUD, std.saturate(0.5 - badge * points) * pinned);
        const cone = std.max(
          std.abs(q.y) - 4 - std.saturate((q.x + 5) / 6) * 5,
          std.abs(q.x + 5) - 6,
        );
        const curl = std.abs(std.length(q - d.vec2f(1, 0)) - 8) - 1.2;
        const wave = std.max(curl, std.abs(q.y) - (q.x - 1) * 0.9);
        color = std.mix(color, INK, std.saturate(0.5 - std.min(cone, wave) * points) * pinned);
      }

      const p = (position - view.$.cursor.xy) / points / (1 - 0.18 * view.$.cursor.z) / 1.35;
      const drop = std.smoothstep(7, -3, arrow(p - d.vec2f(2, 5), d.f32(0))) * 0.35;
      color = std.mix(color, INK, drop * view.$.cursor.w);
      color = std.mix(
        color,
        d.vec3f(1),
        std.saturate(0.5 - arrow(p, d.f32(2)) * points) * view.$.cursor.w,
      );
      color = std.mix(
        color,
        INK,
        std.saturate(0.5 - arrow(p, d.f32(0)) * points) * view.$.cursor.w,
      );
      if (encoded) color = linearToSrgb(std.saturate(color));
      // Half a step of noise hides the bands of the desk's slow gradient
      randf.seed2(uv);
      color += (randf.sample() - 0.5) / 255;
      return d.vec4f(color, 1);
    },
  });
  return { view, shown, drawing };
}
