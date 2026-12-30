import { cameras, passes, pipelines } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Air } from './air.ts';

/** What the page holds, by its place in the buffer that everything on the page reads. */
export const ITEMS = {
  footer: 0,
  header: 1,
  banner: 2,
  cookie: 3,
  milk: 4,
  frog: 5,
  plane: 6,
  station: 7,
  kite: 8,
  /** The first of the geese, which fly in a row of places. */
  geese: 9,
  page: 16,
} as const;
export const GEESE = 7;
const COUNT = 17;

const Item = d.struct({
  /** From the eye, in metres. */
  position: d.vec3f,
  scale: d.f32,
  /** The item's own axes in the world. */
  right: d.vec3f,
  /** The height that its light is taken from, in kilometres. */
  height: d.f32,
  up: d.vec3f,
  time: d.f32,
  forward: d.vec3f,
  /** How far a button on it is pressed, or how hot it is. */
  pressed: d.f32,
  /** Half its width, half its height and one number of its own. */
  size: d.vec4f,
});

/** What a surface is made of where a ray meets it. */
export const Skin = d.struct({
  color: d.vec3f,
  /** From 0 for chalk to 1 for enamel. */
  gloss: d.f32,
  /** Light of its own, as the camera sees it. */
  glow: d.vec3f,
  alpha: d.f32,
});

const Spot = d.struct({ position: d.vec4f, world: d.vec3f, item: d.u32 });

const STEPS = 72;
const SHADE_STEPS = 14;

export type Items = ReturnType<typeof createItems>;

/** Where everything on the page stands, moved from the CPU once a frame. */
export function createItems(root: TgpuRoot) {
  const uniform = root.createUniform(d.arrayOf(Item, COUNT));
  const values = Array.from({ length: COUNT }, () => ({
    position: d.vec3f(0, 1e4, -20),
    scale: 1,
    right: d.vec3f(1, 0, 0),
    height: 0,
    up: d.vec3f(0, 1, 0),
    time: 0,
    forward: d.vec3f(0, 0, 1),
    pressed: 0,
    size: d.vec4f(1),
  }));
  return {
    uniform,
    values,
    /** Turns an item by yaw, then pitch, then roll, in radians. */
    turn(item: number, yaw: number, pitch: number, roll: number) {
      const value = values[item]!;
      const [cy, sy] = [Math.cos(yaw), Math.sin(yaw)];
      const [cp, sp] = [Math.cos(pitch), Math.sin(pitch)];
      const [cr, sr] = [Math.cos(roll), Math.sin(roll)];
      value.right = d.vec3f(cy * cr + sy * sp * sr, cp * sr, cy * sp * sr - sy * cr);
      value.up = d.vec3f(sy * sp * cr - cy * sr, cp * cr, sy * sr + cy * sp * cr);
      value.forward = d.vec3f(sy * cp, -sp, cy * cp);
    },
    /** Whether one of `count` items of `radius` metres is `reach` metres up or down the page. */
    shown(item: number, radius: number, reach: number, count = 1) {
      for (let k = item; k < item + count; k++) {
        const { position, scale } = values[k]!;
        if (Math.abs(position.y) < radius * scale + reach) return true;
      }
      return false;
    },
    write() {
      uniform.write(values);
    },
  };
}

/** The distance to a prop's surface, and what it is made of, in its own space. */
export interface Shape {
  readonly label: string;
  readonly item: number;
  /** Items in a row that share the shape. Default 1. */
  readonly count?: number;
  /** Half the sides of a box round the shape, for an item of scale 1. */
  readonly bounds: d.v3f;
  /** Scales `bounds` by the item's `size`: width and height, or radius and height. Default neither. */
  readonly sized?: 'flat' | 'round';
  readonly field: (point: d.v3f, time: number, size: d.v4f) => number;
  readonly skin: (
    point: d.v3f,
    time: number,
    size: d.v4f,
    pressed: number,
  ) => d.InferGPU<typeof Skin>;
  readonly shown: () => boolean;
}

/** Light that the page itself throws on what is on it, as a screen does, as the camera sees it. */
export const GLOW = 0.32;

/** Draws a distance field in the light of its height, marched within its own box. */
export function createProp(air: Air, items: Items, pixel: { readonly $: number }, shape: Shape) {
  const { field, skin, bounds, sized, count = 1 } = shape;
  const halfOf = (size: d.v4f) => {
    'use gpu';
    if (sized === 'flat') {
      return bounds * d.vec3f(size.xy, 1) + d.vec3f(0.15);
    }
    if (sized === 'round') {
      return bounds * size.xyx;
    }
    return d.vec3f(bounds);
  };

  const normalAt = (point: d.v3f, time: number, size: d.v4f, e: number) => {
    'use gpu';
    const k = d.vec2f(1, -1);
    return std.normalize(
      k.xyy * field(point + k.xyy * e, time, size) +
        k.yyx * field(point + k.yyx * e, time, size) +
        k.yxy * field(point + k.yxy * e, time, size) +
        k.xxx * field(point + k.xxx * e, time, size) +
        d.vec3f(0, 0, 1e-7),
    );
  };

  return passes.drawing({
    label: shape.label,
    Vertex: Spot,
    primitive: { topology: 'triangle-strip' },
    interpolate: { item: 'flat' },
    blend: pipelines.blend.over,
    draw(pass) {
      if (shape.shown()) pass.draw(4, count);
    },
    at: (vertex, instance) => {
      'use gpu';
      const index = d.u32(shape.item) + instance;
      const item = items.uniform.$[index];
      const half = halfOf(item.size) * item.scale;
      // The box as the eye sees it, on a plane that faces the page before its nearest corner
      const across =
        std.abs(item.right) * half.x + std.abs(item.up) * half.y + std.abs(item.forward) * half.z;
      const near = std.max(-item.position.z - across.z, 0.3);
      const low = std.min(
        (item.position.xy - across.xy) / near,
        (item.position.xy - across.xy) / (near + 2 * across.z),
      );
      const high = std.max(
        (item.position.xy + across.xy) / near,
        (item.position.xy + across.xy) / (near + 2 * across.z),
      );
      const corner = std.mix(low, high, d.vec2f(d.f32(vertex & 1), d.f32(vertex >>> 1)));
      const world = d.vec3f(corner * near, -near);
      return Spot({ position: cameras.toClip(world), world, item: index });
    },
    pixelOf: ({ world, item: index }) => {
      'use gpu';
      const item = items.uniform.$[index];
      const size = d.vec4f(item.size);
      const time = item.time;
      const direction = std.normalize(world);
      const away = item.position * (-1 / item.scale);
      const from = d.vec3f(
        std.dot(away, item.right),
        std.dot(away, item.up),
        std.dot(away, item.forward),
      );
      const along = d.vec3f(
        std.dot(direction, item.right),
        std.dot(direction, item.up),
        std.dot(direction, item.forward),
      );
      const half = halfOf(size);
      const inverse = d.vec3f(1) / (along + d.vec3f(1e-6));
      const a = (half * -1 - from) * inverse;
      const b = (half - from) * inverse;
      const enter = std.min(a, b);
      const leave = std.max(a, b);
      let t = std.max(enter.x, enter.y, enter.z, 0);
      const end = std.min(leave.x, leave.y, leave.z);
      const cone = pixel.$;
      let closest = d.f32(1e3);
      let best = t;
      let hit = false;
      if (t < end) {
        for (let i = 0; i < STEPS; i++) {
          const gap = field(from + along * t, time, size);
          const share = gap / (t * cone);
          if (share < closest) {
            closest = share;
            best = t;
          }
          if (share < 0.35) {
            hit = true;
            break;
          }
          t += gap;
          if (t > end) {
            break;
          }
        }
      }
      const cover = std.saturate(1.2 - closest * 0.75);
      if (!hit && cover <= 0) {
        return d.vec4f();
      }
      const point = from + along * best;
      const e = std.max(best * cone, 0.002);
      const normal = normalAt(point, time, size, e);
      const surface = skin(point, time, size, item.pressed);
      const toSun = air.sun();
      const sun = d.vec3f(
        std.dot(toSun, item.right),
        std.dot(toSun, item.up),
        std.dot(toSun, item.forward),
      );

      let shade = d.f32(1);
      let reach = d.f32(0.06);
      for (let i = 0; i < SHADE_STEPS; i++) {
        const gap = field(point + normal * 0.03 + sun * reach, time, size);
        shade = std.min(shade, (gap * 10) / reach + 0.1);
        reach += std.clamp(gap, 0.06, 0.6);
        if (shade < 0.02) {
          break;
        }
      }
      shade = std.saturate(shade);
      shade = shade * shade * (3 - 2 * shade);
      let open = d.f32(1);
      for (let i = 1; i < 5; i++) {
        const out = d.f32(i) * 0.11;
        open -= std.max(out - field(point + normal * out, time, size), 0) * (1.1 / d.f32(i));
      }
      open = std.saturate(open);

      const facing = std.dot(normal, sun);
      const up = normal.x * item.right.y + normal.y * item.up.y + normal.z * item.forward.y;
      const light = air.lightAt(item.height);
      const above = std.mix(light.side, light.up, std.saturate(up));
      const around = std.mix(above, light.down, std.saturate(-up));
      const wrapped = std.saturate((facing + 0.12) / 1.12);
      const glance = std.pow(1 - std.saturate(-std.dot(normal, along)), 4);
      const halfway = std.normalize(sun - along);
      const shine =
        std.pow(std.saturate(std.dot(normal, halfway)), std.mix(10, 160, surface.gloss)) *
        std.mix(0.12, 3.2, surface.gloss);
      let color =
        surface.color * ((light.sun * (wrapped * shade)) / Math.PI + around * (0.25 + 0.75 * open));
      color += light.sun * (shine * shade * std.step(0, facing) * 0.16);
      color +=
        std.mix(light.down, light.up, std.saturate(up * 0.5 + 0.5)) *
        (glance * open * (0.12 + 0.5 * surface.gloss));
      const lamp = GLOW * std.saturate(-std.dot(normal, along)) * open;
      const seen = color * air.exposure() + surface.color * lamp + surface.glow;
      const alpha = surface.alpha * std.select(cover, d.f32(1), hit);
      return d.vec4f(seen * alpha, alpha);
    },
  });
}
