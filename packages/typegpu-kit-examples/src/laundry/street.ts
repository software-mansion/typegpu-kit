// The street the washing hangs across: two rows of plastered houses with windows, shutters, pots
// and tiled eaves

import { instances, shading, type meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { perlin2d } from '@typegpu/noise';
import { mulberry32 } from 'math/random';
import { d, std, type TgpuRoot } from 'typegpu';
import { hexToLinearRgb } from './colours.ts';

/** What `Stone` paints a thing as. */
export const FINISH = {
  plain: 0,
  plaster: 1,
  slats: 2,
  tile: 3,
  leaf: 4,
  glass: 5,
  fur: 6,
  roof: 7,
} as const;

/** Houses, trims and pots, painted by their finish from where they stand. */
const Stone = instances.define('Stone', {
  host: { finish: d.f32 },
  material: (pixel, base) => {
    'use gpu';
    const p = pixel.point.position;
    const n = pixel.point.normal;
    const finish = pixel.instance.finish;
    const made = shading.Material(base);
    // The wall seen face on, along whichever way it runs
    const flat = std.select(d.vec2f(p.x, p.y), d.vec2f(p.z, p.y), std.abs(n.x) > 0.5);
    const blotch = perlin2d.sample(flat * 0.55 + 3) + perlin2d.sample(flat * 1.7) * 0.6;
    const speck = perlin2d.sample(flat * 9) * 0.5 + perlin2d.sample(flat * 31) * 0.4;
    const streak = perlin2d.sample(d.vec2f(flat.x * 5.5, flat.y * 0.35 + 9));

    const near = std.saturate(1.4 - std.fwidth(p.y) * 30);

    if (finish === FINISH.plaster) {
      // Washed out by the rain below the eaves, and patched where the plaster came off
      let coat = base.color * (1 + blotch * 0.16 + speck * 0.07);
      coat *= 1 - std.saturate(streak * 0.9 - 0.1) * 0.24;
      const bare = std.smoothstep(0.62, 0.68, blotch + speck * 0.35);
      const brick = std.step(0.12, std.fract(flat.y / 0.085)) * 0.35 + 0.65;
      coat = std.mix(coat, d.vec3f(0.42, 0.21, 0.13) * brick, bare * 0.75);
      made.color = d.vec3f(coat);
    } else if (finish === FINISH.slats) {
      const line = std.fract(p.y / 0.052);
      const gap = std.smoothstep(0.02, 0.12, line) * (1 - std.smoothstep(0.75, 0.98, line) * 0.6);
      made.color = base.color * (std.mix(0.75, gap, near) * (1 + speck * 0.2));
    } else if (finish === FINISH.tile) {
      const own = perlin2d.sample(pixel.instance.position.zy * 7.3 + pixel.instance.position.x);
      made.color = base.color * (1 + own * 0.75 + speck * 0.25);
    } else if (finish === FINISH.leaf) {
      made.color = base.color * (1 + speck * 0.7 + std.saturate(n.y) * 0.25);
      // Leaves let the low sun through
      const past = std.saturate(-std.dot(n, shading.towardsSun()));
      made.emission = base.color * d.vec3f(1.3, 1.35, 0.4) * past * 0.8;
    } else if (finish === FINISH.fur) {
      // The ends of the hairs catch a sun behind them
      const rim = (1 - std.saturate(std.dot(n, pixel.point.view))) ** 2.2;
      const behind = std.saturate(0.35 - std.dot(pixel.point.view, shading.towardsSun()));
      made.color = base.color * (1 + speck * 0.25);
      made.emission = (base.color + 0.08) * d.vec3f(2.6, 1.9, 1.1) * (rim * behind);
    } else if (finish === FINISH.roof) {
      // Rows of half-round tiles down the slope, each its own shade of clay
      const rib = std.abs(std.fract(p.x / 0.3) - 0.5) * 2;
      const own = perlin2d.sample(d.vec2f(std.floor(p.x / 0.3) * 1.7, std.floor(p.z / 0.34) * 2.3));
      const lap = std.smoothstep(0.7, 1, std.fract(p.z / 0.34)) * 0.35;
      made.color = base.color * ((0.45 + rib * 0.75) * (1 + own * 0.6 - lap));
    } else if (finish === FINISH.glass) {
      made.color = base.color * (0.6 + 0.4 * std.saturate(blotch + 0.5));
    }
    return made;
  },
});

const colour = (hex: string) => hexToLinearRgb(hex);
const TRIM = colour('#f3e3c6');
const DARK = colour('#2a1c1c');
const TILE = colour('#c4643a');
const IRON = colour('#23262b');
const POT = colour('#b9552f');
const LEAVES = ['#3f7d34', '#5b963c', '#2f6a35'].map(colour);
const BRACTS = ['#e8307f', '#ff4f9a', '#d61f74', '#ff7fb4'].map(colour);
const PETALS = ['#ff4d5a', '#ff8fb0', '#ff5a3c', '#ffffff'].map(colour);

interface House {
  /** Where along the street it stands, front first. */
  readonly from: number;
  readonly to: number;
  /** Metres it stands back from the street. */
  readonly back: number;
  readonly top: number;
  readonly coat: string;
  readonly shutters: string;
}

const LEFT: readonly House[] = [
  { from: 5, to: -4.2, back: 0, top: 3.5, coat: '#eb9c86', shutters: '#2a7568' },
  { from: -4.2, to: -8.4, back: 0.4, top: 4.7, coat: '#f0b65a', shutters: '#35618f' },
  { from: -8.4, to: -14, back: -0.25, top: 3.6, coat: '#f3dcb8', shutters: '#b2503f' },
  { from: -14, to: -22, back: 0.3, top: 5.4, coat: '#d9826a', shutters: '#2f7a66' },
];
const RIGHT: readonly House[] = [
  { from: 5, to: -3.1, back: 0, top: 4.0, coat: '#d96f5b', shutters: '#dfe8dc' },
  { from: -3.1, to: -7.4, back: 0.45, top: 2.75, coat: '#f2c777', shutters: '#2d6f8e' },
  { from: -7.4, to: -13, back: 0.1, top: 2.7, coat: '#e79a57', shutters: '#2f7a66' },
  { from: -13, to: -22, back: 0.5, top: 3.3, coat: '#efc9a4', shutters: '#a3463a' },
];

const turnY = (angle: number): [number, number, number, number] => [
  0,
  Math.sin(angle / 2),
  0,
  Math.cos(angle / 2),
];
const turnZ = (angle: number): [number, number, number, number] => [
  0,
  0,
  Math.sin(angle / 2),
  Math.cos(angle / 2),
];

type Vec3 = readonly [number, number, number];

type Doors = readonly (readonly [y: number, z: number])[];

/** Where bougainvillea grows: its middle along the street, its top, how far it hangs, its leaves. */
const BUSHES = [
  [-2.6, 4.05, 2.4, 900],
  [-1.3, 4.05, 0.8, 380],
  [0.35, 4.0, 2.5, 500],
] as const;
/** Patches of flowers among the leaves. */
const patch = (y: number, z: number) => Math.sin(y * 5.1 + z * 3) * Math.sin(z * 7.3) * 0.5 + 0.5;

export interface StreetOptions {
  readonly pool: meshPool.MeshPool;
  /** Windows on the left where washing comes out: the height and depth of their middles. */
  readonly doors: Doors;
}

export function createStreet(root: TgpuRoot, { pool, doors }: StreetOptions) {
  const seed = mulberry32.create(11);
  const random = () => mulberry32.sample(seed);
  const box = pool.add(meshes.box({ width: 1, height: 1, depth: 1 }));
  const rod = pool.add(meshes.cylinder({ radius: 0.5, height: 1, radialSegments: 14 }));
  const ball = pool.add(meshes.icosphere({ radius: 0.5, segments: 3 }));
  const set = instances.create(root, pool, { kind: Stone, capacity: 6400 });
  type Model = typeof box;

  /** What moves with a wall as the street gets wider: its id, side and distance past the wall. */
  type Id = ReturnType<typeof set.add>;
  const placed: { id: Id; side: number; past: number; y: number; z: number; door: number }[] = [];
  const shutters: {
    id: Id;
    side: number;
    end: number;
    open: number;
    leaf: number;
    hinge: number;
    past: number;
    y: number;
  }[] = [];
  /** The door that what is added next belongs to, or -1. */
  let door = -1;
  let walls = 3;

  const add = (
    model: Model,
    side: number,
    [past, y, z]: Vec3,
    scale: Vec3,
    color: d.v3f,
    finish: number,
    rotation: [number, number, number, number] = [0, 0, 0, 1],
    roughness = 0.9,
  ) => {
    const id = set.add(model, {
      position: [side * (walls + past), y, z],
      rotation,
      scale: [...scale] as [number, number, number],
      color: [color.x, color.y, color.z],
      roughness,
      finish,
    });
    placed.push({ id, side, past, y, z, door });
    return id;
  };

  /** A leaf or petal, turned any way. */
  const sprig = (side: number, at: Vec3, size: number, paint: d.v3f) => {
    const [a, b, c, e] = [random() - 0.5, random() - 0.5, random() - 0.5, random() - 0.5];
    const long = Math.hypot(a, b, c, e);
    add(ball, side, at, [0.1 * size, 0.016, 0.075 * size], paint, FINISH.leaf, [
      a / long,
      b / long,
      c / long,
      e / long,
    ]);
  };

  const pot = (side: number, past: number, y: number, z: number, size: number) => {
    add(rod, side, [past, y + 0.09 * size, z], [0.2 * size, 0.18 * size, 0.2 * size], POT, 0);
    add(rod, side, [past, y + 0.175 * size, z], [0.235 * size, 0.035 * size, 0.235 * size], POT, 0);
    const petal = PETALS[Math.floor(Math.abs(z) * 7) % PETALS.length]!;
    for (let i = 0; i < 46; i++) {
      const [turn, out, up] = [random() * 6.3, random() ** 0.6, random()];
      const wide = 0.17 * out * (1.1 - up * 0.5) * size;
      const flowers = up > 0.55 && random() < 0.6;
      const at: Vec3 = [
        past + Math.cos(turn) * wide,
        y + (0.17 + up * 0.26) * size,
        z + Math.sin(turn) * wide * 1.25,
      ];
      const green = LEAVES[Math.floor(random() * LEAVES.length)]!;
      sprig(side, at, (flowers ? 0.55 : 0.8) * size, flowers ? petal : green);
    }
  };

  const window = (side: number, y: number, z: number, high: number, wide: number, house: House) => {
    const face = house.back;
    add(
      box,
      side,
      [face + 0.02, y, z],
      [0.1, high, wide],
      DARK,
      FINISH.glass,
      undefined,
      door < 0 ? 0.35 : 1,
    );
    for (const end of [-1, 1]) {
      add(box, side, [face, y, z + end * (wide / 2 + 0.05)], [0.12, high + 0.2, 0.1], TRIM, 0);
      const hinge = z + end * (wide / 2 + 0.06);
      const leaf = wide * 0.52;
      const open = door < 0 ? 0.16 + random() * 0.3 : 0.05;
      const id = add(
        box,
        side,
        [face - 0.06 - (Math.sin(open) * leaf) / 2, y, hinge + end * Math.cos(open) * (leaf / 2)],
        [0.045, high, leaf],
        colour(house.shutters),
        FINISH.slats,
        turnY(side * end * open),
        0.7,
      );
      if (door < 0) shutters.push({ id, side, end, open, leaf, hinge, past: face - 0.06, y });
    }
    add(box, side, [face, y + high / 2 + 0.06, z], [0.16, 0.12, wide + 0.28], TRIM, 0);
    add(box, side, [face - 0.05, y - high / 2 - 0.05, z], [0.32, 0.08, wide + 0.34], TRIM, 0);
  };

  const balcony = (side: number, y: number, z: number, wide: number, back: number) => {
    add(box, side, [back - 0.28, y, z], [0.62, 0.09, wide], TRIM, 0);
    add(box, side, [back - 0.56, y + 0.72, z], [0.035, 0.03, wide], IRON, 0, undefined, 0.5);
    const bars = Math.round(wide / 0.11);
    for (let i = 0; i <= bars; i++) {
      const at = z - wide / 2 + (i * wide) / bars;
      add(rod, side, [back - 0.56, y + 0.38, at], [0.018, 0.68, 0.018], IRON, 0, undefined, 0.5);
    }
  };

  const eaves = (side: number, house: House) => {
    const { from, to, back, top } = house;
    const middle = (from + to) / 2;
    add(box, side, [back + 0.05, top, middle], [0.5, 0.1, from - to], TRIM, 0);
    const slope = 0.42;
    const count = Math.floor((from - to) / 0.165);
    for (let i = 0; i < count; i++) {
      const z = from - (i + 0.5) * ((from - to) / count);
      for (const row of [0, 1]) {
        const past = back - 0.16 + row * 0.36;
        const jog = (random() - 0.5) * 0.03;
        const tilt = turnZ(side * (Math.PI / 2 - slope));
        const y = top + 0.12 + row * 0.16 + jog * 0.4;
        add(rod, side, [past + jog, y, z], [0.15, 0.44, 0.15], TILE, FINISH.tile, tilt);
      }
    }
  };

  const build = (side: number, houses: readonly House[]) => {
    for (const [index, house] of houses.entries()) {
      const { from, to, back, top, coat } = house;
      const low = -9;
      add(
        box,
        side,
        [back + 2, (top + low) / 2, (from + to) / 2],
        [4, top - low, from - to],
        colour(coat),
        FINISH.plaster,
      );
      add(box, side, [back + 0.02, -1.75, (from + to) / 2], [0.1, 0.12, from - to], TRIM, 0);
      eaves(side, house);
      const first = index === 0;
      const columns = first ? [] : [0.27, 0.74];
      for (const share of columns) {
        const z = from + (to - from) * share;
        for (const floor of [-3.3, -0.35, 2.3]) {
          if (floor + 0.9 > top) continue;
          window(side, floor, z, 1.25, 0.8, house);
          if (random() < 0.6) pot(side, back - 0.12, floor - 0.68, z + 0.1, 0.9);
          if (floor < 0 && random() < 0.35) balcony(side, floor - 0.75, z, 1.7, back);
        }
      }
      add(rod, side, [back - 0.05, -3, to + 0.16], [0.09, 13, 0.09], colour('#8d8478'), 0);
    }
  };

  build(-1, LEFT);
  build(1, RIGHT);
  for (const [i, [y, z]] of doors.entries()) {
    door = i;
    window(-1, y, z, 1.75, 1.0, LEFT[0]!);
  }
  door = -1;
  window(-1, -2.9, -2.2, 1.25, 0.9, LEFT[0]!);
  window(1, 1.15, -1.95, 1.5, 0.9, RIGHT[0]!);
  window(1, -1.0, -0.6, 1.3, 0.9, RIGHT[0]!);
  pot(1, -0.14, 0.4, -2.05, 1.05);
  pot(-1, -0.16, -1.05, -2.9, 1.1);
  balcony(1, -1.7, -0.7, 2, 0);
  balcony(-1, -1.15, -2.9, 1.6, 0);

  // Bougainvillea let go over the right-hand house, which the sun reaches only through its leaves
  for (const [middle, top, long, many] of BUSHES) {
    for (let i = 0; i < many; i++) {
      const down = random() ** 1.6;
      const spread = (1 - down * 0.8) * 0.55;
      const at: Vec3 = [
        -0.04 - random() ** 1.5 * 0.34 * (1 - down * 0.6),
        top - down * long + (random() - 0.5) * 0.1,
        middle + (random() - 0.5) * 2 * spread + Math.sin(down * 6 + middle) * 0.1,
      ];
      const colours = patch(at[1], at[2]) + random() * 0.8 > 0.55 ? BRACTS : LEAVES;
      const paint = colours[Math.floor(random() * colours.length)]!;
      sprig(1, at, 0.7 + random() * 0.6, paint);
    }
  }

  let shut = 0;
  return {
    renderer: set.renderer(),
    random,
    box,
    rod,
    ball,
    set,
    /** Moves the houses to `next` metres from the middle of the street, and the doors to theirs. */
    arrange(next: number, at: Doors) {
      walls = next;
      for (const { id, side, past, y, z, door: through } of placed) {
        const [dy, dz] =
          through < 0
            ? [0, 0]
            : [at[through]![0] - doors[through]![0], at[through]![1] - doors[through]![1]];
        set.write(id, { position: [side * (walls + past), y + dy, z + dz] });
      }
    },
    /** Swings the shutters, from 0 open to 1 closed. */
    shutter(next: number) {
      if (Math.abs(next - shut) < 0.002) return;
      shut = next;
      for (const { id, side, end, open, leaf, hinge, past, y } of shutters) {
        const angle = open + (Math.PI - open) * shut;
        set.write(id, {
          position: [
            side * (walls + past - (Math.sin(angle) * leaf) / 2),
            y,
            hinge + end * Math.cos(angle) * (leaf / 2),
          ],
          rotation: turnY(side * end * angle),
        });
      }
    },
  };
}

export type Street = ReturnType<typeof createStreet>;
