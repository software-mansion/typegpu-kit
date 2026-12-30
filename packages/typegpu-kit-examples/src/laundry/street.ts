// The street the washing hangs across: two rows of plastered houses with windows, shutters, pots
// and tiled eaves, and a town with a bell tower at its end

import { instances, shading, type meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { perlin2d } from '@typegpu/noise';
import { mulberry32 } from 'math/random';
import { d, std, type TgpuRoot } from 'typegpu';
import { hexToLinearRgb } from './colours.ts';

/** What `Stone` paints a thing as. */
export const FINISH = { plain: 0, plaster: 1, slats: 2, tile: 3, leaf: 4, glass: 5, fur: 6 } as const;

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
const LEAF = colour('#3f7d34');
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

export interface StreetOptions {
  readonly pool: meshPool.MeshPool;
  /** Windows on the left where washing comes out: the height and depth of their middles. */
  readonly doors: readonly (readonly [y: number, z: number])[];
}

export function createStreet(root: TgpuRoot, { pool, doors }: StreetOptions) {
  const seed = mulberry32.create(11);
  const random = () => mulberry32.sample(seed);
  const box = pool.add(meshes.box({ width: 1, height: 1, depth: 1 }));
  const rod = pool.add(meshes.cylinder({ radius: 0.5, height: 1, radialSegments: 14 }));
  const ball = pool.add(meshes.icosphere({ radius: 0.5, segments: 3 }));
  const set = instances.create(root, pool, { kind: Stone, capacity: 2600 });
  type Model = typeof box;

  /** What moves with a wall as the street gets wider: its id, side and distance past the wall. */
  const placed: { id: ReturnType<typeof set.add>; side: number; past: number; y: number; z: number }[] =
    [];
  const shutters: { id: ReturnType<typeof set.add>; side: number; way: number; open: number }[] = [];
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
    placed.push({ id, side, past, y, z });
    return id;
  };

  const pot = (side: number, past: number, y: number, z: number, size: number) => {
    add(rod, side, [past, y + 0.09 * size, z], [0.2 * size, 0.18 * size, 0.2 * size], POT, 0);
    add(rod, side, [past, y + 0.175 * size, z], [0.235 * size, 0.035 * size, 0.235 * size], POT, 0);
    for (let i = 0; i < 9; i++) {
      const [a, b, c] = [random() - 0.5, random(), random() - 0.5];
      const wide = (0.13 + random() * 0.1) * size;
      const at: Vec3 = [past + a * 0.24 * size, y + (0.22 + b * 0.17) * size, z + c * 0.3 * size];
      add(ball, side, at, [wide, wide * 0.75, wide], LEAF, FINISH.leaf);
    }
    for (let i = 0; i < 7; i++) {
      const [a, b, c] = [random() - 0.5, random(), random() - 0.5];
      const at: Vec3 = [past + a * 0.3 * size, y + (0.3 + b * 0.2) * size, z + c * 0.38 * size];
      const petal = PETALS[Math.floor(Math.abs(z) * 7) % PETALS.length]!;
      add(ball, side, at, [0.055 * size, 0.05 * size, 0.055 * size], petal, FINISH.leaf);
    }
  };

  const window = (side: number, y: number, z: number, high: number, wide: number, house: House) => {
    const face = house.back;
    add(box, side, [face + 0.02, y, z], [0.1, high, wide], DARK, FINISH.glass, undefined, 0.35);
    for (const end of [-1, 1]) {
      add(box, side, [face, y, z + end * (wide / 2 + 0.05)], [0.12, high + 0.2, 0.1], TRIM, 0);
      const hinge = z + end * (wide / 2 + 0.06);
      const leaf = wide * 0.52;
      const open = 0.16 + random() * 0.3;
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
      shutters.push({ id, side, way: end, open });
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
  for (const [y, z] of doors) window(-1, y, z, 1.75, 1.0, LEFT[0]!);
  window(-1, -2.9, -2.2, 1.25, 0.9, LEFT[0]!);
  window(1, 1.15, -1.95, 1.5, 0.9, RIGHT[0]!);
  window(1, -1.0, -0.6, 1.3, 0.9, RIGHT[0]!);
  pot(1, -0.14, 0.4, -2.05, 1.05);
  pot(-1, -0.16, -1.05, -2.9, 1.1);
  balcony(1, -1.7, -0.7, 2, 0);
  balcony(-1, -1.15, -2.9, 1.6, 0);

  // The town at the end of the street, and its bell tower
  const town = (x: number, z: number, wide: number, top: number, coat: string) => {
    set.add(box, {
      position: [x, (top - 9) / 2, z],
      scale: [wide, top + 9, 4],
      color: [...colour(coat)] as [number, number, number],
      finish: FINISH.plaster,
    });
    set.add(box, {
      position: [x, top + 0.1, z],
      scale: [wide + 0.4, 0.35, 4.5],
      color: [...TILE] as [number, number, number],
      finish: FINISH.tile,
    });
    for (let k = 0; k < 3; k++) {
      for (let floor = 0; floor < 4; floor++) {
        const at: [number, number, number] = [
          x + (k - 1) * wide * 0.3,
          top - 1.25 - floor * 2,
          z + 2.02,
        ];
        set.add(box, {
          position: at,
          scale: [0.62, 1.15, 0.06],
          color: [...DARK] as [number, number, number],
          finish: FINISH.plain,
        });
        for (const side of [-1, 1]) {
          set.add(box, {
            position: [at[0] + side * 0.5, at[1], at[2]],
            scale: [0.34, 1.15, 0.1],
            color: [...colour(k % 2 ? '#2a7568' : '#35618f')] as [number, number, number],
            finish: FINISH.slats,
          });
        }
      }
    }
  };
  town(-4.2, -27, 4.4, 1.3, '#efc08a');
  town(0.9, -30, 4.6, -1.4, '#e89c7c');
  town(5.2, -27, 4.4, 0.4, '#f3d8ae');
  town(-1.4, -36, 6, 0.5, '#dcab93');
  town(4.4, -38, 6, -0.4, '#f0bd7d');
  const tower = (part: Model, y: number, scale: Vec3, coat: d.v3f, turned = 0) => {
    set.add(part, {
      position: [-1.35, y, -33],
      rotation: turnY(turned),
      scale: [...scale] as [number, number, number],
      color: [coat.x, coat.y, coat.z],
      finish: FINISH.plaster,
    });
  };
  tower(box, 2, [2.1, 11, 2.1], colour('#f1cf9b'));
  tower(box, 7.6, [2.5, 0.25, 2.5], TRIM);
  for (const x of [-1, 1]) {
    for (const z of [-1, 1]) {
      set.add(box, {
        position: [-1.35 + x * 0.82, 8.5, -33 + z * 0.82],
        scale: [0.42, 1.7, 0.42],
        color: [...colour('#f1cf9b')] as [number, number, number],
        finish: FINISH.plaster,
      });
    }
  }
  tower(box, 9.45, [2.5, 0.25, 2.5], TRIM);
  tower(ball, 9.6, [2.1, 2.7, 2.1], colour('#4f9a94'));
  tower(rod, 11.3, [0.06, 1, 0.06], IRON);
  tower(ball, 8.35, [0.75, 0.9, 0.75], colour('#6b4a2a'));
  set.add(box, {
    position: [0, -9, -10],
    scale: [16, 0.4, 60],
    color: [...colour('#a98d74')] as [number, number, number],
    finish: FINISH.plaster,
  });

  return {
    renderer: set.renderer(),
    box,
    rod,
    ball,
    set,
    /** Moves the houses to `next` metres from the middle of the street. */
    widen(next: number) {
      if (next === walls) return;
      walls = next;
      for (const { id, side, past, y, z } of placed) {
        set.write(id, { position: [side * (walls + past), y, z] });
      }
    },
  };
}

export type Street = ReturnType<typeof createStreet>;
