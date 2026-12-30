// Light and water drawn as dots alone: where there is no dot, what lies behind shows

import { shading, type meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std } from 'typegpu';
import { Bit, look, WRAP } from './bits.ts';
import { TABLE } from './device.ts';
import { dotted, Mapped } from './dots.ts';
import { addPart, standing, type Bits, type Quat } from './rig.ts';
import type { Vec3 } from './shapes.ts';

/** Half the beam's angle, as a slope, and where it starts and ends in shares of its reach. */
const BEAM = { slope: 0.21, from: 0.03, share: 0.6 };
const REACH = 4.6;

/** Paper where the dots of `share` lie, which wane as the share does. */
const inDots = (point: shading.Point, base: shading.Material, share: number) => {
  'use gpu';
  const uv = point.uv;
  const place = Mapped({ at: uv, dx: std.dpdx(uv), dy: std.dpdy(uv) });
  const dots = dotted(place, std.saturate(share), look.$.spacing);
  return shading.Shaded({ point, material: base, coverage: dots });
};

/** A plane whose uv is half its own x and z, clear of the uv that marks an outline. */
const deform = (vertex: d.InferGPU<typeof meshes.Vertex>) => {
  'use gpu';
  const flat = meshes.Vertex(vertex);
  flat.uv = vertex.position.xz * 0.49;
  return flat;
};

/** A lighthouse's beam along +z, level with its lamp. */
const beam: meshPool.Surface = {
  deform,
  show: (point, _where, base) => {
    'use gpu';
    const at = point.uv / 0.49;
    const along = at.y;
    const aside = std.abs(at.x) / std.max(along, 1e-3) / BEAM.slope;
    const lit = (1 - aside * aside) * (1 - along) * std.smoothstep(BEAM.from, 0.06, along);
    return inDots(point, base, std.select(d.f32(0), lit * BEAM.share, along > 0));
  },
};

/** Rings running outwards and waning, `grain.x` seconds old. */
const ripple: meshPool.Surface = {
  deform,
  show: (point, _where, base, row) => {
    'use gpu';
    const age = Bit.grain(row).x;
    const r = std.length(point.uv) / 0.49;
    const front = 1 - std.exp(-age * 1.9);
    const behind = (front - r) * 13;
    const wave = std.pow(std.saturate(0.5 + 0.5 * std.cos(behind * 1.9)), 3);
    const train = std.step(0, behind + 0.5) * std.exp(-std.max(behind, 0) * 0.32);
    const wane = std.smoothstep(1.5, 0.35, age);
    return inDots(point, base, wave * train * wane);
  },
};

const NOWHERE = standing([0, 0, 0], 0);
const MIDDLE: Vec3 = [0, 0, 0];

/** Adds the lighthouse's beam and room for `rings` ripples. */
export function createDecals(bits: Bits, pool: meshPool.MeshPool, rings: number) {
  const plain = { size: 1, wrap: WRAP.plain, tone: 1 };
  const beams = pool.add(meshes.plane({ width: 2, depth: 2 }), { surface: beam });
  const water = pool.add(meshes.plane({ width: 2, depth: 2 }), { surface: ripple });
  const light = addPart(bits, beams, plain);
  const ripples = Array.from({ length: rings }, () => ({
    part: addPart(bits, water, plain),
    at: MIDDLE,
    age: Infinity,
    size: 1,
  }));
  let next = 0;

  return {
    /** Points the beam from a lamp at `at` along `turned`'s z, `shown` of its reach. */
    light(at: Vec3, turned: Quat, shown: number) {
      light.put(shown > 0.01 ? standing(at, REACH * shown, turned) : NOWHERE, MIDDLE);
    },
    /** Starts rings at a point of the table. */
    drop(x: number, z: number, size: number) {
      const ring = ripples[next++ % rings]!;
      ring.at = [x, TABLE + 0.012 + (next % rings) * 0.002, z];
      ring.age = 0;
      ring.size = size;
    },
    update(dt: number) {
      for (const ring of ripples) {
        ring.age += dt;
        const shown = ring.age < 1.5;
        ring.part.put(shown ? standing(ring.at, ring.size) : NOWHERE, MIDDLE);
        if (shown) ring.part.grain(ring.age, 0, 0);
      }
    },
  };
}
export type Decals = ReturnType<typeof createDecals>;
