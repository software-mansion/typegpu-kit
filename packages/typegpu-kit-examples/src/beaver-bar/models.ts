// The model railway's models: trees, houses, logs, the cotton cloud and the Done button

import { instances, materials, meshPool, type Instances } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import type { Inject } from '@typegpu/kit/inject';
import { perlin2d, perlin3d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { quat, vec3, type Quat, type QuatArg } from 'wgpu-matrix';
import { courseAt, DAM, DEPTH, FARM, LENGTH } from './relief.ts';

/** What a model is made of. */
const STUFF = { paint: 0, bark: 1, leaves: 2, wall: 3, roof: 4, cotton: 5, button: 6 } as const;

const Model = instances.define('Model', {
  host: { stuff: d.f32 },
  deform: (vertex, row) => {
    'use gpu';
    const moved = meshes.Vertex(vertex);
    if (row.stuff === STUFF.leaves || row.stuff === STUFF.cotton) {
      // Cotton keeps its lumps as the cloud moves, and every tree has its own
      const cotton = row.stuff === STUFF.cotton;
      const own = std.select(row.position * 5, row.scale * 41, cotton);
      const lump = perlin3d.sample(vertex.position * 3.1 + own);
      moved.position = vertex.position * (1 + lump * 0.3);
    }
    return moved;
  },
  material: (pixel, base) => {
    'use gpu';
    const row = pixel.instance;
    const inverse = d.vec4f(row.rotation.xyz * -1, row.rotation.w);
    const local = instances.rotate(inverse, pixel.point.position - row.position);
    const facing = instances.rotate(inverse, pixel.point.normal);
    const color = d.vec3f(base.color);

    if (row.stuff === STUFF.bark) {
      // Rings on the sawn ends, furrows along the rest
      const out = std.length(local.xz) / row.scale.x;
      if (std.abs(facing.y) > 0.7) {
        const wobble = perlin2d.sample(local.xz * 14 + row.position.xy) * 0.09;
        const ring = std.sin((out + wobble) * 34) * 0.5 + 0.5;
        const wood = std.mix(d.vec3f(0.72, 0.46, 0.2), d.vec3f(0.5, 0.27, 0.1), ring * 0.7);
        return materials.matte(std.mix(wood, color * 0.6, std.smoothstep(0.86, 0.93, out)));
      }
      const around = std.atan2(local.z, local.x);
      const groove = perlin2d.sample(d.vec2f(around * 5, local.y * 5 + row.position.y * 3));
      const fleck = perlin2d.sample(d.vec2f(around * 13, local.y * 26));
      return materials.matte(color * std.saturate(0.75 + groove * 0.75 + fleck * 0.4));
    }
    if (row.stuff === STUFF.leaves) {
      const p = pixel.point.position;
      const tuft = perlin3d.sample(p * 34) * 0.55 + perlin3d.sample(p * 78) * 0.45;
      const under = std.smoothstep(-0.9, 0.7, facing.y);
      return materials.matte(color * std.max(0.5 + under * 0.55 + tuft * 0.5, 0.28));
    }
    if (row.stuff === STUFF.cotton) {
      // Tufts stand out of the wool, and it turns blue below
      const lump = perlin3d.sample((local / row.scale) * 3.1 + row.scale * 41);
      const wool = perlin3d.sample(local * 13) * 0.6 + perlin3d.sample(local * 34) * 0.4;
      const below = std.smoothstep(0.35, -0.9, facing.y);
      const shade = std.saturate(0.8 + lump * 0.55 + wool * 0.4) * (1 - below * 0.35);
      const soft = materials.matte(
        color * std.mix(d.vec3f(0.62, 0.72, 0.9), d.vec3f(1), shade) * shade,
      );
      soft.emission = soft.color * 0.22;
      return soft;
    }
    if (row.stuff === STUFF.wall && facing.y > 0.7) {
      // Joists over a dark room, seen once the roof is gone
      const rim = std.max(std.abs(local.x / row.scale.x), std.abs(local.z / row.scale.z));
      const joist = std.step(std.abs(std.abs(local.x / row.scale.x) - 0.15), 0.035);
      const attic = std.mix(d.vec3f(0.025, 0.018, 0.014), d.vec3f(0.36, 0.2, 0.09), joist);
      return materials.matte(std.mix(attic, color, std.step(0.43, rim)));
    }
    if (row.stuff === STUFF.wall) {
      const across = std.select(
        local.x / row.scale.x,
        local.z / row.scale.z,
        std.abs(facing.x) > 0.7,
      );
      const up = local.y / row.scale.y;
      const panes = d.vec2f(std.abs(std.abs(across) - 0.24), std.abs(up - 0.02));
      const window = std.max(panes.x / 0.1, panes.y / 0.17);
      const door = std.max(std.abs(across) / 0.085, std.abs(up + 0.24) / 0.27);
      const frame = std.step(window, 1.35) + std.step(door, 1.2);
      let painted = std.mix(color, d.vec3f(0.85, 0.8, 0.7), std.saturate(frame));
      painted = std.mix(painted, d.vec3f(0.03, 0.05, 0.09), std.step(window, 1));
      painted = std.mix(painted, d.vec3f(0.1, 0.16, 0.13), std.step(door, 1));
      const board = std.smoothstep(0.1, 0.02, std.fract(up * 9 + 0.5)) * (1 - std.saturate(frame));
      return materials.matte(painted * (1 - board * 0.3));
    }
    if (row.stuff === STUFF.roof) {
      const tile = std.fract(d.vec2f(local.z * 26, (local.x + local.y) * 32));
      const gap = std.smoothstep(0.86, 0.98, std.max(tile.x, tile.y));
      return materials.matte(color * (1.05 - gap * 0.45));
    }
    if (row.stuff === STUFF.button) {
      return materials.glossy(color, 0.22);
    }
    return materials.glossy(color, 0.5);
  },
});

type Vec3 = [number, number, number];
type Id = ReturnType<Instances<typeof Model>['add']>;
export interface Turned {
  x: number;
  y: number;
  z: number;
  pitch: number;
  yaw: number;
  roll: number;
}
/** A log and its twigs, each with its place on the log. */
export type LogParts = readonly { readonly id: Id; readonly at: Vec3; readonly turn: Quat }[];

/** Evenly scattered numbers from 0 to 1. */
const spread = (i: number, k: number) =>
  (0.5 + i * [0.7548776662, 0.5698402909, 0.618033988][k]!) % 1;

export const CLOTH = {
  off: [0.5, 0.47, 0.41] as Vec3,
  on: [0.0, 0.2, 0.95] as Vec3,
};
/** The Done button's hinge, and half its size. */
export const DONE = { x: DAM.x, y: 0.21, z: DEPTH / 2 + 0.15, wide: 0.66, tall: 0.225 } as const;

const PUFFS: readonly (readonly [number, number, number, number])[] = [
  [0, 0, 0, 0.36],
  [-0.34, -0.06, 0.05, 0.27],
  [0.36, -0.05, 0.02, 0.29],
  [-0.62, -0.1, 0, 0.18],
  [0.66, -0.11, 0.02, 0.19],
  [0.15, 0.2, -0.06, 0.25],
  [-0.17, 0.17, 0.08, 0.22],
  [0.18, -0.08, 0.22, 0.19],
  [-0.14, -0.08, 0.24, 0.17],
  [0.46, 0.11, 0.1, 0.15],
  [-0.46, 0.08, 0.12, 0.14],
  [0.02, 0.31, 0.08, 0.14],
  [0.78, -0.16, 0.06, 0.11],
  [-0.75, -0.15, 0.05, 0.11],
  [0.46, -0.11, 0.2, 0.14],
  [-0.4, -0.12, 0.2, 0.13],
];

const turned = (yaw: number) => quat.fromEuler(0, yaw, 0, 'xyz');

export function createModels(
  root: TgpuRoot,
  { noise, height }: { noise: Inject; height: (x: number, z: number) => number },
) {
  const pool = meshPool.create(root);
  const ball = pool.add(meshes.icosphere({ radius: 1, segments: 10 }));
  const box = pool.add(meshes.box({ width: 1, height: 1, depth: 1 }));
  const rod = pool.add(meshes.cylinder({ radius: 1, height: 1, radialSegments: 24 }));
  const pill = pool.add(
    meshes.capsule({ radius: DONE.tall, height: (DONE.wide - DONE.tall) * 2, segments: 12 }),
  );
  const fir = pool.add(
    meshes.parametric(
      {
        at: (u, v) => {
          'use gpu';
          const tier = v * 3.999;
          const down = std.fract(tier);
          const step = std.floor(tier);
          const angle = u * Math.PI * 2;
          const tooth = 1 + std.sin(angle * 9 + step * 2) * 0.12 * down;
          const wide = (0.12 + down * 0.88) * (0.4 + step * 0.2) * tooth;
          const y = 1 - (step + down * 1.25) * 0.235;
          return d.vec3f(std.sin(angle) * wide, y, std.cos(angle) * wide);
        },
      },
      { cols: 26, rows: 24 },
    ),
  );
  const things = instances.create(root, pool, { kind: Model, capacity: 700 });
  const add = (
    mesh: typeof ball,
    stuff: number,
    position: Vec3,
    scale: Vec3,
    color: Vec3,
    rotation: QuatArg = [0, 0, 0, 1],
  ) =>
    things.add(mesh, {
      stuff,
      position,
      scale,
      color,
      rotation: rotation,
      roughness: 0.9,
    });

  const tree = (x: number, z: number, size: number, conifer: boolean, tint: number) => {
    const y = height(x, z);
    add(
      rod,
      STUFF.bark,
      [x, y + size * 0.16, z],
      [size * 0.09, size * 0.42, size * 0.09],
      [0.2, 0.12, 0.07],
    );
    if (conifer) {
      const dark: Vec3 = [0.05 + tint * 0.03, 0.14 + tint * 0.05, 0.05];
      add(
        fir,
        STUFF.leaves,
        [x, y + size * 0.28, z],
        [size * 0.4, size * 1.25, size * 0.4],
        dark,
        turned(tint * 6),
      );
      return;
    }
    const leaf: Vec3 = [0.1 + tint * 0.12, 0.18 + tint * 0.04, 0.035];
    add(ball, STUFF.leaves, [x, y + size * 0.72, z], [size * 0.44, size * 0.4, size * 0.44], leaf);
    add(
      ball,
      STUFF.leaves,
      [x + size * 0.24, y + size * 0.58, z + size * 0.12],
      [size * 0.28, size * 0.26, size * 0.28],
      leaf,
    );
  };

  /** The parts of the last house's roof: where they sit on it and how they are turned. */
  let roof: LogParts = [];
  const house = (x: number, z: number, size: number, yaw: number, paint: Vec3, tiles: Vec3) => {
    const y = height(x, z) - 0.01;
    const turn = turned(yaw);
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    const at = (dx: number, dy: number, dz: number): Vec3 => [
      x + (dx * c + dz * s) * size,
      y + dy * size,
      z + (dz * c - dx * s) * size,
    ];
    add(box, STUFF.wall, at(0, 0.5, 0), [size * 1.5, size, size], paint, turn);
    // A box on its edge is a gable roof, its lower half inside the walls
    const gable = quat.mul(turn, quat.fromEuler(Math.PI / 4, 0, 0, 'xyz'));
    const tiled: Vec3 = [size * 1.64, size * 0.78, size * 0.78];
    const stack: Vec3 = [size * 0.2, size * 0.75, size * 0.2];
    const top = at(0, 0.98, 0);
    const chimney = at(0.42, 1.6, -0.12);
    const from = (part: Vec3): Vec3 => [part[0] - x, part[1] - top[1], part[2] - z];
    roof = [
      { id: add(box, STUFF.roof, top, tiled, tiles, gable), at: from(top), turn: gable },
      {
        id: add(box, STUFF.wall, chimney, stack, [0.42, 0.2, 0.14], turn),
        at: from(chimney),
        turn,
      },
    ];
    return top[1];
  };

  house(0.55, -0.72, 0.17, -0.3, [0.78, 0.7, 0.52], [0.52, 0.13, 0.06]);
  house(1.0, -0.86, 0.15, 0.2, [0.75, 0.55, 0.25], [0.45, 0.12, 0.06]);
  house(0.2, -0.98, 0.16, 0.5, [0.55, 0.62, 0.62], [0.4, 0.1, 0.05]);
  const farm: Vec3 = [0.82, 0.76, 0.62];
  const roofHome = house(FARM.x, FARM.z, 0.34, 0.32, farm, [0.4, 0.022, 0.012]);
  const farmRoof = roof;

  for (let i = 0; i < 420; i++) {
    const x = (spread(i, 0) - 0.5) * (LENGTH - 0.5);
    const z = (spread(i, 1) - 0.5) * (DEPTH - 0.3);
    const tint = spread(i, 2);
    const y = height(x, z);
    const river = Math.abs(z - courseAt(x));
    if (river < 0.4 || (x > 2.4 && z > 0.05) || Math.hypot(x - DAM.x, z) < 0.85) continue;
    if (
      Math.hypot(x - FARM.x, z - FARM.z) < 0.5 ||
      (Math.abs(x - 0.6) < 0.8 && Math.abs(z + 0.85) < 0.3)
    )
      continue;
    const plain = x > -1.1 && z > -0.9;
    if (y > 1.55 || (plain && tint < 0.84) || (!plain && tint < 0.3)) continue;
    // Where the lake would leave only the crown to float, nothing grows
    if (plain && y < 0.84) continue;
    const high = x < -1.4 || z < -0.95;
    tree(
      x,
      z,
      (high ? 0.2 : 0.17) * (0.8 + spread(i + 7, 2) * 0.55),
      high && spread(i + 3, 0) < 0.72,
      spread(i + 11, 1),
    );
  }

  // Cotton wool
  const puffs = PUFFS.map(([, , , r]) =>
    add(ball, STUFF.cotton, [0, 0, 0], [r, r * 0.92, r], [0.95, 0.96, 0.98]),
  );
  // on a wire that slides along the back of the bar
  const RAIL = -DEPTH / 2 - 0.1;
  const post = add(rod, STUFF.paint, [0, 0, 0], [0.02, 1, 0.02], [0.8, 0.74, 0.62]);
  const boom = add(
    rod,
    STUFF.paint,
    [0, 0, 0],
    [0.016, 1, 0.016],
    [0.5, 0.46, 0.4],
    quat.fromEuler(Math.PI / 2, 0, 0, 'xyz'),
  );

  const button = add(
    pill,
    STUFF.button,
    [DONE.x, DONE.y + DONE.tall, DONE.z],
    [1, 1, 0.5],
    CLOTH.off,
  );
  for (const side of [-1, 1]) {
    add(
      rod,
      STUFF.paint,
      [DONE.x + side * (DONE.wide * 0.62), DONE.y - 0.03, DONE.z - 0.035],
      [0.022, 0.16, 0.022],
      [0.75, 0.72, 0.66],
    );
  }

  const renderer = things.renderer();
  const place = (parts: LogParts, position: Vec3, rotation: QuatArg) => {
    for (const { id, at, turn } of parts) {
      things.write(id, {
        position: vec3.add(vec3.transformQuat(at, rotation), position),
        rotation: quat.mul(rotation, turn),
      });
    }
  };

  return {
    drawing: renderer.pipe(noise),

    /** A log along its own y, with its twigs and a few leaves left on. */
    addLog(radius: number, length: number, tone: number): LogParts {
      const bark: Vec3 = [0.34 + tone * 0.14, 0.18 + tone * 0.07, 0.085];
      const parts: { id: Id; at: Vec3; turn: Quat }[] = [
        {
          id: add(rod, STUFF.bark, [0, -9, 0], [radius, length, radius], bark),
          at: [0, 0, 0],
          turn: quat.identity(),
        },
      ];
      for (let k = 0; k < 4; k++) {
        const side = k % 2 ? 1 : -1;
        const up = (spread(k + tone * 40, 0) - 0.5) * length * 0.75;
        const reach = 0.3 + spread(k + tone * 30, 1) * 0.35;
        const turn = quat.fromEuler(
          side * (0.5 + spread(k, 2) * 0.7),
          0,
          (spread(k + tone * 20, 1) - 0.5) * 1.6,
          'xyz',
        );
        const middle = vec3.transformQuat([0, reach * 0.4, 0], turn);
        const at: Vec3 = [middle[0]! - radius * 0.5, up + middle[1]!, middle[2]! + radius * 0.7];
        parts.push({
          id: add(rod, STUFF.bark, [0, -9, 0], [0.02, reach, 0.02], [0.3, 0.17, 0.09]),
          at,
          turn,
        });
        if (k > 1) continue;
        const tip = vec3.transformQuat([0, reach * 0.9, 0], turn);
        const leaf: Vec3 = [0.12, 0.25, 0.035];
        parts.push({
          id: add(ball, STUFF.leaves, [0, -9, 0], [0.075, 0.045, 0.06], leaf),
          at: [tip[0]! - radius * 0.5, up + tip[1]!, tip[2]! + radius * 0.7],
          turn,
        });
      }
      return parts;
    },
    placeLog: place,

    /** The farmhouse roof's height on its walls. */
    roofHome,
    /** Puts the farmhouse's roof somewhere, turned from how it sat. */
    placeRoof({ x, y, z, pitch, yaw, roll }: Turned) {
      place(farmRoof, [x, y, z], quat.fromEuler(pitch, yaw, roll, 'xyz'));
    },

    placeCloud(x: number, y: number, z: number, time: number, dark: number) {
      puffs.forEach((id, k) => {
        const [dx, dy, dz] = PUFFS[k]!;
        const bob = Math.sin(time * 1.3 + k * 1.7) * 0.012;
        const shade = 0.95 - dark * 0.42;
        things.write(id, {
          position: [x + dx, y + dy + bob, z + dz],
          color: [shade, shade * 1.01, shade * 1.05],
        });
      });
      things.write(post, { position: [x, y / 2 - 0.08, RAIL], scale: [0.012, y - 0.13, 0.012] });
      things.write(boom, {
        position: [x, y - 0.16, (RAIL + z) / 2],
        scale: [0.012, z - RAIL, 0.012],
      });
    },

    /** Turns the button about its lower edge: 0 stands, above it falls towards the viewer. */
    placeButton(angle: number, lit: number) {
      const mix = (a: number, b: number) => a + (b - a) * lit;
      things.write(button, {
        position: [
          DONE.x,
          DONE.y + Math.cos(angle) * DONE.tall,
          DONE.z + Math.sin(angle) * DONE.tall,
        ],
        rotation: quat.mul(
          quat.fromEuler(angle, 0, 0, 'xyz'),
          quat.fromEuler(0, 0, Math.PI / 2, 'xyz'),
        ),
        color: CLOTH.off.map((off, k) => mix(off, CLOTH.on[k]!)) as Vec3,
      });
    },
  };
}

export type Models = ReturnType<typeof createModels>;
