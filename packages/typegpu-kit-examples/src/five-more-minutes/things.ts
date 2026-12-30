import type { instances, MeshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { srgbToLinear } from '@typegpu/color';
import { quat } from 'wgpu-matrix';
import { d, std } from 'typegpu';
import { FLOOR } from './layout.ts';
import type { Cloth, Wood } from './room.ts';

const paint = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));
const OAK = paint(0.8, 0.55, 0.35);
const TEAL = paint(0.24, 0.5, 0.48);
const CORAL = paint(0.93, 0.36, 0.24);
const BUTTER = paint(0.98, 0.78, 0.4);
const MILK = paint(0.97, 0.93, 0.87);
const COCOA = paint(0.3, 0.16, 0.12);
const BLUE = paint(0.42, 0.56, 0.78);

interface Kinds {
  readonly cloth: instances.Instances<typeof Cloth>;
  readonly wood: instances.Instances<typeof Wood>;
}

/** What stands round the bed: a nightstand with a lamp, books and a mug, a pouf, and slippers. */
export function addThings(pool: MeshPool, { cloth, wood }: Kinds) {
  const ball = pool.add(meshes.sphere({ radius: 1, segments: 40, rings: 28 }));
  const post = pool.add(meshes.cylinder({ radius: 1, height: 1, radialSegments: 40 }));
  const shade = pool.add(
    meshes.parametric(
      {
        at: (u, v) => {
          'use gpu';
          const angle = u * Math.PI * 2;
          // Down its outside and back up its inside
          const down = 1 - std.abs(v * 2 - 1);
          const radius = std.mix(0.62, 1, down) - std.step(0.501, v) * 0.08;
          return d.vec3f(std.cos(angle) * radius, 0.5 - down, std.sin(angle) * radius);
        },
      },
      { cols: 96, rows: 8 },
    ),
  );
  const slab = pool.add(
    meshes.roundedBox({ width: 0.62, height: 0.5, depth: 0.5, radius: 0.05, segments: 6 }),
  );
  const drawer = pool.add(
    meshes.roundedBox({ width: 0.5, height: 0.17, depth: 0.05, radius: 0.02, segments: 4 }),
  );
  const book = pool.add(
    meshes.roundedBox({ width: 0.3, height: 0.055, depth: 0.22, radius: 0.012, segments: 3 }),
  );
  const handle = pool.add(meshes.torus({ radius: 0.04, tube: 0.011 }));
  const pouf = pool.add(
    meshes.roundedBox({ width: 0.66, height: 0.36, depth: 0.6, radius: 0.16, segments: 10 }),
  );

  const x = -1.62;
  const z = -1.18;
  const top = FLOOR + 0.6;
  wood.add(slab, { position: [x, top - 0.25, z], color: OAK });
  for (const y of [-0.14, -0.35]) {
    wood.add(drawer, { position: [x, top + y, z + 0.25], color: OAK });
    wood.add(ball, { position: [x, top + y, z + 0.29], scale: 0.022, color: BUTTER });
  }
  for (const side of [-1, 1]) {
    wood.add(post, {
      position: [x + side * 0.24, FLOOR + 0.05, z + 0.18],
      scale: [0.025, 0.12, 0.025],
      color: OAK,
    });
  }
  const lamp = x - 0.1;
  wood.add(ball, { position: [lamp, top + 0.1, z], scale: [0.12, 0.11, 0.12], color: TEAL });
  wood.add(post, { position: [lamp, top + 0.24, z], scale: [0.014, 0.12, 0.014], color: BUTTER });
  cloth.add(shade, {
    position: [lamp, top + 0.4, z],
    scale: [0.2, 0.24, 0.2],
    color: BUTTER,
    wrinkle: 0.4,
  });
  wood.add(post, {
    position: [x + 0.18, top + 0.055, z + 0.1],
    scale: [0.052, 0.11, 0.052],
    color: CORAL,
  });
  wood.add(post, {
    position: [x + 0.18, top + 0.108, z + 0.1],
    scale: [0.044, 0.008, 0.044],
    color: COCOA,
  });
  wood.add(handle, {
    position: [x + 0.235, top + 0.055, z + 0.12],
    rotation: quat.fromEuler(Math.PI / 2, 0, 0, 'xyz'),
    color: CORAL,
  });

  cloth.add(pouf, {
    position: [1.72, FLOOR + 0.18, -1.02],
    rotation: quat.fromEuler(0, -0.25, 0, 'xyz'),
    color: BUTTER,
    wrinkle: 0.8,
  });
  for (const [k, color] of [BLUE, CORAL, MILK].entries()) {
    wood.add(book, {
      position: [1.7 + k * 0.012, FLOOR + 0.39 + k * 0.056, -1.02],
      rotation: quat.fromEuler(0, 0.25 - k * 0.3, 0, 'xyz'),
      color,
    });
  }

  // Kicked off on the way to bed: one the right way up, one not quite
  for (const [k, turn] of [-0.35, 0.5].entries()) {
    const at = [1.52 + k * 0.3, 0, 0.12 + k * 0.2] as const;
    const facing = quat.fromEuler(0, turn, 0, 'xyz');
    cloth.add(ball, {
      position: [at[0], FLOOR + 0.03, at[2]],
      rotation: facing,
      scale: [0.082, 0.032, 0.17],
      color: MILK,
      wrinkle: 1.5,
    });
    cloth.add(ball, {
      position: [at[0] + Math.sin(turn) * 0.07, FLOOR + 0.06, at[2] + Math.cos(turn) * 0.07],
      rotation: facing,
      scale: [0.088, 0.062, 0.105],
      color: CORAL,
      wrinkle: 1.5,
    });
    cloth.add(ball, {
      position: [at[0] + Math.sin(turn) * 0.1, FLOOR + 0.128, at[2] + Math.cos(turn) * 0.1],
      scale: 0.036,
      color: MILK,
      wrinkle: 3,
    });
  }
}
