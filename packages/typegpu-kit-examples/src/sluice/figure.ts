// Little figures put together from balls, boards and pills, which move as one

import { instances, type meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { quat, vec3, type Vec3Arg } from 'wgpu-matrix';

export type Triple = readonly [number, number, number];

export interface Part {
  readonly shape: 'ball' | 'pill' | 'slab';
  readonly at: Triple;
  readonly scale: Triple;
  readonly color: Triple;
  /** Radians it leans back. */
  readonly lean?: number;
  /** Whether it turns with the engine. */
  readonly spins?: boolean;
  readonly roughness?: number;
}

export interface Pose {
  /** Middle of the figure in the world. */
  readonly at: readonly [number, number, number];
  readonly size: number;
  /** Radians up, around and over. */
  readonly pitch: number;
  readonly heading: number;
  readonly roll: number;
  readonly spin?: number;
  /** How far it is squashed, from 0. */
  readonly squash?: number;
}

export function createShapes(pool: meshPool.MeshPool) {
  return {
    ball: pool.add(meshes.sphere({ segments: 20, rings: 12 })),
    pill: pool.add(meshes.capsule({ radius: 0.5, height: 0.6, segments: 6 })),
    slab: pool.add(meshes.roundedBox({ radius: 0.24, segments: 3 })),
  };
}

export type Shapes = ReturnType<typeof createShapes>;

/** Puts the parts together, nose along -z. */
export function createFigure(things: instances.Instances, shapes: Shapes, parts: readonly Part[]) {
  const ids = parts.map(({ shape, color, roughness = 0.35 }) =>
    things.add(shapes[shape], { color: [...color], roughness }),
  );
  const facing = quat.create();
  const own = quat.create();
  const arm = vec3.create();

  return {
    pose({ at, size, pitch, heading, roll, spin = 0, squash = 0 }: Pose) {
      quat.fromEuler(pitch, heading, roll, 'yxz', facing);
      const wide = size * (1 + squash * 0.5);
      const tall = size * (1 - squash);
      parts.forEach((part, i) => {
        const [x, y, z] = part.at;
        vec3.set(x * wide, y * tall, z * wide, arm);
        vec3.transformQuat(arm as Vec3Arg, facing, arm);
        quat.copy(facing, own);
        if (part.lean) quat.rotateX(own, part.lean, own);
        if (part.spins) quat.rotateZ(own, spin, own);
        const [across, up, along] = part.scale;
        things.write(ids[i]!, {
          position: [arm[0]! + at[0], arm[1]! + at[1], arm[2]! + at[2]],
          rotation: [own[0]!, own[1]!, own[2]!, own[3]!],
          scale: [across * wide, up * tall, along * wide],
        });
      });
    },
  };
}
