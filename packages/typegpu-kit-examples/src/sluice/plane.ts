// The silly thing airplane mode lifts: a frog in a toy plane. It waits by its row, takes off when
// the water comes, circles over the page and lands when the water leaves

import { clock, type instances, type meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { quat, vec3, type Vec3Arg } from 'wgpu-matrix';
import { AIRPLANE, terraceOf, type Plan } from './layout.ts';

type Triple = readonly [number, number, number];

interface Part {
  readonly shape: 'ball' | 'pill' | 'slab' | 'disc';
  readonly at: Triple;
  readonly scale: Triple;
  readonly color: Triple;
  readonly turn?: Triple;
  readonly spins?: boolean;
  readonly shine?: number;
}

const RED: Triple = [0.72, 0.045, 0.03];
const CREAM: Triple = [0.9, 0.8, 0.62];
const FROG: Triple = [0.2, 0.52, 0.07];
const BELLY: Triple = [0.62, 0.75, 0.25];
const INK: Triple = [0.015, 0.015, 0.02];
const WHITE: Triple = [0.9, 0.9, 0.86];
const GOLD: Triple = [0.9, 0.5, 0.06];

/** The plane, nose along -z, with its frog, in units of its length. */
const PARTS: readonly Part[] = [
  { shape: 'pill', at: [0, 0, 0], scale: [0.3, 1, 0.28], turn: [Math.PI / 2, 0, 0], color: RED },
  { shape: 'ball', at: [0, 0, -0.46], scale: [0.27, 0.26, 0.2], color: CREAM },
  { shape: 'slab', at: [0, 0.03, -0.12], scale: [1.35, 0.055, 0.32], color: CREAM },
  { shape: 'slab', at: [-0.52, 0.035, -0.12], scale: [0.16, 0.057, 0.325], color: RED },
  { shape: 'slab', at: [0.52, 0.035, -0.12], scale: [0.16, 0.057, 0.325], color: RED },
  { shape: 'slab', at: [0, 0.03, 0.47], scale: [0.5, 0.045, 0.18], color: CREAM },
  { shape: 'slab', at: [0, 0.15, 0.49], scale: [0.045, 0.26, 0.17], color: RED },
  { shape: 'slab', at: [0, 0, -0.585], scale: [0.62, 0.06, 0.02], color: INK, spins: true },
  { shape: 'ball', at: [0, 0, -0.59], scale: [0.09, 0.09, 0.1], color: GOLD },
  { shape: 'ball', at: [-0.2, -0.17, -0.18], scale: [0.07, 0.14, 0.14], color: INK },
  { shape: 'ball', at: [0.2, -0.17, -0.18], scale: [0.07, 0.14, 0.14], color: INK },
  // The pilot
  { shape: 'ball', at: [0, 0.17, 0.1], scale: [0.26, 0.24, 0.24], color: FROG },
  { shape: 'ball', at: [0, 0.32, 0.05], scale: [0.36, 0.25, 0.3], color: FROG },
  { shape: 'ball', at: [0, 0.285, 0.0], scale: [0.3, 0.16, 0.25], color: BELLY },
  { shape: 'ball', at: [-0.12, 0.43, 0.03], scale: [0.145, 0.145, 0.145], color: FROG },
  { shape: 'ball', at: [0.12, 0.43, 0.03], scale: [0.145, 0.145, 0.145], color: FROG },
  { shape: 'ball', at: [-0.125, 0.46, -0.005], scale: [0.115, 0.11, 0.115], color: WHITE, shine: 0.1 },
  { shape: 'ball', at: [0.125, 0.46, -0.005], scale: [0.115, 0.11, 0.115], color: WHITE, shine: 0.1 },
  { shape: 'ball', at: [-0.125, 0.485, -0.045], scale: [0.06, 0.06, 0.05], color: INK, shine: 0.1 },
  { shape: 'ball', at: [0.125, 0.485, -0.045], scale: [0.06, 0.06, 0.05], color: INK, shine: 0.1 },
  { shape: 'slab', at: [0, 0.2, 0.08], scale: [0.29, 0.07, 0.27], color: GOLD },
  { shape: 'slab', at: [0.06, 0.2, 0.32], scale: [0.09, 0.03, 0.3], color: GOLD },
];
export const PLANE_PARTS = PARTS.length;

/** Depth over the lip that starts the engine. */
const FLOWS = 0.03;
/** Seconds of water before take-off. */
const WARMING = 0.9;
/** Seconds of a round over the page. */
const ROUND = 7.5;
const HEIGHT = 1.35;

export function createPlane(things: instances.Instances, pool: meshPool.MeshPool) {
  const shapes = {
    ball: pool.add(meshes.sphere({ segments: 20, rings: 12 })),
    pill: pool.add(meshes.capsule({ radius: 0.5, height: 0.6, segments: 6 })),
    slab: pool.add(meshes.roundedBox({ radius: 0.24, segments: 3 })),
    disc: pool.add(meshes.cylinder({ radialSegments: 24 })),
  };
  const ids = PARTS.map(({ shape, color, shine }) =>
    things.add(shapes[shape], { color, roughness: shine ?? 0.35 }),
  );

  let warm = 0;
  let aloft = 0;
  let round = 0;
  let spin = 0;
  const at = vec3.create();
  const facing = quat.create();
  const own = quat.create();
  const arm = vec3.create();
  const scale = vec3.create();

  return {
    /** Whether it is off the ground, from 0 to 1. */
    get aloft() {
      return aloft;
    },
    update(dt: number, plan: Plan, depth: number, seconds: number) {
      const flows = depth > FLOWS;
      warm = Math.max(0, Math.min(WARMING, warm + (flows ? dt : -dt * 2)));
      const flying = warm >= WARMING;
      aloft += ((flying ? 1 : 0) - aloft) * clock.ease(dt, flying ? 0.9 : 1.6);
      if (aloft < 0.004 && !flying) round = 0;
      else round += (dt / ROUND) * Math.min(1, aloft * 2.5);
      spin += dt * (5 + 45 * Math.max(aloft, warm / WARMING)) * (warm > 0 || aloft > 0.01 ? 1 : 0);

      // From its stand onto a round over the page
      const size = 0.98 * Math.max(0.72, plan.unit);
      const stand = [plan.stand[0] - plan.width / 2, plan.stand[1] - plan.height / 2] as const;
      const angle = round * Math.PI * 2;
      const wide = plan.width * 0.36;
      const deep = plan.height * 0.3;
      const over = [
        stand[0] + (Math.cos(angle + 0.5) * wide - stand[0]) * 1,
        Math.sin(angle + 0.5) * deep,
      ] as const;
      const lift = aloft * aloft * (3 - 2 * aloft);
      at[0] = stand[0] + (over[0] - stand[0]) * lift;
      at[2] = stand[1] + (over[1] - stand[1]) * lift;
      at[1] = terraceOf(AIRPLANE) + 0.26 * size + lift * HEIGHT + Math.sin(seconds * 2.3) * 0.05 * lift;

      const ahead = Math.atan2(-Math.sin(angle + 0.5) * wide, Math.cos(angle + 0.5) * deep);
      const parked = -2.0;
      const turn = Math.atan2(Math.sin(ahead + Math.PI - parked), Math.cos(ahead + Math.PI - parked));
      const heading = parked + turn * Math.min(1, aloft * 1.6);
      quat.fromEuler(0.1 * lift, heading, 0.3 * lift + Math.sin(seconds * 1.9) * 0.05 * lift, 'yxz', facing);

      PARTS.forEach((part, i) => {
        vec3.scale(part.at as Vec3Arg, size, arm);
        vec3.transformQuat(arm, facing, arm);
        vec3.add(arm, at, arm);
        quat.copy(facing, own);
        if (part.turn) quat.rotateX(own, part.turn[0], own);
        if (part.spins) quat.rotateZ(own, spin, own);
        vec3.scale(part.scale as Vec3Arg, size, scale);
        things.write(ids[i]!, {
          position: [arm[0]!, arm[1]!, arm[2]!],
          rotation: [own[0]!, own[1]!, own[2]!, own[3]!],
          scale: [scale[0]!, scale[1]!, scale[2]!],
        });
      });
    },
  };
}
