// The printer, the desk it stands on and the wall behind it

import { instances, meshPool, shading } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';

/** Linear colours. */
const SHELL = [0.6, 0.04, 0.008] as const;
const CREAM = [0.86, 0.74, 0.52] as const;
const DARK = [0.03, 0.026, 0.03] as const;
const STEEL = [0.5, 0.47, 0.42] as const;
const OCHRE = d.vec3f(0.8, 0.4, 0.085);
const LAMP = [1.7, 0.16, 0.012] as const;

/** The printer's button: where its top is, and how far a tap may miss it. */
export const BUTTON = { at: [0.56, 0.02, 0.36], radius: 0.17 } as const;
/** Height of the head over the slot, where it prints. */
export const HEAD = 0.05;
/** How far the head runs to each side, off the paper. */
export const PARKED = 0.63;

/** The desk and the wall, one colour under a pool of lamp light. */
const Backdrop = instances.define('Backdrop', {
  material: (pixel, base) => {
    'use gpu';
    const at = pixel.point.position;
    const off = d.vec2f(at.x + 0.35, (at.y - 0.75) * 1.15 + at.z * 0.12);
    const pool = std.exp(-std.dot(off, off) * 0.42);
    const lit = shading.Material(base);
    lit.color = OCHRE * (0.3 + 0.85 * pool);
    return lit;
  },
});

export function createPrinter(root: TgpuRoot) {
  const pool = meshPool.create(root);
  const box = pool.add(
    meshes.roundedBox({ width: 1, height: 1, depth: 1, radius: 0.08, segments: 6 }),
  );
  const shell = pool.add(
    meshes.roundedBox({ width: 1.72, height: 0.7, depth: 1.14, radius: 0.15, segments: 12 }),
  );
  const can = pool.add(meshes.cylinder({ radius: 1, height: 1, radialSegments: 48 }));
  const pill = pool.add(meshes.capsule({ radius: 0.27, height: 1.02, segments: 12 }));
  const ball = pool.add(meshes.sphere({ radius: 1, segments: 32, rings: 20 }));

  const backdrop = instances.create(root, pool, { kind: Backdrop, capacity: 2 });
  backdrop.add(box, { position: [0, -1.22, 0], scale: [30, 1, 12], roughness: 0.9 });
  backdrop.add(box, { position: [0, 0, -2.6], scale: [30, 20, 1], roughness: 1 });

  const things = instances.create(root, pool, { capacity: 120 });
  things.add(shell, { position: [0, -0.38, 0.04], color: SHELL, roughness: 0.42 });
  // The drum the roll turns in, behind the slot
  things.add(pill, {
    position: [0, -0.1, -0.3],
    rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2],
    color: SHELL,
    roughness: 0.42,
  });
  things.add(box, {
    position: [0, -0.03, 0.0],
    scale: [1.36, 0.05, 0.17],
    color: DARK,
    roughness: 0.6,
  });
  // The blade
  things.add(box, {
    position: [0, -0.006, 0.034],
    scale: [1.06, 0.034, 0.016],
    color: STEEL,
    roughness: 0.3,
    metallic: 0.8,
  });
  for (let k = 0; k < 26; k++) {
    things.add(box, {
      position: [(k + 0.5) / 26 - 0.5, 0.01, 0.034],
      scale: [0.026, 0.026, 0.013],
      rotation: [0, 0, Math.sin(Math.PI / 8), Math.cos(Math.PI / 8)],
      color: STEEL,
      roughness: 0.3,
      metallic: 0.8,
    });
  }
  // The button in its well, and lamps beside a row of vents
  const [bx, , bz] = BUTTON.at;
  things.add(can, { position: [bx, -0.03, bz], scale: [0.165, 0.02, 0.165], color: DARK });
  const button = things.add(can, {
    position: [bx, 0, bz],
    scale: [0.14, 0.07, 0.14],
    color: CREAM,
    roughness: 0.35,
  });
  const light = things.add(ball, {
    position: [-0.66, -0.026, 0.36],
    scale: [0.028, 0.02, 0.028],
    color: DARK,
    emission: LAMP,
  });
  for (let k = 0; k < 7; k++) {
    things.add(box, {
      position: [-0.5 + k * 0.055, -0.028, 0.36],
      scale: [0.022, 0.012, 0.17],
      color: DARK,
      roughness: 0.8,
    });
  }
  // Louvres down its front, over a cream band
  for (let k = 0; k < 4; k++) {
    things.add(box, {
      position: [0, -0.24 - k * 0.06, 0.605],
      scale: [1.02 - k * 0.05, 0.022, 0.02],
      color: DARK,
      roughness: 0.8,
    });
  }
  things.add(box, {
    position: [0, -0.55, 0.6],
    scale: [1.46, 0.09, 0.03],
    color: CREAM,
    roughness: 0.4,
  });
  const head = things.add(box, {
    position: [PARKED, HEAD, 0.06],
    scale: [0.13, 0.085, 0.07],
    color: CREAM,
    roughness: 0.35,
  });
  const spark = things.add(box, {
    position: [PARKED, HEAD, 0.1],
    scale: [0.05, 0.012, 0.01],
    color: DARK,
    emission: LAMP,
  });

  let kept = '';

  return {
    drawings: [backdrop.renderer(), things.renderer()],
    casters: [things.renderer()],

    /** Places what moves: the head, the button from 0 up to 1 pressed, how bright the lamps
     * are, and how hard a tear jolts the head. */
    write(headAt: number, pressed: number, glow: number, jolt: number) {
      const key = `${headAt.toFixed(4)} ${pressed.toFixed(3)} ${glow.toFixed(2)} ${jolt.toFixed(3)}`;
      if (key === kept) return;
      kept = key;
      const emission = LAMP.map((c) => c * glow) as [number, number, number];
      const high = HEAD + jolt * Math.abs(Math.sin(jolt * 9)) * 0.06;
      things.write(head, { position: [headAt, high, 0.06] });
      things.write(spark, { position: [headAt, high - 0.012, 0.1], emission });
      things.write(light, {
        emission: LAMP.map((c) => c * (0.25 + 0.75 * glow)) as typeof emission,
      });
      things.write(button, { position: [bx, -pressed * 0.028, bz] });
    },
  };
}
