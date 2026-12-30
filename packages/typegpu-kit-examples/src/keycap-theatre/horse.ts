import type { Bones, V3 } from './bones.ts';
import { Matter } from './palette.ts';

/** Keys in one of the horse's own units, of which it is about five long. */
const SIZE = 9.6;
/** Strides a second. */
const PACE = 1.3;
/** The head's own axes: its poll, then along the face and out of the forehead. */
const HEAD = { poll: [1.92, 1.2], slope: -0.66 } as const;
const [ALONG, DROP] = [Math.cos(HEAD.slope), Math.sin(HEAD.slope)];
const face = (u: number, v: number, z: number): V3 => [
  HEAD.poll[0] + u * ALONG - v * DROP,
  HEAD.poll[1] + u * DROP + v * ALONG,
  z,
];
const EYE = face(0.24, 0.08, 0.34);
export const EYE_AT = [EYE[0] * SIZE, EYE[1] * SIZE] as const;

interface Leg {
  readonly hip: V3;
  /** When it leaves the ground, as a share of a stride. */
  readonly phase: number;
  readonly hind: boolean;
  readonly far: boolean;
}
const LEGS: readonly Leg[] = [
  { hip: [-1.02, -0.12, -0.32], phase: 0.19, hind: true, far: true },
  { hip: [1.02, -0.22, -0.3], phase: 0.68, hind: false, far: true },
  { hip: [-1.1, -0.1, 0.3], phase: 0, hind: true, far: false },
  { hip: [0.92, -0.24, 0.3], phase: 0.53, hind: false, far: false },
];
/** The share of a stride at which a leg stands straight down. */
const DOWN = 0.25;
const FAR_TONE = -0.3;

const at = (p: V3, lift: number): V3 => [p[0] * SIZE, p[1] * SIZE, p[2] * SIZE + lift];
/** The end of a bone from `p` at an angle from straight down. */
const step = (p: V3, angle: number, length: number): V3 => [
  p[0] + Math.sin(angle) * length,
  p[1] - Math.cos(angle) * length,
  p[2],
];

/** Where the hooves struck since the last frame, in keys from the horse's middle. */
export type Strike = (x: number, y: number) => void;

/** The stride at the start, which has the horse stretched out when the camera has risen. */
const START = 0.79;

/** Poses a horse at full gallop, `lift` keys out of the board, and calls `strike` for each hoof. */
export function createHorse(bones: Bones, strike: Strike) {
  let stride = START;

  const limb = (
    a: V3,
    r0: number,
    b: V3,
    r1: number,
    matter: number,
    melt: number,
    tone: number,
    lift: number,
  ) => bones.add(at(a, lift), r0 * SIZE, at(b, lift), r1 * SIZE, matter, melt * SIZE, tone);

  return {
    /** Begins again at the stride that the clip begins with. */
    restart() {
      stride = START;
    },

    pose(dt: number, lift: number) {
      const before = stride;
      stride += dt * PACE;
      const turn = stride * Math.PI * 2;
      const bob = Math.cos(turn - 0.6) * 0.09;
      const pitch = Math.sin(turn - 0.2) * 0.085;
      const [c, s] = [Math.cos(pitch), Math.sin(pitch)];
      /** Rocks a point of the body with the gallop. */
      const rock = ([x, y, z]: V3): V3 => [x * c - y * s, x * s + y * c + bob, z];
      const { body, hair, dark } = Matter;

      for (const leg of LEGS) {
        const t = stride - leg.phase;
        const phase = t - Math.floor(t);
        const swing = Math.cos(phase * Math.PI * 2);
        const fold = phase > 0.5 ? Math.sin((phase - 0.5) * 2 * Math.PI) ** 1.4 : 0;
        const tone = leg.far ? FAR_TONE : 0;
        const hip = rock(leg.hip);
        const upper = leg.hind ? 0.08 + swing * 0.68 : 0.08 + swing * 0.86;
        const [l0, l1, l2] = leg.hind ? [0.72, 0.68, 0.32] : [0.76, 0.6, 0.28];
        // A hind leg's hock points back, and a foreleg's knee forward
        const lower = leg.hind ? upper - 0.4 - fold * 0.7 : upper - 0.04 - fold * 1.45;
        const foot = lower + (leg.hind ? 0.35 : 0.15) - fold * 0.6;
        const knee = step(hip, upper, l0);
        const ankle = step(knee, lower, l1);
        const hoof = step(ankle, foot, l2);
        const thick = leg.hind ? 0.36 : 0.26;
        limb(hip, thick, knee, 0.155, body, 0.16, tone, lift);
        limb(knee, 0.15, ankle, 0.115, body, 0.06, tone, lift);
        limb(ankle, 0.115, hoof, 0.15, dark, 0.02, tone, lift);

        const last = before - leg.phase - DOWN;
        if (Math.floor(last) !== Math.floor(t - DOWN)) strike(hoof[0] * SIZE, hoof[1] * SIZE);
      }

      limb(rock([-1.06, 0.1, 0]), 0.56, rock([-0.45, 0.04, 0]), 0.47, body, 0.24, 0, lift);
      limb(rock([-0.45, 0.04, 0]), 0.47, rock([0.92, 0.02, 0]), 0.57, body, 0.24, 0, lift);

      // The neck stretches against the body's rocking
      const nod = -pitch * 0.9 + Math.sin(turn + 0.5) * 0.05;
      const reach = ([x, y, z]: V3): V3 => {
        const [nc, ns] = [Math.cos(nod), Math.sin(nod)];
        const [dx, dy] = [x - 1.1, y - 0.3];
        return rock([1.1 + dx * nc - dy * ns, 0.3 + dx * ns + dy * nc, z]);
      };
      limb(reach([1.08, 0.24, 0]), 0.47, reach([1.88, 1.12, 0.04]), 0.28, body, 0.2, 0, lift);
      const skull = (a: V3, r0: number, b: V3, r1: number, melt: number, tone = 0) =>
        limb(reach(a), r0, reach(b), r1, body, melt, tone, lift);
      const ear = face(-0.1, 0.24, 0);
      skull(ear, 0.11, [ear[0] + 0.16, ear[1] + 0.42, 0], 0.045, 0.04, FAR_TONE);
      skull(face(0.02, 0.05, 0.06), 0.29, face(0.55, 0.03, 0.06), 0.23, 0.1);
      skull(face(0.55, 0.03, 0.06), 0.22, face(1.1, -0.02, 0.06), 0.175, 0.06);
      skull(face(0.1, -0.13, 0.08), 0.27, face(0.36, -0.14, 0.08), 0.19, 0.1);
      skull(face(1.08, -0.04, 0.08), 0.19, face(1.12, -0.09, 0.08), 0.17, 0.05);
      skull([ear[0] - 0.12, ear[1], 0.2], 0.12, [ear[0] - 0.1, ear[1] + 0.46, 0.24], 0.045, 0.04);

      for (let i = 0; i < 6; i++) {
        const k = i / 5;
        const root: V3 = reach([1.84 - k * 0.86, 1.4 - k * 0.8, 0.16]);
        const wave = Math.sin(turn * 1 - k * 2.4) * 0.16;
        const long = 0.62 + 0.18 * Math.sin(k * Math.PI);
        const mid: V3 = [root[0] - long * 0.55, root[1] + 0.12 + wave * 0.5, 0.2];
        const tip: V3 = [root[0] - long * 1.15, root[1] + 0.02 + wave * 1.5, 0.16];
        limb(root, 0.17, mid, 0.13, hair, 0.05, 0, lift);
        limb(mid, 0.13, tip, 0.035, hair, 0.03, 0, lift);
      }
      let last = rock([-1.6, 0.34, 0.05]);
      for (let i = 0; i < 5; i++) {
        const wave = Math.sin(turn - i * 0.85);
        const next: V3 = [last[0] - 0.36, last[1] + 0.1 - i * 0.06 + wave * 0.13, 0.05];
        const width = [0.12, 0.19, 0.22, 0.19, 0.12, 0.03];
        limb(last, width[i]!, next, width[i + 1]!, hair, 0.05, 0, lift);
        last = next;
      }

      const eye = reach(EYE);
      limb(eye, 0.12, eye, 0.12, dark, 0, 0, lift);
      const nostril = reach(face(1.12, 0.02, 0.24));
      limb(nostril, 0.06, nostril, 0.06, dark, 0, 0, lift);
    },
  };
}
