import { mat4 } from 'wgpu-matrix';
import { PART } from './parts.ts';
import { place, type Builder, type Material } from './shapes.ts';

const INK: Material = { tone: 0.16, line: 0.0075, lineTone: 1 };
const SNOW: Material = { tone: 1, line: 0.007 };
const COAL: Material = { tone: 0, glow: 1 };
const PAPER: Material = { tone: 1, glow: 1 };
const HALF = Math.PI / 2;

/** Where the dog's legs hang from its body, front then back, left then right. */
export const HIPS = [
  [0.075, 0.075, 0.034],
  [0.075, 0.075, -0.034],
  [-0.085, 0.075, 0.034],
  [-0.085, 0.075, -0.034],
] as const;
/** Where its neck and tail join. */
export const NECK = [0.105, 0.15, 0] as const;
export const RUMP = [-0.12, 0.135, 0] as const;
/** Where its ears fold, and where it holds the stick, from its neck. */
export const EARS = [-0.008, 0.085, 0] as const;
export const MOUTH = [0.092, -0.004, 0] as const;

/** Three balls of snow, each turning about its middle, and a hat. */
function addSnowman(build: Builder) {
  build.into(PART.snowBase);
  build.ball([0.115, 0.1, 0.115], SNOW);
  build.into(PART.snowMiddle);
  build.ball([0.086, 0.078, 0.086], SNOW);
  for (const y of [0.028, -0.018]) build.ball([0.011, 0.011, 0.011], COAL, place(0, y, 0.083), 3);
  for (const s of [-1, 1]) {
    const arm = mat4.multiply(place(s * 0.075, 0.02, 0), mat4.rotationZ(-s * 1.05));
    build.cone(0.008, 0.006, 0.13, COAL, arm, 6);
  }
  build.into(PART.snowHead);
  build.ball([0.064, 0.06, 0.064], { ...SNOW, tone: 1.5 });
  for (const s of [-1, 1])
    build.ball([0.0135, 0.015, 0.0135], COAL, place(s * 0.024, 0.014, 0.055), 4);
  build.cone(0.014, 0.002, 0.075, { tone: 0.35, line: 0.004 }, place(0, -0.004, 0.055, 0, HALF), 8);
  build.into(PART.hat);
  build.cone(0.082, 0.082, 0.014, { ...INK, tone: 0.1 }, place(0, 0, 0), 18);
  build.cone(0.054, 0.05, 0.085, { ...INK, tone: 0.1 }, place(0, 0.01, 0), 18);
  build.cone(0.0565, 0.0555, 0.018, PAPER, place(0, 0.016, 0), 18);
}

/** A black terrier with a white eye and a stick wider than it is long. It faces +x. */
function addDog(build: Builder) {
  build.into(PART.dogBody);
  build.ball([0.098, 0.068, 0.062], INK, place(-0.035, 0.122, 0));
  build.ball([0.074, 0.076, 0.064], INK, place(0.055, 0.128, 0));
  build.ball([0.052, 0.058, 0.05], INK, place(0.092, 0.168, 0, 0, 0, -0.4));
  build.cone(0.056, 0.054, 0.024, PAPER, place(0.082, 0.158, 0, 0, 0, -0.7), 14);

  // A square head with a beard and pricked ears
  build.into(PART.dogHead);
  build.ball([0.064, 0.06, 0.062], INK, place(0.02, 0.045, 0));
  build.box([0.075, 0.05, 0.066], INK, place(0.082, 0.024, 0));
  build.box([0.05, 0.045, 0.058], INK, place(0.084, -0.014, 0, 0, 0, 0.2));
  build.ball(
    [0.018, 0.016, 0.02],
    { tone: 0, glow: 1, line: 0.005, lineTone: 1 },
    place(0.12, 0.049, 0),
    4,
  );
  for (const s of [-1, 1]) {
    build.ball([0.02, 0.023, 0.014], PAPER, place(0.058, 0.066, s * 0.046), 6);
    build.ball([0.0095, 0.011, 0.007], COAL, place(0.067, 0.064, s * 0.058), 4);
  }
  build.into(PART.dogEars);
  for (const s of [-1, 1]) {
    build.solid(
      [
        [-0.024, 0, 0.012],
        [0.024, 0, 0.012],
        [0.024, 0, -0.012],
        [-0.024, 0, -0.012],
        [0.012, 0.062, 0.006],
        [0.03, 0.056, 0.006],
        [0.03, 0.056, -0.006],
        [0.012, 0.062, -0.006],
      ],
      [
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [1, 2, 6, 5],
        [3, 0, 4, 7],
        [4, 5, 6, 7],
        [3, 2, 1, 0],
      ],
      INK,
      place(0, 0, s * 0.036, 0, s * 0.25),
    );
  }
  build.into(PART.stick);
  const stick = { tone: 0.62, line: 0.007 };
  build.cone(0.0125, 0.0105, 0.46, stick, place(0, 0, -0.23, 0, HALF), 8);
  build.cone(0.007, 0.005, 0.075, stick, place(0, 0.004, 0.12, 0, HALF * 0.35), 6);

  build.into(PART.dogTail);
  build.cone(0.021, 0.012, 0.085, INK, place(0, 0, 0, 0, 0, 0.35), 8);
  PART.dogLegs.forEach((part) => {
    build.into(part);
    build.cone(0.025, 0.027, 0.09, INK, place(0, -0.09, 0), 8);
    build.ball([0.034, 0.018, 0.028], INK, place(0.009, -0.074, 0), 5);
  });
}

/** The dog's skeleton, in the frames of its body and head. */
function addBones(build: Builder) {
  const bone: Material = { tone: 0, glow: 1, line: 0.006, lineTone: 1 };
  build.into(PART.bones);
  build.cone(0.012, 0.012, 0.24, bone, place(0.11, 0.15, 0, 0, 0, HALF), 8);
  for (const x of [0.075, 0.04, 0.005, -0.03]) {
    for (const s of [-1, 1])
      build.cone(0.008, 0.007, 0.085, bone, place(x, 0.075, s * 0.045, 0, -s * 0.55), 6);
  }
  for (const [x, , z] of HIPS) {
    build.cone(0.01, 0.01, 0.13, bone, place(x, 0.01, z), 6);
    build.ball([0.018, 0.012, 0.014], bone, place(x + 0.006, 0.01, z), 4);
    build.ball([0.016, 0.014, 0.016], bone, place(x, 0.075, z), 4);
  }
  build.cone(0.01, 0.004, 0.15, bone, place(-0.12, 0.145, 0, 0, 0, 0.7), 6);
  build.into(PART.boneHead);
  build.ball([0.056, 0.05, 0.046], bone, place(0.018, 0.034, 0));
  build.box([0.075, 0.026, 0.04], bone, place(0.08, 0.028, 0));
  build.box([0.06, 0.014, 0.034], bone, place(0.072, -0.012, 0, 0, 0, -0.18));
  for (const s of [-1, 1])
    build.ball([0.018, 0.019, 0.012], PAPER, place(0.04, 0.042, s * 0.038), 5);
}

/** A paper sun with a face of spikes, a cloud and its bolt. */
function addSky(build: Builder) {
  build.into(PART.sun);
  build.ball([0.13, 0.13, 0.13], { tone: 1, glow: 1, line: 0.012 });
  for (let i = 0; i < 12; i++) {
    const turn = (i / 12) * Math.PI * 2;
    const at = mat4.multiply(mat4.rotationZ(turn), place(0, 0.165, 0));
    build.cone(0.036, 0.003, i % 2 ? 0.075 : 0.12, { tone: 1, glow: 1, line: 0.009 }, at, 8);
  }
  build.into(PART.cloud);
  const puff: Material = { tone: 0.95, line: 0.009 };
  for (const [x, y, z, r] of [
    [0, 0, 0, 0.15],
    [-0.17, -0.03, 0.01, 0.11],
    [0.17, -0.025, 0, 0.12],
    [0.07, 0.07, -0.02, 0.12],
    [-0.08, 0.05, 0.02, 0.11],
    [0.29, -0.05, 0, 0.07],
    [-0.27, -0.055, 0, 0.065],
  ] as const)
    build.ball([r, r * 0.82, r], puff, place(x, y, z));
  build.into(PART.bolt);
  const zig = [
    [-0.02, 0],
    [0.075, 0],
    [0.03, -0.12],
    [0.09, -0.12],
    [-0.055, -0.36],
    [-0.015, -0.17],
    [-0.075, -0.17],
  ] as const;
  // Two halves, since a solid must be convex for its outline
  const slab = (list: readonly number[]) => {
    const n = list.length;
    const corners = [0.02, -0.02].flatMap((z) => list.map((i) => [...zig[i]!, z] as const));
    const front = list.map((_, i) => n - 1 - i);
    const back = list.map((_, i) => n + i);
    const sides = list.map((_, i) => [i, (i + 1) % n, ((i + 1) % n) + n, i + n]);
    build.solid(corners, [front, back, ...sides], { tone: 1, glow: 1, line: 0.013 });
  };
  slab([0, 1, 2, 5, 6]);
  slab([2, 3, 4, 5]);
}

/**
 * Adds everything in the globe that comes loose or takes the stage. Returns the first vertex of
 * the bones, and of what hangs in the sky.
 */
export function addCast(build: Builder) {
  addSnowman(build);
  addDog(build);
  const bones = build.count;
  addBones(build);
  const sky = build.count;
  addSky(build);
  return { bones, sky };
}
