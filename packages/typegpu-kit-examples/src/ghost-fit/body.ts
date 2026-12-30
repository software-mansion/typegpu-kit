// The wearer nobody sees: a skeleton posed on the CPU and the round cones the cloth rests on

import { quat, vec3, type Quat, type Vec3 } from 'math';
import { d } from 'typegpu';

/** Bones, each turning about its joint, parents before children. */
export const BONES = [
  'pelvis',
  'spine',
  'chest',
  'head',
  'upperArmL',
  'forearmL',
  'upperArmR',
  'forearmR',
  'thighL',
  'shinL',
  'footL',
  'thighR',
  'shinR',
  'footR',
] as const;
export type BoneName = (typeof BONES)[number];
export const boneOf = (name: BoneName) => BONES.indexOf(name);

/** Joints of a 178 cm body in its fitting pose, arms 45 degrees out, facing +z, in metres. */
const REST: Record<BoneName, Vec3> = {
  pelvis: [0, 0.97, 0],
  spine: [0, 1.05, -0.005],
  chest: [0, 1.2, -0.01],
  head: [0, 1.5, -0.01],
  upperArmL: [0.172, 1.42, -0.01],
  forearmL: [0.37, 1.222, -0.01],
  upperArmR: [-0.172, 1.42, -0.01],
  forearmR: [-0.37, 1.222, -0.01],
  thighL: [0.085, 0.93, 0],
  shinL: [0.1, 0.5, 0.01],
  footL: [0.1, 0.09, -0.02],
  thighR: [-0.085, 0.93, 0],
  shinR: [-0.1, 0.5, 0.01],
  footR: [-0.1, 0.09, -0.02],
};
export const restOf = (name: BoneName) => REST[name];

const WRIST: Vec3 = [0.547, 1.045, -0.01];
/** Lengths of the upper arm, the forearm, the thigh and the shin. */
const [UPPER, FORE, THIGH, SHIN] = [
  vec3.distance(REST.upperArmL, REST.forearmL),
  vec3.distance(REST.forearmL, WRIST),
  vec3.distance(REST.thighL, REST.shinL),
  vec3.distance(REST.shinL, REST.footL),
];
/** The directions of the arm and leg segments at rest, and which way their joints bend. */
const ARM_REST = { L: [Math.SQRT1_2, -Math.SQRT1_2, 0], R: [-Math.SQRT1_2, -Math.SQRT1_2, 0] };
const BACK: Vec3 = [0, 0, -1];
const AHEAD: Vec3 = [0, 0, 1];

interface RestCone {
  readonly bone: BoneName;
  readonly a: Vec3;
  readonly b: Vec3;
  readonly ra: number;
  readonly rb: number;
}

const cone = (bone: BoneName, a: Vec3, b: Vec3, ra: number, rb = ra): RestCone => ({
  bone,
  a,
  b,
  ra,
  rb,
});
/** A cone across the body's middle. */
const across = (bone: BoneName, half: number, y: number, z: number, r: number) =>
  cone(bone, [-half, y, z], [half, y, z], r);
const mirrored = ({ bone, a, b, ra, rb }: RestCone): RestCone[] => [
  { bone, a, b, ra, rb },
  {
    bone: bone.replace(/L$/, 'R') as BoneName,
    a: [-a[0], a[1], a[2]],
    b: [-b[0], b[1], b[2]],
    ra,
    rb,
  },
];

/** The body at rest: hips, waist, ribs, shoulders, neck and limbs. */
export const CONES: readonly RestCone[] = [
  across('pelvis', 0.068, 0.95, -0.005, 0.105),
  across('pelvis', 0.055, 0.91, -0.045, 0.095),
  across('spine', 0.036, 1.1, 0, 0.08),
  across('chest', 0.058, 1.24, 0, 0.102),
  across('chest', 0.05, 1.285, 0.034, 0.083),
  across('chest', 0.095, 1.36, -0.015, 0.082),
  ...mirrored(cone('chest', [0, 1.465, -0.025], [0.155, 1.425, -0.012], 0.052, 0.054)),
  cone('head', [0, 1.46, -0.015], [0, 1.57, 0.01], 0.051),
  cone('head', [0, 1.65, 0], [0, 1.7, 0.02], 0.088, 0.092),
  ...mirrored(cone('upperArmL', REST.upperArmL, REST.forearmL, 0.052, 0.041)),
  ...mirrored(cone('forearmL', REST.forearmL, WRIST, 0.041, 0.027)),
  ...mirrored(cone('forearmL', WRIST, [0.61, 0.98, -0.005], 0.03, 0.024)),
  ...mirrored(cone('thighL', REST.thighL, REST.shinL, 0.086, 0.056)),
  ...mirrored(cone('shinL', REST.shinL, REST.footL, 0.055, 0.037)),
  ...mirrored(cone('footL', [0.1, 0.06, -0.02], [0.105, 0.035, 0.13], 0.045, 0.03)),
];

/** Radii of the slip worn under a skirt, one more cone after `CONES`, that keeps it from the legs. */
const SLIP = [0.085, 0.06] as const;
/** Metres a full breath adds to the ribs. */
const BREATH = 0.007;
/** How closely the cones blend into one skin, per metre. */
export const BLEND = 60;

/** Distance from `p` to the body at rest, and the way out of it into `out`. */
export function restDistance(p: ArrayLike<number>, out: Vec3) {
  let sum = 0;
  out[0] = out[1] = out[2] = 0;
  for (const { a, b, ra, rb } of CONES) {
    const x = b[0] - a[0];
    const y = b[1] - a[1];
    const z = b[2] - a[2];
    const px = p[0]! - a[0];
    const py = p[1]! - a[1];
    const pz = p[2]! - a[2];
    const t = Math.min(1, Math.max(0, (px * x + py * y + pz * z) / (x * x + y * y + z * z)));
    const dx = px - x * t;
    const dy = py - y * t;
    const dz = pz - z * t;
    const length = Math.hypot(dx, dy, dz) || 1e-6;
    const weight = Math.exp(-(length - ra - (rb - ra) * t) * BLEND);
    sum += weight;
    out[0] += (dx / length) * weight;
    out[1] += (dy / length) * weight;
    out[2] += (dz / length) * weight;
  }
  vec3.normalize(out, out);
  return -Math.log(sum) / BLEND;
}

/** The body's pose: angles in radians, places in metres. */
export interface Pose {
  /** Where it stands and which way it faces. */
  x: number;
  z: number;
  turn: number;
  /** The pelvis from its place over `x` and `z`: aside, up and ahead; then its turns. */
  hips: Vec3;
  /** Lean ahead, twist and list of the pelvis, then of the spine over it. */
  tilt: Vec3;
  bend: Vec3;
  /** Lean ahead, twist and list of the head. */
  nod: Vec3;
  /** Wrists from the chest joint, and the way each elbow points, in the chest's axes. */
  handL: Vec3;
  handR: Vec3;
  elbowL: Vec3;
  elbowR: Vec3;
  /** Ankles from `x` and `z` on the floor, in the body's axes, and the feet's pitch. */
  footL: Vec3;
  footR: Vec3;
  pitchL: number;
  pitchR: number;
  /**
   * A place in the body's axes that a hand takes hold of, whatever the chest does, and how far it
   * has gone there: up to 1 for the left hand, down to -1 for the right.
   */
  grasp: Vec3;
  grasping: number;
  /** How firmly the hands smooth the cloth, from 0 to 1. */
  hands: number;
  /** How full the lungs are, from -1 to 1. */
  breath: number;
}

export const Cone = d.struct({ a: d.vec4f, b: d.vec4f }).$name('Cone');
/** A bone's turn, where its joint is, and where that joint rests. */
export const Bone = d.struct({ turn: d.vec4f, at: d.vec3f, rest: d.vec3f }).$name('Bone');
const CONE_FLOATS = 8;
const BONE_FLOATS = 12;

const euler = (out: Quat, [lean, twist, list]: Vec3) => {
  quat.setAxisAngle(out, [0, 1, 0], twist);
  quat.multiply(out, out, quat.setAxisAngle(quat.create(), [0, 0, 1], list));
  return quat.multiply(out, out, quat.setAxisAngle(quat.create(), [1, 0, 0], lean));
};

/** The turn that takes a segment along `from`, bending toward `bent`, to `to` bending toward `pole`. */
function aligned(out: Quat, from: Vec3, bent: Vec3, to: Vec3, pole: Vec3) {
  quat.rotationTo(out, from, to);
  const now = vec3.transformQuat(vec3.create(), bent, out);
  const side = vec3.cross(vec3.create(), to, now);
  const wanted = vec3.scaleAndAdd(vec3.create(), pole, to, -vec3.dot(pole, to));
  const angle = Math.atan2(vec3.dot(wanted, side), vec3.dot(wanted, now));
  return quat.multiply(out, quat.setAxisAngle(quat.create(), to, angle), out);
}

const other = ([x, y, z]: Vec3): Vec3 => [-x, y, z];

/** The body posed: each bone's turn and joint, then the cones and bones packed for the GPU. */
export function createBody() {
  const turns = BONES.map(() => quat.create());
  const joints = BONES.map((name) => vec3.clone(REST[name]));
  const index = Object.fromEntries(BONES.map((name, i) => [name, i])) as Record<BoneName, number>;
  const local = vec3.create();
  const facing = quat.create();
  const own = quat.create();
  let breath = 0;

  const at = (bone: BoneName, rest: ArrayLike<number>, out: Vec3) => {
    const i = index[bone];
    const joint = REST[bone];
    vec3.set(out, rest[0]! - joint[0], rest[1]! - joint[1], rest[2]! - joint[2]);
    return vec3.add(out, vec3.transformQuat(out, out, turns[i]!), joints[i]!);
  };

  /** Hangs `bone` from `parent`, turned by `angles` from it. */
  const hang = (bone: BoneName, parent: BoneName, angles: Vec3, share: number) => {
    at(parent, REST[bone], joints[index[bone]]!);
    euler(own, [angles[0] * share, angles[1] * share, angles[2] * share]);
    quat.multiply(turns[index[bone]]!, turns[index[parent]]!, own);
  };

  /** Bends a two-bone limb so its end reaches `target`, its joint toward `pole`. */
  const reach = (
    upper: BoneName,
    lower: BoneName,
    [first, second]: readonly [number, number],
    along: Vec3,
    alongLower: Vec3,
    bent: Vec3,
    target: Vec3,
    pole: Vec3,
  ) => {
    const start = joints[index[upper]]!;
    const way = vec3.sub(vec3.create(), target, start);
    const full = (first + second) * 0.998;
    const length = Math.min(full, Math.max(Math.abs(first - second) + 0.02, vec3.length(way)));
    vec3.normalize(way, way);
    const out = vec3.scaleAndAdd(vec3.create(), pole, way, -vec3.dot(pole, way));
    vec3.normalize(out, out);
    const along1 = (first * first + length * length - second * second) / (2 * length);
    const off = Math.sqrt(Math.max(0, first * first - along1 * along1));
    const joint = joints[index[lower]]!;
    vec3.scaleAndAdd(joint, vec3.scaleAndAdd(joint, start, way, along1), out, off);
    const end = vec3.scaleAndAdd(vec3.create(), start, way, length);
    const a = vec3.normalize(vec3.create(), vec3.sub(vec3.create(), joint, start));
    const b = vec3.normalize(vec3.create(), vec3.sub(vec3.create(), end, joint));
    aligned(turns[index[upper]]!, along, bent, a, out);
    aligned(turns[index[lower]]!, alongLower, bent, b, out);
    return end;
  };

  const thighRest = vec3.normalize(vec3.create(), vec3.sub(vec3.create(), REST.shinL, REST.thighL));
  const shinRest = vec3.normalize(vec3.create(), vec3.sub(vec3.create(), REST.footL, REST.shinL));
  const target = vec3.create();
  const pole = vec3.create();

  return {
    /** Where the point `rest` of a bone in the fitting pose is now. */
    at,

    pose(pose: Pose) {
      breath = pose.breath;
      quat.setAxisAngle(facing, [0, 1, 0], pose.turn);
      const root: Vec3 = [pose.x, 0, pose.z];
      const pelvis = joints[index.pelvis]!;
      vec3.set(local, pose.hips[0], REST.pelvis[1] + pose.hips[1], pose.hips[2]);
      vec3.add(pelvis, vec3.transformQuat(pelvis, local, facing), root);
      quat.multiply(turns[index.pelvis]!, facing, euler(own, pose.tilt));
      hang('spine', 'pelvis', pose.bend, 0.5);
      hang('chest', 'spine', pose.bend, 0.5);
      hang('head', 'chest', pose.nod, 1);

      const chest = turns[index.chest]!;
      for (const side of ['L', 'R'] as const) {
        const arm = side === 'L' ? 'upperArmL' : 'upperArmR';
        at('chest', REST[arm], joints[index[arm]]!);
        const hand = side === 'L' ? pose.handL : pose.handR;
        vec3.add(target, vec3.transformQuat(target, hand, chest), joints[index.chest]!);
        const taking = Math.max(0, side === 'L' ? pose.grasping : -pose.grasping);
        vec3.add(local, vec3.transformQuat(local, pose.grasp, facing), root);
        vec3.lerp(target, target, local, taking);
        vec3.transformQuat(pole, side === 'L' ? pose.elbowL : pose.elbowR, chest);
        const along = ARM_REST[side] as Vec3;
        const lower = side === 'L' ? 'forearmL' : 'forearmR';
        reach(arm, lower, [UPPER, FORE], along, along, BACK, target, pole);

        const leg = side === 'L' ? 'thighL' : 'thighR';
        const shin = side === 'L' ? 'shinL' : 'shinR';
        const foot = side === 'L' ? 'footL' : 'footR';
        at('pelvis', REST[leg], joints[index[leg]]!);
        const step = side === 'L' ? pose.footL : pose.footR;
        vec3.add(target, vec3.transformQuat(target, step, facing), root);
        vec3.transformQuat(pole, AHEAD, turns[index.pelvis]!);
        const thigh = side === 'L' ? thighRest : other(thighRest);
        const calf = side === 'L' ? shinRest : other(shinRest);
        const ankle = reach(leg, shin, [THIGH, SHIN], thigh, calf, AHEAD, target, pole);
        vec3.copy(joints[index[foot]]!, ankle);
        const pitch = side === 'L' ? pose.pitchL : pose.pitchR;
        quat.multiply(turns[index[foot]]!, facing, euler(own, [pitch, 0, 0]));
      }
    },

    /** Packs the cones and the slip, as `Cone` lays them out, from float `from` of `out`. */
    packCones(out: Float32Array, from: number) {
      CONES.forEach(({ bone, a, b, ra, rb }, i) => {
        const base = from + i * CONE_FLOATS;
        const swell = bone === 'chest' ? breath * BREATH : 0;
        out.set(at(bone, a, local), base);
        out[base + 3] = ra + swell;
        out.set(at(bone, b, local), base + 4);
        out[base + 7] = rb + swell;
      });
      // The slip: from between the thighs to between the ankles, wherever they are
      const base = from + CONES.length * CONE_FLOATS;
      out.set(at('pelvis', [0, 0.84, 0], local), base);
      out[base + 3] = SLIP[0];
      vec3.lerp(local, joints[index.footL]!, joints[index.footR]!, 0.5);
      out.set(local, base + 4);
      out[base + 7] = SLIP[1];
    },

    /** Packs the bones, as `Bone` lays them out, from float `from` of `out`. */
    packBones(out: Float32Array, from: number) {
      BONES.forEach((name, i) => {
        const base = from + i * BONE_FLOATS;
        out.set(turns[i]!, base);
        out.set(joints[i]!, base + 4);
        out.set(REST[name], base + 8);
      });
    },
  };
}
export type Body = ReturnType<typeof createBody>;
export const FLOATS = {
  cones: (CONES.length + 1) * CONE_FLOATS,
  bones: BONES.length * BONE_FLOATS,
};
