import { d } from 'typegpu';
import { GOLD, moodAt } from './day.ts';

type Vec = readonly [number, number, number];

/** How the sitter holds itself, in metres and radians. A is its right wing, on the picture's left. */
interface Pose {
  readonly centre: Vec;
  readonly size: Vec;
  readonly bend: Vec;
  readonly head: Vec;
  /** Turned to the side, up, and tilted. */
  readonly turn: Vec;
  readonly elbowA: Vec;
  readonly handA: Vec;
  readonly elbowB: Vec;
  readonly handB: Vec;
  readonly kneeA: Vec;
  readonly kneeB: Vec;
  readonly footA: Vec;
  readonly footB: Vec;
  /** Upper lids, lower lids, beak and puddle, 0 to 1. */
  readonly face: readonly [number, number, number, number];
  readonly gaze: readonly [number, number];
  /** How far the tail and the crest are spread, and lean back, in radians. */
  readonly tail: readonly [number, number];
  readonly crest: readonly [number, number];
}

const HARSH: Pose = {
  centre: [0, 0.93, 0],
  size: [0.39, 0.42, 0.42],
  bend: [-0.02, 1.4, 0.1],
  head: [0.02, 1.68, 0.16],
  turn: [0.22, -0.1, -0.12],
  elbowA: [-0.52, 0.86, 0.06],
  handA: [-0.42, 0.6, 0.12],
  elbowB: [0.6, 1.42, 0.16],
  handB: [0.12, 1.96, 0.42],
  kneeA: [-0.15, 0.3, 0.03],
  kneeB: [0.15, 0.3, 0.03],
  footA: [-0.15, 0.03, 0],
  footB: [0.17, 0.03, 0],
  face: [0.62, 0.8, 0.15, 0],
  gaze: [0.05, 0],
  tail: [0.1, 1.9],
  crest: [0.12, 1.5],
};
const MELTED: Pose = {
  centre: [0.26, 0.3, 0],
  size: [0.5, 0.31, 0.46],
  bend: [-0.26, 1.42, 0.06],
  head: [-0.66, 0.42, 0.46],
  turn: [-0.05, -0.05, 0.55],
  elbowA: [-0.4, 0.1, 0.26],
  handA: [-1.16, 0.03, 0.3],
  elbowB: [0.86, 0.14, 0.2],
  handB: [1.34, 0.03, 0.42],
  kneeA: [0.02, 0.14, 0.5],
  kneeB: [0.46, 0.14, 0.5],
  footA: [-0.08, 0.04, 0.88],
  footB: [0.6, 0.04, 0.84],
  face: [0.6, 0.15, 1, 1],
  gaze: [-0.1, 0.32],
  tail: [0.35, 1.85],
  crest: [0.6, 1.75],
};
const PROUD: Pose = {
  centre: [-0.04, 1.0, 0],
  size: [0.37, 0.46, 0.4],
  bend: [-0.2, 1.52, -0.02],
  head: [0.05, 1.93, 0.12],
  turn: [0.62, 0.2, -0.1],
  elbowA: [-0.68, 1.34, 0.02],
  handA: [-0.24, 1.82, -0.04],
  elbowB: [0.68, 1.06, 0.04],
  handB: [0.36, 0.78, 0.24],
  kneeA: [-0.12, 0.3, 0.02],
  kneeB: [0.27, 0.36, 0.16],
  footA: [-0.12, 0.03, 0],
  footB: [0.1, 0.032, 0.22],
  face: [0.36, 0.02, 0.05, 0],
  gaze: [-0.42, -0.05],
  tail: [1.55, 0.1],
  crest: [0.95, 0.25],
};
const GOLDS: readonly Pose[] = [
  PROUD,
  // Over the shoulder
  {
    ...PROUD,
    centre: [0.05, 0.99, 0],
    bend: [0.2, 1.5, 0],
    head: [-0.06, 1.88, 0.16],
    turn: [-0.6, 0.06, 0.2],
    elbowA: [-0.66, 1.02, 0.05],
    handA: [-0.35, 0.74, 0.24],
    elbowB: [0.72, 1.36, 0.04],
    handB: [0.98, 1.72, 0.04],
    face: [0.4, 0.16, 0, 0],
    gaze: [0.4, 0],
  },
  // Too beautiful to bear
  {
    ...PROUD,
    centre: [-0.02, 1.0, 0.02],
    bend: [-0.05, 1.5, 0.06],
    head: [0.03, 1.92, 0.04],
    turn: [0.3, 0.36, 0.2],
    elbowA: [-0.76, 1.3, 0.02],
    handA: [-1.08, 1.52, 0.06],
    elbowB: [0.66, 1.6, 0.1],
    handB: [0.24, 2.04, 0.3],
    face: [0.46, 0.2, 0.35, 0],
    gaze: [0, 0.2],
  },
];
const LATE: Pose = {
  ...HARSH,
  bend: [0, 1.38, 0.12],
  head: [0, 1.62, 0.2],
  turn: [-0.2, -0.3, 0.1],
  elbowB: [0.52, 0.86, 0.06],
  handB: [0.4, 0.6, 0.12],
  face: [0.4, 0.1, 0.1, 0],
  gaze: [0, -0.2],
  tail: [0.35, 1.5],
  crest: [0.3, 0.8],
};
const ASLEEP: Pose = {
  ...HARSH,
  centre: [0, 0.5, 0],
  size: [0.5, 0.46, 0.46],
  bend: [-0.05, 1.0, 0.12],
  head: [-0.12, 1.02, 0.3],
  turn: [-0.3, -0.35, 0.35],
  elbowA: [-0.5, 0.5, 0.16],
  handA: [-0.3, 0.26, 0.4],
  elbowB: [0.5, 0.5, 0.16],
  handB: [0.3, 0.26, 0.4],
  kneeA: [-0.18, 0.12, 0.2],
  kneeB: [0.18, 0.12, 0.2],
  footA: [-0.18, 0.03, 0.36],
  footB: [0.18, 0.03, 0.36],
  face: [1, 0.1, 0, 0],
  gaze: [0, 0],
  tail: [0.12, 1.9],
  crest: [0.1, 1.6],
};

const flat = (pose: Pose) => Object.values(pose).flat() as number[];
/** Where each field of a pose begins among its numbers. */
const starts = {} as Record<keyof Pose, number>;
{
  let at = 0;
  for (const [name, value] of Object.entries(HARSH) as [keyof Pose, readonly number[]][]) {
    starts[name] = at;
    at += value.length;
  }
}
/** Every pose in the order of the first one's fields. */
const numbers = (pose: Pose) =>
  flat(Object.fromEntries(Object.keys(HARSH).map((k) => [k, pose[k as keyof Pose]])) as never);
const POSES = {
  harsh: numbers(HARSH),
  melted: numbers(MELTED),
  late: numbers(LATE),
  asleep: numbers(ASLEEP),
  gold: GOLDS.map(numbers),
};
/** Seconds that it holds a pose while the light is gold, and that it glares when it is woken. */
const HOLD = 1.5;
const GLARE = 1.3;

/**
 * The sitter's vanity: it moves towards the pose that the light deserves, on springs. `onPose` is
 * called as it strikes one, with how many came before it in this light.
 */
export function createSitter(onPose: (count: number) => void) {
  const now = [...POSES.melted];
  const speed = now.map(() => 0);
  const at = (name: keyof Pose): [number, number, number] => {
    const k = starts[name];
    return [now[k]!, now[k + 1]!, now[k + 2]!];
  };
  let gold = -1;
  let time = 0;
  let blinking = 0;
  let nextBlink = 2;
  let pose = 0;
  /** 1 as it opens its eyes at the camera, below 0 as it lowers its lids. */
  let glance = 0;
  let glancing = 0;
  /** Seconds that are left of its glare. */
  let glare = 0;

  const sitter = {
    /** Whether a blink has just shut eyes that were open. */
    get blinks() {
      return blinking > 0.45;
    },
    get awake() {
      return glare > 0;
    },
    /** Wakes it with a flash, at once: the picture shows it. */
    wake() {
      glare = GLARE;
    },
    update(dt: number, angle: number) {
      time += dt;
      const mood = moodAt(angle);
      glare = mood === 'asleep' ? Math.max(glare - dt, 0) : 0;
      let goal: readonly number[];
      let stiff = 60;
      let damp = 11;
      if (mood === 'gold') {
        const before = Math.floor(gold / HOLD);
        gold = gold < 0 ? 0 : gold + dt;
        const count = Math.floor(gold / HOLD);
        if (gold === 0 || count !== before) onPose(count);
        pose = count % POSES.gold.length;
        goal = POSES.gold[pose]!;
        // It snaps out of the heat, and moves from pose to pose with more grace
        stiff = gold < 0.6 ? 430 : 150;
        damp = gold < 0.6 ? 25 : 15;
      } else {
        gold = -1;
        // Between two moods it is in between
        if (mood === 'harsh' || mood === 'melted') {
          const share = Math.min(Math.max((66 - angle) / 22, 0), 1);
          goal = POSES.harsh.map((value, k) => value + (POSES.melted[k]! - value) * share);
          // It gathers itself as the gold comes near
          stiff = angle < GOLD.high + 6 ? 90 : 34;
        } else {
          goal = POSES[mood];
          stiff = mood === 'asleep' ? 55 : 30;
          damp = 10;
        }
      }
      const steps = Math.max(Math.ceil(dt / 0.008), 1);
      const step = dt / steps;
      for (let s = 0; s < steps; s++) {
        for (let k = 0; k < now.length; k++) {
          speed[k]! += ((goal[k]! - now[k]!) * stiff - speed[k]! * damp) * step;
          now[k]! += speed[k]! * step;
        }
      }
      // A look at whoever holds the camera, and then the lids come down
      const into = (gold % HOLD) / HOLD;
      if (gold < 0 || pose === 2) glance = 0;
      else glance = into < 0.2 ? 0 : into < 0.6 ? 1 : into < 0.85 ? -0.7 : 0;
      glancing += (glance - glancing) * (1 - Math.exp(-dt * 16));
      nextBlink -= dt;
      if (nextBlink < 0) nextBlink = 1.7 + (Math.sin(time * 37) + 1) * 0.9;
      blinking = Math.max(1 - Math.abs(nextBlink - 0.1) / 0.1, 0);
    },
    /** Puts the pose into the shape that shaders read. */
    pose() {
      const breath = Math.sin(time * 2.1);
      const centre = at('centre');
      const size = at('size');
      const head = at('head');
      const angry = Math.min(glare * 5, 1);
      const calm = 1 - angry;
      const look = Math.max(glancing, 0);
      let [turn, lift, tilt] = at('turn');
      turn *= calm * (1 - 0.62 * look);
      lift = (lift * calm + 0.02 * angry) * (1 - 0.7 * look);
      tilt *= calm;
      head[1] += 0.12 * angry;
      centre[1] += breath * 0.008;
      size[0] += breath * 0.006;
      head[1] += Math.sin(time * 2.1 - 0.5) * 0.012;
      head[0] += Math.sin(time * 0.9) * 0.01;
      const yaw = turn + Math.sin(time * 0.7) * 0.04;
      const forward: Vec = [
        Math.sin(yaw) * Math.cos(lift),
        Math.sin(lift),
        Math.cos(yaw) * Math.cos(lift),
      ];
      const side: Vec = [Math.cos(yaw), 0, -Math.sin(yaw)];
      const over = cross(forward, side);
      const right = mix(side, over, Math.cos(tilt), Math.sin(tilt));
      const up = cross(forward, right);
      const [upper, low, beak] = at('face');
      const melt = now[starts.face + 3]!;
      const [tail, lean] = at('tail');
      let [crest, back] = at('crest');
      crest += (0.95 - crest) * angry;
      back += (0.2 - back) * angry;
      const flutter = Math.sin(time * 5.3) * 0.012;
      const seat: Vec = [centre[0], centre[1] + 0.02, centre[2] - size[2] * 0.72];
      const plane = (tilted: number) => ({
        up: [0, Math.cos(tilted), -Math.sin(tilted)] as Vec,
        normal: [0, Math.sin(tilted), Math.cos(tilted)] as Vec,
      });
      const fan = (
        share: number,
        tilted: number,
        length: number,
        count: number,
        width: number,
      ) => ({
        base: vec(seat),
        spread: Math.max(share, 0.04),
        right: d.vec3f(1, 0, 0),
        // Folded, it hides behind the back
        length: length * (0.5 + 0.5 * Math.min(share / 0.9, 1)),
        up: vec(plane(tilted).up),
        width,
        normal: vec(plane(tilted).normal),
        count,
      });
      const crestUp = mix(up, forward, Math.cos(back), -Math.sin(back));
      return {
        centre: vec(centre),
        size: vec(size),
        bend: vec(at('bend')),
        head: vec(head),
        lid: Math.min(Math.max(upper - glancing * 0.32, blinking * calm), 1),
        glare: angry,
        low,
        beak: Math.max(beak, 0) * (1 + 0.25 * melt * Math.sin(time * 9)),
        melt: Math.max(melt, 0),
        headRight: vec(right),
        headUp: vec(up),
        headForward: vec(forward),
        gazeX: now[starts.gaze]! * calm * (1 - look),
        gazeY: now[starts.gaze + 1]! * calm * (1 - look),
        time,
        elbowA: vec(at('elbowA')),
        elbowB: vec(at('elbowB')),
        handA: vec(at('handA')),
        handB: vec(at('handB')),
        kneeA: vec(at('kneeA')),
        kneeB: vec(at('kneeB')),
        footA: vec(at('footA')),
        footB: vec(at('footB')),
        fans: [
          fan(tail + flutter, lean + 0.05, 1.42, 15, 0.135),
          fan(tail * 0.86 - flutter, lean, 1.0, 12, 0.115),
          {
            base: vec(add(head, mix(up, forward, 0.12, -0.06))),
            spread: Math.max(crest + flutter * 2, 0.05),
            right: vec(right),
            length: 0.5,
            up: vec(crestUp),
            width: 0.062,
            normal: vec(cross(right, crestUp)),
            count: 7,
          },
        ],
      };
    },
  };
  return sitter;
}

const vec = (v: Vec) => d.vec3f(v[0], v[1], v[2]);
const add = (a: Vec, b: Vec): Vec => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mix = (a: Vec, b: Vec, x: number, y: number): Vec => [
  a[0] * x + b[0] * y,
  a[1] * x + b[1] * y,
  a[2] * x + b[2] * y,
];
const cross = (a: Vec, b: Vec): Vec => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
