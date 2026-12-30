// How the beaver moves: named poses its springs settle into, and the skeleton they pose

import { d } from 'typegpu';
import { mat4, vec3 } from 'wgpu-matrix';
import type { Beaver } from './beaver.ts';
import { HEAD, TALL } from './body.ts';

/** What a pose sets, in the beaver's own frame: a unit tall, facing +z. Angles in radians. */
const REST = {
  x: 0,
  y: 0,
  z: 0,
  yaw: 0,
  pitch: 0,
  roll: 0,
  crouch: 0,
  lean: 0,
  headYaw: 0,
  headPitch: 0,
  headRoll: 0,
  leftX: -0.25,
  leftY: 0.3,
  leftZ: 0.2,
  rightX: 0.25,
  rightY: 0.3,
  rightZ: 0.2,
  lids: 0.12,
  jaw: 0,
  brow: 0,
  smile: 0.2,
  lookX: 0,
  lookY: 0,
  hat: 0,
  tailYaw: -0.9,
  tailPitch: 0.25,
  sit: 0,
};
export type Stance = typeof REST;
type Channel = keyof Stance;
const CHANNELS = Object.keys(REST) as Channel[];

const both = (x: number, y: number, z: number) => ({
  leftX: -x,
  leftY: y,
  leftZ: z,
  rightX: x,
  rightY: y,
  rightZ: z,
});

export const POSES = {
  rest: {},
  /** The next log over its head, one eye on the river. */
  hoist: { ...both(0.31, 1.16, 0.12), smile: 0.8, lids: 0.1, headPitch: -0.05, tailPitch: 0.7 },
  windup: {
    ...both(0.3, 1.24, -0.06),
    lean: -0.16,
    crouch: -0.03,
    brow: 0.9,
    lids: 0.3,
    smile: 0,
    headPitch: -0.18,
    tailPitch: 0.9,
  },
  slam: {
    ...both(0.31, 0.42, 0.33),
    lean: 0.24,
    crouch: 0.13,
    brow: 1,
    lids: 0.55,
    smile: 0,
    jaw: 0.5,
    headPitch: 0.05,
    tailPitch: -0.2,
  },
  /** Straight at you, with nothing on its face. */
  stare: {
    ...both(0.27, 0.5, 0.27),
    smile: 0,
    lids: 0.2,
    headPitch: -0.16,
    tailPitch: 0.1,
    hat: 0.012,
  },
  smug: {
    ...both(0.2, 0.42, 0.2),
    smile: 1,
    lids: 0.28,
    headPitch: -0.16,
    headRoll: 0.12,
    tailPitch: 0.6,
  },
  /** A paw at what the dialog says. */
  point: {
    ...both(0.2, 0.44, 0.22),
    leftX: -0.6,
    leftY: 0.93,
    leftZ: 0.18,
    smile: 0.8,
    lids: 0.02,
    brow: -0.7,
    headPitch: -0.2,
    tailPitch: 0.8,
  },
  /** Down behind the dam for another log. */
  fetch: {
    ...both(0.2, 0.05, 0.1),
    crouch: 0.32,
    lean: -0.04,
    headPitch: 0.25,
    smile: 0,
    tailPitch: 1.1,
  },
  brace: {
    ...both(0.26, 0.44, 0.3),
    lean: 0.3,
    crouch: 0.06,
    brow: 1,
    lids: 0.05,
    jaw: 0.6,
    smile: 0,
    headPitch: -0.18,
  },
  shock: {
    ...both(0.42, 0.86, 0.12),
    lean: -0.12,
    brow: -1.2,
    lids: -0.1,
    jaw: 1,
    smile: 0,
    hat: 0.07,
    headPitch: -0.12,
    tailPitch: 1.2,
  },
  giggle: {
    ...both(0.13, 0.36, 0.22),
    lids: 1,
    jaw: 0.75,
    smile: 1.4,
    headPitch: -0.3,
    crouch: 0.05,
    tailPitch: 0.9,
  },
  glare: { brow: 1.25, lids: 0.38, smile: 0, jaw: 0, ...both(0.29, 0.4, 0.24) },
  ride: {
    ...both(0.44, 0.98, 0.14),
    sit: 1,
    jaw: 0.9,
    smile: 1.2,
    brow: -0.7,
    lids: 0,
    hat: 0.05,
    headPitch: -0.2,
    tailPitch: 0.5,
  },
} satisfies Record<string, Partial<Stance>>;
export type PoseName = keyof typeof POSES;

/** How briskly a channel follows, per second. Where the beaver stands follows at once. */
const BRISK: Partial<Record<Channel, number>> = {
  x: 60,
  y: 40,
  z: 60,
  lids: 34,
  lookX: 26,
  lookY: 26,
  jaw: 22,
  brow: 20,
  hat: 15,
  tailYaw: 11,
  tailPitch: 11,
};

export function createActing(beaver: Beaver) {
  const now: Stance = { ...REST };
  const speed = Object.fromEntries(CHANNELS.map((key) => [key, 0])) as Stance;
  const goal: Stance = { ...REST };
  let time = 0;
  let quick = 1;
  let blink = 1.8;
  let stride = 0;
  let wet = 0;

  const world = mat4.create();
  const scratch = mat4.create();
  /** Where a point of the beaver is in the world. */
  const toWorld = (x: number, y: number, z: number) =>
    vec3.transformMat4([x, y, z], world, vec3.create());

  const write = () => {
    const sway = Math.sin(time * 2.1) * 0.006;
    const step = Math.sin(stride);
    mat4.translation([now.x, now.y + Math.abs(step) * 0.05, now.z], world);
    mat4.rotateY(world, now.yaw, world);
    mat4.rotateZ(world, now.roll + step * 0.13, world);
    mat4.rotateX(world, now.pitch, world);
    mat4.uniformScale(world, TALL, world);

    const low = now.crouch;
    const breath = 1 + Math.sin(time * 2.6) * 0.012;
    const hips = [0, 0.24 - low * 0.35 - now.sit * 0.05, -now.lean * 0.12, 0.235 * breath] as const;
    const chest = [sway, 0.49 - low, now.lean * 0.34 + 0.01, 0.18 * breath] as const;

    const head = mat4.translation([sway * 2, 0.685 - low * 1.08, now.lean * 0.5 + 0.035]);
    mat4.rotateY(head, now.headYaw, head);
    mat4.rotateX(head, now.headPitch, head);
    mat4.rotateZ(head, now.headRoll + step * -0.1, head);
    mat4.uniformScale(head, HEAD, head);

    const tail = mat4.translation([0, 0.1 - low * 0.1, -0.17]);
    mat4.rotateY(tail, now.tailYaw + Math.sin(time * 1.7) * 0.06, tail);
    mat4.rotateX(tail, now.tailPitch, tail);

    const arm = (side: -1 | 1, x: number, y: number, z: number) => {
      const shoulder = [side * 0.155 + chest[0], chest[1] + 0.045, chest[2] + 0.02] as const;
      const gone = Math.hypot(x - shoulder[0], y - shoulder[1], z - shoulder[2]);
      const bend = Math.sqrt(Math.max(0.09 - (gone / 2) ** 2, 0.0004));
      const elbow = [
        (x + shoulder[0]) / 2 + side * bend * 0.8,
        (y + shoulder[1]) / 2 - bend * 0.55,
        (z + shoulder[2]) / 2 - bend * 0.1,
      ] as const;
      return [d.vec4f(...shoulder, 0), d.vec4f(...elbow, 0), d.vec4f(x, y, z, 0)];
    };
    const apart = 0.125 + now.sit * 0.04;
    const feet = [-1, 1].map((side) =>
      d.vec4f(
        side * apart,
        0.025 + now.sit * 0.1 + Math.max(side * step, 0) * 0.06,
        0.09 + now.sit * 0.26 - now.lean * 0.1,
        0,
      ),
    );

    beaver.pose.write({
      body: mat4.inverse(world, scratch),
      head: mat4.inverse(head),
      tail: mat4.inverse(tail),
      hips,
      chest,
      arms: [
        ...arm(-1, now.leftX, now.leftY, now.leftZ),
        ...arm(1, now.rightX, now.rightY, now.rightZ),
      ],
      feet,
      face: [now.lids, now.jaw, now.brow, now.smile],
      look: [now.lookX, now.lookY, now.hat, wet],
    });
  };

  return {
    now,
    goal,
    toWorld,

    /** Heads for a pose, with changes to it, `pace` times as briskly as usual. */
    pose(name: PoseName, changes: Partial<Stance> = {}, pace = 1) {
      const { x, y, z, yaw } = goal;
      Object.assign(goal, REST, { x, y, z, yaw }, POSES[name], changes);
      quick = pace;
    },
    /** Goes to the goal at once. */
    jump() {
      Object.assign(now, goal);
      for (const key of CHANNELS) speed[key] = 0;
    },
    /** Shuts its eyes for a moment, now. */
    blink() {
      blink = 0;
    },
    soak(amount: number) {
      wet = amount;
    },

    /** Moves on by `dt` seconds, with its feet going at `walking` steps a second. */
    update(dt: number, walking: number) {
      time += dt;
      stride = walking > 0 ? stride + walking * Math.PI * dt : stride * Math.exp(-dt * 12);
      blink -= dt;
      if (blink < -0.13) blink = 1.6 + ((time * 7.3) % 2.6);
      const steps = Math.max(1, Math.ceil(dt * 240));
      const h = dt / steps;
      for (const key of CHANNELS) {
        const rate = (BRISK[key] ?? 17) * quick;
        const to = key === 'lids' && blink < 0 && goal.lids > 0 ? 1 : goal[key];
        for (let k = 0; k < steps; k++) {
          // A little less than critical, so every move overshoots by a hair
          speed[key] += ((to - now[key]) * rate * rate - speed[key] * rate * 1.35) * h;
          now[key] += speed[key] * h;
        }
      }
      write();
    },
  };
}

export type Acting = ReturnType<typeof createActing>;
