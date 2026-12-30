import { mat4, vec3 } from 'wgpu-matrix';
import { clock } from '@typegpu/kit';
import { EARS, HIPS, MOUTH, NECK, RUMP } from './cast.ts';
import type { Body } from './globe.ts';
import { PART, PARTS } from './parts.ts';
import { landAt } from './town.ts';
import type { Dog, Look } from './weather.ts';

const DOG = 1.3;
/** Where lightning shows its bones: side on, a little off the ground. */
const STRUCK = [-0.07, -0.19, 0.46];
const TURN = Math.PI * 2;

/** Something the liquid can carry off, which finds its way home as it calms. */
function createLoose(phase: number) {
  const position = clock.spring({ value: [0, 0.1, 0.4], stiffness: 85, damping: 11 });
  const turned = [0, 0, 0].map(() => clock.spring({ stiffness: 60, damping: 10 }));
  let angle = phase;
  let started = false;

  return {
    position: position.value,
    angles: turned,
    step(dt: number, body: Body, home: readonly [number, number, number]) {
      const { loose } = body;
      const pull = Math.min(body.whirl, 1);
      angle += dt * body.spin * (2.5 + 4 * pull);
      const orbit = [
        Math.cos(angle) * 0.46,
        0.12 + 0.3 * Math.sin(angle * 0.63 + phase * 2.3),
        0.26 + Math.sin(angle) * 0.3,
      ];
      if (!started) position.value.splice(0, 3, ...(loose ? orbit : home));
      started = true;
      position.step(loose ? orbit : home, dt);
      turned.forEach((spring, i) => {
        if (loose) {
          spring.velocity +=
            ((3 + i * 1.7 + phase) * pull * body.spin * 1.6 - spring.velocity) *
            Math.min(1, dt * 5);
          spring.value += spring.velocity * dt;
        } else {
          spring.step(Math.round(spring.value / TURN) * TURN, dt);
        }
      });
    },
  };
}

/** 0 until `low`, 1 from `high`. */
const ramp = (low: number, high: number, x: number) => {
  const t = Math.min(Math.max((x - low) / (high - low), 0), 1);
  return t * t * (3 - 2 * t);
};

type Loose = ReturnType<typeof createLoose>;

/** Poses everything that moves, each part's matrix in the world, written into `parts`. */
export function createActors() {
  const matrices = new Float32Array(PARTS * 16);
  const at = (part: number) => matrices.subarray(part * 16, part * 16 + 16);
  const [base, middle, head, hat, dog] = [0.4, 1.7, 2.9, 4.1, 5.2].map(createLoose) as [
    Loose,
    Loose,
    Loose,
    Loose,
    Loose,
  ];
  const local = mat4.identity();
  const dogFrame = mat4.identity();
  let yaw = -0.62;
  const heading: [number, number] = [1, 0];
  let clockwise = 0;
  let time = 0;
  /** How far the hat has flown to the dog, from 0 to 1. */
  let toss = 0;
  /** It looms as it tumbles past. */
  let size = DOG;

  const hide = (part: number) => at(part).fill(0);

  /** Places `part` in the globe: moved to `p`, turned by yaw and the tumble, then scaled. */
  const set = (
    body: Body,
    part: number,
    p: ArrayLike<number>,
    turn: number,
    loose: Loose | undefined,
    scale: readonly number[],
  ) => {
    mat4.translation([p[0]!, p[1]!, p[2]!], local);
    if (loose) {
      mat4.rotateY(local, loose.angles[1]!.value, local);
      mat4.rotateX(local, loose.angles[0]!.value, local);
      mat4.rotateZ(local, loose.angles[2]!.value, local);
    }
    mat4.rotateY(local, turn, local);
    mat4.scale(local, [scale[0]!, scale[1]!, scale[2]!], local);
    mat4.multiply(body.matrix, local, at(part));
  };

  /** Hangs `part` from the dog's frame at `joint`, turned by angles about y, z and x. */
  const hang = (
    part: number,
    joint: readonly [number, number, number],
    turnY: number,
    turnZ: number,
    turnX = 0,
  ) => {
    mat4.translate(dogFrame, joint, local);
    mat4.rotateY(local, turnY, local);
    mat4.rotateZ(local, turnZ, local);
    mat4.rotateX(local, turnX, local);
    at(part).set(local);
  };

  return {
    matrices,
    /** Where the dog is in the globe. */
    dog: dog.position,
    /** The way it heads, along the globe's x and z. */
    heading,

    step(dt: number, body: Body, look: Look, pose: Dog) {
      time += dt;
      const m = look.melt;
      const [x, z] = [0.36, 0.4];
      const y = landAt(x, z);
      base.step(dt, body, [x, y + 0.085 - 0.065 * m, z]);
      middle.step(dt, body, [x + 0.02 * m, y + 0.225 - 0.175 * m, z + 0.01]);
      clockwise += dt * 0.95;
      const swims = pose === 'swim';
      // Its head drifts off after the dog in a flood
      const behind = clockwise - 1.15;
      const headed = swims
        ? [Math.cos(behind) * 0.4 + 0.02, look.level + 0.022, 0.45 + Math.sin(behind) * 0.22]
        : [x - 0.05 * m, y + 0.335 - 0.25 * m, z + 0.03 * m];
      head.step(dt, body, headed as [number, number, number]);
      let home: readonly [number, number, number];
      let facing = -0.62;
      if (swims) {
        home = [
          Math.cos(clockwise) * 0.27 - 0.05,
          look.level - 0.085,
          0.5 + Math.sin(clockwise) * 0.13,
        ];
        facing = Math.atan2(-Math.cos(clockwise) * 0.13, -Math.sin(clockwise) * 0.27);
      } else if (pose === 'roof') home = [0.3, Math.max(-0.045, look.level - 0.1), -0.05];
      else if (pose === 'shade') home = [-0.12, landAt(-0.12, 0.52) - 0.05 * DOG, 0.52];
      else home = [-0.1, landAt(-0.1, 0.52), 0.52];
      dog.step(dt, body, home);
      size += (DOG * (body.loose ? 1.35 : 1) - size) * Math.min(1, dt * 6);
      let apart = facing - yaw;
      apart -= Math.round(apart / TURN) * TURN;
      yaw += apart * Math.min(1, dt * 7);
      heading[0] = Math.cos(yaw);
      heading[1] = -Math.sin(yaw);
      // The dog gets the hat once there is no head left under it
      toss = pose === 'shade' && m > 0.6 && !body.loose ? Math.min(toss + dt * 1.5, 1) : 0;
      const from = [headed[0]!, headed[1]! + 0.05, headed[2]!] as const;
      const to = [home[0] + 0.1, home[1] + 0.335, home[2] + 0.1] as const;
      const along = (a: number, b: number) => a + (b - a) * toss;
      const arc = toss * (1 - toss) * 1.15;
      hat.step(dt, body, [
        along(from[0], to[0]),
        along(from[1], to[1]) + arc,
        along(from[2], to[2]),
      ]);
    },

    /**
     * Writes every matrix. `bones` shows the dog's skeleton in its place, and for
     * `shock` seconds after them it is not itself.
     */
    write(body: Body, look: Look, pose: Dog, bones: boolean, shock: number) {
      const m = look.melt;
      mat4.identity(at(PART.table));
      for (const part of [PART.plinth, PART.town, PART.sky]) at(part).set(body.matrix);
      set(body, PART.snowBase, base.position, 0, base, [1 + 0.75 * m, 1 - 0.8 * m, 1 + 0.55 * m]);
      set(body, PART.snowMiddle, middle.position, -0.3, middle, [
        1 + 0.35 * m,
        1 - 0.62 * m,
        1 + 0.35 * m,
      ]);
      set(body, PART.snowHead, head.position, -0.35, head, [1, 1 - 0.18 * m, 1]);
      const worn = 1 + 0.25 * toss;
      set(body, PART.hat, hat.position, 0, hat, [worn, worn, worn]);
      mat4.rotateZ(at(PART.hat), toss * TURN, at(PART.hat));

      const { loose } = body;
      const swims = pose === 'swim' || (pose === 'roof' && look.level > 0) || loose;
      const lies = pose === 'shade' && !loose;
      const bob = pose === 'swim' && !loose ? Math.sin(time * 5) * 0.008 : 0;
      const p = vec3.create(dog.position[0], dog.position[1]! + bob, dog.position[2]);
      if (bones) {
        set(body, PART.dogBody, STRUCK, -0.25, undefined, [1.8, 1.8, 1.8]);
      } else set(body, PART.dogBody, p, yaw, dog, [size, size, size]);
      dogFrame.set(at(PART.dogBody));
      // It drops the stick, ears flat, and bends down for it in the end
      const dazed = pose === 'stand' && !loose && !bones ? shock : 9;
      const bend = ramp(0.95, 1.15, dazed) * (1 - ramp(1.2, 1.4, dazed));
      const glance = ramp(0.1, 0.4, toss) * (1 - ramp(0.9, 1, toss));
      const nod =
        0.05 * Math.sin(time * 2.1) +
        (swims ? 0.22 : 0) -
        (lies ? 0.12 : 0) +
        glance * 0.4 -
        bend * 0.75;
      if (bones) {
        at(PART.bones).set(dogFrame);
        for (const part of [
          PART.dogBody,
          PART.dogHead,
          PART.dogTail,
          PART.dogEars,
          PART.stick,
          ...PART.dogLegs,
        ])
          hide(part);
      } else {
        for (const part of [PART.bones, PART.boneHead]) hide(part);
        const wag = Math.sin(time * (lies ? 4 : 15)) * (lies ? 0.2 : 0.55);
        hang(PART.dogTail, RUMP, 0, 0.25, wag);
        PART.dogLegs.forEach((part, i) => {
          const pair = i === 0 || i === 3 ? 0 : Math.PI;
          const swing = swims
            ? Math.sin(time * 13 + pair) * 0.75
            : lies
              ? i < 2
                ? 1.35
                : -1.35
              : 0;
          hang(part, HIPS[i]!, 0, swing);
        });
      }
      hang(
        bones ? PART.boneHead : PART.dogHead,
        NECK,
        Math.sin(time * 0.9) * 0.16,
        nod,
        0.12 * Math.sin(time * 1.3),
      );
      if (bones) return;
      const skull = at(PART.dogHead);
      const flat = Math.max(1 - ramp(0.9, 1.2, dazed), ramp(0.7, 1, toss));
      mat4.translate(skull, EARS, local);
      mat4.rotateZ(local, flat * 1.25, at(PART.dogEars));
      const drop = ramp(0.08, 0.3, dazed) * (1 - ramp(1.12, 1.22, dazed));
      if (drop > 0) {
        const y = NECK[1] * (1 - drop) + 0.012 * drop;
        mat4.translate(dogFrame, [NECK[0] + MOUTH[0] - 0.08 * drop, y, 0.08 * drop], local);
        mat4.rotateY(local, drop * 1.15, at(PART.stick));
      } else mat4.translate(skull, MOUTH, at(PART.stick));
    },

    /** Hangs the sun, the cloud and its bolt, which comes down on the dog to show its `bones`. */
    writeSky(body: Body, look: Look, bones: boolean) {
      const s = look.sunUp;
      mat4.translation([0.42, 0.47 + (1 - s) * 0.4, -0.12], local);
      mat4.rotateZ(local, time * 0.35, local);
      mat4.scale(local, [s, s, s], local);
      mat4.multiply(body.matrix, local, at(PART.sun));
      const c = look.cloudUp;
      const sway = Math.sin(time * 0.8) * 0.03;
      mat4.translation([0.3 + sway, 0.5 + (1 - c) * 0.4, 0.02], local);
      mat4.scale(local, [c, c, c], local);
      mat4.multiply(body.matrix, local, at(PART.cloud));
      const b = look.lamps * c * (bones ? 1.15 : 0.95);
      const hung = [0.29 + sway, 0.43 + (1 - c) * 0.4, 0.13];
      mat4.translation(bones ? [0.23, 0.61, 0.5] : hung, local);
      mat4.scale(local, [b, b, b], local);
      mat4.multiply(body.matrix, local, at(PART.bolt));
    },
  };
}
