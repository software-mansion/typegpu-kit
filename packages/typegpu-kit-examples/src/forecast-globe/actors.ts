import { mat4, vec3 } from 'wgpu-matrix';
import { clock } from '@typegpu/kit';
import { HIPS, NECK, RUMP } from './cast.ts';
import type { Body } from './globe.ts';
import { PART, PARTS } from './parts.ts';
import { landAt } from './town.ts';
import type { Dog, Look } from './weather.ts';

/** How stirred the liquid must be to pull the dog and the snowman off their feet. */
const LOOSE = 0.36;
const DOG = 1.3;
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
      const loose = body.whirl > LOOSE;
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
  let yaw = -0.9;
  let clockwise = 0;
  let time = 0;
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

    step(dt: number, body: Body, look: Look, pose: Dog) {
      time += dt;
      const m = look.melt;
      const [x, z] = [0.36, 0.4];
      const y = landAt(x, z);
      base.step(dt, body, [x, y + 0.085 - 0.065 * m, z]);
      middle.step(dt, body, [x + 0.02 * m, y + 0.225 - 0.175 * m, z + 0.01]);
      head.step(dt, body, [x - 0.05 * m, y + 0.335 - 0.25 * m, z + 0.03 * m]);
      clockwise += dt * 0.95;
      let home: readonly [number, number, number];
      let facing = -0.62;
      if (pose === 'swim') {
        home = [
          Math.cos(clockwise) * 0.33 - 0.06,
          look.level - 0.085,
          0.5 + Math.sin(clockwise) * 0.13,
        ];
        facing = Math.atan2(-Math.cos(clockwise) * 0.13, -Math.sin(clockwise) * 0.33);
      } else if (pose === 'roof') home = [0.36, -0.045, -0.2];
      else if (pose === 'shade') home = [-0.12, landAt(-0.12, 0.52) - 0.05 * DOG, 0.52];
      else home = [-0.1, landAt(-0.1, 0.52), 0.52];
      dog.step(dt, body, home);
      size += (DOG * (body.whirl > LOOSE ? 1.35 : 1) - size) * Math.min(1, dt * 6);
      let apart = facing - yaw;
      apart -= Math.round(apart / TURN) * TURN;
      yaw += apart * Math.min(1, dt * 7);
      const shaded = pose === 'shade';
      const onHead = shaded
        ? ([home[0] + 0.1, home[1] + 0.345, home[2] + 0.1] as const)
        : ([head.position[0]!, y + 0.385 - 0.25 * m, z + 0.03 * m] as const);
      hat.step(dt, body, onHead);
    },

    /** Writes every matrix. `flash` is above 0 while lightning shows the dog's bones. */
    write(body: Body, look: Look, pose: Dog, flash: number) {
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
      const worn = pose === 'shade' ? 1.25 : 1;
      set(body, PART.hat, hat.position, 0, hat, [worn, worn, worn]);

      const loose = body.whirl > LOOSE;
      const swims = pose === 'swim' || loose;
      const lies = pose === 'shade' && !loose;
      const bob = pose === 'swim' && !loose ? Math.sin(time * 5) * 0.008 : 0;
      const p = vec3.create(dog.position[0], dog.position[1]! + bob, dog.position[2]);
      if (flash > 0) {
        // Bones are seen from the side, limbs out, wherever it was
        vec3.lerp(p, [-0.05, -0.08, 0.45], 0.6, p);
        set(body, PART.dogBody, p, -0.25, undefined, [1.9, 1.9, 1.9]);
      } else set(body, PART.dogBody, p, yaw, dog, [size, size, size]);
      dogFrame.set(at(PART.dogBody));
      const nod = 0.05 * Math.sin(time * 2.1) + (swims ? 0.22 : 0) - (lies ? 0.12 : 0);
      if (flash > 0) {
        at(PART.bones).set(dogFrame);
        for (const part of [PART.dogBody, PART.dogHead, PART.dogTail, ...PART.dogLegs]) hide(part);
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
        flash > 0 ? PART.boneHead : PART.dogHead,
        NECK,
        Math.sin(time * 0.9) * 0.16,
        nod,
        0.12 * Math.sin(time * 1.3),
      );
    },

    /** Hangs the sun, the cloud and its bolt, `flash` swelling the bolt. */
    writeSky(body: Body, look: Look, flash: number) {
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
      const b = look.lamps * c * (0.95 + flash * 0.45);
      mat4.translation([0.29 + sway, 0.43 + (1 - c) * 0.4, 0.13], local);
      mat4.scale(local, [b, b, b], local);
      mat4.multiply(body.matrix, local, at(PART.bolt));
    },
  };
}
