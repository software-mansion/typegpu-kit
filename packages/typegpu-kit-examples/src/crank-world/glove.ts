// The hand on the crank: a 1-bit glove that winds it, and lets go before the spring does

import { WRAP } from './bits.ts';
import { GRIP, ARM, HUB } from './device.ts';
import { INK, PAPER, type Shapes } from './models.ts';
import { addPart, between, mix, smooth, times, turn, type Bits, type Pose } from './rig.ts';
import type { Vec3 } from './shapes.ts';

/** A bone's length and its turns when open and when closed, 0 along +z and down from there. */
interface Bone {
  readonly long: number;
  readonly open: number;
  readonly shut: number;
}

const FINGER: readonly Bone[] = [
  { long: 0.2, open: -0.12, shut: -0.32 },
  { long: 0.19, open: 0.12, shut: 0.55 },
  { long: 0.13, open: 0.2, shut: 1.55 },
];
const THUMB: readonly Bone[] = [
  { long: 0.2, open: 0.05, shut: 0.1 },
  { long: 0.15, open: 0.2, shut: 0.9 },
];
/** Each finger's place along the grip, its knuckle's height and depth, and how far it splays. */
const DIGITS = [
  { x: -0.165, y: 0.17, z: -0.2, splay: -0.24, thick: 0.077, bones: FINGER },
  { x: 0.02, y: 0.19, z: -0.2, splay: 0, thick: 0.08, bones: FINGER },
  { x: 0.205, y: 0.17, z: -0.2, splay: 0.24, thick: 0.077, bones: FINGER },
  { x: -0.25, y: -0.02, z: -0.16, splay: -0.95, thick: 0.08, bones: THUMB },
] as const;

/** Where the open hand waits, clear of the whirling crank, from the hub. */
const ASIDE: Vec3 = [GRIP + 0.95, 1.15, 0];
/** How fast the open hand bobs, in whole swings a show, in radians per second. */
const BOB = Math.PI * 1.6;
/** How the hand holds the grip, and how it is held up once off it, its palm to the eye. */
const HOLDING = turn(1, -0.12);
const RAISED = times(times(turn(1, Math.PI + 0.5), turn(0, -0.72)), turn(2, Math.PI));

/** Adds the glove, already on the crank. */
export function createGlove(bits: Bits, shapes: Shapes) {
  const palm = addPart(bits, shapes.ball, {
    size: [0.25, 0.21, 0.15],
    wrap: WRAP.round,
    tone: PAPER,
  });
  const cuff = addPart(bits, shapes.post, {
    size: [0.17, 0.13, 0.15],
    wrap: WRAP.turned,
    tone: PAPER,
  });
  const sleeve = addPart(bits, shapes.post, {
    size: [0.125, 0.24, 0.115],
    wrap: WRAP.turned,
    tone: INK,
  });
  const digits = DIGITS.map((digit) => ({
    ...digit,
    parts: digit.bones.map((bone) => ({
      ...bone,
      joint: addPart(bits, shapes.ball, { size: digit.thick, wrap: WRAP.round, tone: PAPER }),
      bone: addPart(bits, shapes.post, {
        size: [digit.thick, bone.long, digit.thick],
        wrap: WRAP.turned,
        tone: PAPER,
      }),
    })),
    tip: addPart(bits, shapes.ball, { size: digit.thick, wrap: WRAP.round, tone: PAPER }),
  }));

  /** How near the hand is to the grip, and how far it has closed on it, from 0 to 1. */
  let near = 1;
  let shut = 1;
  let beat = 0;

  return {
    /** Follows the grip at the crank's `angle` while `on`, and springs away when not. */
    update(dt: number, angle: number, on: boolean) {
      beat += dt * BOB;
      // It opens before it leaves, and arrives before it closes
      shut += ((on && near > 0.9 ? 1 : 0) - shut) * (1 - Math.exp(-dt * 26));
      near += ((on || shut > 0.5 ? 1 : 0) - near) * (1 - Math.exp(-dt * (on ? 16 : 11)));
      const reach = near > 0.995 ? 1 : near;
      const grip: Vec3 = [GRIP + 0.07, Math.cos(angle) * ARM, Math.sin(angle) * ARM];
      const bob = Math.sin(beat) * 0.035;
      const at: Vec3 = [
        HUB[0] + mix(ASIDE[0], grip[0], reach),
        HUB[1] + mix(ASIDE[1] + bob, grip[1], reach),
        HUB[2] + mix(ASIDE[2], grip[2], reach),
      ];
      // The wrist gives with the crank
      const holding = times(HOLDING, turn(0, 0.22 * Math.sin(angle)));
      const pose: Pose = {
        at,
        turned: between(RAISED, holding, smooth(0, 1, reach)),
        scale: 1.12,
        inside: 0,
        pull: 0,
        stride: 0,
        up: 0,
      };
      palm.put(pose, [0.02, 0.02, -0.27]);
      const back = turn(0, -Math.PI / 2 - 0.15);
      cuff.put(pose, [0.02, 0.0, -0.36], back);
      sleeve.put(pose, [0.02, 0.01, -0.45], back);
      for (const { x, y, z, splay, thick, parts, tip } of digits) {
        const aside = splay * (1 - shut);
        let [px, py, pz] = [x, y, z];
        for (const { long, open, shut: closed, joint, bone } of parts) {
          const bend = mix(open, closed, shut);
          const turned = times(turn(1, aside), turn(0, Math.PI / 2 + bend));
          joint.put(pose, [px, py, pz]);
          bone.put(pose, [px, py, pz], turned);
          const flat = Math.cos(bend) * (long - thick * 0.3);
          px += Math.sin(aside) * flat;
          pz += Math.cos(aside) * flat;
          py -= Math.sin(bend) * (long - thick * 0.3);
        }
        tip.put(pose, [px, py, pz]);
      }
    },
  };
}
