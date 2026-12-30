// The world's inhabitants, built from the shapes. Each stands on y = 0, faces +z and is drawn from
// a pose, so the crank alone decides what every one of them is doing

import type { meshPool } from '@typegpu/kit';
import { WRAP } from './bits.ts';
import {
  addPart,
  mix,
  smooth,
  times,
  turn,
  type Bits,
  type Part,
  type PartLook,
  type Pose,
  type Quat,
} from './rig.ts';
import { INK, PAPER, type Shapes } from './models.ts';
import type { Vec3 } from './shapes.ts';

const TAU = Math.PI * 2;

/** Something drawn from a pose. */
export interface Figure {
  draw(pose: Pose): void;
}

type AddPart = (model: meshPool.Model, options: PartLook) => Part;

/** The turn that points a part's y axis from `a` to `b`, in the plane of a leg's swing. */
const along = (a: Vec3, b: Vec3): readonly [turned: Quat, length: number] => {
  const [x, y, z] = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const length = Math.hypot(x, y, z) || 1e-4;
  const q: Quat = [z / length, 0, -x / length, 1 + y / length];
  const size = Math.hypot(...q);
  if (size < 1e-3) return [[1, 0, 0, 0], length];
  return [q.map((value) => value / size) as Quat, length];
};

/** Two skinny legs in oversized boots. Returns how high they hold the figure, and how it rolls. */
const createLegs = (
  add: AddPart,
  shapes: Shapes,
  { height, apart, boot, step }: { height: number; apart: number; boot: number; step: number },
) => {
  const sides = [-1, 1].map((side) => ({
    side,
    leg: add(shapes.post, { size: [0.034, 1, 0.034], wrap: WRAP.turned, tone: INK }),
    boot: add(shapes.boot, { size: boot, wrap: WRAP.round, tone: PAPER }),
  }));
  return (pose: Pose) => {
    const tall = height * pose.up;
    const bob = Math.abs(Math.sin(pose.stride * TAU)) * height * 0.16 * pose.up;
    for (const { side, leg, boot: foot } of sides) {
      // A boot on the ground goes back under the figure, and swings forward in the air
      const phase = -(pose.stride + (side > 0 ? 0.5 : 0)) * TAU;
      const z = Math.cos(phase) * step * pose.up;
      const y = Math.max(Math.sin(phase), 0) * height * 0.55 * pose.up;
      const hip: Vec3 = [side * apart, tall + bob, 0];
      const ankle: Vec3 = [side * apart * 1.15, y + boot * 0.5, z];
      const [q, length] = along(ankle, hip);
      const shown = pose.up > 0.02 ? 1 : 0;
      leg.put(pose, ankle, q, [shown, length * shown, shown]);
      const tip = Math.sin(phase) > 0 ? 0.35 * Math.cos(phase) - 0.1 : 0;
      foot.put(pose, [ankle[0], y, z], turn(0, -tip), smooth(0, 0.4, pose.up));
    }
    return { lift: tall + bob, roll: Math.cos(pose.stride * TAU) * 0.07 * pose.up };
  };
};

/** Hangs a figure's parts on a pose raised and rolled by its legs. */
const raised = (pose: Pose, lift: number, roll: number): Pose => {
  const rolled = times(pose.turned, turn(2, roll));
  const up = lift * pose.scale;
  const [x, y, z, w] = pose.turned;
  return {
    ...pose,
    turned: rolled,
    at: [
      pose.at[0] + 2 * (x * y - z * w) * up,
      pose.at[1] + (1 - 2 * (x * x + z * z)) * up,
      pose.at[2] + 2 * (y * z + x * w) * up,
    ],
  };
};

const createLighthouse = (add: AddPart, shapes: Shapes): Figure => {
  const legs = createLegs(add, shapes, { height: 0.4, apart: 0.08, boot: 0.125, step: 0.17 });
  const tower = add(shapes.tower, { size: [0.17, 0.62, 0.17], wrap: WRAP.turned });
  const deck = add(shapes.post, { size: [0.155, 0.035, 0.155], wrap: WRAP.flat, tone: INK });
  const lamp = add(shapes.post, { size: [0.08, 0.13, 0.08], wrap: WRAP.turned, tone: PAPER });
  const bars = [0, 1, 2, 3].map(() =>
    add(shapes.post, { size: [0.009, 0.13, 0.009], wrap: WRAP.turned, tone: INK }),
  );
  const roof = add(shapes.cone, { size: [0.13, 0.12, 0.13], wrap: WRAP.round, tone: INK });
  const knob = add(shapes.ball, { size: 0.024, wrap: WRAP.round, tone: PAPER });
  const eyes = [-1, 1].map((side) => ({
    side,
    white: add(shapes.ball, { size: [0.05, 0.062, 0.03], wrap: WRAP.plain, tone: PAPER }),
    pupil: add(shapes.ball, { size: [0.024, 0.032, 0.014], wrap: WRAP.plain, tone: INK }),
  }));
  return {
    draw(pose) {
      const { lift, roll } = legs(pose);
      const on = raised(pose, lift, roll);
      tower.put(on, [0, 0, 0]);
      deck.put(on, [0, 0.61, 0]);
      lamp.put(on, [0, 0.645, 0]);
      const spin = pose.stride * TAU * 0.5;
      bars.forEach((bar, k) => {
        const angle = spin + (k * TAU) / 4;
        bar.put(on, [Math.cos(angle) * 0.082, 0.645, Math.sin(angle) * 0.082]);
      });
      roof.put(on, [0, 0.77, 0]);
      knob.put(on, [0, 0.9, 0]);
      for (const { side, white, pupil } of eyes) {
        white.put(on, [side * 0.055, 0.44, 0.107], turn(1, side * 0.4));
        pupil.put(on, [side * 0.055, 0.435, 0.133], turn(1, side * 0.3));
      }
    },
  };
};

const createHouse = (add: AddPart, shapes: Shapes): Figure => {
  const legs = createLegs(add, shapes, { height: 0.24, apart: 0.1, boot: 0.095, step: 0.11 });
  const walls = add(shapes.block, { size: [0.2, 0.15, 0.17], wrap: WRAP.flat, tone: PAPER });
  const roof = add(shapes.gable, { size: [0.2, 0.17, 0.17], wrap: WRAP.flat, tone: INK });
  const chimney = add(shapes.block, { size: [0.035, 0.08, 0.035], wrap: WRAP.flat, tone: PAPER });
  const door = add(shapes.block, { size: [0.045, 0.075, 0.012], wrap: WRAP.flat, tone: INK });
  const windows = [-1, 1].map((side) => ({
    side,
    part: add(shapes.block, { size: [0.035, 0.035, 0.012], wrap: WRAP.flat, tone: INK }),
  }));
  return {
    draw(pose) {
      const { lift, roll } = legs(pose);
      const on = raised(pose, lift, -roll);
      walls.put(on, [0, 0.15, 0]);
      roof.put(on, [0, 0.295, 0]);
      chimney.put(on, [0.11, 0.42, -0.05]);
      door.put(on, [0, 0.08, 0.17]);
      for (const { side, part } of windows) part.put(on, [side * 0.115, 0.2, 0.17]);
    },
  };
};

const createKeeper = (add: AddPart, shapes: Shapes): Figure => {
  const legs = createLegs(add, shapes, { height: 0.24, apart: 0.07, boot: 0.1, step: 0.17 });
  const coat = add(shapes.coat, { size: [0.18, 0.4, 0.16], wrap: WRAP.turned, tone: PAPER });
  const head = add(shapes.ball, { size: 0.13, wrap: WRAP.plain, tone: PAPER });
  const hat = add(shapes.hat, { size: [0.2, 0.18, 0.2], wrap: WRAP.round, tone: INK });
  const eyes = [-1, 1].map((side) => ({
    side,
    part: add(shapes.ball, { size: [0.02, 0.032, 0.012], wrap: WRAP.plain, tone: INK }),
  }));
  const arms = [-1, 1].map((side) => ({
    side,
    arm: add(shapes.post, { size: [0.035, 1, 0.035], wrap: WRAP.turned, tone: INK }),
    hand: add(shapes.ball, { size: 0.042, wrap: WRAP.round, tone: PAPER }),
  }));
  return {
    draw(pose) {
      const { lift, roll } = legs(pose);
      const on = raised(pose, lift, roll * 1.6);
      coat.put(on, [0, 0, 0]);
      head.put(on, [0, 0.47, 0.01]);
      hat.put(on, [0, 0.555, -0.045], turn(0, -0.5));
      for (const { side, part } of eyes) part.put(on, [side * 0.047, 0.5, 0.127]);
      for (const { side, arm, hand } of arms) {
        // Both arms up, waving after the lighthouse
        const swing = Math.sin(pose.stride * TAU + side) * 0.09;
        const shoulder: Vec3 = [side * 0.09, 0.35, 0];
        const reach: Vec3 = [
          side * 0.24,
          mix(0.16, 0.56 + swing, pose.up),
          mix(0.03, 0.14, pose.up),
        ];
        const [q, length] = along(shoulder, reach);
        arm.put(on, shoulder, q, [1, length, 1]);
        hand.put(on, reach);
      }
    },
  };
};

const createSheep = (add: AddPart, shapes: Shapes): Figure => {
  const wool = add(shapes.wool, { size: [0.2, 0.18, 0.26], wrap: WRAP.round, tone: PAPER });
  const head = add(shapes.ball, { size: [0.095, 0.105, 0.125], wrap: WRAP.plain, tone: INK });
  const tuft = add(shapes.wool, { size: [0.085, 0.06, 0.08], wrap: WRAP.round, tone: PAPER });
  const ears = [-1, 1].map((side) => ({
    side,
    ear: add(shapes.ball, { size: [0.07, 0.025, 0.035], wrap: WRAP.plain, tone: INK }),
    eye: add(shapes.ball, { size: 0.03, wrap: WRAP.plain, tone: PAPER }),
  }));
  const legs = [0, 1, 2, 3].map((k) => ({
    x: k % 2 ? 0.1 : -0.1,
    z: k < 2 ? 0.13 : -0.13,
    leg: add(shapes.post, { size: [0.03, 0.2, 0.03], wrap: WRAP.turned, tone: INK }),
  }));
  return {
    draw(pose) {
      // Hops: forelegs reach as the hind legs push
      const phase = pose.stride * TAU;
      const hop = Math.max(Math.sin(phase), 0) * 0.13 * pose.up;
      const tip = Math.cos(phase) * 0.16 * pose.up;
      const on: Pose = { ...raised(pose, hop, 0) };
      const tilted: Pose = { ...on, turned: times(on.turned, turn(0, -tip)) };
      wool.put(tilted, [0, 0.29, 0]);
      const neck: Pose = {
        ...raised(tilted, 0.4, 0),
        turned: times(tilted.turned, turn(1, pose.look ?? 0)),
      };
      head.put(neck, [0, 0.02, 0.27], turn(0, 0.25));
      tuft.put(neck, [0, 0.12, 0.22]);
      for (const { side, ear, eye } of ears) {
        ear.put(neck, [side * 0.115, 0.05, 0.23], turn(2, side * -0.4));
        eye.put(neck, [side * 0.05, 0.065, 0.36]);
      }
      for (const { x, z, leg } of legs) {
        const swing = Math.cos(phase + (z > 0 ? 0 : 2.4)) * 0.5 * pose.up;
        leg.put(tilted, [x, 0.2, z], turn(0, Math.PI + swing));
      }
    },
  };
};

/** Swims along +z about its middle. `stride` beats its tail. */
const createWhale = (add: AddPart, shapes: Shapes): Figure => {
  const trunk = add(shapes.whale, { size: 1, wrap: WRAP.turned });
  const flukes = [-1, 1].map((side) => ({
    side,
    fluke: add(shapes.leaf, { size: [0.55, 0.5, 0.62], wrap: WRAP.flat, tone: INK }),
    fin: add(shapes.leaf, { size: [0.42, 0.6, 0.62], wrap: WRAP.flat, tone: INK }),
    white: add(shapes.ball, { size: [0.03, 0.06, 0.06], wrap: WRAP.plain, tone: PAPER }),
    pupil: add(shapes.ball, { size: [0.02, 0.034, 0.034], wrap: WRAP.plain, tone: INK }),
  }));
  return {
    draw(pose) {
      const beat = Math.sin(pose.stride * TAU);
      trunk.put(pose, [0, 0, 0], turn(0, Math.PI / 2));
      for (const { side, fluke, fin, white, pupil } of flukes) {
        const back = times(turn(1, Math.PI - side * 0.95), turn(0, beat * 0.35));
        fluke.put(pose, [0, 0.16, -1.08], back);
        const out = times(turn(2, side * -0.35 + beat * 0.25 * side), turn(1, side * 2.0));
        fin.put(pose, [side * 0.33, -0.16, 0.36], out);
        white.put(pose, [side * 0.362, 0.09, 0.6], turn(1, side * -0.3));
        pupil.put(pose, [side * 0.383, 0.09, 0.61], turn(1, side * -0.3));
      }
    },
  };
};

const createPine = (add: AddPart, shapes: Shapes): Figure => {
  const tree = add(shapes.pine, { size: 0.3, wrap: WRAP.turned });
  return { draw: (pose) => tree.put(pose, [0, 0, 0]) };
};

const createCloud = (add: AddPart, shapes: Shapes): Figure => {
  const puffs = (
    [
      [0, 0.02, 0, 0.24],
      [-0.27, -0.03, 0.02, 0.17],
      [0.27, -0.02, 0, 0.18],
      [0.1, 0.12, -0.05, 0.19],
      [-0.12, 0.08, 0.07, 0.17],
    ] as const
  ).map(([x, y, z, size]) => ({
    at: [x, y, z] as const,
    puff: add(shapes.wool, { size, wrap: WRAP.round, tone: PAPER }),
  }));
  return {
    draw(pose) {
      for (const { at, puff } of puffs) puff.put(pose, at);
    },
  };
};

const MAKERS = {
  lighthouse: createLighthouse,
  house: createHouse,
  keeper: createKeeper,
  sheep: createSheep,
  whale: createWhale,
  pine: createPine,
  cloud: createCloud,
};
export type FigureName = keyof typeof MAKERS;

/** Adds a figure's parts to `bits`. */
export const createFigure = (bits: Bits, shapes: Shapes, name: FigureName): Figure =>
  MAKERS[name]((model, options) => addPart(bits, model, options), shapes);
