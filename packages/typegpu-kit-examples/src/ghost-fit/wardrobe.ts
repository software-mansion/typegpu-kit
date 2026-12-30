// The garments: which one is worn, which lies on the floor or is on its way out, and what each is
// told to do every frame

import { vec3, type Vec3 } from 'math';
import { d, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Audio } from './audio.ts';
import type { Pose } from './body.ts';
import { createLoom, type Cloth } from './cloth.ts';
import type { createDrapes } from './drape.ts';
import { CLOTH, COLOURS, FABRICS, type FabricName } from './fabrics.ts';
import { GARMENTS, type GarmentName } from './garments.ts';
import type { Limbs } from './limbs.ts';
import { mix, ramp } from './moves.ts';
import { SIZES, type Choice } from './stock.ts';
import type { Orders } from './weave.ts';

/** Ticks a garment hangs before it is first seen. */
const HANGING = 80;
/** How firmly necklines, waistbands and cuffs keep their place. */
const HOLD = 0.09;
/** Seconds to pull a garment on. */
export const DRESSING = 2.1;
/** Metres above its place that a garment comes from, and up to where its layers are told apart. */
const [ABOVE, LAYERED] = [2.1, 0.3];
/** Seconds until a dropped garment's bulk lands. */
const LANDS = 0.5;

/** The light left deep inside each. */
const DEPTHS: Record<GarmentName, number> = { dress: 0.3, hoodie: 0.5, coat: 0.3 };
/** Metres above its place from which a garment casts a shadow into the picture. */
const CASTS = 0.6;

/** How a garment on the floor leaves. */
export interface Way {
  /** Seconds it lies there, and then takes. */
  readonly after: number;
  readonly takes: number;
  /** Where it is drawn into, if it is not dragged off to the left. */
  readonly into?: Readonly<Vec3>;
  /** Called once it has gone. */
  readonly gone?: () => void;
}
const AWAY: Way = { after: 2.4, takes: 1.7 };

/** What the reader's hand does to the garment worn. */
export type Hand = Pick<d.InferInput<typeof Orders>, 'grip' | 'eye' | 'along' | 'tug' | 'home'>;

interface Piece {
  readonly name: GarmentName;
  readonly cloth: Cloth;
  readonly drawn: ReturnType<ReturnType<typeof createDrapes>['add']>;
  state: 'away' | 'worn' | 'dropped';
  /** Seconds in that state. */
  age: number;
  /** Seconds of dressing left, and the metres above its place it comes from. */
  dressing: number;
  from: number;
  /** The size as drawn, easing to the one chosen. */
  girth: number;
  length: number;
  /** Where it was dropped, and how it leaves. */
  readonly where: Vec3;
  way: Way;
  /** What it was last worn in. */
  colour: number;
  fabric: FabricName;
}

export function createWardrobe(
  root: TgpuRoot,
  limbs: Limbs,
  step: number,
  drapes: ReturnType<typeof createDrapes>,
  audio: Audio,
) {
  const loom = createLoom(root, limbs, step);
  const choice: Choice = { garment: 'dress', colour: 0, size: 'M', fabric: 'silk' };
  const pieces = (Object.keys(GARMENTS) as GarmentName[]).map((name): Piece => {
    const cloth = loom.sew(GARMENTS[name]());
    return {
      name,
      cloth,
      drawn: drapes.add(cloth),
      state: name === choice.garment ? 'worn' : 'away',
      age: 0,
      dressing: 0,
      from: ABOVE,
      girth: 1,
      length: 1,
      where: vec3.create(),
      way: AWAY,
      colour: 0,
      fabric: CLOTH[name],
    };
  });
  const chosen = () => pieces.find(({ name }) => name === choice.garment)!;

  /** Dresses the garment chosen in the colour and cloth chosen. */
  const dye = () => {
    const piece = chosen();
    piece.colour = choice.colour;
    piece.fabric = choice.fabric;
    const { outer, inner, trim, second } = COLOURS[piece.name][piece.colour]!;
    const { hang, shine } = FABRICS[piece.fabric];
    piece.cloth.fabric.write(hang);
    piece.drawn.look.write({
      ...shine,
      outer,
      inner,
      trim,
      second,
      depths: DEPTHS[piece.name],
      signed: 1,
      into: d.vec4f(),
    });
  };
  dye();

  let warming = HANGING;
  let time = 0;

  const direct = (piece: Piece, pose: Pose, dt: number, fan: number, hand: Hand | undefined) => {
    const { girth, length } = SIZES[choice.size];
    const gust = 0.75 + 0.35 * Math.sin(time * 2.3) + 0.2 * Math.sin(time * 5.1 + 1);
    const orders: d.InferInput<typeof Orders> = {
      size: d.vec2f(piece.girth, piece.length),
      follow: 0,
      hold: 0,
      offset: d.vec3f(),
      filled: 0,
      wind: d.vec3f(fan * gust * 0.9, fan * gust * 0.35, -fan * gust * 0.5),
      grip: 0,
      eye: d.vec3f(),
      reach: 0,
      along: d.vec3f(0, 0, -1),
      tug: 0,
      home: d.vec3f(),
      hands: piece.state === 'worn' ? pose.hands : 0,
    };
    let lift = 0;
    if (piece.state === 'worn') {
      const by = 1 - Math.exp(-dt * 3.2);
      piece.girth += (girth - piece.girth) * by;
      piece.length += (length - piece.length) * by;
      orders.hold = HOLD;
      orders.filled = 1;
      if (piece.dressing > 0) {
        // Comes down over raised arms, then fills out with whoever is in it
        const u = 1 - piece.dressing / DRESSING;
        const down = ramp(0, 0.66, u);
        lift = piece.from * (1 - down) * (1 - down);
        orders.offset = d.vec3f(0, lift, 0);
        orders.follow = mix(0.22, 0.012, ramp(0.35, 0.8, u)) * (1 - ramp(0.8, 0.96, u));
        orders.filled = ramp(0.6, 0.84, u) * (1 + 0.07 * Math.sin(ramp(0.8, 1, u) * Math.PI));
        orders.hold = HOLD * ramp(0.7, 0.9, u);
        piece.dressing -= dt;
      }
      if (hand) Object.assign(orders, hand);
    }
    if (piece.state === 'dropped') {
      const { after, takes, into, gone } = piece.way;
      const [x, , z] = piece.where;
      const t = (piece.age - after) / takes;
      if (piece.age - dt <= LANDS && piece.age > LANDS) audio.fall();
      if (piece.age - dt <= after && t > 0) {
        // Nobody takes hold of the heap from above
        orders.eye = d.vec3f(x + (into ? 0.2 : -0.2), 2, z + 0.1);
        orders.along = d.vec3f(0, -1, 0);
        piece.cloth.grab();
      } else if (t > 0) {
        // And drags it off
        const up = 0.1 + (into ? 0.28 : 0.5) * ramp(0, 0.4, t);
        orders.grip = 0.3;
        orders.eye = into
          ? d.vec3f(mix(x + 0.15, into[0], t * t), up, mix(z + 0.1, into[2], t * t))
          : d.vec3f(x - 0.15 - 6 * t * t, up, z + 0.1);
        if (into) piece.drawn.look.patch({ into: d.vec4f(...into, ramp(0.1, 1.05, t)) });
        orders.along = d.vec3f(0, 1, 0);
        orders.reach = 0.001;
      }
      if (t >= 1) {
        piece.state = 'away';
        gone?.();
      }
    }
    piece.cloth.orders.write(orders);
    return lift;
  };

  return {
    choice,
    dye,
    /** The garment on the wearer, unless there is none or it is still being pulled on. */
    get worn() {
      const piece = chosen();
      return piece.state === 'worn' && piece.dressing <= 0 ? piece : undefined;
    },

    /** How far, from 0 to 1, someone fills what is worn. */
    get filled() {
      const { state, dressing } = chosen();
      return state === 'worn' ? 1 - ramp(0.1, 0.8, dressing) : 0;
    },
    /** Whether a garment is going into the bag right now. */
    get swallowing() {
      return pieces.some(
        ({ state, age, way: { into, after, takes } }) =>
          state === 'dropped' && into !== undefined && age > after + takes * 0.5,
      );
    },
    /** Whether a garment is being dragged off. */
    get dragging() {
      return pieces.some(({ state, age, way }) => state === 'dropped' && age > way.after);
    },

    /** Lets what is worn fall round whoever is at `x`, `z`, to leave by `way`. */
    drop({ x, z }: Pose, way = AWAY) {
      const piece = chosen();
      if (piece.state !== 'worn') return;
      piece.state = 'dropped';
      piece.age = 0;
      piece.way = way;
      piece.drawn.look.patch({ signed: 0 });
      vec3.set(piece.where, x, 0, z);
    },

    /** Pulls `name` on: from above, or up from the floor if it still lies there. */
    wear(name: GarmentName) {
      choice.garment = name;
      const piece = chosen();
      choice.colour = piece.colour;
      choice.fabric = piece.fabric;
      piece.from = piece.state === 'dropped' ? 0 : ABOVE;
      if (piece.state === 'away') {
        piece.girth = SIZES[choice.size].girth;
        piece.length = SIZES[choice.size].length;
        piece.cloth.fit();
      }
      piece.state = 'worn';
      piece.age = 0;
      piece.dressing = DRESSING + 0.35;
      dye();
    },

    /** Runs `ticks` ticks of every garment about, `dt` seconds in all. */
    advance(
      pass: TgpuComputePass,
      pose: Pose,
      ticks: number,
      dt: number,
      fan: number,
      hand: Hand | undefined,
    ) {
      time += dt;
      for (const piece of pieces) {
        piece.age += dt;
        if (piece.state !== 'away') {
          const lift = direct(piece, pose, dt, fan, hand);
          for (let k = 0; k < warming; k++) piece.cloth.step(pass, 0);
          // Dragged off, or smoothed by hand, cloth passes through itself, and so comes untangled
          const loose = piece.state === 'dropped' ? piece.age > piece.way.after : pose.hands > 0;
          piece.drawn.casts = lift < CASTS;
          const layered = !loose && lift < LAYERED;
          for (let k = 0; k < ticks; k++) piece.cloth.step(pass, k, layered);
          piece.cloth.settle(pass);
        }
        piece.drawn.shown = piece.state !== 'away';
      }
      warming = 0;
    },
  };
}
