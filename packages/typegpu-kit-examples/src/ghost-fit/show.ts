// The show: which garment is worn, which one lies on the floor, and what nobody does with them
// when no one is touching the page

import type { cameras } from '@typegpu/kit';
import { vec3, type Vec3 } from 'math';
import { d, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { CONES, createBody } from './body.ts';
import { createLoom, type Cloth, type Orders } from './cloth.ts';
import type { createDrapes } from './drape.ts';
import { CLOTH, COLOURS, FABRICS } from './fabrics.ts';
import { GARMENTS, type GarmentName } from './garments.ts';
import { createLimbs, MAX_TICKS } from './limbs.ts';
import { groove, idle, lapels, mix, putOn, ramp, twirl, vogue } from './moves.ts';
import { SIZES, type Choice, type SizeName, type Tap } from './page.ts';
import { act, createWearer, go, HOME, indignant, spin, thanks, tugAt, type Act, type Pull } from './wearer.ts';

/** Ticks a second, and the solver's steps in each. */
export const TICK = 1 / 120;
const SUBSTEPS = 5;
/** Ticks a garment hangs before it is first seen. */
const HANGING = 80;
/** Seconds without a touch before nobody goes on with the show. */
const PATIENCE = 6;
/** Seconds the reader can hold on before the cloth is pulled out of their hand. */
const STAMINA = 3.4;
/** How firmly necklines, waistbands and cuffs keep their place. */
const HOLD = 0.09;
/** Seconds to pull a garment on. */
const DRESSING = 2.1;
/** Metres above its place that a garment comes from. */
const ABOVE = 2.1;
/** Seconds the old garment lies on the floor, and how long it takes to be dragged away. */
const LYING = 2.4;
const DRAGGED = 1.5;
/** Where the walk out of the picture ends. */
const OUT = { x: 0.92, z: 1.15, turn: 0 };
const OUT_TALL = { x: 0.1, z: 1.25, turn: -0.1 };

interface Piece {
  readonly name: GarmentName;
  readonly cloth: Cloth;
  readonly drawn: ReturnType<ReturnType<typeof createDrapes>['add']>;
  state: 'away' | 'worn' | 'dropped';
  /** Seconds in that state. */
  age: number;
  /** Seconds of dressing left. */
  dressing: number;
  /** The size as drawn, easing to the one chosen. */
  girth: number;
  length: number;
  readonly where: Vec3;
}

export function createShow(root: TgpuRoot, drapes: ReturnType<typeof createDrapes>) {
  const limbs = createLimbs(root, SUBSTEPS);
  const loom = createLoom(root, limbs, TICK / SUBSTEPS);
  const body = createBody();
  const wearer = createWearer();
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
      girth: 1,
      length: 1,
      where: vec3.create(),
    };
  });
  const pieceOf = (name: GarmentName) => pieces.find((piece) => piece.name === name)!;

  /** Dresses a piece in the colour and cloth chosen. */
  const dye = (piece: Piece) => {
    const { outer, inner, trim, second } = COLOURS[piece.name][choice.colour]!;
    const { hang, shine } = FABRICS[choice.fabric];
    piece.cloth.fabric.write(hang);
    piece.drawn.look.write({ ...shine, outer, inner, trim, second });
  };
  dye(pieceOf('dress'));

  let warming = HANGING;
  let time = 0;
  let tall = false;
  let quiet = PATIENCE;
  let chapter = 0;
  let changed = () => {};
  const out = () => (tall ? OUT_TALL : OUT);

  // The reader's hand
  let pull: (Pull & { taken: Vec3; now: Vec3; readonly home: Vec3 }) | undefined;
  let dragged = 0;
  const ray: cameras.CpuRay<Vec3> = { origin: vec3.create(), direction: vec3.create() };

  /** Lets the garment worn fall, and pulls `name` on. */
  const change = (name: GarmentName) => {
    const old = pieceOf(choice.garment);
    if (name === choice.garment && old.state === 'worn') return;
    old.state = 'dropped';
    old.age = 0;
    vec3.set(old.where, wearer.pose.x, 0, wearer.pose.z);
    choice.garment = name;
    choice.colour = 0;
    choice.fabric = CLOTH[name];
    const next = pieceOf(name);
    next.state = 'worn';
    next.age = 0;
    next.dressing = DRESSING + 0.35;
    next.girth = SIZES[choice.size].girth;
    next.length = SIZES[choice.size].length;
    next.cloth.fit();
    dye(next);
    changed();
  };
  const changing = (name: GarmentName): Act =>
    act(DRESSING + 0.35, (goal, u) => putOn(goal, ramp(0.14, 1, u) === 0 ? 0 : (u - 0.14) / 0.86), () =>
      change(name),
    );
  const sized = (size: SizeName, seconds: number): Act =>
    act(
      seconds,
      (goal, u, t) => {
        idle(goal, 2 + t * 0.4);
        // Looks down at what the dress is doing
        const look = Math.sin(Math.min(1, u * 1.15) * Math.PI);
        goal.bend[0] += look * 0.14;
        goal.nod[0] += look * 0.5;
        const spread = ramp(0.1, 0.4, u) * (1 - ramp(0.7, 1, u));
        goal.handL[0] = mix(goal.handL[0], 0.38, spread);
        goal.handR[0] = mix(goal.handR[0], -0.38, spread);
        goal.handL[1] = mix(goal.handL[1], -0.12, spread);
        goal.handR[1] = mix(goal.handR[1], -0.12, spread);
      },
      () => {
        choice.size = size;
        changed();
      },
    );

  /** What each garment is for, once it is out of the picture. */
  const turns: Record<GarmentName, () => Act[]> = {
    dress: () => [
      spin(2, 2.7, twirl),
      act(1.25, (goal, u, t) => vogue(goal, t, ramp(0, 0.45, u))),
      ...indignant,
    ],
    hoodie: () => [act(4.2, groove)],
    coat: () => [
      spin(1, 1.7, twirl),
      act(1.7, lapels),
      act(1.1, (goal, u, t) => vogue(goal, t, ramp(0, 0.45, u))),
    ],
  };
  const outing = () => [
    act(0.45, (goal) => idle(goal, 0)),
    go(out(), 1.6),
    ...turns[choice.garment](),
    go(HOME, 1.45, true),
  ];
  const fitting = () => [act(0.9, idle), sized('6XL', 2.2), sized('XS', 1.9), sized('M', 1.4)];
  const swap = () => {
    const names = Object.keys(GARMENTS) as GarmentName[];
    return [changing(names[(names.indexOf(choice.garment) + 1) % names.length]!), act(0.5, idle)];
  };
  /** What nobody does with no one there. */
  const chapters: (() => Act[])[] = [outing, fitting, swap, outing, swap, outing, swap];

  /** Metres from the pointer's ray to the body, and the point of the body nearest it. */
  const nearest = (at: Vec3) => {
    let best = 1e3;
    const point = vec3.create();
    const start = vec3.create();
    const end = vec3.create();
    const test = (radius: number) => {
      const reach = vec3.dot(vec3.sub(vec3.create(), point, ray.origin), ray.direction);
      const on = vec3.scaleAndAdd(vec3.create(), ray.origin, ray.direction, reach);
      const gap = vec3.distance(on, point) - radius;
      if (gap >= best) return;
      best = gap;
      vec3.copy(at, on);
    };
    const { girth } = pieceOf(choice.garment);
    for (const { bone, a, b, ra, rb } of CONES) {
      if (bone === 'head' || bone.startsWith('foot')) continue;
      body.at(bone, a, start);
      body.at(bone, b, end);
      for (let k = 0; k <= 4; k++) {
        vec3.lerp(point, start, end, k / 4);
        test(mix(ra, rb, k / 4) * girth);
      }
    }
    // The skirt round the legs
    body.at('pelvis', [0, 1, 0], start);
    for (let k = 0; k <= 6; k++) {
      vec3.set(point, start[0], mix(1, 0.3, k / 6), start[2]);
      test(mix(0.14, choice.garment === 'dress' ? 0.32 : 0.16, k / 6) * girth);
    }
    return best;
  };
  /** From the world to the wearer's own axes, and back. */
  const inward = (at: Vec3): Vec3 => {
    const { x, z, turn } = wearer.pose;
    const from = vec3.set(vec3.create(), at[0] - x, at[1], at[2] - z);
    return vec3.rotateY(from, from, [0, 0, 0], -turn);
  };
  const outward = (at: Vec3): Vec3 => {
    const { x, z, turn } = wearer.pose;
    const from = vec3.rotateY(vec3.create(), at, [0, 0, 0], turn);
    return vec3.set(from, from[0] + x, from[1], from[2] + z);
  };

  const idleOrders = (): d.InferInput<typeof Orders> => ({
    size: d.vec2f(1),
    follow: 0,
    hold: 0,
    offset: d.vec3f(),
    filled: 0,
    wind: d.vec3f(),
    grip: 0,
    eye: d.vec3f(),
    reach: 0,
    along: d.vec3f(0, 0, -1),
    tug: 0,
    home: d.vec3f(),
    time,
  });

  const direct = (piece: Piece, dt: number, fan: number) => {
    const orders = idleOrders();
    const { girth, length } = SIZES[choice.size];
    const by = 1 - Math.exp(-dt * 3.2);
    if (piece.state === 'worn') {
      piece.girth += (girth - piece.girth) * by;
      piece.length += (length - piece.length) * by;
    }
    orders.size = d.vec2f(piece.girth, piece.length);
    const gust = 0.75 + 0.35 * Math.sin(time * 2.3) + 0.2 * Math.sin(time * 5.1 + 1);
    orders.wind = d.vec3f(fan * gust * 0.9, fan * gust * 0.35, -fan * gust * 0.5);

    if (piece.state === 'worn') {
      orders.hold = HOLD;
      orders.filled = 1;
      if (piece.dressing > 0) {
        // Comes down over raised arms, then fills out with whoever is in it
        const u = 1 - piece.dressing / DRESSING;
        const down = ramp(0, 0.66, u);
        orders.offset = d.vec3f(0, ABOVE * (1 - down) * (1 - down), 0);
        orders.follow = mix(0.22, 0.012, ramp(0.35, 0.8, u)) * (1 - ramp(0.8, 0.96, u));
        orders.filled = ramp(0.6, 0.84, u) * (1 + 0.07 * Math.sin(ramp(0.8, 1, u) * Math.PI));
        orders.hold = HOLD * ramp(0.7, 0.9, u);
        piece.dressing -= dt;
      }
      if (pull) {
        orders.grip = 0.35 * ramp(0, 0.12, pull.age);
        orders.eye = d.vec3f(...ray.origin);
        orders.along = d.vec3f(...ray.direction);
        orders.tug = tugAt(pull.age);
        orders.home = d.vec3f(...outward(pull.home));
      }
    }
    if (piece.state === 'dropped') {
      // Nobody takes it by a sleeve and drags it off
      const t = (piece.age - LYING) / DRAGGED;
      if (t > 0) {
        const at: Vec3 = [
          piece.where[0] - 0.15 - 4.4 * t * t,
          0.1 + 0.5 * ramp(0, 0.4, t),
          piece.where[2] + 0.1,
        ];
        orders.grip = 0.3;
        orders.eye = d.vec3f(...at);
        orders.along = d.vec3f(0, 1, 0);
        orders.reach = 0.001;
      }
      if (piece.age - dt <= LYING && piece.age > LYING) {
        orders.eye = d.vec3f(piece.where[0] - 0.2, 2, piece.where[2] + 0.1);
        orders.along = d.vec3f(0, -1, 0);
        piece.cloth.grab();
      }
      if (t > 1) piece.state = 'away';
    }
    piece.drawn.shown = piece.state !== 'away';
    piece.cloth.orders.write(orders);
  };

  const touch = () => {
    quiet = 0;
    chapter = 0;
  };

  return {
    choice,
    ray,

    /** Calls `then` whenever the choice changes by itself. */
    onChange(then: () => void) {
      changed = then;
    },
    dye: () => dye(pieceOf(choice.garment)),

    /** The reader chose something on the page. */
    choose(tap: Tap) {
      touch();
      if (tap.kind === 'garment') {
        if (tap.value !== choice.garment) wearer.perform([changing(tap.value)]);
        return;
      }
      if (tap.kind === 'colour') choice.colour = tap.value;
      else if (tap.kind === 'fabric') choice.fabric = tap.value;
      if (tap.kind === 'colour' || tap.kind === 'fabric') {
        dye(pieceOf(choice.garment));
        wearer.home();
        wearer.perform([spin(1, 1.25, twirl)], true);
      }
      if (tap.kind === 'size') {
        choice.size = tap.value;
        wearer.home();
        wearer.perform([sized(tap.value, 1.7)], true);
      }
      if (tap.kind === 'bag') wearer.perform(thanks);
      changed();
    },

    /** Takes hold of the cloth under the ray, or of the turntable beside it. */
    hold(x: number) {
      touch();
      const at = vec3.create();
      const near = nearest(at);
      if (near < 0.035 && pieceOf(choice.garment).dressing <= 0) {
        const taken = inward(at);
        pull = { taken, now: vec3.clone(taken), home: vec3.clone(taken), age: 0 };
        pieceOf(choice.garment).cloth.grab();
        wearer.perform([]);
        return;
      }
      wearer.dial.held = true;
      wearer.dial.speed = 0;
      dragged = x;
    },
    /** Moves what is held: the ray has moved too, and the pointer is at `x`, from 0 to 1. */
    drag(x: number, dt: number) {
      quiet = 0;
      if (pull) {
        // Where the ray passes over the point that was taken
        const at = outward(pull.taken);
        const reach = vec3.dot(vec3.sub(at, at, ray.origin), ray.direction);
        vec3.scaleAndAdd(at, ray.origin, ray.direction, reach);
        vec3.copy(pull.now, inward(at));
        return;
      }
      if (!wearer.dial.held) return;
      const by = (x - dragged) * 7;
      dragged = x;
      wearer.dial.turn += by;
      wearer.dial.speed = mix(wearer.dial.speed, by / Math.max(dt, 1 / 120), 0.35);
    },
    release() {
      touch();
      if (pull && pull.age > 0.5) wearer.perform(indignant);
      pull = undefined;
      wearer.dial.held = false;
    },

    /** The middle of what is seen, for its shadow. */
    middle(): Vec3 {
      return [wearer.pose.x * 0.6 + 0.2, 0.8, wearer.pose.z * 0.6];
    },

    /** Runs `ticks` ticks of the body and the cloth. */
    advance(pass: TgpuComputePass, ticks: number, dt: number, fan: number, narrow: boolean) {
      time += dt;
      tall = narrow;
      quiet += dt;
      if (pull) {
        quiet = 0;
        pull.age += dt;
        if (pull.age > STAMINA) this.release();
      }
      if (quiet > PATIENCE && !wearer.busy && !wearer.dial.held) {
        wearer.perform(chapters[chapter % chapters.length]!());
        chapter++;
      }

      limbs.write(body, -1);
      for (let k = 0; k < ticks; k++) {
        wearer.update(TICK, pull);
        body.pose(wearer.pose);
        limbs.write(body, k);
      }
      if (warming) {
        body.pose(wearer.pose);
        for (let k = -1; k < MAX_TICKS; k++) limbs.write(body, k);
      }
      limbs.upload();

      for (const piece of pieces) {
        piece.age += dt;
        if (piece.state === 'away') {
          piece.drawn.shown = false;
          continue;
        }
        direct(piece, dt, fan);
        for (let k = 0; k < (warming || 0); k++) piece.cloth.step(pass, 0);
        const loose = piece.state === 'dropped' && piece.age > LYING;
        for (let k = 0; k < ticks; k++) piece.cloth.step(pass, k, !loose);
        piece.cloth.settle(pass);
      }
      warming = 0;
    },
  };
}
export type Show = ReturnType<typeof createShow>;
