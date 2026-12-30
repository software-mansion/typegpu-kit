// The show: which garment is worn, which one lies on the floor, and what nobody does with them
// when no one is touching the page

import type { cameras } from '@typegpu/kit';
import { vec3, type Vec3 } from 'math';
import { d, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { createEar, type Audio } from './audio.ts';
import { createBody } from './body.ts';
import type { createDrapes } from './drape.ts';
import { GARMENTS, type GarmentName } from './garments.ts';
import { createLimbs, MAX_TICKS } from './limbs.ts';
import { groove, idle, lapels, mix, putOn, ramp, twirl, vogue } from './moves.ts';
import { nearest } from './reach.ts';
import type { SizeName, Tap } from './page.ts';
import {
  act,
  createWearer,
  go,
  HOME,
  indignant,
  smoothing,
  spin,
  thanks,
  tugAt,
  type Act,
  type Pull,
} from './wearer.ts';
import { createWardrobe, DRESSING, type Hand } from './wardrobe.ts';

/** Ticks a second, and the solver's steps in each. */
export const TICK = 1 / 120;
const SUBSTEPS = 5;
/** Seconds without a touch before nobody goes on with the show. */
const PATIENCE = 6;
/** Seconds a garment lies before it goes into the bag, goes, and leaves the picture empty. */
const [LIES, GOES, BARE] = [0.85, 0.95, 0.5];
/** Seconds the reader can hold on before the cloth is pulled out of their hand. */
const STAMINA = 3.4;
/** Metres in front of the floor's middle that garments enter the button. */
const COUNTER = 0.5;
/** Where the walk out of the picture ends. */
const OUT = { x: 0.92, z: 1.15, turn: 0 };
const OUT_TALL = { x: 0, z: 1.5, turn: 0 };

export function createShow(root: TgpuRoot, drapes: ReturnType<typeof createDrapes>, audio: Audio) {
  const limbs = createLimbs(root, SUBSTEPS);
  const body = createBody();
  const wearer = createWearer();
  const ear = createEar(audio);
  const wardrobe = createWardrobe(root, limbs, TICK / SUBSTEPS, drapes, audio);
  const { choice } = wardrobe;

  let warm = false;
  let tall = false;
  let quiet = PATIENCE;
  let chapter = 0;
  let bare = false;
  let bag = 0;
  let outside = 0;
  let swell = 0;
  let changed: (() => void) | undefined;
  const out = () => (tall ? OUT_TALL : OUT);

  // The reader's hand
  let pull: (Pull & { readonly home: Vec3; readonly before: Vec3 }) | undefined;
  let dragged = 0;
  const ray: cameras.CpuRay<Vec3> = { origin: vec3.create(), direction: vec3.create() };
  const till: cameras.CpuRay<Vec3> = { origin: vec3.create(), direction: vec3.create() };

  const pullingOn = (name: GarmentName, begin: () => void): Act =>
    act(
      DRESSING + 0.35,
      (goal, u) => putOn(goal, Math.max(0, (u - 0.14) / 0.86)),
      () => {
        begin();
        wardrobe.wear(name);
        changed?.();
      },
    );
  /** Lets what is worn fall, and pulls `name` on. */
  const changing = (name: GarmentName) =>
    pullingOn(name, () => {
      if (name !== choice.garment) wardrobe.drop(wearer.pose);
    });
  const gone = () => {
    bag++;
    swell = 1;
    audio.tick();
  };
  /** The garment worn goes into the bag, the picture stands empty, and nobody puts on another. */
  const buying = (): Act[] => [
    act(0.5, (goal) => putOn(goal, 0)),
    act(
      LIES + GOES + BARE,
      (goal) => putOn(goal, 0),
      () => {
        const { origin, direction } = till;
        const into = vec3.scaleAndAdd(
          vec3.create(),
          origin,
          direction,
          (COUNTER - origin[2]) / direction[2],
        );
        wardrobe.drop(wearer.pose, { after: LIES, takes: GOES, into, gone });
        bare = true;
        changed?.();
      },
    ),
    pullingOn(choice.garment, () => (bare = false)),
    ...thanks,
  ];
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
        changed?.();
      },
    );
  /** Walks home first, if away. */
  const homeward = () => (wearer.away ? [go(HOME, 1.4, 'back')] : []);

  /** What each garment is for, once it is out of the picture. */
  const turns: Record<GarmentName, () => Act[]> = {
    dress: () => [
      spin(2, 2.7, twirl),
      act(1.25, (goal, u, t) => vogue(goal, t, ramp(0, 0.45, u))),
      smoothing,
    ],
    hoodie: () => [act(4.2, (goal, _u, t) => groove(goal, t))],
    coat: () => [
      spin(1, 1.7, twirl),
      act(1.7, lapels),
      act(1.1, (goal, u, t) => vogue(goal, t, ramp(0, 0.45, u))),
    ],
  };
  const outing = () => [
    ...homeward(),
    act(1.05, (goal, _u, t) => idle(goal, t * 0.8)),
    go(out(), 1.75, 'strut'),
    ...turns[choice.garment](),
    go(HOME, 1.45, 'back'),
  ];
  const fitting = () => [
    ...homeward(),
    act(0.9, idle),
    sized('6XL', 2.2),
    sized('XS', 1.9),
    sized(choice.size, 1.4),
  ];
  const swap = () => {
    const names = Object.keys(GARMENTS) as GarmentName[];
    return [
      ...homeward(),
      changing(names[(names.indexOf(choice.garment) + 1) % names.length]!),
      act(0.5, idle),
    ];
  };
  /** What nobody does with no one there. */
  const chapters: (() => Act[])[] = [outing, fitting, swap, outing, swap, outing, swap];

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

  /** What the reader's hand does to the cloth. */
  const hand = (): Hand | undefined =>
    pull && {
      grip: 0.35 * ramp(0, 0.12, pull.age),
      eye: d.vec3f(...ray.origin),
      along: d.vec3f(...ray.direction),
      tug: tugAt(pull.age),
      home: d.vec3f(...outward(pull.home)),
    };

  const touch = () => {
    quiet = 0;
    chapter = 0;
  };

  return {
    choice,
    /** The pointer's ray, and the one through the button that fills the bag. */
    ray,
    till,
    /** Whether nobody has nothing on. */
    get bare() {
      return bare;
    },
    /** Garments in the bag. */
    get bag() {
      return bag;
    },

    /** From 1 to 0, how lately a garment went into the bag. */
    get swell() {
      return swell;
    },

    /** Calls `then` whenever the choice changes by itself. */
    onChange(then: () => void) {
      changed = then;
    },

    /** The reader chose something on the page. */
    choose(tap: Tap) {
      touch();
      // Nothing to change while nobody has nothing on
      if (bare) return;
      if (tap.kind === 'garment') {
        if (tap.value === choice.garment) return;
        wearer.home();
        wearer.perform([changing(tap.value)], true);
        return;
      }
      if (tap.kind === 'colour') choice.colour = tap.value;
      else if (tap.kind === 'fabric') choice.fabric = tap.value;
      if (tap.kind === 'colour' || tap.kind === 'fabric') {
        wardrobe.dye();
        wearer.home();
        wearer.perform([spin(1, 1.7, twirl)], true);
      }
      if (tap.kind === 'size') {
        choice.size = tap.value;
        wearer.home();
        wearer.perform([sized(tap.value, 1.7)], true);
      }
      if (tap.kind === 'bag' && wardrobe.worn) {
        wearer.home();
        wearer.perform(buying(), true);
      }
      changed?.();
    },

    /** Takes hold of the cloth under the ray, or of the turntable beside it. */
    hold(x: number) {
      touch();
      const at = vec3.create();
      const { worn } = wardrobe;
      if (worn && nearest(at, body, ray, worn) < 0.035) {
        const taken = inward(at);
        pull = {
          taken,
          now: vec3.clone(taken),
          home: vec3.clone(taken),
          before: vec3.clone(taken),
          age: 0,
        };
        worn.cloth.grab();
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
      if (pull) audio.snatch();
      if (pull && pull.age > 0.5) wearer.perform(indignant);
      pull = undefined;
      wearer.dial.held = false;
    },

    /** How far, from 0 to 1, what is seen has come out of the photograph. */
    get out() {
      return outside;
    },
    /** The middle of what is seen, for its shadow. */
    middle(): Vec3 {
      return [wearer.pose.x * 0.6 + 0.2, 0.8, wearer.pose.z * 0.6];
    },

    /** Runs `ticks` ticks of the body and the cloth. */
    advance(pass: TgpuComputePass, ticks: number, dt: number, fan: number, narrow: boolean) {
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

      swell = Math.max(0, swell - dt * 3);
      const leaving = wearer.away || wardrobe.dragging || pull !== undefined;
      outside += (Number(leaving) - outside) * (1 - Math.exp(-dt * 5));

      limbs.write(body, -1);
      for (let k = 0; k < ticks; k++) {
        wearer.update(TICK, pull);
        body.pose(wearer.pose);
        limbs.write(body, k);
      }
      if (!warm) {
        warm = true;
        body.pose(wearer.pose);
        for (let k = -1; k < MAX_TICKS; k++) limbs.write(body, k);
      }
      limbs.upload();
      const hauled = pull ? vec3.distance(pull.now, pull.before) / Math.max(dt, TICK) : 0;
      if (pull) vec3.copy(pull.before, pull.now);
      audio.stir(ear(wearer.pose, dt) + hauled, choice.fabric);

      wardrobe.advance(pass, wearer.pose, ticks, ticks * TICK, fan, hand());
    },
  };
}
export type Show = ReturnType<typeof createShow>;
