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
import {
  groove,
  idle,
  lapels,
  looksDown,
  mix,
  putOn,
  ramp,
  squeezed,
  swamped,
  twirl,
  vogue,
} from './moves.ts';
import { nearest } from './reach.ts';
import type { News, SizeName, Tap } from './page.ts';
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
const [LIES, GOES, BARE] = [0.75, 0.9, 0.6];
/** Seconds the reader can hold on before the cloth is pulled out of their hand. */
const STAMINA = 2.4;
/** Metres in front of the floor's middle that garments enter the button. */
const COUNTER = 0.5;
/** Where the walk out of the picture ends. */
const OUT = { x: 0.98, z: 0.68, turn: 0 };
const OUT_TALL = { x: 0, z: 1.55, turn: 0 };

export function createShow(root: TgpuRoot, drapes: ReturnType<typeof createDrapes>, audio: Audio) {
  const limbs = createLimbs(root, SUBSTEPS);
  const body = createBody();
  const wearer = createWearer();
  const wardrobe = createWardrobe(root, limbs, TICK / SUBSTEPS, drapes, audio);
  const { choice } = wardrobe;
  const { inward, outward } = wearer;

  let warm = false;
  let tall = false;
  let quiet = PATIENCE;
  let chapter = 0;
  let bare = false;
  /** Whether what is worn is on its way into the bag. */
  let sold = false;
  let bag = 0;
  let outside = 0;
  let swell = 0;
  /** The size the reader wants, whatever nobody is trying on. */
  let wanted: SizeName = choice.size;
  let flare = 0;
  /** Where feet came down since last asked, and the pointer over the page. */
  let landings: Vec3[] = [];
  let hovering = false;
  let changed: (() => void) | undefined;
  const out = () => (tall ? OUT_TALL : OUT);

  // The reader's hand
  let pull:
    | (Pull & {
        readonly home: Vec3;
        readonly before: Vec3;
        /** The ray it was taken along, until the cloth has found what lies on it. */
        first: cameras.CpuRay<Vec3> | undefined;
      })
    | undefined;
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
    act(0.45, (goal) => putOn(goal, 0)),
    {
      seconds: LIES + GOES + BARE,
      // Goes back to the photograph while there is nothing on to be seen in
      play(goal, u, _t, from) {
        putOn(goal, 0);
        const back = ramp(0.2, 0.8, u);
        goal.x = mix(from.x, HOME.x, back);
        goal.z = mix(from.z, HOME.z, back);
        goal.turn = mix(from.turn, HOME.turn, back);
      },
      begin() {
        const { origin, direction } = till;
        const into = vec3.scaleAndAdd(
          vec3.create(),
          origin,
          direction,
          (COUNTER - origin[2]) / direction[2],
        );
        wardrobe.drop(wearer.pose, { after: LIES, takes: GOES, into, gone });
        bare = true;
        sold = false;
        changed?.();
      },
    },
    pullingOn(choice.garment, () => (bare = false)),
    ...thanks,
  ];
  const sized = (size: SizeName, seconds: number): Act =>
    act(
      seconds,
      size === 'XS' ? squeezed : size === '3XL' || size === '6XL' ? swamped : looksDown,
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
      spin(2, 2.9, twirl),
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
    sized('6XL', 2.5),
    sized('XS', 2.2),
    sized(wanted, 1.4),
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

  const ear = createEar(audio, ([x, , z]) => {
    if (outside > 0.5) landings.push(outward([x, 0, z]));
  });
  /** Where a pointer that holds nothing is, on the wearer's plane. */
  const notice = () => {
    if (!hovering || bare) return undefined;
    const by = (wearer.pose.z - ray.origin[2]) / ray.direction[2];
    return inward(vec3.scaleAndAdd(vec3.create(), ray.origin, ray.direction, by));
  };

  /** What the reader's hand does to the cloth. */
  const hand = (): Hand | undefined =>
    pull && {
      grip: 0.35 * ramp(0, 0.12, pull.age),
      eye: d.vec3f(...(pull.first ?? ray).origin),
      along: d.vec3f(...(pull.first ?? ray).direction),
      tug: tugAt(pull.age),
      home: d.vec3f(...outward(pull.home)),
    };

  const touch = () => {
    quiet = 0;
    chapter = 0;
    if (choice.size !== wanted) {
      choice.size = wanted;
      changed?.();
    }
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
    /** What is worth saying of nobody now, if not of the size. */
    get news(): News | undefined {
      if (bare) return 'bare';
      if (pull) return 'held';
      return wearer.away ? 'away' : undefined;
    },
    /** Where the wearer is, on the floor. */
    get at() {
      return wearer.pose;
    },
    /** Where feet came down on the page since this was last called. */
    landed() {
      const all = landings;
      landings = [];
      return all;
    },
    /** Whether a pointer hovers over the page, along `ray`. */
    hover(over: boolean) {
      hovering = over;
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
      if (bare || sold) {
        changed?.();
        return;
      }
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
        wanted = tap.value;
        choice.size = wanted;
        wearer.home();
        wearer.perform([sized(tap.value, 2.4)], true);
      }
      if (tap.kind === 'bag') {
        // What is still being pulled on is bought once it is on
        sold = true;
        wearer.perform(buying(), !wardrobe.worn);
      }
      changed?.();
    },

    /** Takes hold of the cloth under the ray, or of the turntable beside it. */
    hold(x: number) {
      touch();
      if (sold) return;
      const at = vec3.create();
      const { worn } = wardrobe;
      if (worn && nearest(at, body, ray, worn, flare) < 0.035) {
        const taken = inward(at);
        pull = {
          taken,
          now: vec3.clone(taken),
          home: vec3.clone(taken),
          before: vec3.clone(taken),
          first: { origin: vec3.clone(ray.origin), direction: vec3.clone(ray.direction) },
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
      if (pull && pull.age > 0.5 && !sold) wearer.perform(indignant);
      pull = undefined;
      wearer.dial.held = false;
    },

    /** How far, from 0 to 1, what is seen has come out of the photograph. */
    get out() {
      return outside;
    },
    /** Where the feet are on the floor, and how hard they press. */
    footing() {
      const { feet, weight } = wearer.footing();
      return { feet, weight: weight.mul(wardrobe.filled) };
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

      const seen = notice();
      const before = wearer.pose.turn;
      limbs.write(body, -1);
      for (let k = 0; k < ticks; k++) {
        wearer.update(TICK, pull, seen);
        body.pose(wearer.pose);
        limbs.write(body, k);
      }
      if (!warm) {
        warm = true;
        body.pose(wearer.pose);
        for (let k = -1; k < MAX_TICKS; k++) limbs.write(body, k);
      }
      // A skirt stands out as its wearer turns, and falls back after
      const by = wearer.pose.turn - before;
      const whirl = ticks ? Math.abs(Math.atan2(Math.sin(by), Math.cos(by))) / (ticks * TICK) : 0;
      flare += (Math.min(0.4, whirl * 0.05) - flare) * (1 - Math.exp(-dt * 6));
      limbs.upload();
      const hauled = pull ? vec3.distance(pull.now, pull.before) / Math.max(dt, TICK) : 0;
      if (pull) vec3.copy(pull.before, pull.now);
      audio.stir(ear(wearer.pose, dt) + hauled, choice.fabric);

      wardrobe.advance(pass, wearer.pose, ticks, ticks * TICK, fan, hand());
      if (pull && ticks) pull.first = undefined;
    },
  };
}
export type Show = ReturnType<typeof createShow>;
