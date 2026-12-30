import * as sdf from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { Body, HERE, Orders, Plan, unturned } from './bodies.ts';
import { CELL, COUNT, DUCK, LIP, MEETINGS, slotOf, SPOUT, SYNC } from './week.ts';

/** Corner radius of a block's footprint. */
const CORNER = 0.1;
/** How far inside its sides a block hides the water, clear of its waterline. */
const HIDES = 0.05;
/** Water shallower than this on top of a standing block is rain on it, not the flood over it. */
const FILM = 0.2;
/** Where the sync doesn't quite seal the spout: the gaps at its sides, from its middle. */
const GAPS = { from: 0.5, until: 0.64, soft: 0.04 };
const LANDING = { pause: 0.55, stagger: 0.07 };

const placed = () =>
  MEETINGS.map((meeting) => {
    const { x, z } = slotOf(meeting);
    return {
      at: d.vec3f(x, 0, z),
      yaw: 0,
      velocity: d.vec3f(),
      spin: 0,
      lean: d.vec2f(),
      leaning: d.vec2f(),
      facing: d.vec2f(1, 0),
      afloat: 0,
      sunk: 0,
      squash: 0,
      squashing: 0,
      scale: 1,
      wait: -1,
      life: HERE,
      free: 0,
      stuck: 0,
    };
  });

/** Bodies of the meetings, which the water lifts, carries and turns. */
export function createMeetings(root: TgpuRoot) {
  const plans = root.createReadonly(
    d.arrayOf(Plan, COUNT),
    MEETINGS.map((meeting, i) => {
      const { x, z, halfX, halfZ } = slotOf(meeting);
      const { height, draft } = meeting;
      const rank = i === DUCK ? 0 : LANDING.pause + ((i * 7) % COUNT) * LANDING.stagger;
      return {
        home: d.vec2f(x, z),
        half: d.vec2f(halfX, halfZ),
        height,
        draft,
        wait: rank + 0.35,
      };
    }),
  );
  const bodies = root.createBuffer(d.arrayOf(Body, COUNT), placed()).$usage('storage');
  const seen = bodies.as('readonly');
  const orders = root.createUniform(Orders);
  /** The meeting in the hand, or -1. */
  const hand = root.createMutable(d.i32, -1);
  /** The story's cue in the one tick that hears it, or 0. */
  const cue = root.createBuffer(d.u32, 0).$usage('storage', 'uniform');
  /** 1 once the stand-up has come back as a duck. */
  const comeback = root.createMutable(d.f32, 0);

  /** What the meetings do to the water at a point: raise its bed, or press on it. */
  const standing = (at: d.v2f) => {
    'use gpu';
    let raised = d.f32(0);
    let pressed = d.f32(0);
    let hidden = d.f32(99);
    for (let i = 0; i < COUNT; i++) {
      const it = seen.$[i];
      const plan = plans.$[i];
      const away = at - it.at.xz;
      if (it.life !== HERE || std.dot(away, away) > std.dot(plan.half, plan.half) + 0.05) {
        continue;
      }
      const edge = sdf.sdRoundedBox2d(unturned(away, it.facing), plan.half * it.scale, CORNER);
      const cover = std.saturate(0.5 - edge / (CELL * 3));
      // One still falling into its slot dams nothing yet
      const grounded = (1 - it.afloat) * std.smoothstep(0.3, 0.05, it.at.y);
      raised = std.max(raised, cover * grounded * plan.height * it.scale);
      pressed = std.max(pressed, cover * it.afloat * it.sunk);
      if (edge < -HIDES && it.afloat > 0.5 && it.sunk < plan.height * 0.9) {
        hidden = std.min(hidden, it.at.y + plan.height * 0.7);
      }
      if (cover * grounded > 0.5) {
        hidden = -FILM;
      }
    }
    // The big one plugs the spout when it jams there, but for two jets past its sides
    const aside = std.abs(at.x - SPOUT.x);
    if (at.y > LIP.from - 0.06 && aside < SPOUT.half + 0.12) {
      const plug = seen.$[SYNC];
      const near =
        std.smoothstep(0.95, 0.78, LIP.from - plug.at.z) *
        std.smoothstep(0.75, 0.35, std.abs(plug.at.x - SPOUT.x)) *
        std.smoothstep(0.8, 0.55, plug.at.y);
      const gap =
        std.smoothstep(GAPS.from - GAPS.soft, GAPS.from, aside) *
        std.smoothstep(GAPS.until + GAPS.soft, GAPS.until, aside);
      const seals = std.select(d.f32(0), near * (1 - gap), plug.life === HERE && plug.stuck === 1);
      raised = std.max(raised, seals * (LIP.height - SPOUT.height + 0.12));
    }
    return d.vec3f(raised, pressed, hidden);
  };

  return {
    buffer: bodies,
    /** The bodies and plans, for the kernels that move them. */
    bodies: bodies.as('mutable'),
    plans,
    orders,
    hand,
    /** Written by whoever hears it, and read by the rest. */
    cue: cue.as('mutable'),
    cued: cue.as('uniform'),
    comeback,
    standing,
    /** The meeting in the hand, or -1. */
    held: () => {
      'use gpu';
      return hand.$;
    },
    /** A meeting's body, in any stage. */
    bodyOf: (i: number) => {
      'use gpu';
      return Body(seen.$[i]);
    },
    /** A meeting's plan, in any stage. */
    planOf: (i: number) => {
      'use gpu';
      return Plan(plans.$[i]);
    },
    /** 1 while the stand-up is a duck, in any stage. */
    quacks: comeback.buffer.as('readonly'),
  };
}

export type Meetings = ReturnType<typeof createMeetings>;
