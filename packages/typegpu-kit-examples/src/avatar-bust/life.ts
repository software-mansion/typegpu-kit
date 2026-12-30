// How the busts behave toward you and each other: whom each one watches, what a tap sets off, and
// what they do when nobody is about. Knows nothing of the GPU

import type { Layout } from './layout.ts';
import {
  act,
  LANDED,
  LEAVING,
  LENGTHS,
  REACTIONS,
  SNEEZE_AT,
  type Act,
  type MoodName,
  type Reaction,
} from './mood.ts';
import { clamp, createBody, settle, type Body, type Pose, type Temper } from './poise.ts';
import { under, wayBetween, wayTo, type Way } from './sight.ts';
import { createTrail } from './trail.ts';
import {
  CLICK,
  cursorAt,
  HOVER,
  GREETING,
  LOOM,
  OPENING,
  pairOf,
  PEEK,
  POKE,
  ROUND,
  SHADES,
  SPREAD,
  STARE,
  WATCHED,
  within,
} from './script.ts';

/** What a member looks at. */
type Focus = 'pointer' | 'viewer' | 'floor' | number;

interface Member extends Body {
  focus: Focus;
  /** When it next looks elsewhere. */
  turns: number;
  reaction: Reaction | undefined;
  reacted: number;
  side: number;
  reactions: number;
  /** A mood it was given, and until when. */
  given: MoodName | undefined;
  until: number;
  /** When the pointer came to it. */
  roused: number;
  /** From when until when it is wishing someone well. */
  blessing: readonly [number, number];
  /** What its line says it is up to, if anything, and what it says out loud. */
  doing: string | undefined;
  speech: string | undefined;
}

/** Something a scene shows or sounds. */
export interface Events {
  sneeze?(member: number): void;
  tap?(member: number, reaction: Reaction): void;
  land?(member: number): void;
  /** The wall's own cursor clicked, at this place in pixels. */
  click?(x: number, y: number): void;
}

/** Seconds everyone's eyes are behind the pointer, and their heads: by how far off it is, in head
 * units, so that a jump goes through the wall as a wave. */
const GLANCE = 0.02;
const lagOf = (away: number) => Math.min(0.09 + 0.016 * away, 0.26);
/** Seconds a pointer may rest before they lose interest, and before the wall runs its own. */
const BORED = 2.4;
const ALONE = 7;
/** Seconds a sleeper takes to come out, once an eye is open. */
const WAKING = 0.55;
/** Seconds it stays out after a tap, whether or not the pointer stays: a finger does not. */
const UPRIGHT = 3.4;
/** How far a hovered member comes out, against the sleeper's all the way. */
const CURIOUS = 0.62;

export function createLife(tempers: readonly Temper[], events: Events, random = Math.random) {
  const between = (low: number, high: number) => low + (high - low) * random();
  const members: Member[] = tempers.map((temper, i) => ({
    ...createBody(temper, i),
    focus: 'viewer',
    turns: 0,
    reaction: undefined,
    reacted: 0,
    side: 1,
    reactions: temper.first,
    given: undefined,
    until: 0,
    roused: 0,
    blessing: [0, 0],
    doing: undefined,
    speech: undefined,
  }));

  let time = 0;
  /** The pointer in pixels, when it last moved, and whether it is a reader's. */
  const pointer = { x: 0, y: 0, turn: 0, moved: -99, held: false, real: false };
  /** Whether all of them watch the wall's own cursor. */
  let performing = false;
  /** The sleeper a tap woke, and until when it stays up. */
  const woken = { member: -1, until: 0 };
  /** When this round of the script began, and how many there have been. */
  let began = 0;
  let round = 0;
  /** Seconds into the round at the last frame. */
  let last = -1;
  let hovered = -1;
  const trail = createTrail();

  const react = (index: number, reaction?: Reaction) => {
    const m = members[index]!;
    if (m.reaction === 'shades') {
      // Off they come, unless they are only just on
      if (time - m.reacted > 1) m.reacted = Math.min(m.reacted, time - LENGTHS.shades + LEAVING);
      return;
    }
    if (m.reaction && time - m.reacted < 1) return;
    m.reaction = reaction ?? REACTIONS[m.reactions++ % REACTIONS.length]!;
    m.reacted = time;
    m.side = m.yaw > 0 ? -1 : 1;
    events.tap?.(index, m.reaction);
  };

  const give = (m: Member, mood: MoodName, seconds: number) => {
    m.given = mood;
    m.until = time + seconds;
  };

  /** A pointer comes out of nowhere: whoever is up starts at it. */
  const alarm = () => {
    for (const m of members) {
      if (m.temper.aloof) continue;
      give(m, 'startled', 0.4);
      m.speed.pitch -= 1.8;
    }
  };

  const memberAt = (layout: Layout, x: number, y: number) => under(layout, members, x, y);

  /** Picks something else to look at, when nothing on the wall asks for it. */
  const wander = (m: Member, index: number, columns: number) => {
    const roll = random();
    m.turns = time + between(0.7, 2.3);
    if (roll > 0.62) {
      m.focus = roll < 0.76 ? 'viewer' : 'floor';
      return;
    }
    const column = clamp((index % columns) + (random() < 0.5 ? 1 : -1), 0, columns - 1);
    const down = random() < 0.3 ? 1 : 0;
    const row = (Math.floor(index / columns) + down) % Math.ceil(members.length / columns);
    const other = row * columns + column;
    const them = members[other];
    m.focus = other === index || !them ? 'viewer' : other;
    if (them && them !== m && them.focus === index) {
      // Caught staring: one of them has to look away
      give(m, 'doubt', 1.1);
      give(them, 'startled', 0.5);
      them.turns = time + 0.45;
    } else if (random() < 0.4) {
      give(m, random() < 0.6 ? 'doubt' : 'amused', between(0.8, 1.6));
    }
  };

  /** What a member's last tap has it do now, with what that does to the others. */
  const carryOn = (m: Member, index: number, layout: Layout, dt: number): Act | undefined => {
    if (!m.reaction) return undefined;
    const { spots, unit } = layout;
    const now = time - m.reacted;
    const passed = (at: number) => now - dt < at && now >= at;
    if (m.reaction === 'sneeze' && passed(SNEEZE_AT)) {
      m.speed.pitch += 6;
      events.sneeze?.(index);
      const away = (j: number) =>
        Math.hypot(spots[j]!.x - spots[index]!.x, spots[j]!.y - spots[index]!.y) / unit;
      // The two nearest who are up wish it well
      const polite = members
        .map((_, j) => j)
        .filter((j) => j !== index && !members[j]!.temper.aloof);
      polite.sort((a, b) => away(a) - away(b));
      polite.length = Math.min(polite.length, 2);
      members.forEach((other, j) => {
        if (other === m) return;
        const across = spots[j]!.x - spots[index]!.x;
        const near = away(j) < 4.4;
        // Whoever wished the last one well is spoken over
        other.blessing = [0, 0];
        give(other, near ? 'startled' : 'doubt', between(0.9, 1.6));
        other.focus = index;
        other.turns = time + between(1.1, 2);
        if (near) {
          other.speed.yaw += (across > 0 ? 1 : -1) * 3;
        }
        if (polite.includes(j)) {
          const from = time + between(0.5, 0.95);
          other.blessing = [from, from + 1.3];
        }
      });
    }
    if (m.reaction === 'shades' && passed(LANDED)) {
      m.speed.pitch += 3.2;
      events.land?.(index);
    }
    const doing = act(m.reaction, now, m.side);
    if (!doing) m.reaction = undefined;
    return doing;
  };

  /** Runs the wall's own cursor, `t` seconds into the round. */
  const perform = (t: number, layout: Layout) => {
    const { victim } = pairOf(round);
    cursorAt(t, POKE + SNEEZE_AT, round, layout, pointer);
    const passed = (moment: number) => last < moment && t >= moment;
    if (passed(CLICK) || passed(POKE)) events.click?.(pointer.x, pointer.y);
    if (passed(POKE)) react(victim, 'sneeze');
    if (passed(WATCHED[0])) alarm();
    const from = layout.spots[victim]!;
    const away = layout.spots.map(({ x, y }) => Math.hypot(x - from.x, y - from.y));
    const farthest = Math.max(...away);
    away.forEach((distance, i) => {
      if (passed(SHADES + (SPREAD * distance) / farthest)) react(i, 'shades');
    });
    if (within(t, OPENING)) for (const m of members) m.blinks = Math.max(m.blinks, time + 0.5);
    last = t;
  };

  const update = (dt: number, layout: Layout) => {
    time += dt;
    const { spots, unit, columns } = layout;
    const first = time === dt;
    const idle = time - pointer.moved;
    const real = pointer.real && (pointer.held || idle < ALONE);
    if ((!real && pointer.real) || time - began > ROUND) {
      if (!pointer.real) round++;
      pointer.real = real;
      began = time;
      last = -1;
    }
    const t = time - began;
    const { star } = pairOf(round);
    if (real) pointer.turn = 0;
    else perform(t, layout);
    performing = !real && within(t, WATCHED);
    // Nobody has seen it anywhere else yet
    if (first) trail.start(pointer.x, pointer.y);

    trail.add(pointer.x, pointer.y, time);

    const watched = performing || (real && (idle < BORED || pointer.held));
    const before = hovered;
    if (real) {
      hovered = watched ? memberAt(layout, pointer.x, pointer.y) : -1;
      if (hovered < 0 && time < woken.until) hovered = woken.member;
    } else hovered = within(t, HOVER) ? star : -1;
    if (hovered >= 0 && hovered !== before) members[hovered]!.roused = time;
    const looming = !real && within(t, LOOM);

    members.forEach((m, i) => {
      const { temper } = m;
      const spot = spots[i]!;
      const on = hovered === i;
      let doing = carryOn(m, i, layout, dt);
      // At the end of a round only the sleeper looks over his glasses, at the cursor on the floor
      const peeking = !real && !!temper.aloof && within(t, PEEK);
      if (doing?.shades !== undefined && !real && t > STARE + 1.5) {
        if (peeking) doing = { ...doing, shades: -0.36 };
        else if (doing.shades < 0) doing = { ...doing, mood: 'cool', shades: 0 };
      }
      if (time > m.until) m.given = undefined;
      // He sleeps on with glasses on his nose
      const busy = doing && m.reaction !== 'shades';
      const asleep = !!temper.aloof && !on && !busy && !m.given;

      // Whom it watches
      if (asleep) {
        m.focus = 'viewer';
        m.turns = time;
      } else if (watched && (!temper.aloof || on)) {
        if (m.focus !== 'pointer') {
          m.focus = 'pointer';
          if (real && random() < 0.4) m.blinks = Math.min(m.blinks, time + between(0.02, 0.25));
        }
        m.turns = time + between(0, 0.9);
      } else if (!real && (t > STARE || t < WATCHED[0])) {
        m.focus = 'viewer';
        m.turns = time + between(0, 0.6);
      } else if (time > m.turns) {
        wander(m, i, columns);
      }
      if (looming && !on && !temper.aloof && within(t, [LOOM[0] + 0.3, LOOM[0] + 1.6])) {
        const { x, y } = spots[star]!;
        if (Math.hypot(x - spot.x, y - spot.y) < unit * 4.2) give(m, 'startled', 0.4);
      }

      // The way there, in head units, from between the eyes
      let toward: Way = [0, 0, 1];
      let eyes: Way | undefined;
      const facing = looming && on && t < GREETING;
      const seen = (lag: number) => wayTo(layout, i, m.lean, ...trail.at(time - lag));
      if (m.focus === 'pointer' && !facing) {
        toward = seen(lagOf(Math.hypot(pointer.x - spot.x, pointer.y - spot.y) / unit));
        eyes = seen(GLANCE);
      } else if (m.focus === 'floor') {
        toward = [0.35 * m.side, -0.6, 1];
      } else if (typeof m.focus === 'number') {
        toward = wayBetween(layout, i, m.focus);
      }
      if (peeking) eyes = seen(0);

      const waking = !!temper.aloof && on && time - m.roused < WAKING;
      const curious = temper.aloof ? 1 : CURIOUS;
      const lean = on && !waking ? (real ? curious : looming ? 1 : 0.12) : 0;
      // Whoever is about to sneeze comes out for it
      const inhaling = m.reaction === 'sneeze' && time - m.reacted < SNEEZE_AT + 0.25;
      let mood: MoodName = asleep ? 'asleep' : on ? 'doubt' : 'calm';
      if (waking || peeking) mood = 'waking';
      if (!asleep) mood = doing?.mood ?? (on ? undefined : m.given) ?? mood;
      const resting = m.focus === 'viewer' || facing;
      settle(
        m,
        {
          toward,
          eyes: eyes ?? toward,
          resting,
          asleep: asleep && !peeking,
          doing,
          mood,
          side: m.side,
          hovered: on,
          lean: inhaling ? Math.max(lean, 0.4) : lean,
        },
        time,
        dt,
        random,
      );

      m.doing = doing?.does;
      const blessing = time > m.blessing[0] && time < m.blessing[1] ? 'bless you' : undefined;
      m.speech = doing?.says ?? blessing ?? (on && m.lean > 0.3 ? temper.greeting : undefined);
    });
  };

  return {
    members: members as readonly (Pose & Pick<Member, 'focus' | 'temper' | 'doing' | 'speech'>)[],
    /** The pointer in pixels, the wall's own while no reader has one here. */
    pointer: pointer as { readonly x: number; readonly y: number; readonly turn: number },
    react,
    /** A reader tapped a member: it reacts, but a sleeper is only woken. */
    poke(index: number) {
      const m = members[index]!;
      if (!m.temper.aloof || m.lean > 0.3) react(index);
      else Object.assign(woken, { member: index, until: time + UPRIGHT });
    },
    update,
    memberAt,
    /** The member the pointer is on, or -1. */
    get hovered() {
      return hovered;
    },
    /** Whether the wall's own cursor is on it. */
    get shown() {
      return !pointer.real;
    },
    /** Whether any pointer has their attention. */
    get attended() {
      return performing || (pointer.real && (pointer.held || time - pointer.moved < BORED));
    },
    /** How many have their eyes on the pointer. */
    get watching() {
      return members.filter(({ focus }) => focus === 'pointer').length;
    },
    /** The pointer moved, in pixels. */
    point(x: number, y: number) {
      if (!pointer.real) alarm();
      pointer.x = x;
      pointer.y = y;
      pointer.moved = time;
      pointer.real = true;
    },
    hold(held: boolean) {
      pointer.held = held;
      pointer.moved = time;
    },
    /** The wall changed size by these factors, and the pointer's place with it. */
    resize(x: number, y: number) {
      pointer.x *= x;
      pointer.y *= y;
      trail.start(pointer.x, pointer.y);
    },
    /** The pointer is gone: they give it a moment, then turn to each other. */
    leave() {
      pointer.held = false;
      pointer.moved = Math.min(pointer.moved, time - BORED + 0.6);
    },
  };
}
