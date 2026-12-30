// The turntable's motion, without a GPU: the motor, a hand on the record, and the needle's place

import { clock } from '@typegpu/kit';
import { d } from 'typegpu';
import { COUNT, EIGHTHS, heightAt, hits, notes, ROAD_SHARE, TURN_SECONDS, TURNS } from './score.ts';
import { NEEDLE, roadAt, WAVES } from './stage.ts';

/** Seconds the motor needs to bring the record back to speed. */
const MOTOR = 0.32;
/** How fast the record follows a hand, a second. */
const GRIP = 26;
/** How fast the arm reaches another groove, a second, and how high it lifts on the way. */
const SEEK = { rate: 5, lift: 0.09 };
/** A record scratched by itself: seconds, seconds a stroke, and the pace it reaches. */
const SHOW = { seconds: 2.2, stroke: 0.55, pace: 5.5 };

/** For each eighth, the place in `events` of the last one struck by then, or -1. */
const lastOf = (events: readonly { readonly at: number }[]) =>
  Array.from({ length: COUNT }, (_, eighth) => events.findLastIndex(({ at }) => at <= eighth));
const kicks = hits.filter(({ drum }) => drum === 'kick');
const [lastNote, lastHit, lastKick] = [lastOf(notes), lastOf(hits), lastOf(kicks)];

const wrapped = (turns: number) => ((turns % TURNS) + TURNS) % TURNS;

export function createDeck() {
  let played = 0.012;
  let pace = 1;
  let held = false;
  /** Turns the hand is ahead of the record. */
  let pull = 0;
  /** Turns between the groove the arm is over and the one that plays. */
  let away = 0;
  let show = 0;
  let lean = 0;
  let wind = 1;
  let strain = 0;

  /** Eighths since the needle was on top of the last of `events`, or many before the first. */
  const since = (events: readonly { readonly at: number }[], last: readonly number[]) => {
    const eighth = played * EIGHTHS - 0.5;
    const event = events[last[Math.floor(eighth)] ?? -1];
    return event ? eighth - event.at : 100;
  };
  const waves = Array.from({ length: WAVES }, () => d.vec4f());

  return {
    get played() {
      return played;
    },
    get pace() {
      return pace;
    },
    /** Puts a hand on the record. */
    grab() {
      held = true;
      pull = 0;
      show = 0;
    },
    /** Moves the hand by `turns` around the record, clockwise. */
    move(turns: number) {
      pull += turns;
    },
    release() {
      held = false;
    },
    /** Scratches the record back and forth by itself. */
    scratch() {
      show = SHOW.seconds;
    },
    /** Lifts the arm over to the groove at radius `r`. */
    seek(r: number) {
      const into = played % 1;
      const groove = Math.round((roadAt(0) - r) / (roadAt(0) - roadAt(1)) - into);
      const next = Math.min(TURNS - 1, Math.max(0, groove)) + into;
      away += played - next;
      played = next;
    },

    update(dt: number, motor: number) {
      if (dt <= 0) return;
      if (held) {
        const step = pull * clock.ease(dt, GRIP);
        pull -= step;
        pace = (step / dt) * TURN_SECONDS;
      } else {
        let want = motor;
        if (show > 0) {
          show -= dt;
          const t = 1 - Math.max(show, 0) / SHOW.seconds;
          const swell = Math.min(1, Math.min(t, 1 - t) * 6);
          want += -SHOW.pace * swell * Math.sin((t * SHOW.seconds * Math.PI * 2) / SHOW.stroke);
        }
        pace += (want - pace) * clock.ease(dt, show > 0 ? 24 : 1 / MOTOR);
      }
      const next = played + (pace * dt) / TURN_SECONDS;
      played = wrapped(next);
      away += next - played;
      away -= away * clock.ease(dt, SEEK.rate);

      const jerk = Math.max(-1, Math.min(1, (pace - motor) / 6));
      lean += (jerk * 0.6 - lean) * clock.ease(dt, 12);
      // Up at once as the record is pulled, and held through the strokes
      const pulled = pace < -0.5 || Math.abs(pace - motor) > 2.5;
      strain += ((pulled ? 1 : 0) - strain) * clock.ease(dt, pulled ? 14 : 1.6);
      wind += (Math.max(-1.6, Math.min(1.6, pace)) - wind) * clock.ease(dt, 7);
    },

    /** The needle's tip over land `relief` high. */
    needle(relief: number): [number, number, number] {
      const r = roadAt(played + away);
      const lift = SEEK.lift * Math.min(1, Math.abs(away) * 1.5);
      return [
        Math.cos(NEEDLE) * r,
        heightAt(played) * ROAD_SHARE * relief + lift,
        Math.sin(NEEDLE) * r,
      ];
    },

    /** Eighths since the needle struck a note, on top of its hill. */
    get struck() {
      return since(notes, lastNote);
    },
    /** How hard the last kick still shakes, 0 to 1. */
    get kick() {
      return Math.exp(-since(kicks, lastKick) * 2.2);
    },
    /**
     * The last beats, as waves running out over the land: each one's place in the world, its
     * eighths of age and its strength. They run back in as the record turns back.
     */
    get waves() {
      const eighth = played * EIGHTHS;
      const last = lastHit[Math.floor(eighth - 0.5)] ?? -1;
      waves.forEach((wave, k) => {
        const hit = hits[last - k];
        if (!hit) {
          wave.w = 0;
          return;
        }
        const age = eighth - hit.at - 0.5;
        const angle = NEEDLE + (age / EIGHTHS) * Math.PI * 2;
        const r = roadAt((hit.at + 0.5) / EIGHTHS);
        wave.x = Math.cos(angle) * r;
        wave.y = Math.sin(angle) * r;
        wave.z = age;
        wave.w = hit.drum === 'kick' ? 1 : 0.6;
      });
      return waves;
    },
    /** How much the record is being scratched, 0 to 1. */
    get strain() {
      return strain;
    },
    get pose() {
      return { lean, wind, crouch: Math.min(1, this.kick + Math.abs(lean) * 0.8) };
    },
  };
}
