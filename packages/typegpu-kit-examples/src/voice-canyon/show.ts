// The story and the hands: a message is played, speeds up, ends in one word, and gets its reply.
// It knows no GPU. The pointer takes over at any time, and the story goes on from where it left.

import { BARS, DURATION, loudnessAt } from './voice.ts';
import { CHIP, PLAY, riverAt, shareAt, WAVE, xAt } from './layout.ts';

type Phase = 'flat' | 'playing' | 'ended' | 'folding';

/** Seconds of the story's beats. */
const BEATS = {
  /** The flat chat before play, and how long after it the voice begins. */
  flat: 0.55,
  breath: 0.95,
  /** After the last word: the reply leaves, falls this long, and the next message is recorded. */
  reply: 0.45,
  fall: 0.6,
  recording: 1.55,
  fold: 4.6,
  folding: 1.5,
  /** Without a hand on it, a paused message goes on after this. */
  patience: 7,
};
/** Where the story loses patience and taps 2×. */
const HURRY = 0.365;
/** How fast bars rise one after another, and how they swing as they arrive. */
const RISE = { lag: 0.38, apart: 0.036, stiffness: 6.4, swing: 8.5 };
const FAST = 2;

const clamp = (x: number) => Math.min(Math.max(x, 0), 1);
export const smooth = (x: number) => clamp(x) ** 2 * (3 - 2 * clamp(x));

export function createShow() {
  let phase: Phase = 'flat';
  let since = 0;
  let share = 0;
  let drawn = 0;
  let speed = 1;
  let paused = false;
  let idle = Infinity;
  let grabbed: number | undefined;
  /** The reply: seconds since it left, or none; and how many were sent. */
  let reply = -1;
  let replied = false;
  let landed = false;
  let answered = false;
  /** Whether a hand chose the speed, and the seconds since it last changed. */
  let chosen = false;
  let changed = Infinity;
  let opened = 0;
  const pressed = [0, 0];
  const risen: number[] = Array.from({ length: BARS + 2 }, () => 0);
  let rising = true;

  const go = (next: Phase) => {
    phase = next;
    since = 0;
  };
  const play = () => {
    go('playing');
    share = 0;
    drawn = 0;
    speed = 1;
    paused = false;
    replied = false;
    answered = false;
    chosen = false;
    changed = Infinity;
    reply = -1;
    opened = 0;
    pressed[0] = 1;
  };
  const send = () => {
    if (reply < 0 && phase !== 'flat' && phase !== 'folding') reply = 0;
  };
  const back = () => {
    if (phase === 'ended') go('playing');
  };

  return {
    risen,
    pressed,
    get phase() {
      return phase;
    },
    get since() {
      return since;
    },
    /** The playhead, a share of the message, eased. */
    get share() {
      return drawn;
    },
    get speed() {
      return speed;
    },
    get playing() {
      return phase === 'playing' && !paused;
    },
    get held() {
      return grabbed !== undefined;
    },
    /** Seconds since the message opened. */
    get opened() {
      return opened;
    },
    /** 0 for the flat chat seen straight on, 1 for the canyon. */
    get open() {
      if (phase === 'flat') return 0;
      if (phase === 'folding') return 1 - smooth(since / BEATS.folding);
      return smooth((opened - 0.25) / 1.4);
    },
    /** How far the camera has come down to the canyon: ahead of the rock, to watch it rise. */
    get tilt() {
      if (phase === 'flat') return 0;
      if (phase === 'folding') return 1 - smooth(since / BEATS.folding);
      return smooth(opened / 1.05);
    },
    /** How far the ending has settled, from the last word on. */
    get calm() {
      return phase === 'ended' ? smooth(since / 1.4) : phase === 'folding' ? 1 : 0;
    },
    /** Whether the bars moved this frame. */
    get rising() {
      return rising;
    },
    /** How far through its fall the reply is, 0 to 1, or -1. */
    get reply() {
      return reply < 0 ? -1 : reply / BEATS.fall;
    },
    /** Whether the reply has landed since the last `update`. */
    get landed() {
      return landed;
    },
    /** Whether the reply lies in the chat. */
    get answered() {
      return answered && (phase === 'playing' || phase === 'ended');
    },
    /** Whether the next message is on its way. */
    get recording() {
      return phase === 'ended' && since > BEATS.recording;
    },
    /** How loudly it rains and how hard the spring runs. */
    weather() {
      const wet = phase === 'playing' && opened > 0.8;
      const loud = loudnessAt(drawn);
      const rain = wet && (!paused || grabbed !== undefined) ? 0.06 + loud * 0.2 : 0;
      const first = Math.exp(-(((opened - 1.35) / 0.5) ** 2)) * 1.6;
      // At 2× it all comes at once, then keeps coming
      const surge = speed > 1 ? Math.exp(-(((changed - 0.3) / 0.4) ** 2)) : 0;
      const flood = speed > 1 ? 3.2 + 6 * surge : 1;
      return {
        surge,
        rain: rain * (speed > 1 ? 3 + 5 * surge : 1),
        spring: phase === 'playing' && opened > 0.7 ? (paused ? 0.25 : 0.46 * flood) + first : 0.32,
      };
    },

    update(dt: number, options: { readonly speed: number }) {
      since += dt;
      idle += dt;
      landed = false;
      pressed[0] *= Math.exp(-dt * 7);
      changed += dt;
      pressed[1] = changed < 0.35 ? 1 : Math.exp(-(changed - 0.35) * 7);
      if (phase === 'flat' && since > BEATS.flat) play();
      if (phase === 'playing') {
        opened += dt;
        if (paused && idle > BEATS.patience) paused = false;
        if (grabbed !== undefined) share = grabbed;
        else if (!paused && opened > BEATS.breath) {
          share += (dt * speed * options.speed) / DURATION;
          if (speed === 1 && !chosen && share > HURRY && share < HURRY + 0.1) {
            speed = FAST;
            changed = 0;
          }
          if (share >= 1) {
            share = 1;
            go('ended');
          }
        }
      }
      if (phase === 'ended') {
        opened += dt;
        if (since > BEATS.reply && !replied) {
          replied = true;
          send();
        }
        if (since > BEATS.fold && idle > BEATS.patience) go('folding');
      }
      if (phase === 'folding' && since > BEATS.folding + 0.1) {
        go('flat');
        share = 0;
        speed = 1;
        reply = -1;
      }
      if (reply >= 0) {
        const before = reply;
        reply += dt;
        landed = before < BEATS.fall && reply >= BEATS.fall;
        if (landed) {
          answered = true;
          reply = -1;
        }
      }
      drawn += (share - drawn) * (1 - Math.exp(-dt * (grabbed === undefined ? 30 : 11)));

      const was = risen.slice();
      for (let bar = 0; bar < BARS + 2; bar++) {
        if (phase === 'flat') risen[bar] = 0;
        else if (phase === 'folding') {
          risen[bar] = 1 - smooth((since - (BARS + 1 - bar) * 0.016) / 0.85);
        } else {
          const t = Math.max(opened - RISE.lag - bar * RISE.apart, 0);
          const left = Math.exp(-t * RISE.stiffness);
          risen[bar] = left < 1e-3 ? 1 : 1 - left * Math.cos(t * RISE.swing) - left * t * 1.2;
        }
      }
      rising = risen.some((each, bar) => Math.abs(each - was[bar]!) > 1e-5);
    },

    /** A hand on the message: where it meets the marks on the plateau, and where the river. */
    press([markX, markZ]: readonly [number, number], [x, z]: readonly [number, number]) {
      idle = 0;
      if (phase === 'flat' || phase === 'folding') return play();
      if (Math.hypot(markX - PLAY.x, markZ - PLAY.z) < PLAY.radius * 1.4) {
        pressed[0] = 1;
        if (phase === 'ended') return play();
        paused = !paused;
        return;
      }
      if (
        Math.abs(markX - CHIP.x) < CHIP.half.x * 1.4 &&
        Math.abs(markZ - CHIP.z) < CHIP.half.y * 2.2
      ) {
        changed = 0;
        chosen = true;
        speed = speed === 1 ? FAST : 1;
        back();
        return;
      }
      if (z > 1.75) return send();
      if (x > WAVE.from && x < WAVE.to) {
        back();
        share = shareAt(x);
        paused = false;
      }
    },
    drag(x: number) {
      idle = 0;
      if (phase === 'flat' || phase === 'folding') play();
      back();
      paused = false;
      grabbed = shareAt(x);
    },
    release() {
      grabbed = undefined;
      idle = 0;
    },
    send,
  };
}

export type Show = ReturnType<typeof createShow>;

/** Where the cloud hangs over the message at `s`. */
export function cloudAt(s: number, time: number) {
  const x = xAt(s);
  return [x, 4.4 + Math.sin(time * 1.7) * 0.03, riverAt(x).middle - 0.05] as const;
}

/** The camera: from straight above the chat to low over the canyon, by how far it is open. */
export function shotAt(show: Show, aspect: number, flatHalf: number, flatMiddle: number) {
  const open = show.tilt;
  const tall = aspect < 1;
  const travel = smooth(show.share);
  // Tall views are bound by the block's width, wide ones by its height
  const near = tall ? 3.1 : Math.max(5.65, 3.53 * aspect);
  const far = tall ? 3.4 : Math.max(5.9, 3.69 * aspect);
  const last = tall ? Math.max(3.8, 4.2 * aspect) : Math.max(6, 3.86 * aspect);
  const calm = show.phase === 'ended' || show.phase === 'folding' ? show.calm : 0;
  const mix = (a: number, b: number) => a + (b - a) * open;
  const head = xAt(show.share);
  const follow = tall ? head * 0.72 : -0.35 + travel * 0.65;
  const played = near + (far - near) * smooth((show.share - 0.25) / 0.6);
  const wide = played + (last - played) * calm;
  const half = Math.exp(Math.log(flatHalf) * (1 - open) + Math.log(wide) * open);
  return {
    halfWidth: half,
    yaw: mix(0, tall ? 0.95 - calm * 0.87 : -0.14 + travel * 0.3),
    pitch: mix(Math.PI / 2 - 1e-3, (tall ? 0.78 : 0.68) + calm * 0.16),
    target: [
      mix(0, follow + calm * (tall ? -0.72 : 0.75)),
      mix(0, (tall ? 2.7 : 1.85) - calm * 0.55),
      mix(flatMiddle, (tall ? 0.6 : 0.05) + calm * (tall ? 0.1 : 0.3)),
    ] as const,
  };
}
