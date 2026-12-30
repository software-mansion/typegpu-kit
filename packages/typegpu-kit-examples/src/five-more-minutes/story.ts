import { clock } from '@typegpu/kit';
import type { Pose } from './sleeper.ts';

/** Seconds into its waking at which the exposed clock does things. */
const WAKING = { peek: 0.45, read: 1.0, stare: 1.75, slap: 2.3, reach: 2.75, haul: 3.05, done: 4.2 };
/** Seconds the sleeper sleeps before the alarm rings again. */
const DOZE = 1.7;
/** Metres of pull it takes to expose the sleeper, and the slack before its arms feel any. */
const FREE = 0.62;
const SLACK = 0.1;
/** Seconds between the sleeper's heaves. */
const BEAT = 1.15;

const smooth = (from: number, to: number, t: number) => {
  const s = Math.min(1, Math.max(0, (t - from) / (to - from)));
  return s * s * (3 - 2 * s);
};
const mix = (from: number, to: number, t: number) => from + (to - from) * t;
/** Rises to 1 over `rise` seconds and falls back over `fall`. */
const bump = (t: number, rise: number, fall: number) =>
  t <= 0 || t >= rise + fall ? 0 : t < rise ? smooth(0, rise, t) : 1 - smooth(rise, rise + fall, t);

/** What the sound listens for. */
export type Cue = 'grab' | 'heave' | 'free' | 'gasp' | 'slap' | 'haul' | 'snooze' | 'dodge';

export type Story = ReturnType<typeof createStory>;

/**
 * The fight over the duvet, on the CPU: what the sleeper does as the alarm rings, how far its arms
 * give and when it lets go. It writes a pose, a face and two hands for the frame.
 */
export function createStory(tell: (cue: Cue) => void) {
  let phase: 'asleep' | 'waking' = 'asleep';
  /** Seconds in this phase, and in all. */
  let t = 0;
  let seconds = 0;
  let snoozes = 0;
  /** Seconds until the alarm rings, and since a heave began. */
  let until = 0;
  let heave = 9;
  let beat = 0;
  /** What is left of the sleeper's strength, from 1 to 0. */
  let stamina = 1;
  let pulled = false;
  /** Seconds since the last startle, tap on Stop and tap on Snooze. */
  let startled = 9;
  let dodged = 9;
  let snoozed = 9;
  /** Metres the hem has come towards the feet. */
  const drawn = clock.spring({ stiffness: 260, damping: 21 });
  const jolt = clock.spring({ stiffness: 420, damping: 16 });
  const rolling = clock.spring({ stiffness: 34, damping: 7 });
  const leaning = clock.spring({ stiffness: 60, damping: 11, value: 0.62 });

  const pose: Pose = {
    x: 0,
    y: 0.34,
    z: -0.1,
    lean: 0.62,
    roll: 0,
    tilt: 0,
    breath: 0,
    knees: 0.75,
    sway: 0,
    hammer: 0,
  };
  const face = {
    gaze: [0, 0] as [number, number],
    lids: [1, 1] as [number, number],
    brow: 0,
    mouth: 0,
    smile: 0,
    pupil: 1,
  };
  const makeHand = () => ({
    /** Where it takes the hem, and how strongly, from 0 to 1. */
    target: [0, 0, 0] as [number, number, number],
    grip: 1,
    /** From 0, free, to 1, on the duvet, and which part of it: the hem or Snooze. */
    held: 1,
    on: 'hem' as 'hem' | 'snooze',
    curl: 1,
    slack: 0,
  });
  const hands = [makeHand(), makeHand()];

  const now = {
    pose,
    face,
    hands,
    ringing: 0,
    snoozes: 0,
    /** How far each button is pressed, from 0 to 1. */
    pressed: [0, 0] as [number, number],
    /** Metres the freed duvet carries on by itself: up and towards the feet. */
    carry: [0, 0] as [number, number],
    /** How hard the sleeper's feet spread the duvet out again, from 0 to 1. */
    spread: 0,
    /** Whether the freed duvet still carries the pointer's grip along. */
    flying: false,
    exposed: false,
  };

  const snooze = () => {
    snoozes++;
    until = 0;
    now.snoozes = snoozes;
  };

  const sleep = () => {
    phase = 'asleep';
    t = 0;
    until = DOZE;
    stamina = 1;
    beat = 0;
    rolling.velocity = 5.5;
  };

  const asleep = (dt: number, pull: number, strength: number) => {
    until -= dt;
    const rings = until <= 0;
    now.ringing = rings ? 1 : 0;
    if (rings && until > -dt) startled = 0;

    const effort = Math.max(0, pull - SLACK);
    if (pull > SLACK && !pulled) tell('grab');
    pulled = pull > SLACK;
    beat = effort > 0.08 ? beat + dt : 0;
    if (beat > BEAT) {
      beat = 0;
      heave = 0;
      tell('heave');
    }
    const strain = Math.min(1, effort / 0.7);
    stamina = Math.min(1, Math.max(0, stamina + (effort > 0.05 ? -strain / (2.1 * strength) : 0.7) * dt));
    // It heaves the hem back up the bed, less each time
    const back = bump(heave, 0.16, 0.5) * (0.2 + 0.3 * stamina);
    const give = effort * mix(0.86, 0.42, stamina);
    const dodge = bump(dodged, 0.12, 0.5) * 0.3;
    const burrow = bump(snoozed, 0.3, 1.2) * 0.16;
    drawn.step(Math.min(give - back * Math.min(1, effort * 4), FREE + 0.1) - dodge - burrow, dt);
    if (stamina <= 0 && drawn.value > FREE * 0.7) {
      phase = 'waking';
      t = 0;
      now.flying = true;
      tell('free');
      return;
    }

    const tug = Math.min(1, strain * 1.4);
    const breath = Math.sin(seconds * 1.85);
    pose.breath = mix(0.014 + breath * 0.016, 0.01 + Math.sin(seconds * 9) * 0.004, tug);
    leaning.step(0.62 + drawn.value * 0.35 - back * 0.4, dt);
    rolling.step(Math.sin(seconds * 0.7) * 0.08, dt);
    pose.knees = mix(0.75, 1, Math.max(tug, bump(startled, 0.06, 0.5)));
    face.lids[0] = mix(1, 0.42, tug);
    face.lids[1] = mix(1, 0.34, tug);
    face.brow = mix(0.1, 1, tug);
    face.gaze[0] = 0;
    face.gaze[1] = -0.35;
    face.mouth = 0;
    face.smile = mix(0.2, -0.75, tug);
    face.pupil = 1;
    for (const [k, hand] of hands.entries()) {
      const side = k === 0 ? -1 : 1;
      hand.on = 'hem';
      hand.held = 1;
      hand.grip = 1;
      hand.curl = 1;
      hand.slack = Math.max(0, 0.5 - drawn.value);
      hand.target[0] = side * 0.3 + Math.sin(seconds * 31 + k * 2) * 0.006 * tug;
      hand.target[1] = 0.62 - Math.max(0, drawn.value) * 0.05;
      hand.target[2] = -0.62 + drawn.value;
    }
  };

  const waking = (dt: number) => {
    const w = WAKING;
    now.ringing = t < w.slap + 0.12 ? 1 : 0;
    now.carry[0] = bump(t, 0.3, 0.6) * 0.45;
    now.carry[1] = smooth(0, 0.7, t) * 0.95;
    now.flying = t < 0.75;
    const crossed = (at: number) => t >= at && t - dt < at;
    if (crossed(w.read)) tell('gasp');
    if (crossed(w.slap)) {
      tell('slap');
      snooze();
    }
    if (crossed(w.haul)) tell('haul');

    const haul = smooth(w.haul, w.done, t);
    const peek = smooth(w.peek, w.peek + 0.2, t);
    const horror = smooth(w.read, w.read + 0.15, t) * (1 - smooth(w.slap, w.reach, t));
    const stare = smooth(w.stare, w.stare + 0.15, t);
    leaning.step(mix(0.78, 0.98, horror) - haul * 0.4 + bump(t - w.slap + 0.2, 0.2, 0.4) * 0.25, dt);
    rolling.step(Math.sin(t * 38) * 0.02 * (1 - peek), dt);
    pose.breath = 0.012 + Math.sin(t * 14) * 0.004;
    pose.knees = mix(1, 0.72, horror);
    const blink = bump(t - w.stare - 0.02, 0.07, 0.09);
    face.lids[0] = Math.max(mix(mix(1, 0.45, peek), 0, horror), blink, haul * 0.8);
    face.lids[1] = Math.max(mix(1, 0, horror), blink, haul * 0.8);
    face.brow = mix(mix(0.5, -1, horror), 1, smooth(w.slap - 0.15, w.slap, t));
    face.gaze[0] = mix(mix(0.3, 0, stare), -0.6, smooth(w.slap - 0.2, w.slap, t));
    face.gaze[1] = mix(mix(-0.2, 1, horror), -0.35, stare);
    face.mouth = horror * mix(0.55, 1, stare);
    face.smile = mix(-0.5, 0.9, haul);
    face.pupil = mix(1, 0.55, horror);

    for (const [k, hand] of hands.entries()) {
      const side = k === 0 ? -1 : 1;
      const slap = k === 0 ? bump(t - w.slap + 0.22, 0.22, 0.3) : 0;
      const reach = smooth(w.reach, w.haul, t);
      hand.on = t < w.reach ? 'snooze' : 'hem';
      hand.held = Math.max(slap, reach);
      hand.grip = t < w.haul - 0.1 ? 0 : smooth(w.haul - 0.1, w.haul + 0.15, t);
      hand.curl = mix(mix(0.5, 0.1, horror), 1, smooth(w.haul - 0.1, w.haul, t));
      hand.slack = 0.35 * (1 - Math.max(slap, reach));
      // Over in an arc from the foot of the bed to the pillow
      const over = Math.sin(Math.min(1, haul * 1.05) * Math.PI);
      hand.target[0] = side * mix(0.36, 0.3, haul);
      hand.target[1] = mix(0.35, 0.6, haul) + over * 0.42;
      hand.target[2] = mix(1.05, -0.66, haul);
    }
    now.pressed[0] = bump(t - w.slap + 0.03, 0.06, 0.35);
    drawn.value = 0;
    drawn.velocity = 0;
    if (t > w.done) {
      now.pressed[0] = 0;
      sleep();
    }
  };

  return {
    now,

    /** Advances `dt` seconds under a `pull` in metres against a sleeper of some `strength`. */
    update(dt: number, pull: number, strength: number) {
      seconds += dt;
      t += dt;
      startled += dt;
      dodged += dt;
      snoozed += dt;
      heave += dt;
      now.pressed[1] = bump(dodged, 0.05, 0.25);
      now.pressed[0] = bump(snoozed, 0.06, 0.4);
      now.exposed = phase === 'waking';
      if (phase === 'waking') waking(dt);
      else asleep(dt, pull, strength);
      if (phase === 'asleep') {
        now.flying = false;
        now.carry[0] = 0;
        now.carry[1] = 0;
      }

      if (startled === 0) jolt.velocity = 1.9;
      jolt.step(0, dt);
      now.spread =
        phase === 'waking'
          ? smooth(WAKING.done - 0.35, WAKING.done, t)
          : snoozes > 0
            ? 1 - smooth(0.9, 1.4, t)
            : 0;
      const shiver = now.ringing * Math.sin(seconds * 71) * 0.004;
      pose.y = 0.34 + jolt.value + shiver * 0.6;
      pose.x = Math.sin(seconds * 0.7) * 0.01 + shiver + rolling.value * 0.12;
      pose.z = -0.1 + Math.max(0, drawn.value) * 0.1;
      pose.lean = leaning.value;
      pose.roll = rolling.value;
      pose.sway = Math.sin(seconds * 0.45) * 0.4 + rolling.value * 1.2;
      pose.tilt = Math.sin(seconds * 0.6) * 0.05;
      pose.hammer = now.ringing * Math.sin(seconds * 96);
    },

    /** Taps on the two buttons: Snooze works, and the sleeper pulls Stop from under the finger. */
    tapSnooze() {
      if (phase !== 'asleep') return;
      snoozed = 0;
      snooze();
      until = 6;
      stamina = 1;
      tell('snooze');
    },
    tapStop() {
      if (phase !== 'asleep') return;
      dodged = 0;
      startled = 0;
      tell('dodge');
    },
  };
}
