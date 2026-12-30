import { clock } from '@typegpu/kit';
import { bump, mix, smooth } from './easing.ts';
import type { Pose } from './sleeper.ts';

/** Seconds into its waking at which the exposed clock does things. */
const WAKING = {
  peek: 0.85,
  read: 1.25,
  stare: 1.9,
  reach: 2.4,
  haul: 2.8,
  over: 3.25,
  raise: 3.35,
  slap: 4.1,
  lift: 4.25,
  done: 4.75,
};
/** Seconds the glove takes to come down on Snooze. */
const STRIKE = 0.09;
/** Where the glove is raised over Snooze, in the world. */
export const RAISED = [-0.5, 1.12, 0.3] as const;
/** Seconds into the waking between which the camera comes close to the caught face. */
const CLOSE_UP = { from: 0.6, near: 1.05 };
/** Seconds the sleeper sleeps before the alarm rings again, and lies still before it tidies up. */
const DOZE = 3;
const STILL = 1;
/**
 * Metres across the duvet, and share of the dial it covers, below which it lies in a heap, and
 * seconds until the sleeper minds.
 */
const HEAP = { wide: 1.5, covers: 0.35, for: 0.6 };
/** Reported particles behind the dial that make a billow come through the sleeper. */
const BEHIND = 20;
/** Metres of pull it takes to expose the sleeper, and the slack before its arms feel any. */
const FREE = 0.62;
const SLACK = 0.1;
/** Seconds the freed duvet flies. */
const FLIGHT = 0.62;
/** Seconds between the sleeper's heaves. */
const BEAT = 0.95;
/** Metres to either side of its middle at which the sleeper holds the hem. */
export const GRASP = 0.34;
/** Share of the dial under which the sleeper counts as uncovered, and for how many seconds. */
const BARE = { share: 0.12, for: 0.5 };

/** What the sound listens for. */
export type Cue = 'grab' | 'heave' | 'free' | 'gasp' | 'slap' | 'haul' | 'snooze' | 'dodge';

/** What the duvet reports of itself. */
export interface Sensed {
  /** How much of the dial it covers, from 0 to 1. */
  readonly cover: number;
  /** Metres between its sides. */
  readonly wide: number;
  /** How many of the particles it reports on are behind the dial. */
  readonly behind: number;
}

export type Story = ReturnType<typeof createStory>;

const makeHand = () => ({
  /** Where it takes the hem, and how strongly, from 0 to 1. */
  target: [0, 0, 0] as [number, number, number],
  grip: 1,
  /** From 0, free, to 1, on the duvet, and which part of it: the hem or Snooze. */
  held: 1,
  on: 'hem' as 'hem' | 'snooze',
  curl: 1,
  slack: 0,
  /** How far it is raised to strike, from 0 to 1, and how much bigger that makes it. */
  raised: 0,
  size: 1,
});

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
  let until = 0.4;
  let heave = 9;
  let beat = 0;
  /** What is left of the sleeper's strength, from 1 to 0. */
  let stamina = 1;
  let pulled = false;
  /** Seconds since anybody held the duvet. */
  let loose = 9;
  /** Seconds the duvet has lain in a heap. */
  let heaped = 0;
  /** Seconds the dial has been bare. */
  let bare = 0;
  /** Seconds since the last startle, tap on Stop and tap on Snooze. */
  let startled = 9;
  let dodged = 9;
  let snoozed = 9;
  let slapped = 9;
  /** Metres the hem has come towards the feet. */
  const drawn = clock.spring({ stiffness: 420, damping: 27 });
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
  const hands = [makeHand(), makeHand()];

  const now = {
    pose,
    face,
    hands,
    ringing: 0,
    snoozes: 0,
    /** How far each button is pressed, from 0 to 1. */
    pressed: [0, 0] as [number, number],
    /** How brightly Snooze lights up as it is hit, from 0 to 1. */
    lit: 0,
    /** How fast the freed duvet flies off, in metres a second: up and towards the feet. */
    carry: [0, 0] as [number, number],
    /** How hard the sleeper's feet spread the duvet out again, from 0 to 1. */
    spread: 0,
    /** How strongly the sleeper billows the whole duvet back over the bed, from 0 to 1. */
    toss: 0,
    /** How far the billow has run from the hem to the feet, from 0 to 1. */
    wave: 0,
    /** 1 when the billow finds the duvet off the dial, maybe behind it. */
    through: 0,
    /** Where the rest of the hem goes as the sleeper hauls it over, how strongly, and its drape. */
    hem: { y: 0, z: 0, grip: 0, drape: 0 },
    /** Whether the freed duvet is flying, whoever holds it. */
    flying: false,
    exposed: false,
    /** Whether the sleeper has torn the duvet from whoever holds it. */
    torn: false,
    /** How far the camera steps back from the flying duvet, and comes close to the caught face, from 0 to 1. */
    back: 0,
    close: 0,
    /** How far it has come to the stare alone, once the time has been read. */
    closer: 0,
    /** How firmly each button is held up by its sides to be read, Snooze and Stop, from 0 to 1. */
    shown: [0, 0] as [number, number],
    /** How hard the wall shakes. */
    shake: 0,
    /** 1 while the left hand is out over the duvet to slap Snooze. */
    slapping: 0,
    /** How fast asleep the sleeper is, from 0 to 1. */
    snores: 0,
  };

  const startle = () => {
    startled = 0;
    jolt.velocity = 1.9;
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
    loose = 0.3 - STILL;
    rolling.velocity = 5.5;
  };

  const asleep = (dt: number, pull: number | undefined, strength: number, sensed: Sensed) => {
    const rang = until <= 0;
    until -= dt;
    const rings = until <= 0;
    now.ringing = rings ? 1 : 0;
    if (rings && !rang) startle();
    // Stop faces whoever is about to press it
    now.shown[0] = 0;
    now.shown[1] =
      pull === undefined ? smooth(0, 0.18, -until) * (1 - smooth(0.28, 0.32, -until)) : 0;

    const holding = pull !== undefined;
    const effort = Math.max(0, (pull ?? 0) - SLACK);
    if (effort > 0 && !pulled) tell('grab');
    // Left alone, it billows the duvet straight again
    if (effort > 0) loose = 0;
    else if (!holding) loose += dt;
    const messy = sensed.wide < HEAP.wide || sensed.cover < HEAP.covers;
    if (loose < 0.3) now.through = sensed.behind >= BEHIND || sensed.cover < HEAP.covers ? 1 : 0;
    heaped = !holding && loose > 1.8 && messy ? heaped + dt : 0;
    if (heaped > HEAP.for) loose = 0.2;
    pulled = effort > 0;
    beat = effort > 0.08 ? beat + dt : 0;
    if (beat > BEAT) {
      beat = 0;
      heave = 0;
      tell('heave');
    }
    const strain = Math.min(1, effort / 0.7);
    stamina = Math.min(
      1,
      Math.max(0, stamina + (effort > 0.05 ? -strain / (2.1 * strength) : 0.7) * dt),
    );
    // It heaves the hem back up the bed, less each time
    const back = bump(heave, 0.12, 0.42) * (0.42 + 0.22 * stamina);
    const give = effort * mix(0.92, 0.66, stamina);
    const dodge = bump(dodged - 0.07, 0.1, 0.4) * 0.42;
    const burrow = bump(snoozed, 0.3, 1.2) * 0.16;
    drawn.step(Math.min(give - back * Math.min(1, effort * 4), FREE + 0.1) - dodge - burrow, dt);
    // A pull to the side can bare it too, whatever its arms have left
    bare = holding && sensed.cover < BARE.share ? bare + dt : 0;
    if ((stamina <= 0 && drawn.value > FREE * 0.7) || bare > BARE.for) {
      phase = 'waking';
      t = 0;
      bare = 0;
      now.flying = true;
      // It spins on the spot like a dropped coin
      rolling.value -= Math.PI * 2;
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
      hand.slack = Math.min(0.2, Math.max(0, 0.5 - drawn.value));
      hand.raised = 0;
      hand.size = 1;
      hand.target[0] = side * GRASP + Math.sin(seconds * 31 + k * 2) * 0.006 * tug;
      hand.target[1] = 0.62 - Math.max(0, drawn.value) * 0.05;
      hand.target[2] = -0.62 + drawn.value;
    }
  };

  const waking = (dt: number) => {
    const w = WAKING;
    now.ringing = t < w.slap + 0.12 ? 1 : 0;
    now.flying = t < FLIGHT;
    const left = Math.max(0, 1 - t / FLIGHT);
    now.carry[0] = 6.5 * left - 2;
    now.carry[1] = 0.1 + 0.8 * left;
    const crossed = (at: number) => t >= at && t - dt < at;
    if (crossed(w.read)) tell('gasp');
    if (crossed(w.slap)) {
      tell('slap');
      snooze();
    }
    if (crossed(w.haul)) tell('haul');

    const haul = smooth(w.haul, w.over, t);
    const crouch = smooth(w.reach + 0.1, w.haul, t) * (1 - smooth(w.haul, w.haul + 0.15, t));
    now.torn = t > w.haul + 0.3;
    now.close = smooth(CLOSE_UP.from, CLOSE_UP.near, t) * (1 - smooth(w.reach, w.haul, t));
    now.closer = smooth(w.read + 0.3, w.stare, t) * (1 - smooth(w.reach, w.haul, t));
    now.back = smooth(0, 0.4, t) * (1 - smooth(w.haul, w.over + 0.4, t));
    const peek = smooth(w.peek, w.peek + 0.2, t);
    const horror = smooth(w.read, w.read + 0.15, t) * (1 - smooth(w.reach, w.haul, t));
    const stare = smooth(w.stare, w.stare + 0.15, t);
    // The glove goes up over Snooze, waits, and comes down flat
    const raise = smooth(w.raise, w.raise + 0.2, t) * (1 - smooth(w.lift, w.done, t));
    const strike = smooth(w.slap - STRIKE, w.slap, t);
    const hit = strike * (1 - smooth(w.lift, w.lift + 0.2, t));
    leaning.step(mix(0.78, 0.98, horror) - haul * 0.36 + hit * 0.12 - crouch * 0.3, dt);
    rolling.step(0, dt);
    pose.breath = 0.012 + Math.sin(t * 14) * 0.004;
    pose.knees = mix(1, 0.72, horror);
    const blink = bump(t - w.stare - 0.02, 0.07, 0.09);
    face.lids[0] = Math.max(mix(mix(1, 0.45, peek), 0, horror), blink, haul * 0.8);
    face.lids[1] = Math.max(mix(1, 0, horror), blink, haul * 0.8);
    face.brow = mix(mix(0.5, -1, horror), 1, smooth(w.reach - 0.1, w.reach + 0.1, t));
    face.gaze[0] = mix(0.3, 0, stare);
    face.gaze[1] = mix(mix(-0.2, 1, horror), -0.35, stare);
    face.mouth = horror * mix(0.55, 1, stare);
    face.smile = mix(-0.5, 0.9, haul);
    face.pupil = mix(1, 0.55, horror);

    // The hem comes over in an arc from the foot of the bed to the pillow
    const over = Math.sin(Math.min(1, haul * 1.05) * Math.PI);
    const height = mix(0.2 - crouch * 0.08, 0.6, haul) + over * 0.8;
    const place = mix(0.86 + crouch * 0.14, -0.62, haul);
    now.hem.grip = smooth(0.25, 0.6, t) * (1 - smooth(w.over + 0.1, w.over + 0.4, t));
    now.hem.y = height - 0.06;
    now.hem.z = place;
    now.hem.drape = haul * 0.75;
    for (const [k, hand] of hands.entries()) {
      const side = k === 0 ? -1 : 1;
      const reach = smooth(w.reach, w.haul, t);
      // The left hand lets go of the hem once it is home, for Snooze
      const slapping = k === 0 && t > w.raise + 0.1 && t < w.lift + 0.25;
      const away = k === 0 ? raise : 0;
      if (k === 0) now.slapping = away;
      hand.on = slapping ? 'snooze' : 'hem';
      hand.held = slapping ? hit : reach * (1 - Math.min(1, away * 2));
      // It has a foot hold the patch up to be read, and then its weight dents it
      hand.grip = slapping
        ? Math.max(hit, raise * 0.8)
        : smooth(w.haul - 0.1, w.haul + 0.15, t) * (1 - away);
      hand.curl = mix(mix(0.5, 0.1, horror), 1 - away, smooth(w.haul - 0.1, w.haul, t));
      hand.slack = 0.35 * (1 - hand.held);
      hand.raised = away;
      hand.size = 1 + away * 0.4;
      hand.target[0] = side * mix(0.36, GRASP, haul);
      hand.target[1] = height;
      hand.target[2] = place;
    }
    now.pressed[0] = hit;
    now.shown[0] = smooth(w.raise, w.raise + 0.15, t) * (1 - smooth(w.slap - 0.03, w.slap, t));
    slapped = t - w.slap;
    drawn.value = 0;
    drawn.velocity = 0;
    if (t > w.done) {
      now.pressed[0] = 0;
      now.hem.grip = 0;
      now.slapping = 0;
      now.torn = false;
      sleep();
    }
  };

  return {
    now,

    /**
     * Advances `dt` seconds under a `pull` in metres, undefined while nobody holds the duvet, against
     * a sleeper of some `strength`, with what the duvet reports of itself.
     */
    update(dt: number, pull: number | undefined, strength: number, sensed: Sensed) {
      seconds += dt;
      t += dt;
      startled += dt;
      dodged += dt;
      snoozed += dt;
      slapped += dt;
      heave += dt;
      now.pressed[1] = bump(dodged, 0.05, 0.25);
      now.pressed[0] = bump(snoozed, 0.06, 0.4);
      now.exposed = phase === 'waking';
      const sound = phase === 'asleep' ? until > 0 && !pulled : t > WAKING.lift;
      now.snores += ((sound ? 1 : 0) - now.snores) * clock.ease(dt, sound ? 7 : 14);
      if (phase === 'waking') waking(dt);
      else asleep(dt, pull, strength, sensed);
      if (phase === 'asleep') {
        now.flying = false;
        now.carry[0] = 0;
        now.carry[1] = 0;
      }

      jolt.step(0, dt);
      now.spread =
        phase === 'waking'
          ? smooth(WAKING.over - 0.3, WAKING.over, t)
          : snoozes > 0
            ? 1 - smooth(0.6, 1.1, t)
            : 0;
      now.toss = phase === 'asleep' ? smooth(0.3, 0.45, loose) * (1 - smooth(1.3, 1.6, loose)) : 0;
      now.wave = Math.min(1, Math.max(0, (loose - 0.3) / 1.2));
      now.shake = now.ringing * 1.2 + (bump(heave, 0.05, 0.3) + bump(slapped, 0.03, 0.4)) * 2;
      now.lit = bump(Math.min(slapped, snoozed), 0.03, 0.5);
      // The bells shake the whole sleeper, and the duvet over it
      const shiver = now.ringing * Math.sin(seconds * 71) * 0.004;
      const hop = now.ringing * Math.abs(Math.sin(seconds * 38)) * 0.022;
      pose.y = 0.34 + Math.max(0, drawn.value) * 0.13 + jolt.value + hop;
      pose.x = Math.sin(seconds * 0.7) * 0.01 + shiver + Math.sin(rolling.value) * 0.12;
      pose.z = -0.1 - Math.max(0, drawn.value) * 0.04;
      pose.lean = leaning.value;
      pose.roll = rolling.value;
      pose.sway = Math.sin(seconds * 0.45) * 0.4 + Math.sin(rolling.value) * 1.2;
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
      startle();
      tell('dodge');
    },
    /** A tap on the duvet, which makes it jump. */
    poke() {
      if (phase === 'asleep') startle();
    },
  };
}
