import { clock } from '@typegpu/kit';
import { SWAP } from './act.ts';
import type { Heard, State } from './director.ts';
import { createHooks, HOOKS } from './hooks.ts';
import type { Layout } from './layout.ts';
import { between, eased, type V3 } from './math.ts';
import { isStretched } from './offstage.ts';
import { toWorld } from './staging.ts';

/** How far behind the shut curtain the performer waits before the nose comes out, in seconds. */
const BEAT = 0.75;
/** Seconds until the face follows it. */
const CURIOUS = 1.75;
/** Seconds of peeking before the performer notices, and before he shuts the curtain on you. */
const NOTICE = 0.55;
const SNATCH = 1.4;
/** Seconds he tugs before it slips from the hand, and his nose stays caught after. */
const TUG = 0.62;
/** Seconds of those that neither gives, pulling. */
const HOLDS = 0.3;
const CAUGHT = 0.45;
/** How far the velvet stretches before its hooks give, as a share of the window's half width. */
const YANK = 0.62;
/** Seconds of fright once the velvet is down, before he thinks to wave. */
const AGHAST = 1.15;
/** How near to a nose a press is on it, and how fast that sends it back in. */
const NOSE = 0.13;
const BOOP = 15;
/** Where he stands exposed, as a share of the window's half width. */
const BESIDE = 0.29;
/** Seconds until the weight of a falling hem lands. */
const LANDS = 0.3;

/**
 * The tussle for the velvet, between the hand that pulls at it and whoever is behind it: he waits,
 * pokes his nose out, catches a peeker and tugs it shut, or stands there once it is down.
 */
export function createTussle(state: State, sound: Heard) {
  const nose = clock.spring({ stiffness: 95, damping: 11 });
  const hooks = createHooks(sound);
  /** Seconds since the curtain last fell, and of a peek through it. */
  let shut = 0;
  let peeking = 0;
  let poked = false;
  /** Whether the performer has pulled the velvet out of the hand. */
  let snatched = false;
  /** Where the hand took hold of the velvet. */
  const grasped = [0, 0];
  /** Seconds left of the tug for the velvet, and of a nose caught between the halves. */
  let tugging = 0;
  let stuck = 0;
  /** How far the hand trembles from where it is held. */
  let tremble = 0;

  const hold = (x: number, y: number, start: boolean) => {
    if (start) {
      state.hand = [x, y, -0.16];
      state.from = [x, y, -0.16];
      state.grip = 1;
      state.grasping = true;
      state.side = -1;
      snatched = false;
      tugging = 0;
      grasped[0] = x;
      grasped[1] = y;
    } else if (!snatched) {
      state.haste += Math.hypot(x - state.hand[0], y - state.hand[1]) * 8;
      state.hand[0] = x;
      state.hand[1] = y;
    }
  };
  /** Whether the hand has pulled the velvet further than its hooks hold. */
  const yanked = (layout: Layout) =>
    state.grip > 0 &&
    !state.playing &&
    !state.scrubbing &&
    tugging <= 0 &&
    Math.hypot(state.hand[0] - grasped[0]!, state.hand[1] - grasped[1]!) > YANK * layout.window[0];
  const release = () => {
    if (tugging <= 0) state.grip = 0;
  };
  /** How far the hand has drawn the velvet from the middle, or lifted it there. */
  const opened = (layout: Layout) => {
    const [x, y] = grasped as [number, number];
    const near = 1 - eased(between((Math.abs(x) / layout.window[0] - 0.3) / 0.4, 0, 1));
    const out = (state.hand[0] - x) * Math.sign(x || 1);
    return Math.max(out, state.hand[1] - y) * near;
  };

  /** Moves the performer behind the shut curtain, whom `time` keeps moving. */
  const lurk = (dt: number, time: number, layout: Layout, busy: boolean) => {
    const { off } = state;
    const closed = !state.playing && !state.scrubbing;
    if (shut < LANDS && shut + dt >= LANDS && state.hauled < 0.3) state.thud = 1;
    shut += dt;
    const bare = hooks.down;
    if (bare) {
      peeking = stuck = tugging = 0;
      shut = 0.35;
      poked = false;
    }
    const settled = closed && shut > 0.3;
    const peeped = settled && state.grip > 0 && tugging <= 0 && !bare && opened(layout) > 0.1;
    const before = peeking;
    peeking = peeped || tugging > 0 ? peeking + dt : Math.max(0, peeking - dt * 1.5);
    if (before < NOTICE && peeking >= NOTICE) sound.cue('fright');
    if (before < SNATCH && peeking >= SNATCH) {
      sound.cue('snatch');
      snatched = true;
      tugging = TUG;
      tremble = 0;
    }
    if (tugging > 0) {
      // Both gloves on it, he hauls the edge back where it hung
      tugging -= dt;
      const pull = tugging > TUG - HOLDS ? 0 : clock.ease(dt, 12);
      const trembled = Math.sin(time * 40) * 0.014;
      state.hand[0] += trembled - tremble;
      tremble = trembled;
      state.hand[0] += (grasped[0]! * 0.3 - state.hand[0]) * pull;
      state.hand[1] += (grasped[1]! - state.hand[1]) * pull;
      if (tugging <= 0) {
        state.grip = 0;
        state.falling = 1;
        state.snatched = 1;
        peeking = 0;
        shut = 0.2;
        poked = false;
        stuck = CAUGHT;
      }
    }
    stuck -= dt;
    const aghast = bare && hooks.since < AGHAST;
    const seen = aghast || tugging > 0 || (peeped && peeking > NOTICE);
    const waves = bare && !aghast && !hooks.mending;
    off.wave += ((waves ? 1 : 0) - off.wave) * clock.ease(dt, 8);
    const seizes = tugging > 0 || (peeped && peeking > NOTICE + 0.35);
    off.seize += ((seizes ? 1 : 0) - off.seize) * clock.ease(dt, seizes ? 13 : 9);
    off.held = [state.hand[0], state.hand[1], state.hand[2]];
    const awayGoal = closed ? (settled ? 1 : 0) : 0;
    off.away += (awayGoal - off.away) * clock.ease(dt, closed ? 6 : 3.2);
    off.fright += ((seen ? 1 : 0) - off.fright) * clock.ease(dt, seen ? 16 : 5);

    const out = closed && shut > BEAT && !peeped && !busy && !bare;
    if (out && !poked) {
      poked = true;
      sound.cue('poke');
    }
    if (nose.value < 0 && !out) nose.velocity = 0;
    off.poke = Math.max(0, nose.step(out ? 1 : 0, dt));
    if (!out) off.poke = nose.value = stuck > 0 ? 1 : nose.value * Math.exp(-dt * 16);

    off.peer += ((out && shut > CURIOUS ? 1 : 0) - off.peer) * clock.ease(dt, out ? 5 : 15);

    const stride = Math.sin(time * 2.1);
    // Caught, he is in the opening, not beside it
    const caught = peeped ? grasped[0]! + (state.hand[0] - grasped[0]!) * 0.3 : 0;
    const exposed = bare
      ? (state.torn[1] > state.torn[0] ? BESIDE : -BESIDE) * layout.window[0]
      : caught;
    const beside = busy ? stride * layout.window[0] * 0.55 : exposed;
    off.x += (beside - off.x) * clock.ease(dt, busy ? 5 : 7);
    off.press += ((busy ? 0.75 + 0.25 * Math.sin(time * 11) : 0) - off.press) * clock.ease(dt, 7);
    const eyes: V3 =
      seen || peeped
        ? [state.hand[0] - off.x, state.hand[1] - layout.lift - off.y - 0.05, 0.9]
        : [Math.sin(time * 0.9) * 0.4, 0.05, 1];
    for (let i = 0; i < 3; i++) off.gaze[i]! += (eyes[i]! - off.gaze[i]!) * clock.ease(dt, 9);
  };

  return {
    hold,
    release,
    /** Pushes a nose back in that is out at a point, for it to spring out again. */
    boop({ lift, near }: Layout, x: number, y: number) {
      const { off } = state;
      if (off.poke < 0.5 || hooks.down) return false;
      const droop = isStretched(state.beat) ? 0.13 : 0;
      const [noseX, noseY] = toWorld({ lift, near }, [off.x, off.y - droop, 0]);
      if (Math.hypot(x - noseX, y - noseY) > NOSE * near) return false;
      nose.velocity = -BOOP;
      return true;
    },
    /** The curtain has been let go. */
    fell() {
      shut = 0;
      poked = false;
    },
    /** The set is changed behind it, and whoever is on may look out again. */
    settled() {
      shut = 0.2;
      poked = false;
    },
    /** Whether any of the velvet is off its hooks. */
    get down() {
      return hooks.down;
    },
    /** Whether something goes on that the large button would hide. */
    get lively() {
      return state.grip > 0 || stuck > 0 || hooks.down;
    },
    /** How far the stage's working light is up. */
    get light() {
      if (hooks.down) return 0.9;
      if (peeking > 0) return 0.55;
      return state.off.poke > 0.5 ? 0.3 : 0;
    },

    /** `busy` while the set is being changed. */
    update(dt: number, time: number, layout: Layout, busy: boolean) {
      if (yanked(layout)) hooks.give(grasped[0]! > -0.06 ? 1 : 0);
      hooks.update(dt, state.grip > 0, state.playing || state.scrubbing || busy);
      if (hooks.giving >= 0) state.side = hooks.giving;
      // The stats fall with it
      if (hooks.since > 0.7) state.nerds = false;
      state.torn = [hooks.lost[0] / HOOKS, hooks.lost[1] / HOOKS];
      state.mending = hooks.mending;
      if (state.grip > 0) state.hand[2] += (0.05 - state.hand[2]) * clock.ease(dt, 5);
      lurk(dt, time, layout, busy);
      const height = hooks.down ? -0.08 : state.beat < SWAP ? -0.34 : -0.4;
      state.off.y += (height - state.off.y) * clock.ease(dt, 9);
    },
  };
}
