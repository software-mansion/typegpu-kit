import { clock } from '@typegpu/kit';
import { beatAt, DURATION, SWAP } from './act.ts';
import { createHooks, HOOKS } from './hooks.ts';
import type { Layout } from './layout.ts';
import { createLoop } from './loop.ts';
import { between, eased, type V3 } from './math.ts';
import type { Offstage } from './offstage.ts';
import { BIG, BUTTONS, TARGET, VOLUME } from './player.ts';

/** What the pointer or the idle cursor may ask of the player. */
export type Control = keyof typeof BUTTONS | 'big';

/** Seconds without a touch before the demo plays itself again. */
const PATIENCE = 9;
/** How far behind the shut curtain the performer waits before the nose comes out, in seconds. */
const BEAT = 0.75;
/** Seconds until the face follows it. */
const CURIOUS = 1.75;
/** Seconds of peeking before the performer notices, and before he shuts the curtain on you. */
const NOTICE = 0.55;
const SNATCH = 1.4;
/** Seconds he tugs before it slips from the hand, and his nose stays caught after. */
const TUG = 0.34;
const CAUGHT = 0.45;
/** How far the velvet stretches before its hooks give, as a share of the window's half width. */
const YANK = 0.62;
/** Seconds of fright once the velvet is down, before he thinks to wave. */
const AGHAST = 1.15;
/** Where he stands exposed, as a share of the window's half width. */
const BESIDE = 0.29;
/** Seconds until the weight of a falling hem lands. */
const LANDS = 0.3;
/** Seconds the stagehands take behind the curtain to change the set. */
const CHANGING = 2.6;

export type Cue =
  | 'press'
  | 'open'
  | 'shut'
  | 'poke'
  | 'fright'
  | 'snatch'
  | 'change'
  | 'end'
  | 'slip'
  | 'gulp'
  | 'bow'
  | 'pop'
  | 'hook';

export interface Heard {
  /** Takes a cue for its sound. `level` scales it. */
  cue(name: Cue, level?: number): void;
}

/** The player at rest, its curtain shut. */
const createState = () => ({
  playing: false,
  /** Seconds into the show, and the beat of the act they fall on. */
  show: 0,
  beat: 0,
  /** How far the curtain is hauled up, and the lights: the house's, the stage's. */
  hauled: 0,
  house: 1,
  stage: 0,
  /** How freely the curtain is falling, from 1 as its cords are let go. */
  falling: 0,
  /** How far the large button has faded, and the knob has swollen. */
  gone: 0,
  knob: 1,
  /** Whether the scrubber holds the cords. */
  scrubbing: false,
  volume: 0.7,
  /** Whether captions show, and whether the card fills the view. */
  captions: true,
  full: false,
  /** Whether the stats for nerds show, over the velvet's threads in their solver's colours. */
  nerds: false,
  over: -1,
  pressed: 0,
  /** Where the hand holds the velvet, and how firmly. */
  hand: [0, 0, 0] as V3,
  /** Where it took hold, which may be a few moves behind it. */
  from: [0, 0, 0] as V3,
  grip: 0,
  /** How fast the hand moves, in world units a second or so. */
  haste: 0,
  /** Whether the velvet is still to be taken hold of. */
  grasping: false,
  /** Where the pointer strokes the pile. */
  pointer: [9, 9] as [number, number],
  cursor: { at: [0, 0] as [number, number], shown: 0, pressed: 0 },
  off: {
    away: 1,
    poke: 0,
    peer: 0,
    x: 0,
    y: -0.26,
    gaze: [0, 0, 1],
    fright: 0,
    seize: 0,
    held: [0, 0, 0],
    press: 0,
    wave: 0,
  } as {
    -readonly [K in keyof Offstage]: Offstage[K];
  },
  /** Whether the set is being changed behind the curtain. */
  changing: false,
  /** Share of each half that is off its hooks, and whether it is being hung again. */
  torn: [0, 0] as [number, number],
  mending: false,
  /** The knock of the hem as it lands, dying away. */
  thud: 0,
  /** 1 as the performer pulls the curtain shut on a peeker. */
  snatched: 0,
});
export type State = ReturnType<typeof createState>;

/**
 * Runs the player: what plays, how far the curtain is hauled, the lights, what the performer does
 * when it falls shut, and the loop that shows it all while nobody touches it.
 */
export function createDirector(sound: Heard) {
  const nose = clock.spring({ stiffness: 95, damping: 11 });
  const haul = clock.spring({ stiffness: 17, damping: 7.2 });
  const state = createState();
  const hooks = createHooks(sound);
  /** Seconds since the curtain last fell, and into a change of the set. */
  let shut = 0;
  let changing = 0;
  let peeking = 0;
  let poked = false;
  let quiet = PATIENCE;
  let clicked = 0;
  let last = 0;
  /** Whether the performer has pulled the velvet out of the hand. */
  let snatched = false;
  /** Where the hand took hold of the velvet. */
  const grasped = [0, 0];
  /** Seconds left of the tug for the velvet, and of a nose caught between the halves. */
  let tugging = 0;
  let stuck = 0;

  const click = (control: Control) => {
    clicked = 1;
    if (control !== 'big') state.over = BUTTONS[control].index;
    sound.cue('press');
  };
  const play = () => {
    if (state.playing || changing > 0) return;
    if (state.show >= DURATION - 0.05) state.show = 0;
    state.playing = true;
    sound.cue('open');
  };
  const pause = () => {
    if (!state.playing) return;
    state.playing = false;
    state.falling = 1;
    shut = 0;
    poked = false;
    sound.cue('shut');
  };
  const rewind = () => {
    if (state.playing) pause();
    changing = CHANGING;
    state.falling = 1;
    sound.cue('change');
  };
  const use = (control: Control) => {
    click(control);
    if (control === 'next') rewind();
    else if (control === 'captions') state.captions = !state.captions;
    else if (control === 'nerds') state.nerds = !state.nerds;
    else if (control === 'full') state.full = !state.full;
    else if (control === 'volume') state.volume = state.volume > 0.02 ? 0 : 0.7;
    else if (state.playing) pause();
    else play();
  };
  const wake = () => {
    if (quiet >= PATIENCE) {
      state.over = -1;
      state.scrubbing = false;
      state.nerds = false;
      state.grip = 0;
    }
    quiet = 0;
  };

  const hold = (x: number, y: number, start: boolean) => {
    if (start) {
      state.hand = [x, y, -0.16];
      state.from = [x, y, -0.16];
      state.grip = 1;
      state.grasping = true;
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
    tugging <= 0 &&
    Math.hypot(state.hand[0] - grasped[0]!, state.hand[1] - grasped[1]!) > YANK * layout.window[0];
  const release = () => {
    if (tugging <= 0) state.grip = 0;
  };
  const loop = createLoop({ state, use, hold, release });

  /** How far the hand has drawn the velvet from the middle, or lifted it there. */
  const opened = (layout: Layout) => {
    const [x, y] = grasped as [number, number];
    const near = 1 - eased(between((Math.abs(x) / layout.window[0] - 0.3) / 0.4, 0, 1));
    const out = (state.hand[0] - x) * Math.sign(x || 1);
    return Math.max(out, state.hand[1] - y) * near;
  };

  /** Moves the performer behind the shut curtain, whom `time` keeps moving. */
  const lurk = (dt: number, time: number, layout: Layout) => {
    const { off } = state;
    const closed = !state.playing;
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
    }
    if (tugging > 0) {
      // Both gloves on it, he hauls the edge back where it hung
      tugging -= dt;
      const pull = clock.ease(dt, 12);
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

    const busy = changing > 0;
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
    state,
    play,
    pause,
    /** Whether the demo is playing itself. */
    get alone() {
      return quiet >= PATIENCE;
    },

    /** The control at a point of the card, or none. */
    at(layout: Layout, x: number, y: number): Control | undefined {
      if (state.gone < 0.5 && Math.hypot(x, y - 0.16) < BIG) return 'big';
      const [half] = layout.window;
      for (const [name, button] of Object.entries(BUTTONS)) {
        const middle = button.x > 0 ? button.x - half : button.x + half;
        if (Math.hypot(x - middle, y - layout.buttons) < TARGET) return name as Control;
      }
      return undefined;
    },
    /** Whether a point of the card is on the scrubber, or on the volume's slider. */
    onScrubber: (layout: Layout, x: number, y: number) =>
      Math.abs(y - layout.scrubber) < 0.065 && Math.abs(x) < layout.window[0] + 0.05,
    onVolume(layout: Layout, x: number, y: number) {
      const from = x + layout.window[0] - VOLUME.from;
      return Math.abs(y - layout.buttons) < 0.06 && from > -0.04 && from < VOLUME.length + 0.04;
    },

    hover(layout: Layout, x: number, y: number) {
      wake();
      state.pointer = [x, y];
      const control = this.at(layout, x, y);
      state.over = control && control !== 'big' ? BUTTONS[control].index : -1;
    },
    leave() {
      state.pointer = [9, 9];
      state.over = -1;
    },
    /** Presses what is at a point: a control, or the video itself, which plays and pauses. */
    press(layout: Layout, x: number, y: number) {
      wake();
      const control = this.at(layout, x, y);
      const [half, high] = layout.window;
      if (control === undefined && (Math.abs(x) > half || Math.abs(y) > high)) return undefined;
      use(control ?? 'big');
      return control;
    },
    /** Moves the scrubber to a point along it, dragging the cords. */
    scrub(layout: Layout, x: number) {
      wake();
      const [half] = layout.window;
      state.scrubbing = true;
      state.show = between((x + half - 0.035) / (half * 2 - 0.07), 0, 1) * DURATION;
    },
    turnVolume(layout: Layout, x: number) {
      wake();
      state.volume = between((x + layout.window[0] - VOLUME.from) / VOLUME.length, 0, 1);
    },
    /** Takes hold of the velvet at a point, or moves the hand that holds it. */
    hold(x: number, y: number, start: boolean) {
      wake();
      state.pointer = [9, 9];
      hold(x, y, start);
    },
    release() {
      state.scrubbing = false;
      release();
    },

    update(dt: number, time: number, layout: Layout) {
      // Nobody is idle who watches the show they started, or holds on to something
      const busy = hooks.down || state.playing || state.scrubbing || state.grip > 0 || changing > 0;
      if (quiet >= PATIENCE || !busy) quiet += dt;
      else quiet = 0;
      state.haste *= Math.exp(-dt * 10);
      if (quiet >= PATIENCE) {
        if (quiet - dt < PATIENCE) {
          pause();
          loop.restart();
          state.show = 0;
          state.grip = 0;
          state.nerds = false;
        }
        loop.update(dt, layout);
      } else {
        state.cursor.shown *= Math.exp(-dt * 12);
      }

      clicked *= Math.exp(-dt * 9);
      state.pressed = clicked;
      state.cursor.pressed = state.scrubbing ? 1 : clicked;
      if (quiet >= PATIENCE && clicked < 0.05) state.over = -1;

      if (changing > 0) {
        changing -= dt;
        state.show = Math.max(0, state.show - dt * DURATION);
        if (changing <= 0) {
          state.show = 0;
          if (quiet < PATIENCE) play();
          shut = 0.2;
          poked = false;
        }
      }
      if (state.playing && !state.scrubbing && state.hauled > 0.4) state.show += dt;
      if (state.show >= DURATION && state.playing && !state.scrubbing) {
        state.show = DURATION;
        sound.cue('end');
        pause();
      }
      state.beat = beatAt(state.show);
      for (const [at, name] of CUES) {
        if (last < at && state.beat >= at && state.beat - last < 0.4) sound.cue(name);
      }
      last = state.beat;

      if (yanked(layout)) hooks.give(grasped[0]! > -0.06 ? 1 : 0);
      hooks.update(dt, state.grip > 0, state.playing || changing > 0);
      state.torn = [hooks.lost[0] / HOOKS, hooks.lost[1] / HOOKS];
      state.mending = hooks.mending;

      if (state.playing) {
        // Nothing can be hauled that is not on its hooks
        state.hauled = haul.step(hooks.down ? 0 : 1, dt);
      } else {
        // The cords are let go: the velvet falls at once
        haul.value *= Math.exp(-dt * 26);
        haul.velocity = 0;
        state.hauled = haul.value;
      }
      state.changing = changing > 0;
      const { playing } = state;
      state.house += ((playing ? 0 : 1) - state.house) * clock.ease(dt, playing ? 4.5 : 6);
      const working = hooks.down ? 0.9 : peeking > 0 ? 0.55 : 0;
      state.stage += ((playing ? 1 : working) - state.stage) * clock.ease(dt, playing ? 3.4 : 7);
      state.gone +=
        ((playing || changing > 0 || state.grip > 0 || stuck > 0 || hooks.down ? 1 : 0) -
          state.gone) *
        clock.ease(dt, playing ? 13 : 7);
      state.knob += ((state.scrubbing ? 1.35 : 1) - state.knob) * clock.ease(dt, 14);
      state.snatched *= Math.exp(-dt * 3);
      state.thud *= Math.exp(-dt * 9);
      state.falling = state.playing ? 0 : state.falling * Math.exp(-dt * 1.6);
      if (state.falling < 0.05) state.falling = 0;
      if (changing > 0) state.falling = Math.max(state.falling, 0.5);
      if (state.grip > 0) state.hand[2] += (0.05 - state.hand[2]) * clock.ease(dt, 5);
      lurk(dt, time, layout);
      const height = hooks.down ? -0.08 : state.beat < SWAP ? -0.34 : -0.4;
      state.off.y += (height - state.off.y) * clock.ease(dt, 9);
    },
  };
}

/** What the idle loop may do to the player. */
export interface Player {
  readonly state: State;
  use(control: Control): void;
  hold(x: number, y: number, start: boolean): void;
  release(): void;
}

/** What is heard as the act passes a beat. */
const CUES: readonly (readonly [number, Cue])[] = [
  [4.45, 'slip'],
  [7.95, 'gulp'],
  [10.9, 'bow'],
];

export type Director = ReturnType<typeof createDirector>;
