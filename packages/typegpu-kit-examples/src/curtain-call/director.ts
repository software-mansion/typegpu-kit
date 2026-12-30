import { clock } from '@typegpu/kit';
import { beatAt, DURATION } from './act.ts';
import type { Layout } from './layout.ts';
import { createLoop } from './loop.ts';
import { between, type V3 } from './math.ts';
import type { Offstage } from './offstage.ts';
import { BIG, BUTTONS, TARGET, VOLUME } from './player.ts';
import { createTussle } from './tussle.ts';

/** What the pointer or the idle cursor may ask of the player. */
export type Control = keyof typeof BUTTONS | 'big';

/** Seconds without a touch before the demo plays itself again. */
const PATIENCE = 9;
/** How far in from the side of the window fallen velvet buries the controls. */
const BURIED = 0.62;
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
  | 'hook'
  | 'honk'
  | 'muffle';

export interface Heard {
  /** Takes a cue for its sound. `level` scales it. */
  cue(name: Cue, level?: number): void;
}

/** Seconds into the show at a point along the scrubber. */
const playedAt = (layout: Layout, x: number) => {
  const [half] = layout.window;
  return between((x + half - 0.035) / (half * 2 - 0.07), 0, 1) * DURATION;
};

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
  /** The half that comes off its hooks in the hand, 0 or 1, or -1. */
  side: -1,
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
  /** 1 as a nose is pressed, and as a control is under the velvet that lies on it. */
  honked: 0,
  muffled: 0,
  /** 1 as the performer pulls the curtain shut on a peeker. */
  snatched: 0,
});
export type State = ReturnType<typeof createState>;

/**
 * Runs the player: what plays, how far the curtain is hauled, the lights, what the performer does
 * when it falls shut, and the loop that shows it all while nobody touches it.
 */
export function createDirector(sound: Heard) {
  const haul = clock.spring({ stiffness: 17, damping: 7.2 });
  const state = createState();
  const tussle = createTussle(state, sound);
  /** Seconds left of a change of the set. */
  let changing = 0;
  let quiet = PATIENCE;
  let clicked = 0;
  let last = 0;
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
  /** Lets go of the cords. */
  const drop = () => {
    state.falling = 1;
    tussle.fell();
    sound.cue('shut');
  };
  const pause = () => {
    if (!state.playing) return;
    state.playing = false;
    drop();
  };
  const rewind = () => {
    if (state.playing) pause();
    changing = CHANGING;
    state.falling = 1;
    sound.cue('change');
  };
  /** Whether velvet that has come down lies over a control. */
  const isUnder = (control: Control) => {
    if (control === 'big') return false;
    const { x } = BUTTONS[control];
    return state.torn[x > 0 ? 0 : 1]! > 0.5 && Math.abs(x) < BURIED;
  };
  /** Presses a control. `to` is what it should be after, or it turns to what it was not. */
  const use = (control: Control, to?: boolean) => {
    if (isUnder(control)) {
      state.muffled = 1;
      sound.cue('muffle');
      return;
    }
    click(control);
    if (control === 'next') rewind();
    else if (control === 'captions') state.captions = to ?? !state.captions;
    else if (control === 'nerds') state.nerds = to ?? !state.nerds;
    else if (control === 'full') state.full = !state.full;
    else if (control === 'volume') state.volume = state.volume > 0.02 ? 0 : 0.7;
    else if (to ?? !state.playing) play();
    else pause();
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

  /** Presses a nose that is out at a point. */
  const boop = (layout: Layout, x: number, y: number) => {
    if (!tussle.boop(layout, x, y)) return false;
    clicked = state.honked = 1;
    sound.cue('honk');
    return true;
  };
  const loop = createLoop({ state, use, boop, hold: tussle.hold, release: tussle.release });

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

    /** Strokes the pile, and lights a control. The demo plays on till something is pressed. */
    hover(layout: Layout, x: number, y: number) {
      if (quiet < PATIENCE) quiet = 0;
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
      if (control === undefined) {
        if (this.onScrubber(layout, x, y)) {
          state.show = playedAt(layout, x);
          return undefined;
        }
        if (boop(layout, x, y)) return undefined;
      }
      const [half, high] = layout.window;
      if (control === undefined && (Math.abs(x) > half || Math.abs(y) > high)) return undefined;
      use(control ?? 'big');
      return control;
    },
    /** Moves the scrubber to a point along it, dragging the cords. */
    scrub(layout: Layout, x: number) {
      wake();
      state.scrubbing = true;
      state.show = playedAt(layout, x);
    },
    turnVolume(layout: Layout, x: number) {
      wake();
      state.volume = between((x + layout.window[0] - VOLUME.from) / VOLUME.length, 0, 1);
    },
    /** Takes hold of the velvet at a point, or moves the hand that holds it. */
    hold(x: number, y: number, start: boolean) {
      wake();
      state.pointer = [9, 9];
      tussle.hold(x, y, start);
    },
    release() {
      if (state.scrubbing && !state.playing) drop();
      state.scrubbing = false;
      tussle.release();
    },

    update(dt: number, time: number, layout: Layout) {
      // Nobody is idle who watches the show they started, or holds on to something
      const busy =
        tussle.down || state.playing || state.scrubbing || state.grip > 0 || changing > 0;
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
          state.full = false;
          state.captions = true;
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
          tussle.settled();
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

      // A hand on the scrubber hauls the curtain up too, for as long as it holds on
      const open = state.playing || state.scrubbing;
      if (open) {
        // Nothing can be hauled that is not on its hooks
        state.hauled = haul.step(tussle.down ? 0 : 1, dt);
      } else {
        // The cords are let go: the velvet falls at once
        haul.value *= Math.exp(-dt * 26);
        haul.velocity = 0;
        state.hauled = haul.value;
      }
      state.changing = changing > 0;
      state.house += ((open ? 0 : 1) - state.house) * clock.ease(dt, open ? 4.5 : 6);
      const working = tussle.light;
      state.stage += ((open ? 1 : working) - state.stage) * clock.ease(dt, open ? 3.4 : 7);
      state.gone +=
        ((open || changing > 0 || tussle.lively ? 1 : 0) - state.gone) *
        clock.ease(dt, open ? 13 : 7);
      state.knob += ((state.scrubbing ? 1.35 : 1) - state.knob) * clock.ease(dt, 14);
      state.snatched *= Math.exp(-dt * 3);
      state.honked *= Math.exp(-dt * 2.4);
      state.muffled *= Math.exp(-dt * 2.4);
      state.thud *= Math.exp(-dt * 9);
      state.falling = open ? 0 : state.falling * Math.exp(-dt * 1.6);
      if (state.falling < 0.05) state.falling = 0;
      if (changing > 0) state.falling = Math.max(state.falling, 0.5);
      tussle.update(dt, time, layout, changing > 0);
    },
  };
}

/** What the idle loop may do to the player. */
export interface Player {
  readonly state: State;
  use(control: Control, to?: boolean): void;
  boop(layout: Layout, x: number, y: number): boolean;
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
