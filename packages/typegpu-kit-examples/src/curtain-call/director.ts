import { clock } from '@typegpu/kit';
import { DURATION, SWAP, type Offstage, type V3 } from './act.ts';
import type { Layout } from './layout.ts';
import { BIG, BUTTONS, knobAt, TARGET, VOLUME } from './player.ts';

/** What the pointer or the idle cursor may ask of the player. */
export type Control = keyof typeof BUTTONS | 'big';

/** Seconds without a touch before the demo plays itself again. */
const PATIENCE = 9;
/** How far behind the shut curtain the performer waits before the nose comes out, in seconds. */
const BEAT = 0.75;
/** Seconds of peeking before the performer notices, and before he shuts the curtain on you. */
const NOTICE = 0.55;
const SNATCH = 1.25;
/** Seconds the stagehands take behind the curtain to change the set. */
const CHANGING = 2.6;

export type Cue = 'press' | 'open' | 'shut' | 'poke' | 'fright' | 'snatch' | 'change' | 'end' | 'slip' | 'gulp' | 'bow';

/** A place the idle cursor goes: `at` seconds into the loop, by when it has arrived. */
interface Mark {
  readonly at: number;
  readonly to: (layout: Layout) => readonly [number, number];
}

const aside = (layout: Layout) => [layout.window[0] * 0.62, layout.card.bottom - 0.16] as const;
const large = () => [0.02, 0.13] as const;
const pauseButton = (layout: Layout) =>
  [-layout.window[0] + BUTTONS.play.x, layout.buttons - 0.01] as const;
const nextButton = (layout: Layout) =>
  [-layout.window[0] + BUTTONS.next.x, layout.buttons - 0.01] as const;

/**
 * The loop that plays while nobody touches it, in seconds: a nose in the curtain, play, pause at
 * the best of the trick, play again, a scrub back and forth, and the rabbit's bow.
 */
const LOOP = 26.6;
const SCRUB = { from: 11.7, until: 14.7 };
const MARKS: readonly Mark[] = [
  { at: 0.3, to: aside },
  { at: 0.95, to: large },
  { at: 1.35, to: large },
  { at: 2.3, to: aside },
  { at: 4.5, to: aside },
  { at: 5.3, to: pauseButton },
  { at: 5.9, to: pauseButton },
  { at: 6.9, to: aside },
  { at: 8.2, to: aside },
  { at: 8.85, to: large },
  { at: 9.25, to: large },
  { at: 10.2, to: aside },
  { at: 24.2, to: aside },
  { at: 25, to: nextButton },
  { at: LOOP - 0.8, to: nextButton },
  { at: LOOP, to: aside },
];
const PLAYS = [1.05, 8.95];
const PAUSES = [5.45];
const REWINDS = [25.15];

const eased = (t: number) => t * t * (3 - 2 * t);
const between = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

export interface Heard {
  /** Takes a cue for its sound. `level` scales it. */
  cue(name: Cue, level?: number): void;
}

/**
 * Runs the player: what plays, how far the curtain is hauled, the lights, what the performer does
 * when it falls shut, and the loop that shows it all while nobody touches it.
 */
export function createDirector(sound: Heard) {
  const nose = clock.spring({ stiffness: 95, damping: 11 });
  const haul = clock.spring({ stiffness: 17, damping: 7.2 });
  const state = {
    playing: false,
    /** Seconds into the show, and the furthest it has loaded. */
    show: 0,
    /** How far the curtain is hauled up, and the lights: the house's, the stage's. */
    hauled: 0,
    house: 1,
    stage: 0,
    /** How far the large button has faded, and the knob has swollen. */
    gone: 0,
    knob: 1,
    /** Whether the scrubber holds the cords. */
    scrubbing: false,
    volume: 0.7,
    over: -1,
    pressed: 0,
    /** Where the hand holds the velvet, and how firmly. */
    hand: [0, 0, 0] as V3,
    grip: 0,
    /** Whether the velvet is to be taken hold of this frame. */
    grasping: false,
    /** Where the pointer strokes the pile. */
    pointer: [9, 9] as [number, number],
    cursor: { at: [0, 0] as [number, number], shown: 0, pressed: 0 },
    off: { away: 1, poke: 0, x: 0, y: -0.26, gaze: [0, 0, 1], fright: 0, press: 0 } as {
      -readonly [K in keyof Offstage]: Offstage[K];
    },
    /** 1 as the performer pulls the curtain shut on a peeker. */
    snatched: 0,
  };
  /** Seconds since the curtain last fell, and into a change of the set. */
  let shut = 0;
  let changing = 0;
  let peeking = 0;
  let poked = false;
  let resumes = false;
  let idle = -0.7;
  let quiet = PATIENCE;
  let clicked = 0;
  let last = 0;
  let snatchedAt: V3 | undefined;
  const pulled: V3 = [0, 0, 0];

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
    shut = 0;
    poked = false;
    sound.cue('shut');
  };
  const rewind = () => {
    if (state.playing) pause();
    changing = CHANGING;
    resumes = true;
    sound.cue('change');
  };
  const wake = () => {
    if (quiet >= PATIENCE) {
      state.over = -1;
      state.scrubbing = false;
    }
    quiet = 0;
  };

  /** Plays the loop's next `dt` seconds. */
  const demonstrate = (dt: number, layout: Layout) => {
    const before = idle;
    idle += dt;
    const passed = (at: number) => before < at && idle >= at;
    if (PLAYS.some(passed)) {
      click('big');
      play();
    }
    if (PAUSES.some(passed)) {
      click('play');
      pause();
    }
    if (REWINDS.some(passed)) {
      click('next');
      rewind();
      resumes = false;
    }
    if (passed(SCRUB.from)) state.scrubbing = true;
    if (passed(SCRUB.until)) state.scrubbing = false;
    if (state.scrubbing) {
      const t = (idle - SCRUB.from) / (SCRUB.until - SCRUB.from);
      const swing = Math.sin(Math.PI * 2 * 1.5 * eased(t));
      state.show = between(6.4 + swing * 4.6 * (1 - t * 0.25) * Math.sin(Math.PI * t) - t * 0.7, 0.4, 13.4);
    }

    let k = 0;
    while (k < MARKS.length - 1 && MARKS[k + 1]!.at <= idle) k++;
    const from = MARKS[k]!;
    const next = MARKS[Math.min(k + 1, MARKS.length - 1)]!;
    const t = next.at > from.at ? eased(between((idle - from.at) / (next.at - from.at), 0, 1)) : 0;
    const [ax, ay] = from.to(layout);
    const [bx, by] = next.to(layout);
    let x = ax + (bx - ax) * t;
    // Arcs, as a wrist moves
    let y = ay + (by - ay) * t - Math.sin(Math.PI * t) * 0.07 * Math.sign(bx - ax);
    const reach = Math.max(
      0,
      Math.min(eased(between((idle - SCRUB.from + 0.9) / 0.8, 0, 1)), eased(between((SCRUB.until + 1 - idle) / 0.8, 0, 1))),
    );
    x += (knobAt(layout, state.show / DURATION) - x) * reach;
    y += (layout.scrubber - 0.015 - y) * reach;
    state.cursor.at = [x, y];
    state.cursor.shown += (1 - state.cursor.shown) * clock.ease(dt, 8);
    if (idle >= LOOP) idle = 0;
  };

  /** Moves the performer behind the shut curtain, whom `time` keeps moving. */
  const lurk = (dt: number, time: number, layout: Layout) => {
    const { off } = state;
    const closed = !state.playing;
    shut += dt;
    const settled = closed && shut > 0.3;
    const peeped = settled && state.grip > 0 && Math.hypot(...pulled) > 0.1;
    peeking = peeped ? peeking + dt : Math.max(0, peeking - dt * 1.5);
    if (peeping(peeking - dt, NOTICE)) sound.cue('fright');
    if (peeping(peeking - dt, SNATCH)) {
      sound.cue('snatch');
      state.grip = 0;
      snatchedAt = [...state.hand];
      state.snatched = 1;
      peeking = 0;
      shut = 0.2;
      poked = false;
    }
    const seen = peeped && peeking > NOTICE;
    const awayGoal = closed ? (settled ? 1 : 0) : 0;
    off.away += (awayGoal - off.away) * clock.ease(dt, closed ? 6 : 3.2);
    off.fright += ((seen ? 1 : 0) - off.fright) * clock.ease(dt, seen ? 16 : 5);

    const busy = changing > 0;
    const out = closed && shut > BEAT && !peeped && !busy;
    if (out && !poked) {
      poked = true;
      sound.cue('poke');
    }
    if (nose.value < 0 && !out) nose.velocity = 0;
    off.poke = Math.max(0, nose.step(out ? 1 : 0, dt));
    if (!out) off.poke = nose.value = nose.value * Math.exp(-dt * 16);

    const stride = Math.sin(time * 2.1);
    const beside = busy ? stride * layout.window[0] * 0.55 : 0;
    off.x += (beside - off.x) * clock.ease(dt, busy ? 5 : 7);
    off.press += ((busy ? 0.75 + 0.25 * Math.sin(time * 11) : 0) - off.press) * clock.ease(dt, 7);
    const eyes: V3 = seen || peeped
      ? [state.hand[0] - off.x, state.hand[1] - off.y - 0.05, 0.9]
      : [Math.sin(time * 0.9) * 0.4, 0.05, 1];
    for (let i = 0; i < 3; i++) off.gaze[i]! += (eyes[i]! - off.gaze[i]!) * clock.ease(dt, 9);
  };
  const peeping = (before: number, at: number) => before < at && peeking >= at;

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
      click(control ?? 'big');
      if (control === 'next') rewind();
      else if (control === 'volume') state.volume = state.volume > 0.02 ? 0 : 0.7;
      else if (control === undefined || control === 'play' || control === 'big') {
        if (state.playing) pause();
        else play();
      }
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
      if (start) {
        state.hand = [x, y, -0.16];
        state.grip = 1;
        state.grasping = true;
        snatchedAt = undefined;
        pulled.fill(0);
      } else if (snatchedAt === undefined) {
        pulled[0] += x - state.hand[0];
        pulled[1] += y - state.hand[1];
        state.hand[0] = x;
        state.hand[1] = y;
      }
      state.pointer = [9, 9];
    },
    release() {
      state.scrubbing = false;
      state.grip = 0;
    },

    update(dt: number, time: number, layout: Layout) {
      state.grasping = false;
      quiet += dt;
      if (quiet >= PATIENCE) {
        if (quiet - dt < PATIENCE) {
          if (state.playing) pause();
          idle = state.playing ? -0.7 : -1.2;
          state.show = 0;
          state.grip = 0;
        }
        demonstrate(dt, layout);
      } else {
        state.cursor.shown *= Math.exp(-dt * 12);
      }

      clicked *= Math.exp(-dt * 9);
      state.pressed = clicked;
      state.cursor.pressed = state.scrubbing ? 1 : clicked;
      if (quiet >= PATIENCE && clicked < 0.05) state.over = -1;

      if (changing > 0) {
        changing -= dt;
        state.show = Math.max(0, state.show - dt * 14);
        if (changing <= 0) {
          state.show = 0;
          if (resumes) play();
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
      for (const [at, name] of CUES) {
        if (last < at && state.show >= at && state.show - last < 0.2) sound.cue(name);
      }
      last = state.show;

      if (state.playing) {
        state.hauled = haul.step(1, dt);
      } else {
        // The cords are let go: the velvet falls at once
        haul.value *= Math.exp(-dt * 26);
        haul.velocity = 0;
        state.hauled = haul.value;
      }
      const { playing } = state;
      state.house += ((playing ? 0 : 1) - state.house) * clock.ease(dt, playing ? 3 : 5);
      const working = peeking > 0 ? 0.55 : 0;
      state.stage += ((playing ? 1 : working) - state.stage) * clock.ease(dt, playing ? 3.4 : 7);
      state.gone += ((playing || changing > 0 || state.grip > 0 ? 1 : 0) - state.gone) * clock.ease(dt, playing ? 13 : 7);
      state.knob += ((state.scrubbing ? 1.35 : 1) - state.knob) * clock.ease(dt, 14);
      state.snatched *= Math.exp(-dt * 3);
      if (state.grip > 0) state.hand[2] += (0.05 - state.hand[2]) * clock.ease(dt, 5);
      lurk(dt, time, layout);
      state.off.y = state.show < SWAP ? -0.26 : -0.16;
    },
  };
}

/** What is heard as the show passes a time. */
const CUES: readonly (readonly [number, Cue])[] = [
  [4.45, 'slip'],
  [7.95, 'gulp'],
  [10.9, 'bow'],
];

export type Director = ReturnType<typeof createDirector>;
