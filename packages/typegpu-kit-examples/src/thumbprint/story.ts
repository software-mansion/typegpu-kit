// What the finger does to the lock screen, in time: numbers only, so it runs without a GPU

import { clamp, climb, CLIMB, DIVE, lerp, smooth } from './flight.ts';

/** Minutes past midnight of daybreak, of the flood at its height and of the unlock. */
const DAWN = 5 * 60 + 41;
const NOON = 14 * 60 + 20;
const NIGHT = 21 * 60 + 7;
/** Seconds: before the first press, between idle presses, and before one after a real finger. */
const WAIT = { first: 0.2, next: 0.35, after: 3.5 };
/** Seconds that a new print takes to grow, and that the unlocked screen stays. */
const GROW = 0.42;
const HOME = 0.7;
/** Seconds the view takes to climb out after a finger lifts, or to the next print if it presses. */
const CLIMBS = { lifted: 1.7, pressed: 0.75 };
/** Seconds the clock takes to run through the night. */
const ROLL = 0.45;
/** World units a second that a new print and the land after it spread. */
const SPREAD = { print: 30, land: 7.5 };
/**
 * The unlock's light, in seconds of the climb and world units: it turns the core into its glyph
 * while the view comes over it, waits for the padlock to open, then runs out over the print.
 */
const WAVE = { core: 1.5, gathers: [0.5, 1.4], opens: 1.75, sets: 2.1, speed: 3.6, hurried: 14 };

type Phase = 'locked' | 'held' | 'open' | 'released' | 'home';

export type Story = ReturnType<typeof createStory>;

export function createStory() {
  let phase: Phase = 'locked';
  let since = 0;
  let idle = true;
  let wait = WAIT.first;
  let minutes = DAWN;
  let hint = 'Hold to unlock';
  let held = 0;
  let dive = 0;
  /** How high the land stands. */
  let relief = 0;
  let hour = 0;
  /** Seconds since this print was unlocked, how far its light has run, and the padlock's opening. */
  let after = 0;
  let wave = 0;
  let opened = 0;
  let pressed = false;
  let down = false;
  /** Whether the last print let its water go. */
  let spilt = false;
  /** Whether the finger waits for the next print while the view leaves this one. */
  let again = false;
  /** Whether this print has been unlocked. */
  let spent = false;

  const turn = (to: Phase) => {
    phase = to;
    since = 0;
    if (to === 'locked' || to === 'home') relief = 0;
  };

  const begin = () => {
    turn('held');
    held = 0;
    relief = 1;
    again = false;
    hour = 0;
    spilt = false;
    spent = false;
    after = wave = opened = 0;
    hint = 'Hold to unlock';
    pressed = true;
  };

  return {
    get phase() {
      return phase;
    },
    /** Seconds the finger has been down. */
    get held() {
      return held;
    },
    /** How far down the view has dived, from 0 on the lock screen to 1 over the land. */
    get dive() {
      return dive;
    },
    /** Whether a real finger, and not the idle screen, made the last press. */
    get touched() {
      return !idle;
    },
    get hour() {
      return hour;
    },
    get hint() {
      return hint;
    },
    /** The time on the lock screen. */
    get clock() {
      const its = Math.floor(minutes) % (24 * 60);
      return `${Math.floor(its / 60)}:${String(its % 60).padStart(2, '0')}`;
    },
    get growing() {
      return phase === 'held' && held < GROW;
    },
    /** How far a new print has spread from the finger, and how far the land has risen after it. */
    get spread() {
      return held * SPREAD.print;
    },
    get front() {
      return Math.max(0, held - 0.12) * SPREAD.land;
    },
    /** How high the land stands: it sinks back into the glass at the end of the climb. */
    get relief() {
      return relief;
    },
    /** The ring of light a press sends out. */
    get pulse() {
      return phase === 'held' ? Math.exp(-held * 2.2) : 0;
    },
    /** How far from the core the unlock's light has turned the land into the glyph. */
    get wave() {
      return wave;
    },
    /** How bright the light runs. */
    get surge() {
      return smooth((wave - WAVE.core) / 0.8) * Math.exp(-Math.max(0, wave - 8) * 0.35);
    },
    /** How far the padlock has opened. */
    get opened() {
      return smooth(opened);
    },
    /** Whether nothing on the country moves: the glyph shows alone. */
    get still() {
      return phase === 'home' || (phase === 'locked' && !spilt);
    },
    /** Whether the glyph's valleys glow, whatever water is left in them. */
    get filled() {
      return (spent && phase !== 'held') || (phase === 'locked' && !spilt);
    },
    /** Seconds since the last ring filled, or 0. */
    get unlocked() {
      return after;
    },
    get flooding() {
      return phase === 'open' || (phase === 'held' && held > GROW);
    },
    get draining() {
      return (phase === 'released' && !spent) || (phase === 'locked' && spilt);
    },
    /** Whether a new press began since the last call. */
    takePress() {
      const was = pressed;
      pressed = false;
      return was;
    },
    /**
     * A real finger goes down. It takes over a press the idle screen made, and picks up a print
     * whose water still drains. After an unlock, the view leaves the country for the next.
     */
    press() {
      idle = false;
      down = true;
      if (phase === 'held') return;
      if (phase === 'open' || (phase === 'released' && spent)) {
        if (phase === 'open') turn('released');
        again = true;
      } else if (held > GROW && (phase === 'released' || (phase === 'locked' && spilt))) {
        turn('held');
      } else begin();
    },
    release() {
      wait = WAIT.after;
      again = down = false;
      if (phase !== 'held') return;
      turn('released');
      spilt = true;
    },
    /** The last ring has filled. */
    unlock() {
      if (phase !== 'held') return;
      spent = true;
      turn('open');
    },
    update(dt: number) {
      since += dt;
      if (spent) after += dt;
      if (phase === 'locked') {
        dive = 0;
        if (since > wait) {
          idle = !down;
          wait = WAIT.next;
          begin();
        }
      } else if (phase === 'held') {
        held += dt;
        relief = Math.min(1, relief + dt * 2.5);
        dive = Math.min(clamp(held / DIVE), dive + dt / DIVE);
        hour =
          0.12 +
          clamp(held / 1.3) * 0.3 +
          clamp((held - 1.3) / 5.5) * 0.62 +
          clamp((held - 7) / 6) * 0.2;
        minutes = lerp(DAWN, NOON, smooth(held / 4));
      } else if (phase === 'open') {
        hour = Math.min(2, hour + dt * 0.85);
        held += dt;
        const rising = since - CLIMB.after;
        dive = climb(rising);
        const [starts, ends] = WAVE.gathers;
        opened = clamp((rising - WAVE.opens) / 0.32);
        wave =
          WAVE.core * smooth((rising - starts!) / (ends! - starts!)) +
          Math.max(0, rising - WAVE.sets) * WAVE.speed;
        minutes = NIGHT;
        hint = 'Welcome home';
        if (rising > CLIMB.takes) turn('home');
      } else if (phase === 'released') {
        if (again) dive = Math.max(0, dive - dt / CLIMBS.pressed);
        else if (since > 0.35) dive = Math.max(0, dive - dt / CLIMBS.lifted);
        if (spent) {
          wave += dt * WAVE.hurried;
          opened = Math.min(1, opened + dt * 3);
          hour = Math.min(2, hour + dt * 0.85);
        } else {
          minutes = lerp(DAWN, NOON, smooth(held / 4));
          relief = Math.min(relief, smooth((dive - 0.03) / 0.36));
          hint = held > 0.5 ? 'Hold a little longer' : 'Press and hold';
        }
        if (dive === 0) {
          if (again) begin();
          else if (spent) turn('home');
          else turn('locked');
        }
      } else {
        wave += dt * WAVE.speed;
        if (since > HOME) opened = 1 - clamp((since - HOME) / 0.4);
        if (since > HOME) minutes = lerp(NIGHT, DAWN + 24 * 60, smooth((since - HOME) / ROLL));
        if (since > HOME + ROLL) {
          spent = false;
          opened = 0;
          minutes = DAWN;
          hint = 'Hold to unlock';
          if (idle) wait = WAIT.next;
          turn('locked');
        }
      }
      if (phase === 'locked' && spilt) {
        // The clock runs back to where the press began
        minutes = lerp(DAWN, NOON, smooth(held / 4) * smooth((2.2 - since) / 0.6));
      }
      if (phase === 'locked' && since > 2.2) {
        spilt = false;
        hint = 'Hold to unlock';
        minutes = DAWN;
      }
    },
  };
}
