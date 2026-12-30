// What the finger does to the lock screen, in time: numbers only, so it runs without a GPU

import { clamp, CLIMB, DIVE, lerp, smooth } from './flight.ts';

/** Minutes past midnight of daybreak, of the flood at its height and of the unlock. */
const DAWN = 5 * 60 + 41;
const NOON = 14 * 60 + 20;
const NIGHT = 21 * 60 + 7;
/** Seconds: before the first press, between idle presses, and before one after a real finger. */
const WAIT = { first: 0.5, next: 1, after: 3.5 };
/** Seconds that a new print takes to grow, and that the unlocked screen stays. */
const GROW = 0.55;
const HOME = 1.6;
/** Seconds the view takes to climb out after a finger lifts, or to the next print if it presses. */
const CLIMBS = { lifted: 1.7, pressed: 0.75 };
/** Seconds the clock takes to run through the night. */
const ROLL = 0.7;
/** World units a second that a new print, the land after it, and the unlock's light spread. */
const SPREAD = { print: 22, land: 7.5, home: 5 };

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
  let hour = 0;
  let from = 0;
  let pressed = false;
  /** Whether the last print let its water go. */
  let spilt = false;
  /** Whether the finger waits for the next print while the view leaves this one. */
  let again = false;
  /** Whether this print has been unlocked. */
  let spent = false;

  const turn = (to: Phase) => {
    phase = to;
    since = 0;
  };

  const begin = () => {
    turn('held');
    held = 0;
    again = false;
    hour = 0;
    spilt = false;
    spent = false;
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
      return phase === 'home' ? since * SPREAD.home : Math.max(0, held - 0.12) * SPREAD.land;
    },
    /** How high the land stands: it sinks back into the glass at the end of the climb. */
    get relief() {
      return phase === 'held' || (phase === 'released' && dive > 0.4 && !spent)
        ? 1
        : smooth((dive - 0.03) / 0.36);
    },
    /** The ring of light a press sends out. */
    get pulse() {
      if (phase === 'home') return Math.exp(-since * 1.1);
      return phase === 'held' ? Math.exp(-held * 2.2) : 0;
    },
    /** How far the padlock has opened. */
    get opened() {
      return phase === 'home' ? smooth((since - 0.25) / 0.3) : 0;
    },
    /** Whether nothing on the country moves: the glyph shows alone. */
    get still() {
      return phase === 'home' || (phase === 'locked' && !spilt);
    },
    /** Whether the glyph's valleys glow, whatever water is left in them. */
    get filled() {
      return phase === 'open' || phase === 'home' || (phase === 'locked' && !spilt);
    },
    /** Seconds since the last ring filled, or 0. */
    get unlocked() {
      return phase === 'open' || phase === 'home' ? since + from : 0;
    },
    get flooding() {
      return phase === 'open' || (phase === 'held' && held > 0.7);
    },
    get draining() {
      return phase === 'released' || (phase === 'locked' && spilt);
    },
    /** Whether a new press began since the last call. */
    takePress() {
      const was = pressed;
      pressed = false;
      return was;
    },
    /**
     * A real finger goes down. It takes over a press the idle screen made, and picks up a print
     * that is still draining. After an unlock, the view leaves the country for the next.
     */
    press() {
      idle = false;
      if (phase === 'held') return;
      if (phase === 'open') {
        turn('released');
        again = true;
      } else if (phase === 'released' && held > GROW && !spent) {
        turn('held');
      } else begin();
    },
    release() {
      wait = WAIT.after;
      again = false;
      if (phase !== 'held') return;
      turn('released');
      spilt = true;
    },
    /** The last ring has filled. */
    unlock() {
      if (phase !== 'held') return;
      spent = true;
      turn('open');
      from = 0;
    },
    update(dt: number) {
      since += dt;
      if (phase === 'locked') {
        dive = 0;
        if (since > wait) {
          idle = true;
          wait = WAIT.next;
          begin();
        }
      } else if (phase === 'held') {
        held += dt;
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
        dive = 1 - clamp((since - CLIMB.after) / CLIMB.takes);
        minutes = NIGHT;
        hint = 'Welcome home';
        if (dive === 0) {
          from = since;
          turn('home');
        }
      } else if (phase === 'released') {
        if (again) dive = Math.max(0, dive - dt / CLIMBS.pressed);
        else if (since > 0.35) dive = Math.max(0, dive - dt / CLIMBS.lifted);
        minutes = lerp(DAWN, NOON, smooth(held / 4));
        hint = held > 0.5 ? 'Hold a little longer' : 'Press and hold';
        if (dive === 0) {
          if (again) begin();
          else turn('locked');
        }
      } else if (since > HOME) {
        minutes = lerp(NIGHT, DAWN + 24 * 60, smooth((since - HOME) / ROLL));
        if (since > HOME + ROLL) {
          minutes = DAWN;
          hint = 'Hold to unlock';
          if (idle) wait = WAIT.next;
          turn('locked');
        }
      }
      if (phase === 'locked' && since > 2.2) {
        spilt = false;
        hint = 'Hold to unlock';
        minutes = DAWN;
      }
    },
  };
}
