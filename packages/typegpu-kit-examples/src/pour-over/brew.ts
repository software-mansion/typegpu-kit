import type { Pointing } from '../contract.ts';
import { LOST } from './story.ts';
import { UNTASTED, type Report } from './taste.ts';
import { noteOf, type Note } from './verdict.ts';

/** Grams the kettle pours in a second at full flow. */
const GRAMS = 46;
/** Seconds of brewing the timer counts for each second that passes, as the clip is no longer than a tea break. */
export const HASTE = 12;
/** Seconds the stream takes from the top of the picture to the bed, and height it falls. */
const FALL = 0.26;
export const HIGH = 3.4;
/** Seconds after the last pour until the bed counts as done, whatever stands on it. */
const PATIENCE = 6;
/** Seconds a tasting note stays before the next dose, by itself and after a player's brew. */
const SAVOUR = 4.8;
const SAVOUR_PLAYED = 7;
/** Seconds a fresh dose takes to cover the bed. */
const DOSING = 1.1;
/** Seconds that the player who takes over is not blamed for what was already falling. */
const GRACE = 0.4;
/** Seconds the lens spends with him after his house, once nothing pours. */
const MOURNING = 3.3;
/** Seconds after which he turns back to whoever poured. */
const TURNING = 1.8;

/** What the lens is on: all of the filter, close on him, or him and what was his house. */
export type Shot = 'wide' | 'man' | 'house';

type Stage = 'waiting' | 'brewing' | 'served' | 'dosing';

/**
 * Where the app pours by itself and how hard, `t` seconds into its brew. At the end its hand slips
 * towards the house.
 */
const recipe = (t: number) => {
  if (t < 2.1) return undefined;
  if (t < 3.25) {
    const turn = 2.6 + (t - 2.1) * 4.4;
    return {
      x: 0.12 + Math.cos(turn) * 0.13,
      z: 0.12 + Math.sin(turn) * 0.12,
      flow: 0.85,
      slips: false,
    };
  }
  if (t < 4.5) return undefined;
  if (t < 8.6) {
    const s = (t - 4.5) / 4.1;
    // The circles pass the house while they are small, and come round to it at the end
    const turn = -0.95 - s * 9.2;
    const out = 0.2 + 0.34 * Math.sin(s * Math.PI * 0.95);
    return { x: Math.cos(turn) * out, z: Math.sin(turn) * out, flow: 1, slips: s > 0.66 };
  }
  return undefined;
};

/** Moves a value towards another by `most` at most. */
const ease = (from: number, to: number, most: number) =>
  from + Math.max(-most, Math.min(most, to - from));

export type Cue = 'start' | 'land' | 'stop' | 'float' | 'launch' | 'serve' | 'dose';

export interface BrewOptions {
  /** Where a point of the picture meets the bed, or undefined off it. */
  readonly bedAt: (x: number, y: number) => readonly [number, number] | undefined;
  /** Hears each turn of the story. */
  readonly cue: (cue: Cue) => void;
}

/** The brew: who pours, where and how much, the timer, the note at the end and the next dose. */
export function createBrew({ bedAt, cue }: BrewOptions) {
  const now = {
    stage: 'waiting' as Stage,
    /** Where the stream lands, and how fast it moves there. */
    x: 0.1,
    z: 0.1,
    movingX: 0,
    movingZ: 0,
    /** Flow out of the kettle, and as it lands. */
    flow: 0,
    landing: 0,
    /** Grams a second by the timer's own clock. */
    rate: 0,
    /** Heights between which the falling stream shows. */
    front: HIGH,
    tail: -1,
    /** Seconds since the first pour, 0 before it. */
    seconds: 0,
    grams: 0,
    /** The boatman's look up and his hat, from 0 to 1. */
    look: 0,
    hat: 0,
    /** His turn from the house back to the lens, from 0 to 1. */
    back: 0,
    /** Growth of the farm, from 0 to 1, and the fresh dose's radius. */
    ripe: 0,
    fresh: 0,
    home: 1,
    note: undefined as Note | undefined,
    /** Seconds since the note was served. */
    served: 0,
    playing: false,
    shot: 'man' as Shot,
  };
  let report: Report = UNTASTED;
  /** Seconds in this stage, and of the app's own brew. */
  let since = 0;
  let own = 0;
  /** Seconds since water last left the kettle. */
  let idle = 0;
  let round = 0;
  /** Where on the bed the pointer holds the stream, which stays there however the lens moves. */
  let held: readonly [number, number] | undefined;
  let floated = false;
  let launched = false;
  let landed = false;
  /** The flow that lands, before the hand's waver. */
  let landing = 0;
  /** What the stream had already hit when the player took over. */
  let before = { house: 0, boat: 0 };
  /** Seconds since the player took over, and spent on his loss. */
  let taken = 0;
  let mourned = 0;

  const enter = (stage: Stage) => {
    now.stage = stage;
    since = 0;
  };
  const dose = () => {
    if (now.stage === 'dosing') return;
    enter('dosing');
    cue('dose');
  };

  const pointing: Pointing = {
    drag(x, y, start) {
      if (start && now.stage === 'served') dose();
      const at = bedAt(x, y);
      if (!at) {
        // Off the filter nothing pours, until it comes back
        held = undefined;
        return;
      }
      if (!held) {
        now.x = at[0];
        now.z = at[1];
      }
      // Only what the app was pouring as they took over is not theirs
      if (!now.playing) taken = now.flow > 0 ? 0 : GRACE;
      now.playing = true;
      held = at;
    },
    end() {
      held = undefined;
    },
  };

  return {
    now,
    pointing,
    /** Throws the grounds out for a fresh dose. */
    dose,

    /** Moves the brew on, given what the taster last measured. */
    update(dt: number, measured: Report | undefined) {
      if (measured) report = measured;
      since += dt;
      taken += dt;
      if (!now.playing || taken < GRACE) {
        before = { house: report.houseStruck, boat: report.boatStruck };
      }
      if ((now.stage === 'waiting' || now.stage === 'brewing') && !now.playing) own += dt;

      // Who pours, and where
      const mine = now.playing ? undefined : recipe(own);
      const { houseAt } = report;
      const aim =
        held ??
        (mine && (mine.slips ? ([houseAt.x, houseAt.z] as const) : ([mine.x, mine.z] as const)));
      const pours = now.stage !== 'served' && now.stage !== 'dosing' && (held ?? mine);
      if (aim) {
        const pull = Math.min(1, dt * (now.playing ? 16 : mine?.slips ? 11 : 40));
        const x = now.x + (aim[0] - now.x) * pull;
        const z = now.z + (aim[1] - now.z) * pull;
        now.movingX = dt > 0 ? (x - now.x) / dt : 0;
        now.movingZ = dt > 0 ? (z - now.z) / dt : 0;
        now.x = x;
        now.z = z;
      }
      const strength = mine?.flow ?? 1;
      if (pours) now.tail = HIGH;
      if (pours && now.flow === 0) {
        now.front = HIGH;
        landed = false;
        cue('start');
      }
      now.flow = ease(now.flow, pours ? strength : 0, dt / 0.16);
      const fall = (HIGH / FALL) * dt;
      if (now.flow > 0) now.front = Math.max(-1, now.front - fall);
      if (!pours) now.tail = Math.max(-1, now.tail - fall);
      const lands = now.front <= 0.1 && now.tail > 0.1;
      landing = ease(landing, lands ? strength : 0, dt / 0.09);
      // No hand holds a kettle still
      const waver = Math.sin(now.seconds * 7.3) * 0.06 + Math.sin(now.seconds * 3.1) * 0.08;
      now.landing = landing * (0.92 + waver);
      now.rate = (now.landing * GRAMS) / HASTE;
      if (lands && !landed) {
        landed = true;
        cue('land');
        if (now.stage === 'waiting') enter('brewing');
      }
      if (!lands && landed) {
        landed = false;
        cue('stop');
      }
      idle = lands || pours ? 0 : idle + dt;
      // A touch that poured nothing leaves the brew to the app again
      if (now.playing && now.stage === 'waiting' && !held && idle > 2.5) now.playing = false;

      const mourning =
        now.stage === 'brewing' &&
        report.houseStruck > LOST &&
        !pours &&
        idle > 0.25 &&
        mourned < MOURNING;
      if (mourning) mourned += dt;
      now.back = ease(now.back, mourning && mourned > TURNING ? 1 : 0, dt / 0.45);

      // The boatman hears it coming
      const alarmed = now.stage === 'brewing' || pours || own > 0.75;
      now.look = ease(now.look, now.stage === 'waiting' && alarmed ? 1 : 0, dt / 0.22);
      now.hat = ease(
        now.hat,
        alarmed && now.stage !== 'dosing' && own + now.seconds > 1.75 && !mourning ? 1 : 0,
        dt / 0.24,
      );

      if (now.stage === 'brewing') {
        now.seconds += dt;
        now.grams += now.landing * GRAMS * dt;
        if (!floated && report.boat > 0.6) {
          floated = true;
          cue('float');
        }
        if (!launched && report.houseSailed > 0.6) {
          launched = true;
          cue('launch');
        }
        const drained = idle > 1.1 && report.standing < 0.012;
        // A player who has only wet the bed is waiting for it to bloom
        const rest = now.grams < 120 ? 4.5 : 1.6;
        const brewed = now.playing ? idle > rest : own > 8.8;
        if (brewed && !mourning && (drained || idle > PATIENCE)) {
          now.note = noteOf(
            {
              grams: now.grams,
              uneven: report.uneven,
              houseStruck: report.houseStruck - before.house,
              boatStruck: report.boatStruck - before.boat,
            },
            round,
            now.playing,
          );
          enter('served');
          cue('serve');
        }
      }
      if (now.stage === 'served') {
        now.served = since;
        now.ripe = Math.min(1, since / 1.5);
        if (since > (now.playing ? SAVOUR_PLAYED : SAVOUR)) dose();
      }
      const opening =
        (now.stage === 'waiting' && !pours) || (now.stage === 'dosing' && since > 0.3);
      now.shot = opening ? 'man' : mourning ? 'house' : 'wide';
      now.home = 0;
      if (now.stage === 'dosing') {
        now.fresh = (since / DOSING) * 2.7;
        now.home = 1;
        now.ripe = 0;
        if (since > DOSING) {
          enter('waiting');
          now.fresh = 0;
          now.seconds = 0;
          now.grams = 0;
          now.note = undefined;
          now.served = 0;
          now.hat = 0;
          own = 0;
          floated = false;
          launched = false;
          mourned = 0;
          now.playing = held !== undefined;
          taken = GRACE;
          before = { house: 0, boat: 0 };
          round++;
        }
      }
      if (now.stage === 'waiting' && since < 0.1) now.home = 1;
    },
  };
}

export type Brew = ReturnType<typeof createBrew>;
