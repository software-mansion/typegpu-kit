// The phone itself: the number typed so far, the call, who answers, and what the display shows

import { createLcd, LCD, widthOf, type Caller } from './lcd.ts';
import { CALL, FACES, HASH, KEYS, STAR } from './layout.ts';

/**
 * Who answers a wrong number, the digits that spell a word of theirs and reach them for certain, and
 * what they say: at first, then once they get going.
 */
const CALLERS: readonly {
  who: Caller;
  name: string;
  spelled: string;
  first: string;
  shout: string;
}[] = [
  { who: 'sheep', name: 'A SHEEP', spelled: '222', first: 'BAA?', shout: 'BAA!' },
  { who: 'ghost', name: 'NOBODY', spelled: '266', first: 'BOO?', shout: 'BOOO!' },
  { who: 'cat', name: 'THE CAT', spelled: '639', first: 'MEW?', shout: 'MEOW!' },
  { who: 'alien', name: 'NOT EARTH', spelled: '967', first: 'ZORP', shout: 'ZORP!' },
];
/** The number worth dialling. */
const MUM = { who: 'heart', name: 'MUM', first: 'HI!', shout: 'LUV U' } as const;
export const RIGHT = '5550199';
const NUMBER = 'MUM 555-0199';

/** Who picks up at `number`: whoever it spells, or else always the same one for the same number. */
const callerAt = (number: string) =>
  CALLERS.find(({ spelled }) => number.includes(spelled)) ??
  CALLERS[[...number].reduce((sum, digit) => sum + Number(digit), 0) % CALLERS.length]!;

/** Seconds into a call: when it is picked up, when the caller gets loud, and when it ends. */
export const CALLING = { answer: 1.15, loud: 2.65, end: 6.4, clear: 7.2, rings: [0.12, 0.62] };
/** Digits the display has room for. */
const ROOM = 7;

export interface Sounds {
  key(key: number, strength: number): void;
  /** One chord for many keys struck together, `step` choosing it. */
  chord(step: number): void;
  ring(): void;
  voice(who: Caller, loud: boolean): void;
  hangUp(): void;
}

const passed = (at: number, from: number, to: number) => from < at && to >= at;

export function createDial(sounds: Sounds) {
  const lcd = createLcd();
  /** How lit each key is, from a landing to a moment after. */
  const lit = new Float32Array(KEYS);
  let number = '';
  /** Seconds since the call began, or undefined while typing. */
  let call: number | undefined;
  let speaker: (typeof CALLERS)[number] | typeof MUM = MUM;
  /** Whether the show plays without a sound until somebody taps, which a struck speaker says. */
  let muted = false;
  /** How bright the display flashes, from 1 to 0. */
  let flash = 0;
  /** Seconds since a digit was typed, for the pop it makes. */
  let fresh = 1;
  let time = 0;
  /** The caller's mouth, from 0 shut to 1. */
  let mouth = 0;
  let note = '';
  let noted = 0;

  const spaced = () => (number.length > 3 ? `${number.slice(0, 3)}-${number.slice(3)}` : number);

  /** The signal, or the ringing, in up to four bars. */
  const bars = (count: number) => {
    for (let k = 0; k < count; k++) lcd.box(LCD.columns - 14 + k * 4, 5 - k * 2, 2, 2 + k * 2);
  };

  const draw = () => {
    lcd.clear();
    if (call === undefined) {
      lcd.write(noted > 0 ? note : number === '' ? 'PRESS A KEY' : NUMBER, 0, 0);
      if (muted) lcd.muted(LCD.columns - 14, 0, time % 1 < 0.7);
      else bars(4);
      const end = lcd.write(spaced(), 4, fresh < 0.06 ? 9 : 10, 2, 3);
      const blink = time % 0.8 < 0.45 && number.length < ROOM;
      if (blink) lcd.box(number === '' ? 4 : end + 3, 10, 2, 21);
      return;
    }
    if (call < CALLING.answer) {
      // The number it should have been stays up while the bars count the ringing
      lcd.write(NUMBER, 0, 0);
      bars(1 + (Math.floor(call * 7) % 4));
      lcd.write(spaced(), 4, 10, 2, 3);
      return;
    }
    if (call > CALLING.end) {
      lcd.write('CALL ENDED', (LCD.columns - widthOf('CALL ENDED')) / 2, 12);
      return;
    }
    const { who, name, first, shout } = speaker;
    const loud = call > CALLING.loud;
    lcd.write(name, 0, 0);
    const shake = loud && mouth > 0.4 ? Math.round(Math.sin(time * 70)) : 0;
    lcd.write(loud ? shout : first, 2 + shake, 10, 2, 3);
    lcd.face(who, 86 + shake, 14, mouth, time % 2.3 < 0.12);
  };

  const type = (key: number) => {
    // A full number drops its first digit
    number = (number + FACES[key]!).slice(-ROOM);
    fresh = 0;
  };

  return {
    lit,
    bits: lcd.bits,
    get calling() {
      return call !== undefined;
    },
    /** Seconds into the call, or undefined. */
    get call() {
      return call;
    },
    get mouth() {
      return mouth;
    },
    /** A finger pushes a key, which sounds without typing. */
    press(key: number) {
      lit[key] = 1;
      sounds.key(key, 0.6);
    },
    /** A ball landed on a key and types it: `strength` from 0 to 1. */
    hit(key: number, strength: number) {
      lit[key] = 1;
      sounds.key(key, strength);
      if (call !== undefined) return;
      if (key === CALL) {
        if (number === '') return;
        speaker = number === RIGHT ? MUM : callerAt(number);
        call = 0;
        return;
      }
      if (key === STAR) {
        note = 'MOON GRAVITY';
        noted = 2;
      } else if (key === HASH) {
        note = 'MULTIBALL';
        noted = 2;
      } else {
        type(key);
      }
    },
    /** Lights a key without a sound, such as the one a pull aims at. */
    light(key: number, share: number) {
      lit[key] = Math.max(lit[key]!, share);
    },
    /** Types a digit without a sound. */
    type,
    /** Everything lands at once: chord number `step`, with every key and the display lit. */
    burst(step: number) {
      lit.fill(1.5);
      flash = 1;
      sounds.chord(step);
    },
    set muted(value: boolean) {
      muted = value;
    },
    get flash() {
      return flash;
    },
    /** Hangs up and forgets the number. */
    clear() {
      number = '';
      call = undefined;
      mouth = 0;
    },
    update(dt: number) {
      time += dt;
      fresh += dt;
      noted -= dt;
      flash *= Math.exp(-dt * 9);
      for (let key = 0; key < KEYS; key++) lit[key]! *= Math.exp(-dt * 5);
      if (call !== undefined) {
        const before = call;
        call += dt;
        for (const at of CALLING.rings) if (passed(at, before, call)) sounds.ring();
        const { who } = speaker;
        if (passed(CALLING.answer, before, call)) sounds.voice(who, false);
        for (let at = CALLING.loud; at < CALLING.end - 0.3; at += 0.72) {
          if (passed(at, before, call)) sounds.voice(who, true);
        }
        if (passed(CALLING.end, before, call)) sounds.hangUp();
        // The mouth opens with each word
        let open = 0;
        if (call > CALLING.answer && call < CALLING.answer + 0.4) {
          open = Math.sin(((call - CALLING.answer) / 0.4) * Math.PI);
        } else if (call > CALLING.loud && call < CALLING.end) {
          open = Math.max(Math.sin((((call - CALLING.loud) % 0.72) / 0.5) * Math.PI), 0);
        }
        mouth = open;
        if (call > CALLING.clear) this.clear();
      }
      draw();
    },
  };
}

export type Dial = ReturnType<typeof createDial>;
