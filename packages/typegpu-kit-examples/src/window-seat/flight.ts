import { clock } from '@typegpu/kit';
import { WINDOWS } from './atmosphere.ts';
import type { Sounds } from './audio.ts';
import { OPEN, PITCH, SHUT } from './shape.ts';
import type { Shades } from './shades.ts';
import { DAWN, DUSK, OFFERS, SUNSET } from './views.ts';

// Everything the cabin does over time: the show it plays by itself, the plane's bank, the camera
// and the sale

/** Where window `index` is along the wall before anything slides. */
export const xOf = (index: number) => (index - WINDOWS / 2 + 0.5) * PITCH;

/** Beats of the show in seconds; it loops at `end`. */
const SHOW = {
  back: 0.95,
  wave: 1.1,
  bank: 1.9,
  bill: 2,
  flash: 2.75,
  buy: 3.15,
  turn: 3.15,
  follow: Infinity,
  sink: 4.7,
  hide: 6.4,
  peep: 7.1,
  shut: 8.5,
  ajar: 9,
  end: 9.7,
};
/** A narrow picture walks past the storm and the sunset sooner, and follows the sold window. */
const NARROW: typeof SHOW = { ...SHOW, turn: 2.1, flash: 2.3, bill: 2.6, follow: 5.15, sink: 5.3 };
/** Radians the plane turns for the sunset, which brings its sun to where its window goes. */
const TURN = -0.52;
const NARROW_TURN = -0.33;
/** How far up the show leaves its first shade, so that gold shows from the first frame. */
const AJAR = 0.3;
/** Seconds after the last touch before the show takes over again. */
const PATIENCE = 9;
/** Beats of a sale: the wall slides, the small print appears, a drawing goes up, the bill runs on, and it is over. */
const SALE = { slide: 0.75, print: 1.4, tape: 1.55, bill: 2.45, end: 5.3 };

const PROMPT = 'CHOOSE YOUR WINDOW SEAT';
/** What the sign says of each window, and shorter for a narrow picture. */
const VIEWS = [
  ['QUIET ZONE', 'QUIET ZONE'],
  ['DAWN, SERVED ALL DAY', 'DAWN, ALL DAY'],
  ['NORTHERN LIGHTS INCLUDED', 'LIGHTS INCLUDED'],
  ['LIGHT REFRESHMENT, SOME TURBULENCE', 'SOME TURBULENCE'],
  ['SUNSET, BILLED BY THE SECOND', 'BILLED BY THE SECOND'],
  ['SHARED WITH ONE OTHER PASSENGER', 'SEAT IS SHARED'],
] as const;
/** What the sign admits once a seat is sold. */
const SMALL_PRINT = [
  '*ENGINE SOLD SEPARATELY',
  '*VIEW NOT AS PICTURED',
  '*LIGHTS ARE EXTRA',
  '*STORM NON-REFUNDABLE',
  '*WINDOW NOT INCLUDED',
  '*SEAT ALREADY TAKEN',
] as const;

const smooth = (from: number, to: number, x: number) => {
  const t = Math.min(Math.max((x - from) / (to - from), 0), 1);
  return t * t * (3 - 2 * t);
};

export interface Shot {
  /** The point of the wall looked at, metres of wall seen top to bottom, and the turn in radians. */
  x: number;
  y: number;
  height: number;
  yaw: number;
}

export type Flight = ReturnType<typeof createFlight>;

export function createFlight(
  shades: Shades,
  sounds: Pick<Sounds, 'chime' | 'slap'>,
  strike: () => void,
) {
  const shot: Shot = { x: xOf(DAWN) + 0.06, y: 0.15, height: 1.2, yaw: 0.1 };
  /** Where the camera goes while someone has the controls. */
  const chosen: Shot = { ...shot };
  const roll = clock.spring({ stiffness: 22, damping: 7 });
  const heading = clock.spring({ stiffness: 16, damping: 7 });
  const slide = clock.spring({ stiffness: 60, damping: 12 });
  /** Where the wall parts at a sale, how far each side slides, and the last window on its left. */
  const parted = { x: xOf(0) + PITCH / 2, slides: [0, 0] as [number, number], last: 0 };
  /** Size of the drawing taped where the window was. */
  let drawing = 0;
  const tape = clock.spring({ stiffness: 620, damping: 21 });
  const steer = { roll: 0, heading: 0, held: false };
  let show = 0;
  let idle = Infinity;
  let sold = -1;
  let sale = Infinity;
  let words = PROMPT;
  /** The seat whose price runs on after the words, or -1. */
  let billed = -1;
  let time = 0;
  let meter = 0;
  let stage = 0;
  /** How far the sunset's sun has gone under, 0 to 1. */
  let sunk = 0;
  let guestShut = true;
  let aspect = 1.6;
  shades.all[DAWN]!.edge += (OPEN - SHUT) * AJAR;
  shades.peek(DAWN, AJAR);

  const beats = () => (aspect < 1 ? NARROW : SHOW);

  const nameOf = (index: number) =>
    aspect < 1 ? VIEWS[index]![1] : `${OFFERS[index]!.seat}  ${VIEWS[index]![0]}`;

  const near = (): Shot => ({
    x: xOf(DAWN) + 0.06,
    y: 0.15,
    height: Math.max(1.2, 0.68 / aspect),
    yaw: 0.1,
  });
  const wide = (): Shot =>
    aspect >= 1
      ? { x: -0.06, y: 0.13, height: Math.max(1.45, 2.95 / aspect), yaw: 0.2 }
      : {
          // A phone shows two windows at a time, so it walks the row
          x: xOf(0) + (xOf(SUNSET) - xOf(0)) * smooth(SHOW.back, SHOW.buy - 0.6, show),
          y: 0.06,
          height: 1.6,
          yaw: 0.24,
        };
  const seat = (index: number): Shot => ({ ...near(), x: xOf(index) + 0.02, yaw: 0.1 });

  const price = (index: number) =>
    Math.min(OFFERS[index]!.price + (index === SUNSET ? Math.floor(meter * 3) * 7 : 0), 9999);

  const say = (message: string, seatBilled = -1) => {
    words = message;
    billed = seatBilled;
  };

  const buy = (index: number) => {
    sold = index;
    parted.last = index;
    sale = 0;
    say(aspect < 1 ? 'CONFIRMED' : 'WINDOW SEAT CONFIRMED', index);
    sounds.chime('buy');
  };

  const play = (dt: number) => {
    const before = show;
    show += dt;
    const passed = (beat: number) => before <= beat && show > beat;
    if (before === 0) shades.set(DAWN, true);
    if (passed(beats().bill)) say(nameOf(SUNSET));
    if (passed(beats().flash)) strike();
    if (passed(SHOW.hide)) {
      shades.set(DUSK, false);
      if (aspect < 1) say(nameOf(DUSK));
    }
    if (passed(SHOW.peep)) {
      shades.set(DUSK, true);
      say(nameOf(DUSK));
    }
    if (passed(SHOW.ajar)) shades.peek(DAWN, AJAR);
    for (let i = 0; i < WINDOWS; i++) {
      if (passed(SHOW.wave + Math.abs(i - DAWN) * 0.17)) shades.set(i, true);
      if (passed(SHOW.shut + (WINDOWS - i) * 0.06)) shades.set(i, false);
    }
    if (passed(SHOW.buy)) buy(SUNSET);
    const banking =
      smooth(SHOW.bank, SHOW.bank + 0.5, show) * smooth(SHOW.buy + 0.6, SHOW.buy - 0.2, show);
    const turn = (show - SHOW.bank) * 3;
    const turned =
      smooth(beats().turn, beats().turn + 1.4, show) * smooth(SHOW.shut + 0.4, SHOW.shut - 1, show);
    steer.roll = (Math.sin(turn) * 0.055 - 0.025) * banking + 0.12 * turned * (1 - turned);
    steer.heading =
      Math.sin(turn * 0.8 + 1.4) * 0.1 * banking + (aspect < 1 ? NARROW_TURN : TURN) * turned;
    const { sink } = beats();
    if (show > sink && show < sink + 1.2) sunk = smooth(sink, sink + 1.1, show);
    if (passed(SHOW.shut + 0.45)) sunk = 0;
    if (show > SHOW.end) {
      show = 0;
      meter = 0;
      stage = 0;
      say(PROMPT);
    }
  };

  return {
    shot,
    chosen,
    roll,
    heading,
    steer,
    parted,
    get drawing() {
      return drawing;
    },
    /** Where the drawing hangs. */
    get drawingX() {
      return xOf(parted.last);
    },
    /** Where window `index` is now. */
    windowX: (index: number) => xOf(index) + parted.slides[index > parted.last ? 1 : 0]!,
    /** Where the plaque of seat `index` is now: the last one sold stays with its seat. */
    plaqueX: (index: number) =>
      index === parted.last ? xOf(index) : xOf(index) + parted.slides[index > parted.last ? 1 : 0]!,
    get sold() {
      return sold;
    },
    get blink() {
      return sold < 0 ? 0 : sale < 1.2 ? 0.5 + 0.5 * Math.cos(sale * 21) : 1;
    },
    get words() {
      return billed < 0 ? words : `${words}  $${price(billed)}`;
    },
    get stage() {
      return stage;
    },
    /** A sale is on, or the wall still slides back from one. */
    get selling() {
      return sale < SALE.end || slide.value > 0.01;
    },
    get sunk() {
      return sunk;
    },
    /** Dollars a window costs by now: the sunset is billed as you watch it. */
    price,
    get time() {
      return time;
    },
    /** Someone touched the cabin. */
    touch() {
      if (idle >= PATIENCE) Object.assign(chosen, shot);
      idle = 0;
    },
    get handled() {
      return idle < PATIENCE;
    },
    tell(index: number) {
      if (sale >= SALE.end) say(nameOf(index));
    },
    buy,
    widen(by: number) {
      chosen.height = Math.min(Math.max(chosen.height * by, 0.85), 2.4);
    },
    pan(by: number) {
      chosen.x = Math.min(Math.max(chosen.x + by, xOf(0) - 0.2), xOf(WINDOWS - 1) + 0.2);
    },

    update(dt: number, size: { width: number; height: number }) {
      aspect = size.width / size.height;
      time += dt;
      if (idle < PATIENCE) {
        if (!steer.held) idle += dt;
        if (idle >= PATIENCE) {
          // Back to the show at the moment it shuts every shade
          show = SHOW.shut - 0.01;
          say(PROMPT);
        }
      } else {
        play(dt);
      }

      if (sale < SALE.end) {
        const before = sale;
        sale += dt;
        if (before < SALE.print && sale >= SALE.print) {
          say(SMALL_PRINT[sold]!);
          sounds.chime('print');
        }
        if (sold === SUNSET && before < SALE.bill && sale >= SALE.bill) say('STILL BILLING', sold);
        if (before < SALE.tape && sale >= SALE.tape) sounds.slap();
        if (sale >= SALE.end) {
          sold = -1;
          say(idle < PATIENCE ? 'NO REFUNDS. CHOOSE AGAIN' : PROMPT);
        }
      }
      const open = slide.step(sale > SALE.slide && sale < SALE.end ? 1 : 0, dt);
      // Every window up to the sold one moves a seat along
      parted.slides = [-PITCH * open, 0];
      parted.x = xOf(parted.last) + PITCH * (0.5 - 0.5 * open);

      drawing = Math.max(tape.step(sale > SALE.tape && sale < SALE.end - 0.25 ? 1 : 0, dt), 0);
      if (drawing < 0.02) drawing = 0;

      if (!steer.held && idle < PATIENCE) {
        steer.roll *= Math.exp(-dt * 0.7);
        steer.heading *= Math.exp(-dt * 0.35);
        sunk = Math.max(sunk - dt * 0.4, 0);
      }
      const drift = Math.sin(time * 0.5) * 0.012;
      roll.step(steer.roll + drift, dt);
      heading.step(steer.heading + Math.sin(time * 0.31) * 0.012, dt);

      meter += dt * shades.openness(SUNSET);
      // Whoever is on the wing moves only while nobody can see
      const { edge } = shades.all[DUSK]!;
      // A shade bounces off its stop, which is not another look outside
      const shut = edge <= SHUT + (guestShut ? 0.05 : 0.002);
      if (shut && !guestShut) {
        if (idle < PATIENCE) stage = (stage + 1) % 3;
        else stage = show < SHOW.shut ? 2 : 0;
      }
      guestShut = shut;

      let to: Shot;
      if (sale > 0.12 && sale < SALE.end) {
        // A narrow picture has no room for the joke, the window and the neighbour at once
        const alone = idle >= PATIENCE && aspect < 1;
        to = seat(alone && show > SHOW.hide - 0.05 ? DUSK : sold);
        if (alone && show > NARROW.follow && show < SHOW.hide - 0.05) to.x -= PITCH;
      } else if (idle < PATIENCE) to = chosen;
      else to = show > SHOW.back && show < SHOW.buy + 1 ? wide() : near();
      const pace = clock.ease(
        dt,
        time < 0.01 ? 1e3 : idle < PATIENCE ? 7 : sale < SALE.end ? 4.2 : 3.2,
      );
      const sway = Math.sin(time * 0.43) * 0.02;
      shot.x += (to.x - shot.x) * pace;
      shot.y += (to.y - shot.y) * pace;
      shot.height += (to.height - shot.height) * pace;
      shot.yaw += (to.yaw + sway - shot.yaw) * pace;
    },
  };
}
