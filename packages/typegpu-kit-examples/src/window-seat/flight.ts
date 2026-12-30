import { clock } from '@typegpu/kit';
import { WINDOWS } from './atmosphere.ts';
import { PITCH, SHUT } from './shape.ts';
import type { Shades } from './shades.ts';
import { DAWN, DUSK, OFFERS, SUNSET } from './views.ts';

// Everything the cabin does over time: the show it plays by itself, the plane's bank, the camera
// and the sale

/** Where window `index` is along the wall before anything slides. */
export const xOf = (index: number) => (index - WINDOWS / 2 + 0.5) * PITCH;

/** Beats of the show in seconds; it loops at `end`. */
const SHOW = { lift: 0.3, back: 1.5, wave: 1.75, bank: 3.3, buy: 5.6, shut: 9.5, end: 11.2 };
/** Seconds after the last touch before the show takes over again. */
const PATIENCE = 9;
/** Beats of a sale: the wall slides, the small print appears, and it is over. */
const SALE = { slide: 0.6, print: 1.7, end: 4.6 };

const PROMPT = 'CHOOSE YOUR WINDOW SEAT';
const VIEWS = [
  'QUIET ZONE',
  'DAWN, SERVED ALL DAY',
  'NORTHERN LIGHTS INCLUDED',
  'LIGHT REFRESHMENT, SOME TURBULENCE',
  'SUNSET, BILLED BY THE SECOND',
  'SHARED WITH ONE OTHER PASSENGER',
];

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

export function createFlight(shades: Shades, sounds: { chime(kind: 'buy' | 'print'): void }) {
  const shot: Shot = { x: xOf(DAWN), y: 0.1, height: 1.2, yaw: 0.2 };
  /** Where the camera goes while someone has the controls. */
  const chosen: Shot = { ...shot };
  const roll = clock.spring({ stiffness: 22, damping: 7 });
  const heading = clock.spring({ stiffness: 16, damping: 7 });
  const slide = clock.spring({ stiffness: 60, damping: 12 });
  /** Where the wall parts at a sale, how far each side slides, and the last window on its left. */
  const parted = { x: xOf(0) + PITCH / 2, slides: [0, 0] as [number, number], last: 0 };
  /** Size of the drawing taped where the window was. */
  let drawing = 0;
  const tape = clock.spring({ stiffness: 260, damping: 19 });
  const steer = { roll: 0, heading: 0, held: false };
  let show = 0;
  let idle = Infinity;
  let sold = -1;
  let sale = Infinity;
  let words = PROMPT;
  let time = 0;
  let meter = 0;
  let stage = 0;
  let guestShut = true;
  let aspect = 1.6;

  const near = (): Shot => ({
    x: xOf(DAWN) + 0.06,
    y: 0.12,
    height: Math.max(1.2, 0.74 / aspect),
    yaw: 0.1,
  });
  const wide = (): Shot =>
    aspect > 1
      ? { x: -0.12, y: 0.09, height: Math.max(1.6, 3.12 / aspect), yaw: 0.26 }
      : {
          // A phone shows two windows at a time, so it walks the row
          x: xOf(0) + (xOf(WINDOWS - 1) - xOf(0)) * smooth(SHOW.back, SHOW.buy - 0.4, show),
          y: 0.06,
          height: 1.7,
          yaw: 0.42,
        };
  const seat = (index: number): Shot => ({ ...near(), x: xOf(index) + 0.02, yaw: 0.1 });

  const buy = (index: number) => {
    sold = index;
    parted.last = index;
    sale = 0;
    words = 'WINDOW SEAT CONFIRMED';
    sounds.chime('buy');
  };

  const play = (dt: number) => {
    const before = show;
    show += dt;
    const passed = (beat: number) => before <= beat && show > beat;
    if (passed(SHOW.lift)) shades.set(DAWN, true);
    for (let i = 0; i < WINDOWS; i++) {
      if (passed(SHOW.wave + Math.abs(i - DAWN) * 0.17)) shades.set(i, true);
      if (passed(SHOW.shut + (WINDOWS - i) * 0.06)) shades.set(i, false);
    }
    if (passed(SHOW.buy)) buy(SUNSET);
    const banking =
      smooth(SHOW.bank, SHOW.bank + 0.9, show) * smooth(SHOW.buy + 0.4, SHOW.buy - 0.5, show);
    const turn = (show - SHOW.bank) * 2.5;
    steer.roll = (Math.sin(turn) * 0.055 - 0.025) * banking;
    steer.heading = Math.sin(turn * 0.8 + 0.4) * 0.22 * banking;
    if (show > SHOW.end) {
      show = 0;
      words = PROMPT;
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
    get sold() {
      return sold;
    },
    get blink() {
      return sold < 0 ? 0 : sale < 1.2 ? 0.5 + 0.5 * Math.cos(sale * 21) : 1;
    },
    get words() {
      return words;
    },
    get stage() {
      return stage;
    },
    get selling() {
      return sale < SALE.end;
    },
    /** Euros a window costs by now: the sunset is billed as you watch it. */
    price: (index: number) =>
      OFFERS[index]!.price + (index === SUNSET ? Math.floor(meter * 3) * 7 : 0),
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
      if (sale >= SALE.end) words = `${OFFERS[index]!.seat}  ${VIEWS[index]!}`;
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
          words = PROMPT;
        }
      } else {
        play(dt);
      }

      if (sale < SALE.end) {
        const before = sale;
        sale += dt;
        if (before < SALE.print && sale >= SALE.print) {
          words = '*WINDOW NOT INCLUDED';
          sounds.chime('print');
        }
        if (sale >= SALE.end) {
          sold = -1;
          words = idle < PATIENCE ? 'NO REFUNDS. CHOOSE AGAIN' : words;
        }
      }
      const open = slide.step(sale > SALE.slide && sale < SALE.end ? 1 : 0, dt);
      // The sold window leaves to the left and its neighbour to the right, evenly round the seat
      parted.slides = [-0.75 * PITCH * open, -0.25 * PITCH * open];
      parted.x = xOf(parted.last) + PITCH * (0.5 - 0.5 * open);

      drawing = Math.max(
        tape.step(sale > SALE.print + 0.25 && sale < SALE.end - 0.25 ? 1 : 0, dt),
        0,
      );
      if (drawing < 0.02) drawing = 0;

      if (!steer.held && idle < PATIENCE) {
        steer.roll *= Math.exp(-dt * 0.7);
        steer.heading *= Math.exp(-dt * 0.35);
      }
      const drift = Math.sin(time * 0.5) * 0.012;
      roll.step(steer.roll + drift, dt);
      heading.step(steer.heading + Math.sin(time * 0.31) * 0.012, dt);

      if (shades.isOpen(SUNSET)) meter += dt;
      // Whoever is on the wing moves only while nobody can see
      const shut = shades.all[DUSK]!.edge <= SHUT + 0.002;
      if (shut && !guestShut) stage = (stage + 1) % 3;
      guestShut = shut;

      let to: Shot;
      if (sale > SALE.slide * 0.6 && sale < SALE.end) to = seat(sold);
      else if (idle < PATIENCE) to = chosen;
      else to = show > SHOW.back && show < SHOW.shut ? wide() : near();
      const pace = clock.ease(dt, time < 0.01 ? 1e3 : idle < PATIENCE ? 7 : 2.6);
      const sway = Math.sin(time * 0.43) * 0.02;
      shot.x += (to.x - shot.x) * pace;
      shot.y += (to.y - shot.y) * pace;
      shot.height += (to.height - shot.height) * pace;
      shot.yaw += (to.yaw + sway - shot.yaw) * pace;
    },
  };
}
