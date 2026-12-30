import type { Body } from './globe.ts';
import { approach, forecasts, type Forecast, type Look } from './weather.ts';
import type { createWidget } from './widget.ts';

/** Seconds of a round while nobody touches it, and of the shake that starts it. */
const ROUND = 5.6;
const SHAKE = 1.15;
/** How stirred the liquid is before the forecast gives way, and before it may again. */
const GIVES = 0.72;
/** Seconds between forecasts while it is still being shaken. */
const AGAIN = 1.15;
/** Seconds after a touch until it goes on by itself. */
const PATIENCE = 5;
/** Order of the rounds: indices of `forecasts`. */
const ORDER = [1, 2, 0, 4, 3];
/** Picture heights a second that new inks spread. */
const SPREAD = 4.6;

interface Values {
  readonly restless: boolean;
  readonly lightning: boolean;
}

/** Runs the show: who shakes the globe, when the forecast changes, and where the camera goes. */
export function createShow(body: Body, widget: ReturnType<typeof createWidget>, values: Values) {
  let next = 0;
  let forecast = forecasts[0]!;
  let shown: Forecast = forecasts[0]!;
  let printed: Forecast = forecasts[0]!;
  const look: Look = { ...forecast.look };
  let take = 1;
  let round = 0;
  let alone = Infinity;
  let sinceChange = 9;
  let pending = false;
  /** Whether it has calmed, or been held on to for long enough, since the last change. */
  let ready = true;
  let holding = false;
  const grip = { x: 0, y: 0 };
  const wanted = { x: 0, y: 0 };
  const lean = { x: 0, y: 0 };
  let userZoom = 0;
  let strike = 1.2;
  let sinceStrike = 9;

  /** Moves on to the next forecast, hidden by the blizzard. */
  const change = () => {
    forecast = forecasts[ORDER[next % ORDER.length]!]!;
    next++;
    take++;
    sinceChange = 0;
    pending = true;
    ready = false;
  };
  /** Prints it: the inks spread and the widget shows it. */
  const land = () => {
    pending = false;
    printed = shown;
    shown = forecast;
    show.spread = 0;
    widget.show(forecast, take);
    strike = 0.55;
  };

  const show = {
    look,
    time: 0,
    /** The inks being printed over, and those that spread over them. */
    get inks() {
      return [printed, shown] as const;
    },
    spread: 9,
    /** Above 0 while lightning strikes, 1 as it does. */
    flash: 0,
    /** Set in the frame lightning strikes. */
    struck: false,
    yaw: 0,
    pitch: 0,
    /** How near the camera is, from 0 for the whole widget to 1 for a roof, and to what. */
    near: 0,
    focus: [0.05, -0.2, 0],
    get forecast() {
      return forecast;
    },
    get touched() {
      return holding;
    },

    lean(x: number, y: number) {
      lean.x = x;
      lean.y = y;
    },
    drag(x: number, y: number, start: boolean) {
      if (start) {
        grip.x = x - body.centre[0]!;
        grip.y = y - body.centre[1]!;
        holding = true;
      }
      alone = 0;
      wanted.x = x - grip.x;
      wanted.y = y - grip.y + 0.1;
      body.hold(wanted.x, wanted.y);
    },
    release() {
      holding = false;
      body.letGo();
    },
    tap(x: number) {
      alone = 0;
      body.knock(x - body.centre[0]!);
    },
    zoom(by: number) {
      userZoom = Math.max(0, Math.min(1, userZoom - Math.log(by) * 0.7));
      alone = Math.min(alone, 0);
    },
    /** Shakes it once, as it does by itself. */
    shake() {
      round = 0;
      alone = PATIENCE;
    },

    /** Moves the hand that shakes it while nobody else does. */
    drive(dt: number) {
      if (holding) return;
      alone += dt;
      if (alone < PATIENCE || !values.restless) {
        if (alone >= PATIENCE) return;
        round = ROUND - 0.4;
        return;
      }
      round += dt;
      if (round > ROUND) round -= ROUND;
      if (round < SHAKE) {
        const t = round / SHAKE;
        const swing =
          Math.sin(round * Math.PI * 2 * 3.1) *
          0.5 *
          Math.sin(Math.min(t * 2.4, 1) * (Math.PI / 2));
        body.hold(swing, 0.27 * Math.min(1, t * 5) + 0.06 * Math.sin(round * 31));
      } else body.letGo();
    },

    /** Reacts to the step the globe just made. */
    felt(dt: number) {
      sinceChange += dt;
      if (body.whirl < GIVES / 2 || (holding && sinceChange > AGAIN)) ready = true;
      if (body.whirl > GIVES && !pending && ready) change();
      if (pending) {
        const calm = !body.held && (body.landed > 0.6 || !body.lifted);
        if (calm || sinceChange > AGAIN * 0.8) land();
      }
    },

    update(dt: number) {
      show.time += dt;
      approach(look, forecast.look, 1 - Math.exp(-dt * 5.5));
      if (pending || (body.whirl > GIVES && body.held)) widget.spin(dt, take);
      else widget.settle(dt, shown.glyph);
      show.spread += dt * SPREAD;

      sinceStrike += dt;
      show.struck = false;
      if (forecast.look.lamps > 0 && !pending) {
        strike -= dt;
        if (strike < 0) {
          strike = 2.1 + 1.3 * Math.abs(Math.sin(show.time * 7.3));
          sinceStrike = 0;
          show.struck = true;
        }
      }
      show.flash = sinceStrike < 0.1 ? 1 : 0;

      // It leans in for a look between two shakes, then out again before the next
      const idle = alone >= PATIENCE && values.restless;
      const t = round / ROUND;
      const push = idle && next % 2 === 0 ? smooth(0.3, 0.52, t) * (1 - smooth(0.78, 0.97, t)) : 0;
      const near = Math.max(userZoom, push * 0.72);
      show.near += (near - show.near) * (1 - Math.exp(-dt * 6));
      const sway = Math.sin(show.time * 0.55) * 0.13;
      show.yaw += (sway - lean.x * 0.5 - show.yaw) * (1 - Math.exp(-dt * 4));
      show.pitch += (lean.y * 0.22 - show.pitch) * (1 - Math.exp(-dt * 4));
    },
  };
  widget.show(forecast, take);
  body.whirl = 0.6;
  return show;
}

export type Show = ReturnType<typeof createShow>;

function smooth(low: number, high: number, x: number) {
  const t = Math.max(0, Math.min(1, (x - low) / (high - low)));
  return t * t * (3 - 2 * t);
}
