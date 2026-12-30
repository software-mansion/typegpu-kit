import type { Body } from './globe.ts';
import { TABLE } from './parts.ts';
import { approach, forecasts, type Forecast, type Look } from './weather.ts';
import type { createWidget } from './widget.ts';

/** Seconds of a round while nobody touches it, and of the shake that starts it. */
const ROUND = 5.6;
const SHAKE = 1;
/** How stirred the liquid is before the forecast gives way, and before it may again. */
const GIVES = 0.72;
/** Seconds between forecasts while it is still being shaken. */
const AGAIN = 1.15;
/** Seconds after a touch until it goes on by itself. */
const PATIENCE = 5;
/** Order of the rounds: indices of `forecasts`. */
const ORDER = [1, 4, 2, 3, 0];
/** Seconds the picture stays flipped by lightning, and the dog's bones show. */
const FLASH = 0.1;
const BONES = 0.4;
/** Seconds of calm until the dog is on its feet again. */
const SETTLES = 0.3;
/** Seconds of calm until a forecast does what it does later. */
const LATER = 1.3;
/** World units a second that new inks spread, and where they stop counting. */
const SPREAD = 14;
/** How far they run until they have taken the picture. */
const PRINTED = 13;
const SPENT = 40;
/** How far into the glass the camera goes by itself, from 0 to 1. */
const PEEK = 0.8;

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
  const look: Look = { ...forecast.look, flakes: 0.12 };
  let take = 1;
  // It opens on a quiet village, for as long as it takes to see one
  let round = ROUND - 0.45;
  let alone = Infinity;
  let sinceChange = 9;
  let pending = false;
  /** Whether it has calmed, or been held on to for long enough, since the last change. */
  let ready = true;
  let holding = false;
  let asked = false;
  const grip = { x: 0, y: 0 };
  const wanted = { x: 0, y: 0 };
  const lean = { x: 0, y: 0 };
  let userZoom = 0;
  let strike = 1.2;
  let sinceStrike = 9;
  let strikes = 0;
  let sinceLand = Infinity;
  let calm = 0;
  let late = false;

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
    sinceLand = 0;
    late = false;
    printed = shown;
    shown = forecast;
    show.spread = 0;
    show.source.splice(0, 3, ...body.foot);
    widget.show(forecast, take);
    strike = 0.05;
    strikes = 0;
  };

  const show = {
    look,
    time: 0,
    /** The inks being printed over, and those that spread over them. */
    get inks() {
      return [printed, shown] as const;
    },
    /** World units the new inks have run, and from where on the table. */
    spread: SPENT,
    source: [0, TABLE, 0.6],
    /** Above 0 while lightning strikes, 1 as it does. */
    flash: 0,
    /** Whether it still shows the dog's bones. */
    bones: false,
    /** Seconds since the dog got its flesh back. */
    shock: 9,
    /** Set in the frame lightning strikes. */
    struck: false,
    yaw: 0,
    pitch: 0,
    /** How near the camera is, from 0 for the whole widget to 1 for a roof, and to what. */
    near: 0,
    get forecast() {
      return forecast;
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
        sinceLand = Infinity;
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
      body.letGo();
      body.knock(x);
    },
    zoom(by: number) {
      userZoom = Math.max(0, Math.min(1, userZoom - Math.log(by) * 0.7));
      alone = 0;
      if (!holding) body.letGo();
    },
    /** Shakes it once, as it does by itself. */
    shake() {
      round = 0;
      asked = true;
    },

    /** Moves the hand that shakes it while nobody else does. */
    drive(dt: number) {
      if (holding) return;
      alone += dt;
      const idle = alone >= PATIENCE && values.restless;
      if (!idle && !asked) {
        // It picks up again soon after its patience runs out
        round = ROUND - 0.4;
        body.letGo();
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
      } else {
        asked = false;
        body.letGo();
      }
    },

    /** Reacts to the step the globe just made. */
    felt(dt: number) {
      sinceChange += dt;
      if (body.whirl < GIVES / 2 || (holding && sinceChange > AGAIN)) ready = true;
      // Shaken on and on, it keeps changing its mind
      if (body.whirl > GIVES && ready) change();
      // One print dries before the next
      if (pending && show.spread > PRINTED) {
        // The table prints it, or a hand that has stopped shaking
        const down = !body.held && (body.landed > 0.6 || !body.lifted);
        if (down || body.whirl < GIVES / 3) land();
      }
    },

    /** Moves on by `dt` seconds. `reach` holds the camera back, from 0 to 1, in a narrow picture. */
    update(dt: number, reach: number) {
      show.time += dt;
      calm = body.loose || pending ? 0 : calm + dt;
      late ||= calm > LATER;
      if (late && forecast.later) approach(look, forecast.later, 1 - Math.exp(-dt * 3));
      else if (!pending) approach(look, forecast.look, 1 - Math.exp(-dt * 5.5));
      if (pending) widget.spin(dt, take);
      else widget.settle(dt, shown.glyph);
      show.spread = Math.min(show.spread + dt * SPREAD, SPENT);

      sinceStrike += dt;
      show.struck = false;
      if (forecast.look.lamps > 0 && calm > SETTLES && show.spread > PRINTED) {
        strike -= dt;
        if (strike < 0) {
          strike = strikes++ % 2 ? 2.7 : 1.5;
          sinceStrike = 0;
          show.struck = true;
        }
      }
      show.flash = sinceStrike < FLASH ? 1 : 0;
      show.bones = sinceStrike < BONES;
      show.shock = sinceStrike - BONES;

      // It leans in for a look at what it got, then out again
      if (!holding) sinceLand += dt;
      const push = smooth(1.25, 1.8, sinceLand) * (1 - smooth(3.6, 4.2, sinceLand));
      const near = Math.max(userZoom, push * PEEK * reach);
      show.near += (near - show.near) * (1 - Math.exp(-dt * 6));
      const sway = Math.sin(show.time * 0.55) * 0.13;
      show.yaw += (sway - lean.x * 0.5 - show.yaw) * (1 - Math.exp(-dt * 4));
      show.pitch += (lean.y * 0.22 - show.pitch) * (1 - Math.exp(-dt * 4));
    },
  };
  widget.show(forecast, take);
  widget.settle(1, forecast.glyph);
  return show;
}

export type Show = ReturnType<typeof createShow>;

function smooth(low: number, high: number, x: number) {
  const t = Math.max(0, Math.min(1, (x - low) / (high - low)));
  return t * t * (3 - 2 * t);
}
