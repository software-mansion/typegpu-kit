import {
  HORIZON,
  PAD,
  ramp,
  riseOf,
  ROWS,
  STRIPS,
  SWATCHES,
  TRACK,
  type Layout,
} from './layout.ts';

// What moves on the sheet: the sun behind its handle, the beads, the green flash and the hand that
// plays while nobody touches it. No GPU here

export const BEADS = 4;
/** Seconds without a pointer before the hand comes back, and the length of what it plays. */
const PATIENCE = 8;
const LOOP = 13;
/**
 * Radii the sun's green stands over its red, some fifty times what air does so that it can be seen,
 * and the seconds it stays.
 */
export const SPLIT = 0.36;
const GREEN_LASTS = 1.8;
/** Seconds of green before the idle hand takes it. */
const CATCH = 1.1;
/** Seconds from the dot's landing to the answer about its colour. */
const ANSWER = 1.1;

type Key = readonly [time: number, u: number, v: number];
/** The sun's way in the idle loop: down in the evening on the right, up in the morning on the left. */
const WAY: readonly Key[] = [
  [0, 0.74, 0.2],
  [1, 0.7, 0.56],
  [1.8, 0.64, 0.73],
  [2.3, 0.6, 0.8],
  [2.6, 0.59, 0.85],
  [5.6, 0.57, 0.87],
  [7.2, 0.54, 0.915],
  [8.4, 0.38, 0.9],
  [9.5, 0.26, 0.77],
  [10.7, 0.31, 0.62],
  [12, 0.6, 0.27],
  [LOOP, 0.74, 0.2],
];
/** Dust in the idle morning, by time: 1 at its thickest. */
const DUSTY = [
  [7.6, 0],
  [9.2, 1],
  [10.6, 1],
  [12, 0],
] as const;
const THICK = 5;

function between(keys: readonly (readonly number[])[], time: number, channel: number) {
  const next = keys.findIndex(([at]) => at! > time);
  if (next < 0) return keys.at(-1)![channel]!;
  if (next === 0) return keys[0]![channel]!;
  const [a, b] = [keys[next - 1]!, keys[next]!];
  return a[channel]! + (b[channel]! - a[channel]!) * ramp(a[0]!, b[0]!, time);
}

/** Moves `from` towards `to` at `rate` a second. */
const near = (from: number, to: number, rate: number, dt: number) =>
  from + (to - from) * (1 - Math.exp(-dt * rate));

type Color = readonly [number, number, number];

interface Bead {
  /** Seconds since it left. */
  time: number;
  readonly lasts: number;
  readonly from: readonly [number, number];
  /** The swatch it falls to, or -1 for the poster's full stop. */
  readonly slot: number;
  /** Its linear colour, once the CPU has read it. */
  color: Color | undefined;
}

export interface Air {
  dust: number;
  ozone: number;
  altitude: number;
}

/** The most each strip gives: times a clear day's dust, Dobson units and kilometres. */
export const MOST = { dust: 10, ozone: 1200, altitude: 40 };

export interface Options {
  /** The settings: the air the strips set. */
  readonly air: Air;
  readonly layout: () => Layout & { readonly stop: readonly [number, number] };
  readonly green: Color;
  /** The colour under the dropper as the CPU last read it, linear. */
  readonly picked: () => Color;
  readonly left: () => void;
  readonly landed: (slot: number) => void;
}

/** The sun's radius in units, larger as it comes down. */
const discOf = (v: number) => 10.5 + 8.5 * ramp(0.5, 0.05, Math.max(riseOf(v), 0));

const inside = (n: number) => Math.min(Math.max(n, 0.012), 0.988);

/** Where a bead is after `time` seconds on its way to `x` and `y`. */
function flown({ from, lasts, slot }: Bead, [x, y]: readonly [number, number], time: number) {
  const t = Math.min(time / lasts, 1);
  if (slot < 0) {
    // A throw over the gap: even across, up and over
    const s = t * t * (3 - 2 * t) * 0.5 + t * 0.5;
    const lift = 4 * s * (1 - s) * 104;
    return [from[0] + (x - from[0]) * s, from[1] + (y - from[1]) * s - lift] as const;
  }
  // Hangs for a moment, then falls
  const s = Math.max(t - 0.22, 0) / 0.78;
  return [from[0] + (x - from[0]) * ramp(0.2, 1, t), from[1] + (y - from[1]) * s * s] as const;
}

/** Runs the sheet's motion over the air its settings hold. */
export function createStory({ air, layout, green: greenColor, picked, left, landed }: Options) {
  const sun = { u: 0.74, v: 0.2, toU: 0.74, toV: 0.2 };
  const dropper = { u: 0.3, v: 0.6 };
  const hand = { x: 0, y: 0, shown: 1, pressed: 1 };
  const pins = Array.from({ length: SWATCHES }, () => ({
    color: [0, 0, 0] as Color,
    on: 0,
    want: 0,
    rang: 9,
  }));
  const beads: (Bead | undefined)[] = Array.from({ length: BEADS });
  const held = [0, 0, 0];
  let holding: 'sun' | 'nothing' | 0 | 1 | 2 = 'nothing';
  let quiet = PATIENCE + 1;
  let alone = true;
  let idle = 0;
  let next = 0;
  let dusty = 0;
  let clicked = 9;

  /** Whether the full stop is green; how far it is filled, sprung; and the time since it landed. */
  const dot = { on: false, size: 0, speed: 0, since: 9 };
  /** The last rim: whether the sun is setting, how low it got, and how long it has been green. */
  const last = { setting: false, rim: 9, lowest: 9, green: 0, taken: false };
  /** Whether the sun came up since it was last under, and the turning point it is measured from. */
  const way = { morning: false, turn: 0.2 };
  let loupe = 0;
  let green = 0;

  const rimOf = (v: number) => ((HORIZON - v) * layout().field + discOf(v)) / discOf(v);

  /** A place in the field, from 0 to 1 each way, in units. */
  const inField = (u: number, v: number) => {
    const { panel, field } = layout();
    return [panel[0] + u * panel[2], panel[1] + v * field] as const;
  };

  /** A swatch's or the full stop's middle, in units. */
  const goalOf = (slot: number): readonly [number, number] => {
    const { panel, field, stop } = layout();
    if (slot < 0) return stop;
    const each = (panel[2] - PAD * 2 + 8) / SWATCHES;
    const y = panel[1] + field + ROWS.swatches + ROWS.high / 2;
    return [panel[0] + PAD + (slot + 0.5) * each - 4, y];
  };

  const launch = (from: readonly [number, number], slot: number, color?: Color) => {
    const free = beads.findIndex((bead) => !bead);
    if (free < 0) return;
    beads[free] = { time: 0, lasts: slot < 0 ? 1.1 : 0.62, from, slot, color };
    left();
  };

  const catchGreen = () => {
    if (green < 0.3 || last.taken) return false;
    last.taken = true;
    clicked = 0;
    launch(inField(sun.u, HORIZON - 0.03), -1, greenColor);
    return true;
  };

  /** What lies at a place in units. */
  const under = (x: number, y: number) => {
    const { panel, field } = layout();
    const [u, v] = [(x - panel[0]) / panel[2], (y - panel[1]) / field];
    if (u < -0.03 || u > 1.03) return undefined;
    if (v >= -0.03 && v <= 1) return { kind: 'field', u, v } as const;
    const down = y - panel[1] - field;
    const strip = Math.round((down - ROWS.strips) / ROWS.apart);
    const along = x - panel[0];
    const onTrack = along > TRACK.from - 14 && along < panel[2] - TRACK.to + 14;
    if (onTrack && down > 88 && strip >= 0 && strip < STRIPS) {
      return { kind: 'strip', strip: strip as 0 | 1 | 2 } as const;
    }
    const slot = Math.floor(((along - PAD) / (panel[2] - PAD * 2)) * SWATCHES);
    if (down > ROWS.swatches - 6 && slot >= 0 && slot < SWATCHES) {
      return { kind: 'swatch', slot } as const;
    }
    return undefined;
  };

  const setStrip = (strip: 0 | 1 | 2, x: number) => {
    const { panel } = layout();
    const track = panel[2] - TRACK.from - TRACK.to - 11;
    const t = Math.min(Math.max((x - panel[0] - TRACK.from - 5.5) / track, 0), 1);
    if (strip === 0) air.dust = MOST.dust * t * t;
    else if (strip === 1) air.ozone = MOST.ozone * t;
    else air.altitude = MOST.altitude * t * t;
  };

  const pointAt = (point: { u: number; v: number }) => {
    dropper.u = inside(point.u);
    dropper.v = inside(point.v);
  };

  const playAlone = (dt: number) => {
    if (idle === 0) {
      dot.on = false;
      for (const pin of pins) pin.want = 0;
    }
    idle += dt;
    if (idle >= LOOP) idle = 0;
    sun.toU = between(WAY, idle, 1);
    sun.toV = between(WAY, idle, 2);
    // Under the horizon on a short field too, where the sun is large
    const down = HORIZON + discOf(HORIZON) / layout().field + 0.012;
    if (idle > 2.5 && idle < 8) sun.toV = Math.max(sun.toV, down);
    if (last.green > CATCH) catchGreen();
    if (idle > 11.2) dot.on = false;
  };

  /** Moves the sun after its handle, slowly over the last rim, and opens the loupe there. */
  const setSun = (dt: number) => {
    sun.u = near(sun.u, sun.toU, 13, dt);
    let to = near(sun.v, sun.toV, 13, dt);
    const before = rimOf(sun.v);
    if (to > sun.v && before > 0 && before < 1.1) {
      const pace = before < SPLIT ? SPLIT / GREEN_LASTS : 2;
      to = Math.min(to, sun.v + (pace * dt * discOf(sun.v)) / layout().field);
    }
    sun.v = to;
    const rim = rimOf(to);
    // A trembling hand does not end a sunset; a clear way up does
    if (rim < last.rim - 1e-5) last.setting = true;
    last.lowest = last.setting ? Math.min(last.lowest, rim) : rim;
    if (rim > last.lowest + 0.12) last.setting = false;
    if (way.morning) {
      way.turn = Math.min(way.turn, to);
      if (to > way.turn + 0.03) Object.assign(way, { morning: false, turn: to });
    } else {
      way.turn = Math.max(way.turn, rim < 0 ? to : 0);
      if (rim < 0 && to < way.turn - 0.008) Object.assign(way, { morning: true, turn: to });
    }
    if (rim > 1.1) last.taken = false;
    last.rim = rim;
    const over = last.setting && !last.taken && rim > 0;
    const flashing = over && rim < SPLIT && last.green < GREEN_LASTS * 1.4;
    last.green = over && rim < SPLIT ? last.green + dt : 0;
    green = near(green, flashing ? 1 : 0, flashing ? 16 : 9, dt);
    const open = flashing || (over && rim < 1 && rim >= SPLIT);
    loupe = near(loupe, open ? 1 : 0, open ? 11 : 9, dt);
  };

  const moveBeads = (dt: number) => {
    for (const [i, bead] of beads.entries()) {
      if (!bead) continue;
      bead.time += dt;
      // The dropper's new place takes a few frames to come back from the GPU
      if (!bead.color && bead.time > 0.09) bead.color = picked();
      if (bead.time < bead.lasts) continue;
      beads[i] = undefined;
      if (bead.slot < 0) Object.assign(dot, { on: true, size: 0.45, speed: 9, since: 0 });
      else Object.assign(pins[bead.slot]!, { color: bead.color ?? picked(), want: 1, rang: 0 });
      landed(bead.slot);
    }
    for (const pin of pins) {
      pin.rang += dt;
      pin.on = near(pin.on, pin.want, pin.want ? 20 : 7, dt);
    }
  };

  /** A sprung drop: it lands too large and settles. */
  const settleDot = (dt: number) => {
    dot.since += dt;
    const full = dot.on ? 1 : 0;
    const steps = Math.max(1, Math.ceil(dt * 240));
    for (let i = 0; i < steps; i++) {
      const pull = (full - dot.size) * (full ? 260 : 60) - dot.speed * (full ? 11 : 16);
      dot.speed += pull * (dt / steps);
      dot.size += dot.speed * (dt / steps);
    }
    if (!dot.on && dot.size < 0.004) [dot.size, dot.speed] = [0, 0];
  };

  return {
    sun,
    dropper,
    hand,
    pins,
    held,
    dot,
    /** The air in the field: the settings', with dust while the hand plays its morning. */
    get air(): Air {
      return { ...air, dust: air.dust + Math.max(THICK - air.dust, 0) * dusty };
    },
    /** Whether nobody touches the sheet and the hand plays. */
    get alone() {
      return alone;
    },
    /** Whether the sun is on its way up from the horizon. */
    get morning() {
      return way.morning;
    },
    /** The angle of the sun's middle as its upper rim leaves the horizon, in radians. */
    get sets() {
      return riseOf(HORIZON + discOf(HORIZON) / layout().field);
    },
    /** The sun's radius in units, and how much of it is up, in radii. */
    get disc() {
      return discOf(sun.v);
    },
    get rim() {
      return rimOf(sun.v);
    },
    get loupe() {
      return loupe;
    },
    get green() {
      return green;
    },
    /** How far the answer about the dot has opened. */
    get answered() {
      return dot.on ? ramp(ANSWER, ANSWER + 0.25, dot.since) : 0;
    },
    /** Each bead's middle, radius, way, stretch and colour. */
    beadAt(i: number) {
      const bead = beads[i];
      if (!bead) return undefined;
      const goal = goalOf(bead.slot);
      const [x, y] = flown(bead, goal, bead.time);
      const [thenX, thenY] = flown(bead, goal, bead.time + 0.012);
      const [dx, dy] = [thenX - x, thenY - y];
      const fast = Math.hypot(dx, dy);
      const heading = fast > 1e-3 ? ([dx / fast, dy / fast] as const) : ([0, 1] as const);
      const r = (bead.slot < 0 ? 15 : 11) * ramp(0, 0.18, bead.time);
      return { x, y, r, way: heading, stretch: Math.min(fast / 11, 1.1), color: bead.color };
    },

    move(x: number, y: number) {
      quiet = 0;
      const point = under(x, y);
      if (point?.kind === 'field') pointAt(point);
    },
    drag(x: number, y: number, start: boolean) {
      quiet = 0;
      const point = under(x, y);
      if (start) {
        holding =
          point?.kind === 'field' ? 'sun' : point?.kind === 'strip' ? point.strip : 'nothing';
      }
      if (holding === 'sun') {
        const { panel, field } = layout();
        sun.toU = Math.min(Math.max((x - panel[0]) / panel[2], 0.03), 0.97);
        sun.toV = Math.min(Math.max((y - panel[1]) / field, 0.04), 0.97);
      } else if (holding !== 'nothing') setStrip(holding, x);
    },
    end() {
      quiet = 0;
      if (holding === 'sun') catchGreen();
      holding = 'nothing';
    },
    press(x: number, y: number) {
      quiet = 0;
      const point = under(x, y);
      if (point?.kind === 'field') {
        if (catchGreen()) return;
        pointAt(point);
        launch(inField(dropper.u, dropper.v), next++ % SWATCHES);
      } else if (point?.kind === 'strip') setStrip(point.strip, x);
      else if (point?.kind === 'swatch') pins[point.slot]!.want = 0;
      else if (Math.hypot(x - layout().stop[0], y - layout().stop[1]) < 30) dot.on = false;
    },

    update(dt: number) {
      quiet += dt;
      clicked += dt;
      alone = quiet > PATIENCE && holding === 'nothing';
      if (alone) playAlone(dt);
      else idle = 0;
      dusty = near(dusty, alone ? between(DUSTY, idle, 1) : 0, alone ? 30 : 5, dt);
      setSun(dt);
      moveBeads(dt);
      settleDot(dt);
      for (const i of [0, 1, 2] as const) held[i] = near(held[i]!, holding === i ? 1 : 0, 16, dt);
      [hand.x, hand.y] = inField(sun.u, sun.v);
      hand.pressed = 1 - ramp(0.25, 0, clicked);
      hand.shown = near(hand.shown, alone ? 1 : 0, 8, dt);
    },
  };
}
