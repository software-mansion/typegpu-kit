import {
  CLOSER,
  flatOf,
  HORIZON,
  LOW,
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

/** Beads in the air at once. The last place is the green's, so it never waits. */
export const BEADS = 5;
/** The swatches in the order taps fill them: the poster's stripes first, its ground and foot last. */
const FILLS = [2, 1, 3, 0, 4] as const;
/** Seconds without a pointer before the hand comes back, and the length of what it plays. */
const PATIENCE = 8;
const LOOP = 13.6;
/** Radii the sun's green stands over its red, some fifty times what air does so that it is seen. */
export const SPLIT = 0.36;
/**
 * The last rim, by the radii of sun still up: the loupe opens on the green at `OPENS`, the sun
 * creeps from `CREEPS` on, and the idle hand takes the green at `CATCH`. It lasts `GREEN_LASTS`
 * seconds, the first of them at `FAST` radii a second.
 */
const OPENS = 1;
const CREEPS = 0.62;
const FAST = 1.3;
const GREEN_LASTS = 1.8;
const CATCH = 0.3;
/** Seconds from the dot's landing to the answer about its colour, and to the end of the talk. */
const ANSWER = 0.8;
const TALKED = 4.2;
/** The longest step the last rim is played in, so that every frame rate sees it. */
const STEP = 1 / 120;
/** Units a stroke goes before it drags the sun; until then it may be a tap on the sky. */
const SLOP = 9;
/** When the idle hand takes a bead of blue, and when it has the sun. */
const TAKES = 0.35;
const HOLDS = 0.85;
/** Where that bead comes from, down the field: the pale air over the horizon. */
const PALE = 0.72;

type Key = readonly [time: number, u: number, v: number];
/** The sun's way in the idle loop: down in the evening on the right, up in the morning on the left. */
const WAY: readonly Key[] = [
  [0, 0.74, 0.2],
  [HOLDS, 0.74, 0.2],
  [1.7, 0.7, 0.56],
  [2.4, 0.64, 0.73],
  [2.9, 0.6, 0.8],
  [3.1, 0.59, 0.84],
  [8.1, 0.57, 0.842],
  [9, 0.54, 0.915],
  [9.7, 0.38, 0.9],
  [10.6, 0.26, 0.77],
  [11.6, 0.31, 0.62],
  [12.8, 0.74, 0.2],
  [LOOP, 0.74, 0.2],
];
/** Dust in the idle morning, by time: 1 at its thickest. */
const DUSTY = [
  [9.3, 0],
  [10.3, 1],
  [11.6, 1],
  [12.8, 0],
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
  /** Where in the field it was taken, and frames since. */
  readonly at: readonly [number, number];
  frames: number;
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
  /** The colour the bead in place `bead` left with as the CPU last read it, linear. */
  readonly picked: (bead: number) => Color;
  readonly left: () => void;
  readonly landed: (slot: number) => void;
}

/** The sun's radius in units, larger as it comes down. */
const discOf = (v: number) => 10.5 + 8.5 * ramp(0.5, 0.05, Math.max(riseOf(v), 0));

const inside = (n: number) => Math.min(Math.max(n, 0.012), 0.988);

/** Radii of the sun over the horizon at `v` down a field so many units high, and the reverse. */
const rimAt = (v: number, field: number) =>
  ((HORIZON - v) * field) / discOf(v) + 1 / flatOf(riseOf(v));
const downTo = (rim: number, field: number) =>
  HORIZON + ((1 / flatOf(0) - rim) * discOf(HORIZON)) / field;

/** Where a bead is after `time` seconds on its way to `x` and `y`, `bend` units off the straight. */
function flown(
  { from, lasts, slot }: Bead,
  [x, y]: readonly [number, number],
  bend: readonly [number, number],
  time: number,
) {
  const t = Math.min(time / lasts, 1);
  if (slot < 0) {
    // A swing round the title's letters
    const s = t * t * (3 - 2 * t) * 0.5 + t * 0.5;
    const curve = (a: number, b: number, c: number) =>
      (1 - s) * (1 - s) * a + 2 * s * (1 - s) * b + s * s * c;
    return [curve(from[0], x + bend[0], x), curve(from[1], y + bend[1], y)] as const;
  }
  // Hangs for a moment, then falls
  const s = Math.max(t - 0.22, 0) / 0.78;
  return [from[0] + (x - from[0]) * ramp(0.2, 1, t), from[1] + (y - from[1]) * s * s] as const;
}

/** Runs the sheet's motion over the air its settings hold. */
export function createStory({ air, layout, picked, left: leaves, landed }: Options) {
  const sun = { u: 0.74, v: 0.2, toU: 0.74, toV: 0.2 };
  const dropper = { u: 0.3, v: PALE };
  const hand = { x: 0, y: 0, shown: 1, pressed: 0 };
  const pins = Array.from({ length: SWATCHES }, () => ({
    color: [0, 0, 0] as Color,
    on: 0,
    want: 0,
    rang: 9,
  }));
  const beads: (Bead | undefined)[] = Array.from({ length: BEADS });
  const held = [0, 0, 0];
  /** What a stroke holds: the sky while it may still be a tap, the sun, a strip or nothing. */
  let holding: 'sky' | 'sun' | 'nothing' | 0 | 1 | 2 = 'nothing';
  let start: readonly [number, number] = [0, 0];
  /** Whether the last stroke dragged, so that no host also takes its end for a tap. */
  let dragged = false;
  let quiet = PATIENCE + 1;
  let played = false;
  let idle = 0;
  let next = 0;
  let dusty = 0;
  let clicked = 9;

  /** Whether the full stop is green; how far it is filled, sprung; and the time since it landed. */
  const dot = { on: false, size: 0, speed: 0, since: 9 };
  /** The palette and the dot a person made, kept while the hand plays with it. */
  const keep = () => ({ dot: dot.on, pins: pins.map(({ color, want }) => ({ color, want })) });
  let kept: ReturnType<typeof keep> | undefined;
  /** The last rim: whether the sun is setting, how low it got, and how long it has been green. */
  const last = { setting: false, rim: 9, lowest: 9, green: 0, taken: false };
  /** Whether the sun came up since it was last under, and the turning point it is measured from. */
  const way = { morning: false, turn: 0.2 };
  let loupe = 0;
  let green = 0;
  let left = 0;
  let chosen = false;
  let noted = 1;

  const isAlone = () => quiet > PATIENCE && holding === 'nothing';
  const rimOf = (v: number) => rimAt(v, layout().field);

  /** A place in the field, from 0 to 1 each way, in units. */
  const inField = (u: number, v: number) => {
    const { panel, field } = layout();
    return [panel[0] + u * panel[2], panel[1] + v * field] as const;
  };

  /** The loupe in the field: its middle, its radius and its radius once open. It grows from the sun. */
  const glassOf = () => {
    const { panel, field } = layout();
    const reach = Math.min(0.36 * panel[2], 0.4 * field);
    const open = ramp(0, 1, loupe);
    const wide = panel[2] / 2 - reach - 8;
    const x = sun.u * panel[2];
    const y = sun.v * field;
    const toX = panel[2] / 2 + Math.max(-wide, Math.min(wide, (x - panel[2] / 2) * 0.45));
    const toY = Math.min(HORIZON * field, field - reach - 14);
    return [x + (toX - x) * open, y + (toY - y) * open, reach * loupe, reach] as const;
  };

  /** The middle of the last rim as the loupe shows it, in units. */
  const rimSpot = () => {
    const { panel } = layout();
    const [x, y, , reach] = glassOf();
    const high = Math.min(Math.max(rimOf(sun.v), 0) * discOf(sun.v) * CLOSER * 0.5, reach * 0.8);
    return [panel[0] + x, panel[1] + y + reach * LOW - high] as const;
  };

  /** A swatch's or the full stop's middle, in units. */
  const goalOf = (slot: number): readonly [number, number] => {
    const { panel, field, stop } = layout();
    if (slot < 0) return stop;
    const each = (panel[2] - PAD * 2 + 8) / SWATCHES;
    const y = panel[1] + field + ROWS.swatches + ROWS.high / 2;
    return [panel[0] + PAD + (slot + 0.5) * each - 4, y];
  };

  const catchGreen = () => {
    if (last.green === 0 || last.taken || beads[BEADS - 1]) return false;
    last.taken = true;
    chosen = true;
    clicked = 0;
    const at = [sun.u, HORIZON] as const;
    beads[BEADS - 1] = { time: 0, lasts: 1.05, from: rimSpot(), slot: -1, at, frames: 0 };
    leaves();
    return true;
  };

  /** Lifts a bead from under the dropper into `slot`, unless too many are in the air. */
  const lift = (slot: number) => {
    const free = beads.findIndex((bead, i) => !bead && i < BEADS - 1);
    if (free < 0) return false;
    const at = [dropper.u, dropper.v] as const;
    beads[free] = { time: 0, lasts: 0.62, from: inField(...at), slot, at, frames: 0 };
    clicked = 0;
    leaves();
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
    const onRow = down > ROWS.swatches - 6 && down < ROWS.swatches + ROWS.high + 12;
    if (onRow && slot >= 0 && slot < SWATCHES) {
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
    chosen = false;
    dropper.u = inside(point.u);
    dropper.v = inside(point.v);
  };

  const playAlone = (dt: number) => {
    if (idle === 0) {
      dot.on = false;
      for (const pin of pins) pin.want = 0;
      Object.assign(way, { morning: false, turn: sun.v });
    }
    const before = idle;
    idle += dt;
    if (idle >= LOOP) idle = 0;
    dropper.u = near(dropper.u, 0.3, 9, dt);
    dropper.v = near(dropper.v, PALE, 9, dt);
    // As any picker does it: a click on the sky, and its colour is in the palette for a while
    if (before < TAKES && idle >= TAKES) lift(FILLS[0]);
    if (idle > 2.2) pins[2]!.want = 0;
    sun.toU = between(WAY, idle, 1);
    sun.toV = between(WAY, idle, 2);
    // Under the horizon on a short field too, where the sun is large
    if (idle > 3 && idle < 9.2) sun.toV = Math.max(sun.toV, downTo(-0.06, layout().field));
    if (last.green > 0 && last.rim < CATCH) catchGreen();
    if (idle > 12.6) dot.on = false;
  };

  /** Moves the sun after its handle, slowly over the last rim, and opens the loupe there. */
  const setSun = (dt: number) => {
    const { field } = layout();
    sun.u = near(sun.u, sun.toU, 13, dt);
    let to = near(sun.v, sun.toV, 13, dt);
    const before = rimOf(sun.v);
    if (to > sun.v && before > OPENS + 0.01) to = Math.min(to, downTo(OPENS, field));
    if (to > sun.v && before > 0 && before <= OPENS + 0.01) {
      const pace = before <= CREEPS ? CREEPS / (GREEN_LASTS - (OPENS - CREEPS) / FAST) : FAST;
      to = Math.min(to, sun.v + (pace * dt * discOf(sun.v)) / field);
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
    const over = last.setting && !last.taken && rim > 0 && rim <= OPENS + 0.01;
    // It is over after its time, also under a hand that holds the sun still
    if ((over && last.green >= GREEN_LASTS) || rim <= 0) last.taken = true;
    const flashing = over && !last.taken;
    last.green = flashing ? last.green + dt : 0;
    if (flashing) {
      left = 1 - last.green / GREEN_LASTS;
      Object.assign(way, { morning: false, turn: to });
    }
    green = near(green, flashing ? 1 : 0, flashing ? 14 : 9, dt);
    // It stays for the click that takes the green
    const open = flashing || (last.taken && clicked < 0.16);
    loupe = near(loupe, open ? 1 : 0, open ? 11 : 9, dt);
    // The green is the picked colour until the dropper or the sun moves on
    if (last.green > 0.05) chosen = true;
    else if ((rim < -0.2 || rim > OPENS || !dot.on) && !beads[BEADS - 1]) chosen = false;
  };

  const moveBeads = (dt: number) => {
    for (const [i, bead] of beads.entries()) {
      if (!bead) continue;
      bead.time += dt;
      bead.frames++;
      if (bead.time < bead.lasts) continue;
      beads[i] = undefined;
      if (bead.slot < 0) Object.assign(dot, { on: true, size: 0.45, speed: 12, since: 0 });
      else Object.assign(pins[bead.slot]!, { color: picked(i), want: 1, rang: 0 });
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
      return isAlone();
    },
    /** Whether the sun is on its way up from the horizon. */
    get morning() {
      return way.morning;
    },
    /** Radians the sun is under its setting, 0 while its last rim is green and while a bead of it flies. */
    get under() {
      const { field } = layout();
      if (chosen) return 0;
      const rise = riseOf(sun.v);
      const [from, to] = [riseOf(downTo(OPENS, field)), riseOf(downTo(0, field))];
      return rise > from ? from - rise : Math.max(to - rise, 0);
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
    get glass() {
      return glassOf();
    },
    /** Whether the picked colour is the green, which it stays until the dropper or the sun moves on. */
    get chosen() {
      return chosen;
    },
    /** What is left of the green's time, from 1 to 0. */
    get left() {
      return left;
    },
    /** How far the comment about the dot has opened, and the answer to it. */
    get noted() {
      return noted;
    },
    get answered() {
      return dot.on ? ramp(ANSWER, ANSWER + 0.2, dot.since) * noted : 0;
    },
    /** Each bead's middle, radius, way and stretch, and where it was taken. */
    beadAt(i: number) {
      const bead = beads[i];
      if (!bead) return undefined;
      const goal = goalOf(bead.slot);
      const bend = layout().upright ? ([-96, 158] as const) : ([120, -64] as const);
      const [x, y] = flown(bead, goal, bend, bead.time);
      const [thenX, thenY] = flown(bead, goal, bend, bead.time + 0.012);
      const [dx, dy] = [thenX - x, thenY - y];
      const fast = Math.hypot(dx, dy);
      const heading = fast > 1e-3 ? ([dx / fast, dy / fast] as const) : ([0, 1] as const);
      const r = (bead.slot < 0 ? 20 : 11) * ramp(0, 0.18, bead.time);
      const { at, slot, frames } = bead;
      const stretch = Math.min(fast / 16, 0.5);
      return { x, y, r, way: heading, stretch, at, fresh: frames === 1, green: slot < 0 ? 1 : 0 };
    },

    move(x: number, y: number) {
      quiet = 0;
      const point = under(x, y);
      if (point?.kind === 'field') pointAt(point);
    },
    drag(x: number, y: number, starts: boolean) {
      quiet = 0;
      const point = under(x, y);
      if (starts) {
        start = [x, y];
        dragged = false;
        holding =
          point?.kind === 'field' ? 'sky' : point?.kind === 'strip' ? point.strip : 'nothing';
      }
      if (holding === 'sky' && Math.hypot(x - start[0], y - start[1]) > SLOP) {
        holding = 'sun';
        dragged = true;
      }
      if (holding === 'sun') {
        const { panel, field } = layout();
        sun.toU = Math.min(Math.max((x - panel[0]) / panel[2], 0.03), 0.97);
        sun.toV = Math.min(Math.max((y - panel[1]) / field, 0.04), 0.97);
      } else if (typeof holding === 'number') setStrip(holding, x);
    },
    end() {
      quiet = 0;
      if (holding === 'sun') catchGreen();
      holding = 'nothing';
    },
    press(x: number, y: number) {
      quiet = 0;
      const ended = dragged;
      dragged = false;
      const point = under(x, y);
      if (point?.kind === 'field') {
        // A lift can end a drag and tap, and the green it caught is one bead
        if (catchGreen() || (beads[BEADS - 1]?.time ?? 1) < 0.2 || ended) return;
        pointAt(point);
        if (lift(FILLS[next]!)) next = (next + 1) % FILLS.length;
      } else if (point?.kind === 'strip') setStrip(point.strip, x);
      else if (point?.kind === 'swatch') pins[point.slot]!.want = 0;
      else if (Math.hypot(x - layout().stop[0], y - layout().stop[1]) < 30) dot.on = false;
    },

    update(dt: number) {
      quiet += dt;
      clicked += dt;
      const alone = isAlone();
      if (alone && !played) kept = keep();
      if (!alone && played && kept) {
        for (const [i, pin] of pins.entries()) Object.assign(pin, kept.pins[i]);
        dot.on = kept.dot;
        // What the hand has in the air is not theirs
        for (const [i, bead] of beads.entries()) if (bead?.frames) beads[i] = undefined;
      }
      played = alone;
      if (alone) playAlone(dt);
      else idle = 0;
      dusty = near(dusty, alone ? between(DUSTY, idle, 1) : 0, alone ? 30 : 5, dt);
      const steps = Math.max(1, Math.ceil(dt / STEP));
      for (let i = 0; i < steps; i++) setSun(dt / steps);
      moveBeads(dt);
      settleDot(dt);
      for (const i of [0, 1, 2] as const) held[i] = near(held[i]!, holding === i ? 1 : 0, 16, dt);
      noted = near(noted, dot.on && dot.since > TALKED ? 0 : 1, 9, dt);
      // From the blue it clicks to the sun, over to the green in the loupe, and back
      const free = Math.max(ramp(HOLDS - 0.05, TAKES + 0.05, idle), ramp(12.9, LOOP, idle));
      const [sunX, sunY] = inField(sun.u, sun.v);
      const [skyX, skyY] = inField(dropper.u, dropper.v);
      const [rimX, rimY] = rimSpot();
      const over = ramp(0.3, 1, loupe);
      hand.x = sunX + (rimX - sunX) * over + (skyX - sunX) * free;
      hand.y = sunY + (rimY - sunY) * over + (skyY - sunY) * free;
      hand.pressed = ramp(0.3, 0, clicked);
      // Away while the sun is under and nothing is held
      const seen = alone && (idle < 4 || idle > 9 || last.green > 0 || clicked < 0.25);
      hand.shown = near(hand.shown, seen ? 1 : 0, 9, dt);
    },
  };
}
