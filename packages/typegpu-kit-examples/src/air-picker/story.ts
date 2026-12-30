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

export const BEADS = 3;
/** Seconds without a pointer before the hand comes back, and the length of what it plays. */
const PATIENCE = 6;
const LOOP = 21;
/**
 * Radii the sun's green stands over its red, some fifty times what air does so that it can be seen,
 * and the seconds it stays.
 */
export const SPLIT = 0.26;
const GREEN_LASTS = 1.5;

type Key = readonly [time: number, u: number, v: number];
/** The sun's way in the idle loop: down in the evening on the right, up in the morning on the left. */
const WAY: readonly Key[] = [
  [0, 0.74, 0.2],
  [0.25, 0.74, 0.22],
  [1.1, 0.71, 0.5],
  [2.1, 0.64, 0.7],
  [2.8, 0.59, 0.77],
  [3.2, 0.58, 0.84],
  [5.8, 0.57, 0.845],
  [7.6, 0.55, 0.9],
  [11.4, 0.46, 0.925],
  [13.2, 0.3, 0.86],
  [14.6, 0.26, 0.765],
  [16.2, 0.28, 0.68],
  [18, 0.44, 0.46],
  [19.6, 0.7, 0.23],
  [LOOP, 0.74, 0.2],
];
/** Seconds of green before the idle hand takes it. */
const CATCH = 0.75;
/** The bead it takes at dusk: when, and from where. */
const TAP = { time: 9.1, at: [0.3, 0.6] as const };
/** Dust in the idle morning, by time. */
const DUSTY: readonly (readonly [number, number])[] = [
  [11.5, 0],
  [14.5, 1],
  [16.8, 1],
  [19, 0],
];

function between(keys: readonly (readonly number[])[], time: number, channel: number) {
  const next = keys.findIndex(([at]) => at! > time);
  if (next < 0) return keys.at(-1)![channel]!;
  if (next === 0) return keys[0]![channel]!;
  const [a, b] = [keys[next - 1]!, keys[next]!];
  return a[channel]! + (b[channel]! - a[channel]!) * ramp(a[0]!, b[0]!, time);
}

interface Bead {
  /** Seconds since it left, and how long it flies. */
  time: number;
  lasts: number;
  readonly from: readonly [number, number];
  /** The swatch it falls to, or -1 for the poster's full stop. */
  readonly slot: number;
}

export interface Air {
  dust: number;
  ozone: number;
  altitude: number;
}

/** The most each strip gives: times a clear day's dust, Dobson units and kilometres. */
export const MOST = { dust: 10, ozone: 1200, altitude: 40 };

export interface Events {
  /** The picked colour as the CPU last read it, linear. */
  readonly picked: () => readonly [number, number, number];
  readonly left: () => void;
  readonly landed: (slot: number) => void;
}

/** The sun's radius in units, larger as it comes down. */
const discOf = (v: number) => 10.5 + 8.5 * ramp(0.5, 0.05, Math.max(riseOf(v), 0));

const inside = (n: number) => Math.min(Math.max(n, 0.012), 0.988);

/** Runs the sheet's motion over the settings it shares, in the layout `where` returns. */
export function createStory(
  air: Air,
  where: () => Layout & { stop: readonly [number, number] },
  events: Events,
) {
  const sun = { u: 0.74, v: 0.2, toU: 0.74, toV: 0.2 };
  const dropper = { u: 0.3, v: 0.6 };
  const hand = { x: 0, y: 0, shown: 1, pressed: 1 };
  const pins = Array.from({ length: SWATCHES }, () => ({
    color: [0, 0, 0] as readonly number[],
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
  let caught = 0;
  let filled = 0;
  let speed = 0;
  let ripple = 0;
  let loupe = 0;
  let green = 0;
  let turn = 0;
  let base: Air | undefined;
  let lastRim = 9;
  let greenFor = 0;
  let clicked = 9;

  const rimOf = (v: number) => ((HORIZON - v) * where().field + discOf(v)) / discOf(v);

  /** A swatch's or the full stop's middle, in units. */
  const goalOf = (slot: number): readonly [number, number] => {
    const { panel, field, stop } = where();
    if (slot < 0) return stop;
    const each = (panel[2] - PAD * 2 + 8) / SWATCHES;
    return [
      panel[0] + PAD + (slot + 0.5) * each - 4,
      panel[1] + field + ROWS.swatches + ROWS.high / 2,
    ];
  };

  const launch = (from: readonly [number, number], slot: number) => {
    const free = beads.findIndex((bead) => !bead);
    if (free < 0) return;
    beads[free] = { time: 0, lasts: slot < 0 ? 1.15 : 0.62, from, slot };
    events.left();
  };

  const take = () => {
    const slot = turn++ % SWATCHES;
    const { panel, field } = where();
    launch([panel[0] + dropper.u * panel[2], panel[1] + dropper.v * field], slot);
  };

  const catchGreen = () => {
    if (green < 0.3 || caught > 0) return false;
    const { panel, field } = where();
    caught = 1;
    launch([panel[0] + sun.u * panel[2], panel[1] + (HORIZON - 0.03) * field], -1);
    return true;
  };

  const place = (bead: Bead) => {
    const [x, y] = goalOf(bead.slot);
    const t = Math.min(bead.time / bead.lasts, 1);
    if (bead.slot < 0) {
      // A throw over the gap: even across, up and over
      const over = Math.min(bead.from[1], y) - 130;
      const s = t * t * (3 - 2 * t) * 0.5 + t * 0.5;
      const lift = 4 * s * (1 - s) * (Math.min(bead.from[1], y) - over) * 0.8;
      return [
        bead.from[0] + (x - bead.from[0]) * s,
        bead.from[1] + (y - bead.from[1]) * s - lift,
      ] as const;
    }
    // Hangs for a moment, then falls
    const s = Math.max(t - 0.22, 0) / 0.78;
    const across = ramp(0.2, 1, t);
    return [
      bead.from[0] + (x - bead.from[0]) * across,
      bead.from[1] + (y - bead.from[1]) * s * s,
    ] as const;
  };

  const letGo = () => {
    if (base) Object.assign(air, base);
    base = undefined;
    quiet = 0;
  };

  const setStrip = (strip: 0 | 1 | 2, x: number) => {
    const { panel } = where();
    const track = panel[2] - TRACK.from - TRACK.to - 11;
    const t = Math.min(Math.max((x - panel[0] - TRACK.from - 5.5) / track, 0), 1);
    if (strip === 0) air.dust = MOST.dust * t * t;
    else if (strip === 1) air.ozone = MOST.ozone * t;
    else air.altitude = MOST.altitude * t * t;
  };

  /** What lies at a place in units. */
  const under = (x: number, y: number) => {
    const { panel, field } = where();
    const [u, v] = [(x - panel[0]) / panel[2], (y - panel[1]) / field];
    if (u < -0.03 || u > 1.03) return undefined;
    if (v >= -0.03 && v <= 1) return { kind: 'field', u, v } as const;
    const down = y - panel[1] - field;
    const strip = Math.round((down - ROWS.strips) / ROWS.apart);
    if (down > 80 && strip >= 0 && strip < STRIPS)
      return { kind: 'strip', strip: strip as 0 | 1 | 2 } as const;
    const slot = Math.floor(((x - panel[0] - PAD) / (panel[2] - PAD * 2)) * SWATCHES);
    if (down > ROWS.swatches - 6 && slot >= 0 && slot < SWATCHES)
      return { kind: 'swatch', slot } as const;
    return undefined;
  };

  const pointAt = (point: { u: number; v: number }) => {
    dropper.u = inside(point.u);
    dropper.v = inside(point.v);
  };

  return {
    sun,
    dropper,
    hand,
    pins,
    held,
    /** The angle of the sun's middle as its upper rim leaves the horizon, in radians. */
    get sets() {
      return riseOf(HORIZON + discOf(HORIZON) / where().field);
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
    /** Whether nobody touches the sheet and the hand plays. */
    get alone() {
      return alone;
    },
    /** Whether the full stop has its green, how far it is filled, and its ripple from 0 to 1. */
    get caught() {
      return filled > 0.5;
    },
    get filled() {
      return Math.max(filled, 0);
    },
    get ripple() {
      return ripple > 0 && ripple < 1 ? ripple : 0;
    },
    /** Each bead's middle, radius, way and stretch. */
    beadAt(i: number) {
      const bead = beads[i];
      if (!bead) return undefined;
      const [x, y] = place(bead);
      const [nextX, nextY] = place({ ...bead, time: bead.time + 0.012 });
      const [dx, dy] = [nextX - x, nextY - y];
      const fast = Math.hypot(dx, dy);
      const grown = ramp(0, 0.18, bead.time);
      const way = fast > 1e-3 ? ([dx / fast, dy / fast] as const) : ([0, 1] as const);
      return {
        x,
        y,
        r: (bead.slot < 0 ? 14 : 11) * grown,
        way,
        stretch: Math.min(fast / 11, 1.1),
        green: bead.slot < 0,
      };
    },

    leave() {
      quiet = Math.max(quiet, PATIENCE - 2);
    },
    move(x: number, y: number) {
      letGo();
      const point = under(x, y);
      if (point?.kind === 'field') pointAt(point);
    },
    drag(x: number, y: number, start: boolean) {
      letGo();
      const point = under(x, y);
      if (start) {
        holding =
          point?.kind === 'field' ? 'sun' : point?.kind === 'strip' ? point.strip : 'nothing';
      }
      if (holding === 'sun') {
        const { panel, field } = where();
        sun.toU = Math.min(Math.max((x - panel[0]) / panel[2], 0.03), 0.97);
        sun.toV = Math.min(Math.max((y - panel[1]) / field, 0.04), 0.97);
      } else if (holding !== 'nothing') setStrip(holding, x);
    },
    end() {
      if (holding === 'sun') catchGreen();
      holding = 'nothing';
    },
    press(x: number, y: number) {
      letGo();
      const point = under(x, y);
      if (point?.kind === 'field') {
        if (catchGreen()) return;
        pointAt(point);
        take();
      } else if (point?.kind === 'strip') setStrip(point.strip, x);
      else if (point?.kind === 'swatch') pins[point.slot]!.want = 0;
      else {
        const { stop } = where();
        if (Math.hypot(x - stop[0], y - stop[1]) < 30) caught = 0;
      }
    },

    update(dt: number) {
      quiet += dt;
      alone = quiet > PATIENCE && holding === 'nothing';
      const { panel, field } = where();
      const last = idle;
      if (alone) {
        base ??= { ...air };
        idle = (idle + dt) % LOOP;
        if (idle < last) {
          turn = 0;
          for (const pin of pins) pin.want = 0;
        }
        sun.toU = between(WAY, idle, 1);
        sun.toV = between(WAY, idle, 2);
        // Under the horizon on a short field too, where the sun is large
        if (idle > 3.2 && idle < 9)
          sun.toV = Math.max(sun.toV, HORIZON + discOf(HORIZON) / field + 0.012);
        air.dust = base.dust + (5.2 - base.dust) * between(DUSTY, idle, 1);
        if (last < TAP.time && idle >= TAP.time) {
          pointAt({ u: TAP.at[0], v: TAP.at[1] });
          take();
        }
        if (idle > 17.6 && idle < 18) caught = 0;
      } else idle = 0;

      // The sun follows its handle, but takes its time over the last rim
      const follow = 1 - Math.exp(-dt * 13);
      sun.u += (sun.toU - sun.u) * follow;
      let next = sun.v + (sun.toV - sun.v) * follow;
      const rim = rimOf(sun.v);
      if (next > sun.v && rim > 0 && rim < 1.1) {
        const pace = rim < SPLIT ? SPLIT / GREEN_LASTS : 2.4;
        next = Math.min(next, sun.v + (pace * dt * discOf(sun.v)) / field);
      }
      sun.v = next;
      const now = rimOf(sun.v);
      const setting = now < lastRim - 1e-6;
      lastRim = now;
      const flashing = setting && now > 0 && now < SPLIT && caught === 0;
      green += ((flashing ? 1 : 0) - green) * (1 - Math.exp(-dt * (flashing ? 16 : 9)));
      greenFor = flashing ? greenFor + dt : 0;
      clicked += dt;
      if (alone && greenFor > CATCH && catchGreen()) clicked = 0;
      const closer = setting && now > 0 && now < 1 && (caught === 0 || green > 0.05);
      loupe += ((closer ? 1 : 0) - loupe) * (1 - Math.exp(-dt * (closer ? 9 : 7)));

      for (const [i, bead] of beads.entries()) {
        if (!bead) continue;
        bead.time += dt;
        if (bead.time < bead.lasts) continue;
        beads[i] = undefined;
        if (bead.slot < 0) {
          filled = 0.45;
          speed = 9;
          ripple = 0.001;
        } else {
          const pin = pins[bead.slot]!;
          Object.assign(pin, { color: [...events.picked()], on: 1, want: 1, rang: 0 });
        }
        events.landed(bead.slot);
      }
      if (ripple > 0) ripple = Math.min(ripple + dt / 0.7, 1);
      const full = filled > 0 && caught > 0 ? 1 : 0;
      // A sprung drop: it lands too large and settles
      const steps = Math.max(1, Math.ceil(dt * 240));
      for (let i = 0; i < steps; i++) {
        speed += ((full - filled) * (full ? 260 : 60) - speed * (full ? 11 : 16)) * (dt / steps);
        filled += speed * (dt / steps);
      }
      if (full === 0 && filled < 0.004) [filled, speed, ripple] = [0, 0, 0];
      for (const pin of pins) {
        pin.rang += dt;
        if (pin.want === 0) pin.on *= Math.exp(-dt * 7);
      }
      for (const i of [0, 1, 2] as const)
        held[i] += ((holding === i ? 1 : 0) - held[i]!) * (1 - Math.exp(-dt * 16));

      // The hand holds the ring, lets go for the green and the bead, and comes back
      const atSun = [panel[0] + sun.u * panel[2], panel[1] + sun.v * field] as const;
      const atTap = [panel[0] + TAP.at[0] * panel[2], panel[1] + TAP.at[1] * field] as const;
      const gone = ramp(7.6, 8.8, idle) * ramp(11.3, 10, idle);
      hand.x = atSun[0] + (atTap[0] - atSun[0]) * gone;
      hand.y = atSun[1] + (atTap[1] - atSun[1]) * gone;
      const click = Math.max(ramp(0.22, 0, clicked), ramp(0.16, 0, Math.abs(idle - TAP.time)));
      hand.pressed = gone > 0 ? click : 1 - click;
      hand.shown += ((alone ? 1 : 0) - hand.shown) * (1 - Math.exp(-dt * 8));
    },
  };
}
