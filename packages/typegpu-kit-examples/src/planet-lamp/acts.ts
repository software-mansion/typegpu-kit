import { PLANETS } from './planets.ts';

const TAU = Math.PI * 2;
/** Seconds the cat leaves each planet on, and when in them its paw lands. */
const CYCLE = 4.6;
const SWAT = 1.25;
/** Seconds without a touch before the cat takes over again. */
const PATIENCE = 5;
/** Seconds the globe turns to another planet, and when the lamp is dark enough to change it. */
const TURNING = 1.15;
const DARK = 0.12;
/** The sun's lowest height in radians, and how much the dimmer adds. */
const LOW = -0.045;
const SPAN = 0.57;
/** The lamp's stutter after a change: seconds, and how bright it burns from then on. */
const STUTTER = [
  [0, 1.5],
  [0.05, 0.12],
  [0.16, 0.85],
  [0.21, 0.06],
  [0.31, 1.15],
  [0.36, 0.3],
  [0.42, 1.3],
] as const;

type Point = readonly [number, number, number];
/** Where the paw rests, winds up, lands and follows through. */
const REST: Point = [-1.5, 0.15, 0.02];
const WIND: Point = [-1.12, 2.12, 0.3];
const LAND: Point = [-1.02, 1.72, 0.52];
const THROUGH: Point = [-0.62, 1.55, 1];
/** The head asleep and awake: its place, turn and nod. */
const ASLEEP = [-1.72, 0.98, -0.18, 0.3, 0.3] as const;
const AWAKE = [-1.76, 1.3, -0.3, 0.75, 0.02] as const;

const smooth = (t: number) => {
  const s = Math.min(Math.max(t, 0), 1);
  return s * s * (3 - 2 * s);
};
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const between = (a: Point, b: Point, t: number): Point => [
  mix(a[0], b[0], t),
  mix(a[1], b[1], t),
  mix(a[2], b[2], t),
];

const wrap = (index: number) => (index + PLANETS.length) % PLANETS.length;

/** The paw `s` seconds from landing. */
const pawAt = (s: number): Point => {
  if (s < -0.32) {
    // Up between its face and the globe
    const t = smooth((s + 0.95) / 0.6);
    const [x, y, z] = between(REST, WIND, t);
    return [x + Math.sin(t * Math.PI) * 0.22, y, z + Math.sin(t * Math.PI) * 0.1];
  }
  if (s < 0) return between(WIND, LAND, ((s + 0.32) / 0.32) ** 3);
  if (s < 0.16) return between(LAND, THROUGH, 1 - (1 - s / 0.16) ** 2);
  return between(THROUGH, REST, smooth((s - 0.3) / 0.75));
};

/** The lamp, the cat and the show: plain numbers, no GPU. */
export function createActs(on: { planet(index: number): void; click(): void }) {
  let planet = 0;
  let next = 0;
  let changing = Infinity;
  let spin = 0;
  let spinFrom = 0;
  let spinTo = 0;
  let held = false;
  let pulled = 0;
  let sun = PLANETS[0]!.show[0];
  let goal = sun;
  let quiet = Infinity;
  let clock = 0;
  /** Seconds from the paw's landing; it swats once as this passes 0. */
  let swat = -SWAT;
  let time = 0;
  let awake = 0;
  let poked = false;
  let paw = REST;
  let rock = 0;
  let rocking = 0;

  const change = (to: number, way: number) => {
    if (to === planet && changing > TURNING) return;
    next = to;
    changing = 0;
    spinFrom = spin;
    spinTo = way * TAU;
    on.click();
  };

  const state = {
    planet: 0,
    spin: 0,
    sun,
    power: 1,
    paw: REST,
    head: ASLEEP as readonly number[],
    eyes: [0, 0] as [number, number],
    tail: 0,
    ear: 0,
    rock: 0,
    hop: 0,
    time: 0,
  };

  return {
    state,
    get idle() {
      return quiet > PATIENCE;
    },
    /** Any touch stops the show. */
    touch() {
      quiet = 0;
      // A paw on its way up thinks better of it
      if (swat < 0 && !poked) swat = 2;
    },
    choose(index: number) {
      if (index !== planet) change(index, index > planet ? 1 : -1);
    },
    step(way: number) {
      change(wrap(planet + way), way);
    },
    /** Sends the paw, which turns the globe when it lands. */
    poke() {
      if (swat > 1 || swat < -SWAT) {
        swat = -0.6;
        poked = true;
      }
    },
    /** The dimmer: 0 is just after sunset, 1 the height of the afternoon. */
    dim(level: number) {
      goal = LOW + Math.min(Math.max(level, 0), 1) * SPAN;
    },
    get level() {
      return (sun - LOW) / SPAN;
    },
    /** Turns the world under a finger, by `turn` radians. */
    pull(turn: number) {
      held = true;
      pulled = turn;
    },
    /** Lets go: past a third of a turn it runs on to the next planet. */
    release() {
      if (!held) return;
      held = false;
      if (Math.abs(pulled) > 0.6) change(wrap(planet + (pulled > 0 ? 1 : -1)), Math.sign(pulled));
      pulled = 0;
    },
    update(dt: number, show: boolean) {
      time += dt;
      quiet += dt;
      const idle = show && quiet > PATIENCE;
      if (idle) {
        clock += dt;
        if (swat > CYCLE - SWAT) swat = -SWAT;
        const [from, to] = PLANETS[planet]!.show;
        // The sun sinks from one swat to the next
        const gone = swat < 0 ? CYCLE - SWAT + swat + SWAT : swat;
        goal =
          clock < CYCLE && planet === 0
            ? mix(from, to, swat < 0 ? 0.3 : 0)
            : mix(from, to, smooth(gone / CYCLE));
      }
      const last = swat;
      swat += dt;
      if (last < 0 && swat >= 0) {
        change(wrap(planet + 1), 1);
        poked = false;
        rocking += 0.85;
      }
      rocking += (-rock * 210 - rocking * 5) * dt;
      rock += rocking * dt;
      if (!show && quiet > PATIENCE && !poked) swat = Math.max(swat, 2);

      const was = changing;
      changing += dt;
      if (was < DARK && changing >= DARK && next !== planet) {
        planet = next;
        if (idle) sun = PLANETS[planet]!.show[0];
        on.planet(planet);
      }
      if (changing < TURNING) {
        spin = mix(spinFrom, spinTo, 1 - (1 - changing / TURNING) ** 3);
      } else {
        spin = held ? pulled : spin * Math.exp(-dt * 9);
        if (Math.abs(spin) > Math.PI * 1.5) spin = 0;
      }
      sun += (goal - sun) * (1 - Math.exp(-dt * 9));

      let power = 1;
      if (changing < 1) {
        for (const [at, level] of STUTTER) if (changing >= at) power = level;
        if (changing > 0.42) power = 1 + 0.3 * Math.exp(-(changing - 0.42) * 7);
      } else if (Math.abs(spin) > 0.25) {
        // A bulb half unscrewed
        const loose = Math.sin(spin * 23) + Math.sin(spin * 37 + 1);
        power = loose > 0.7 ? 0.25 : 1.1;
      }

      // It opens an eye before it reaches, and looks innocent after
      const up = smooth((swat + 1.15) / 0.5) * (1 - smooth((swat - 0.75) / 0.6));
      // Somebody else at its lamp keeps it up
      const watching = quiet < 1.4 ? 0.85 : 0;
      awake += (Math.max(up, watching) - awake) * (1 - Math.exp(-dt * 14));
      state.planet = planet;
      state.spin = spin;
      state.sun = sun;
      state.power = power;
      paw = between(paw, pawAt(swat), 1 - Math.exp(-dt * 34));
      state.paw = paw;
      state.head = ASLEEP.map((value, i) => mix(value, AWAKE[i]!, awake));
      const wide = smooth((swat + 1.35) / 0.25) * (1 - smooth((swat - 1.5) / 0.3));
      const seen = smooth((awake - 0.3) / 0.4);
      state.eyes = [
        Math.max(seen * (1 - smooth((swat - 0.6) / 0.3)), watching && seen),
        Math.max(wide, watching && seen),
      ];
      state.tail = Math.max(0, Math.sin(time * 1.9)) ** 6 * 0.5;
      state.ear = Math.max(0, Math.sin(time * 2.7 + 1)) ** 24;
      state.rock = rock;
      // The lander leaves the ground with the blow, and bounces once
      const flight = changing / 0.62;
      const second = (changing - 0.62) / 0.3;
      state.hop =
        flight < 1 ? flight * (1 - flight) * 1.1 : second < 1 ? second * (1 - second) * 0.24 : 0;
      state.time = time;
    },
  };
}

export type Acts = ReturnType<typeof createActs>;
