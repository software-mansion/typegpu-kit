import { PLANETS } from './planets.ts';

const TAU = Math.PI * 2;
/** Seconds before its paw lands that the cat stirs. */
const SWAT = 1.25;
/** Seconds without a touch before the cat takes over again. */
const PATIENCE = 5;
/** Seconds after a swat by which the cat is asleep again, and the first swat's wait. */
const ASLEEP_BY = 2.4;
const FIRST = 2.2;
/** Seconds the globe turns to another planet, and when the lamp is dark enough to change it. */
const TURNING = 0.95;
const DARK = 0.12;
/** The sun's lowest height in radians, and how much the dimmer adds. */
const LOW = -0.03;
const SPAN = 0.55;
/** The lamp's stutter after a change: seconds, and how bright it burns from then on. */
const STUTTER = [
  [0, 1.4],
  [0.05, 0.12],
  [0.16, 0.4],
  [0.22, 0.06],
  [0.34, 0.6],
  [0.4, 0.15],
  [0.46, 1.5],
] as const;
/** When it catches: the new sun is in view by then. */
const CAUGHT = 0.46;

type Point = readonly [number, number, number];
/** Where the paw rests, winds up, lands and follows through. */
const REST: Point = [-1.5, 0.15, 0.02];
const WIND: Point = [-1.14, 1.98, 0.32];
const LAND: Point = [-1.02, 1.72, 0.52];
const THROUGH: Point = [-0.62, 1.55, 1];
/** The head asleep, awake, and looking at whoever saw it: its place, turn and nod. */
const ASLEEP = [-1.72, 0.98, -0.18, 0.3, 0.3] as const;
const AWAKE = [-1.76, 1.3, -0.3, 0.75, 0.02] as const;
const SEEN = [-1.78, 1.3, -0.22, 0.24, -0.06] as const;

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
  let sun = mix(...PLANETS[0]!.show, 0.5);
  let goal = sun;
  let quiet = Infinity;
  /** Seconds from the paw's landing; it swats once as this passes 0. */
  let swat = -FIRST;
  let time = 0;
  let awake = 0;
  let poked = false;
  let paw = REST;
  let rock = 0;
  let rocking = 0;

  const change = (to: number, way: number) => {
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
    inner: 1,
    paw: REST,
    head: ASLEEP as readonly number[],
    eyes: [0, 0] as [number, number],
    /** How much it looks at you, from 0 to 1. */
    glance: 0,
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
      if (swat < 0 && !poked) swat = ASLEEP_BY;
    },
    choose(index: number) {
      if (index !== next) change(index, index > next ? 1 : -1);
    },
    step(way: number) {
      change(wrap(next + way), way);
    },
    /** Sends the paw, which turns the globe when it lands. */
    poke() {
      if (swat > 1.7 || swat < -SWAT) {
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
        const {
          show: [from, to],
          stay,
        } = PLANETS[planet]!;
        if (swat > stay - SWAT) swat = -SWAT;
        // The sun sinks from one swat to the next, and waits while the lamp changes
        if (next === planet) goal = mix(from, to, smooth((swat < 0 ? stay + swat : swat) / stay));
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
      if (!show && quiet > PATIENCE && !poked) swat = Math.max(swat, ASLEEP_BY);

      const was = changing;
      changing += dt;
      if (was < DARK && changing >= DARK && next !== planet) {
        planet = next;
        if (idle) sun = PLANETS[planet]!.show[0];
        on.planet(planet);
      }
      if (changing < TURNING) {
        spin = mix(spinFrom, spinTo, 1 - (1 - changing / TURNING) ** 4);
      } else {
        // A whole turn is no turn
        if (was < TURNING) spin = 0;
        spin = held ? pulled : spin * Math.exp(-dt * 9);
      }
      sun += (goal - sun) * (1 - Math.exp(-dt * 9));

      let power = 1;
      if (changing < 1) {
        for (const [at, level] of STUTTER) if (changing >= at) power = level;
        if (changing > CAUGHT) power = 1 + 0.5 * Math.exp(-(changing - CAUGHT) * 6);
      } else if (held && Math.abs(spin) > 0.25) {
        // A bulb half unscrewed
        const loose = Math.sin(spin * 23) + Math.sin(spin * 37 + 1);
        power = loose > 0.7 ? 0.25 : 1.1;
      }

      // It opens an eye before it reaches, then sees that you saw
      const up = smooth((swat + 1.15) / 0.5) * (1 - smooth((swat - 1.9) / 0.45));
      const glance = smooth((swat - 0.4) / 0.22) * (1 - smooth((swat - 1.95) / 0.35));
      // Somebody else at its lamp keeps it up
      const watching = quiet < 1.4 ? 0.85 : 0;
      awake += (Math.max(up, watching) - awake) * (1 - Math.exp(-dt * 14));
      state.planet = planet;
      state.spin = spin;
      state.sun = sun;
      state.power = power;
      // The world stays lit while it turns, so the change shows
      state.inner = Math.max(power, mix(1.3, 0.55, smooth((changing - 0.7) / 0.6)));
      paw = between(paw, pawAt(swat), 1 - Math.exp(-dt * 34));
      state.paw = paw;
      state.glance = glance;
      state.head = ASLEEP.map((value, i) => mix(value, mix(AWAKE[i]!, SEEN[i]!, glance), awake));
      const wide = smooth((swat + 1.35) / 0.25) * (1 - smooth((swat - 1.95) / 0.25));
      const seen = smooth((awake - 0.3) / 0.4);
      state.eyes = [
        Math.max(seen * (1 - smooth((swat - 1.85) / 0.25)), watching && seen),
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
