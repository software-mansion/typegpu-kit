// Small loose characters: foam and bubbles, crumbs that sink, and what a meal weighed

import { glyphOf } from './font.ts';
import type { Color, Letters } from './letters.ts';
import { linear } from './species.ts';
import { SAND } from './stage.ts';

interface Fleck {
  glyph: number;
  x: number;
  y: number;
  z: number;
  rise: number;
  /** How fast it falls back. */
  pull?: number;
  drift: number;
  size: number;
  age: number;
  life: number;
  color: Color;
  crumb: boolean;
}

const rgb = (hex: string): Color => {
  const { x, y, z } = linear(hex);
  return [x, y, z];
};
const FOAM = rgb('#d8fff6');
const CRUMB = rgb('#ffd98a');
const GAIN = rgb('#ffe873');
const SURF = Array.from('~~o^~*~°~', glyphOf).filter((glyph) => glyph > 0);
const DROPS = Array.from(".o'*", glyphOf);
/** Seconds the sum of a meal is shown after the last bite. */
const SHOWN = 2.1;
const BUBBLES = Array.from('.oO0', glyphOf);
const CRUMBS = Array.from(";*,':+", glyphOf);
const MOST = 220;

export type Flecks = ReturnType<typeof createFlecks>;

export function createFlecks() {
  const flecks: Fleck[] = [];
  const sum = { amount: 0, age: 9, x: 0, y: 0 };
  let made = 0;
  const next = () => (++made * 0.61803) % 1;
  const add = (fleck: Omit<Fleck, 'age'>) => {
    if (flecks.length < MOST) flecks.push({ ...fleck, age: 0 });
  };

  return {
    flecks,
    clear() {
      flecks.length = 0;
      sum.age = 9;
    },
    bubble(x: number, y: number, z: number, big = next()) {
      add({
        glyph: BUBBLES[Math.min(3, Math.floor(big * 4))]!,
        x: x + (next() - 0.5) * 0.05,
        y,
        z,
        rise: 0.22 + big * 0.3,
        drift: next() * 6.28,
        size: 0.05 + big * 0.05,
        life: 7,
        color: FOAM,
        crumb: false,
      });
    },
    crumb(x: number, y: number, z: number) {
      add({
        glyph: CRUMBS[Math.floor(next() * CRUMBS.length)]!,
        x: x + (next() - 0.5) * 0.12,
        y: y + (next() - 0.5) * 0.08,
        z: z + (next() - 0.5) * 0.2,
        rise: -0.13 - next() * 0.1,
        drift: next() * 6.28,
        size: 0.085,
        life: 9,
        color: CRUMB,
        crumb: true,
      });
    },
    /** Drops thrown up from the surface. */
    splash(x: number, y: number) {
      add({
        glyph: DROPS[Math.floor(next() * DROPS.length)]!,
        x,
        y,
        z: 0,
        rise: 0.5 + next() * 0.8,
        pull: 3.4,
        drift: next() * 6.28,
        size: 0.06 + next() * 0.04,
        life: 0.7,
        color: FOAM,
        crumb: false,
      });
    },
    /** Adds megabytes to the sum shown over the hunter. */
    gain(amount: number) {
      sum.amount = sum.age > SHOWN ? amount : sum.amount + amount;
      sum.age = 0;
    },
    /** How lately the hunter has swallowed something, from 1 down to 0. */
    get fresh() {
      return Math.max(0, 1 - sum.age / SHOWN);
    },
    /** Foam along the surface while it stands on the glass between `-aspect` and `aspect`. */
    foam(letters: Letters, aspect: number, surface: (x: number) => number, time: number) {
      const count = Math.ceil(aspect * 34);
      for (let i = 0; i < count; i++) {
        const own = (i * 0.61803) % 1;
        const x = -aspect + ((i + 0.5) * 2 * aspect) / count;
        const beat = Math.sin(time * (5 + own * 4) + i * 1.9);
        letters.add({
          glyph: SURF[Math.floor((i * 0.37 + time * 3 + own) % SURF.length)]!,
          x: x + beat * 0.012,
          y: surface(x) - 0.012 - own * own * 0.09,
          z: 0,
          size: 0.075 + own * 0.045,
          color: FOAM,
          alpha: 0.95 - own * 0.5,
          turn: beat * 0.3,
          weight: 1.2,
          haze: 0,
        });
      }
    },
    /** Eats the crumbs near a mouth, and returns how many. */
    eat(x: number, y: number, reach: number) {
      let eaten = 0;
      for (const fleck of flecks) {
        if (fleck.crumb && Math.hypot(fleck.x - x, fleck.y - y) < reach) {
          fleck.age = fleck.life;
          eaten++;
        }
      }
      return eaten;
    },
    /**
     * Moves everything on and adds its letters. `over` is where the sum of a meal is shown, and
     * `level` the height of the water, past which only drops go.
     */
    update(
      dt: number,
      letters: Letters,
      over: { x: number; y: number; scale: number },
      level: number,
    ) {
      sum.age += dt;
      if (sum.age < SHOWN) {
        const pop = over.scale * (1 + 0.5 * Math.exp(-sum.age * 9));
        const text = `+${sum.amount}M`;
        Array.from(text, (character, i) =>
          letters.add({
            glyph: glyphOf(character),
            x: over.x + (i - (text.length - 1) / 2) * 0.115 * pop,
            y: over.y + Math.max(0, sum.age - 1) * 0.1,
            z: 0.001,
            size: 0.23 * pop,
            color: GAIN,
            alpha: Math.min(1, (SHOWN - sum.age) * 3),
            weight: 1.45,
            haze: 0,
          }),
        );
      }
      for (let i = flecks.length - 1; i >= 0; i--) {
        const fleck = flecks[i]!;
        fleck.age += dt;
        const still = fleck.crumb && fleck.y < SAND + 0.03;
        fleck.rise -= (fleck.pull ?? 0) * dt;
        if (!still) fleck.y += fleck.rise * dt;
        if (fleck.age > fleck.life || fleck.y > (fleck.pull ? 1.6 : level + 0.05)) {
          flecks.splice(i, 1);
          continue;
        }
        const wobble = Math.sin(fleck.age * 3.1 + fleck.drift) * 0.018;
        const fade = Math.min(1, fleck.age * 6) * Math.min(1, (fleck.life - fleck.age) * 2);
        letters.add({
          glyph: fleck.glyph,
          x: fleck.x + wobble,
          y: fleck.y,
          z: fleck.z,
          size: fleck.size,
          color: fleck.color,
          alpha: fade,
          turn: fleck.crumb ? fleck.age * 1.3 + fleck.drift : 0,
          haze: 0.8,
        });
      }
    },
  };
}
