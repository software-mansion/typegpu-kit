// Small loose characters: bubbles that rise, crumbs that sink, and what a meal weighed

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
const BUBBLES = Array.from('.oO0', glyphOf);
const CRUMBS = Array.from(";*,':+", glyphOf);
const MOST = 220;

export type Flecks = ReturnType<typeof createFlecks>;

export function createFlecks() {
  const flecks: Fleck[] = [];
  let made = 0;
  const next = () => (++made * 0.61803) % 1;
  const add = (fleck: Omit<Fleck, 'age'>) => {
    if (flecks.length < MOST) flecks.push({ ...fleck, age: 0 });
  };

  return {
    flecks,
    clear() {
      flecks.length = 0;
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
    /** Writes `text` large in the water, rising from a point. */
    announce(text: string, x: number, y: number, z: number) {
      Array.from(text, (character, i) =>
        add({
          glyph: glyphOf(character),
          x: x + (i - (text.length - 1) / 2) * 0.11,
          y,
          z,
          rise: 0.17,
          drift: -1,
          size: 0.21,
          life: 2.4,
          color: GAIN,
          crumb: false,
        }),
      );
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
    update(dt: number, letters: Letters, wake: number) {
      for (let i = flecks.length - 1; i >= 0; i--) {
        const fleck = flecks[i]!;
        fleck.age += dt;
        const still = fleck.crumb && fleck.y < SAND + 0.03;
        if (!still) fleck.y += fleck.rise * dt;
        if (fleck.age > fleck.life || fleck.y > 1.6) {
          flecks.splice(i, 1);
          continue;
        }
        const wobble = fleck.drift < 0 ? 0 : Math.sin(fleck.age * 3.1 + fleck.drift) * 0.018;
        const fade = Math.min(1, fleck.age * 6) * Math.min(1, (fleck.life - fleck.age) * 2);
        letters.add({
          glyph: fleck.glyph,
          x: fleck.x + wobble,
          y: fleck.y,
          z: fleck.z,
          size: fleck.size,
          color: fleck.color,
          alpha: fade * wake,
          turn: fleck.crumb ? fleck.age * 1.3 + fleck.drift : 0,
          weight: fleck.drift < 0 ? 1.35 : 1,
          haze: fleck.drift < 0 ? 0 : 0.8,
        });
      }
    },
  };
}
