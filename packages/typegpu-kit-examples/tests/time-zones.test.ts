// The sun over the scheduler's cities against almanac times, and the joke its calendar rests on

import { d } from 'typegpu';
import { describe, expect, it } from 'vitest';
import { bestOf, CAST, doing, joins, localHour } from '../src/time-zones/cast.ts';
import { seasonOf, sunOver } from '../src/time-zones/sun.ts';

const JUNE = 170;
const over = (city: string, hour: number, day = JUNE) => {
  const { declination, ahead } = seasonOf(day);
  const [north, east] = CAST.find((who) => who.city === city)!.place;
  return sunOver(d.vec2f(north, east), hour, d.vec2f(declination, ahead));
};

describe('time-zones', () => {
  it('sets and raises the sun when almanacs say, within half a degree', () => {
    // On 19 June 2026: Lisbon 21:04 WEST, New York 05:24 EDT, Tokyo 19:00 JST
    for (const [city, hour] of [
      ['Lisbon', 20 + 4 / 60],
      ['New York', 9 + 24 / 60],
      ['Tokyo', 10],
    ] as const) {
      // Its upper edge on the horizon puts its middle a quarter of a degree under
      expect(Math.abs(over(city, hour).x + 0.27)).toBeLessThan(0.5);
    }
  });

  it('keeps the sun up at midnight on Svalbard in June and down at noon in December', () => {
    expect(over('Svalbard', 23).x).toBeGreaterThan(11);
    expect(over('Svalbard', 11, 355).x).toBeLessThan(-10);
  });

  it('finds no hour of any day that works for everyone, and one in June that misses one', () => {
    for (let day = 1; day <= 365; day += 7) {
      for (let hour = 0; hour < 24; hour += 0.25) {
        const free = CAST.filter((who) => joins(doing(who, localHour(who, hour, day))[1]));
        expect(free.length).toBeLessThanOrEqual(bestOf(day).count);
      }
      expect(bestOf(day).count).toBeLessThan(CAST.length);
    }
    const { hour, count, missing } = bestOf(JUNE);
    expect(count).toBe(CAST.length - 1);
    expect(joins(doing(CAST[missing]!, localHour(CAST[missing]!, hour, JUNE))[1])).toBe(false);
  });
});
