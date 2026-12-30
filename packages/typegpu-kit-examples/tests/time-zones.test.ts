// The sun over the scheduler's cities against almanac times, its calendar, and its loop under a hand

import { d } from 'typegpu';
import { describe, expect, it } from 'vitest';
import { bestOf, CAST, doing, joins, localHour } from '../src/time-zones/cast.ts';
import { createShow } from '../src/time-zones/show.ts';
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
      const most = bestOf(day).count;
      for (let hour = 0; hour < 24; hour += 0.25) {
        const free = CAST.filter((who) => joins(doing(who, localHour(who, hour, day))[1]));
        expect(free.length).toBeLessThanOrEqual(most);
      }
      expect(most).toBeLessThan(CAST.length);
    }
    const { hour, count, missing } = bestOf(JUNE);
    expect(count).toBe(CAST.length - 1);
    expect(joins(doing(CAST[missing]!, localHour(CAST[missing]!, hour, JUNE))[1])).toBe(false);
  });

  it('mails the one who is missing last, in the idle loop', () => {
    const missing = 3;
    const show = createShow(
      CAST.length,
      { hour: 12, missing },
      CAST.map(() => 18),
    );
    const landed: number[] = [];
    for (let t = 0; t < 11.5; t += 1 / 60) {
      show.update(1 / 60, 1);
      CAST.forEach((_, i) => {
        if (show.mailed(i) && !landed.includes(i)) landed.push(i);
      });
    }
    expect(landed).toHaveLength(CAST.length);
    expect(landed.at(-1)).toBe(missing);
  });

  it('leaves the playhead where a hand takes it, also after midnight', () => {
    const show = createShow(
      CAST.length,
      { hour: 12, missing: 0 },
      CAST.map(() => 18),
    );
    for (let t = 0; t < 3.6; t += 1 / 60) show.update(1 / 60, 1);
    const { hour } = show;
    expect(hour).toBeLessThan(12);
    show.hold();
    show.seek(hour);
    show.update(1 / 60, 1);
    expect(show.hour).toBeCloseTo(hour, 5);
  });

  it('keeps a letter sent by hand out for seconds, also when the press ends a drag', () => {
    const show = createShow(
      CAST.length,
      { hour: 12, missing: 0 },
      CAST.map(() => 18),
    );
    show.hold();
    show.send();
    show.release();
    let out = 0;
    for (let t = 0; t < 7; t += 1 / 60) {
      show.update(1 / 60, 1);
      if (CAST.every((_, i) => show.mailed(i))) out += 1 / 60;
    }
    expect(out).toBeGreaterThan(3);
  });

  it('answers a tap that calls the letters back, louder each time, and calls no meeting', () => {
    const show = createShow(
      CAST.length,
      { hour: 12, missing: 0 },
      CAST.map(() => 18),
    );
    const run = (seconds: number) => {
      for (let t = 0; t < seconds; t += 1 / 60) show.update(1 / 60, 1);
    };
    run(9);
    expect(show.mailed(4)).toBe(true);
    show.poke(4);
    run(1.2);
    expect(show).toMatchObject({ asked: 4, asking: true, again: false, times: 1 });
    show.poke(4);
    expect(show.times).toBe(2);
    show.poke(5);
    expect(show.times).toBe(1);
  });
});
