import { describe, expect, it } from 'vitest';
import { createSounds } from '../src/window-seat/audio.ts';
import { createFlight } from '../src/window-seat/flight.ts';
import { createShades } from '../src/window-seat/shades.ts';
import { PITCH, PLAQUE } from '../src/window-seat/shape.ts';
import { createTouch } from '../src/window-seat/touch.ts';
import { AURORA, DUSK, SUNSET } from '../src/window-seat/views.ts';

/** Where the point at `x` and `y` on the wall is in the picture. */
const at = (x: number, y: number) => [(x + 2) / 4, (1 - y) / 2] as const;

/** The cabin's hands, looked at straight on: the view is 4 m wide and 2 m high. */
const cabin = () => {
  const sounds = createSounds();
  const shades = createShades(() => {});
  const flight = createFlight(shades, sounds, () => {});
  const camera = {
    rayAt(x: number, y: number, ray: { origin: Float32Array; direction: Float32Array }) {
      ray.origin.set([x * 4 - 2, 1 - y * 2, 1]);
      ray.direction.set([0, 0, -1]);
      return ray;
    },
  };
  const { pointing, update } = createTouch({ camera, shades, flight, sounds, aspect: () => 2 });
  const pass = (seconds: number) => {
    for (let t = 0; t < seconds; t += 1 / 60) {
      update(1 / 60);
      shades.update(1 / 60);
      flight.update(1 / 60, { width: 1600, height: 800 });
    }
  };
  return { pointing, shades, flight, pass };
};

describe('a tap on a window', () => {
  // The docs' host presses within the stroke, another may press after it
  it.each(['press, end', 'end, press'])('moves its shade when the host sends %s', (order) => {
    const { pointing, shades, flight, pass } = cabin();
    const spot = at(flight.windowX(AURORA), 0);
    for (const open of [true, false]) {
      pointing.drag!(...spot, true);
      pass(0.05);
      if (order === 'press, end') pointing.press!(...spot);
      pointing.end!();
      if (order === 'end, press') pointing.press!(...spot);
      pass(1);
      expect(shades.openness(AURORA)).toBeCloseTo(open ? 1 : 0);
    }
  });
});

describe('a stroke on a shade', () => {
  it('throws it open though it starts and ends between two frames', () => {
    const { pointing, shades, flight, pass } = cabin();
    const x = flight.windowX(AURORA);
    pointing.drag!(...at(x, -0.25), true);
    pointing.drag!(...at(x, -0.1), false);
    pointing.end!();
    pass(1);
    expect(shades.openness(AURORA)).toBeCloseTo(1);
  });
});

describe('the show', () => {
  it('starts over with the guest far out, though a touch broke off the last one', () => {
    const { pointing, flight, pass } = cabin();
    pass(6.9);
    expect(flight.stage).toBe(2);
    pointing.press!(...at(0, -0.9));
    pass(9 + 1.9);
    expect(flight.handled).toBe(false);
    expect(flight.stage).toBe(0);
  });
});

describe('the guest', () => {
  it('comes one seat nearer each time its shade shuts, bounce and all', () => {
    const { pointing, shades, flight, pass } = cabin();
    pointing.press!(...at(0, -0.9));
    for (const stage of [1, 2]) {
      shades.set(DUSK, true);
      pass(1);
      shades.set(DUSK, false);
      pass(1);
      expect(flight.stage).toBe(stage);
    }
  });
});

describe('a sale', () => {
  it('takes a tap on a plaque, not on the wall beside it', () => {
    const { pointing, flight } = cabin();
    pointing.press!(...at(flight.plaqueX(AURORA) + PITCH / 2, PLAQUE.y));
    expect(flight.sold).toBe(-1);
    pointing.press!(...at(flight.plaqueX(AURORA), PLAQUE.y));
    expect(flight.sold).toBe(AURORA);
  });

  it('leaves the plaque over its seat and slides the window a seat away', () => {
    const { pointing, flight, pass } = cabin();
    const seat = flight.plaqueX(AURORA);
    pointing.press!(...at(seat, PLAQUE.y));
    pass(2.5);
    expect(flight.plaqueX(AURORA)).toBe(seat);
    expect(flight.windowX(AURORA)).toBeCloseTo(seat - PITCH, 2);
  });

  it('bills the sunset only while it shows', () => {
    const { pointing, shades, flight, pass } = cabin();
    pointing.press!(...at(0, -0.9));
    pass(2);
    const price = flight.price(SUNSET);
    pass(2);
    expect(flight.price(SUNSET)).toBe(price);
    shades.set(SUNSET, true);
    pass(2);
    expect(flight.price(SUNSET)).toBeGreaterThan(price);
  });
});
