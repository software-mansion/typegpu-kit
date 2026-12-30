// The last picture

import { cycle, FLOOR, smooth, stage, type Draw } from './room.ts';

const TAU = Math.PI * 2;
const { sin, cos, max, abs } = Math;

/** A runner on the way to the tape. */
export const run: Draw = (pen, { time, pull, done }) => {
  const skin = { tone: 0.95 };
  const kit = { tone: 0.3 };
  const shoe = { tone: 1 };
  stage(pen, 0.97);
  const pace = time * 1.55;
  const won = smooth(done / 0.2);

  // Hills and trees slide by
  pen.apart(() => {
    pen.move(-0.35, FLOOR - 0.05, -0.55).draw('ball', 0.45, 0.26, 0.08, { tone: 0.75 });
    pen.move(0.75, 0, -0.02).draw('ball', 0.5, 0.34, 0.08, { tone: 0.6 });
  });
  for (let k = 0; k < 5; k++) {
    const x = 1.1 - cycle(pace, 0.11, k / 5) * 2.2;
    const near = k % 2;
    pen.apart(() => {
      pen.move(x, FLOOR, -0.48 + near * 0.08).limb(0, 0.16, 0, 0.012, 0.01, { tone: 0.2 });
      pen.move(0, 0.06, 0).draw('ball', 0.085, 0.12, 0.075, { tone: 0.45 });
    });
  }
  for (let k = 0; k < 9; k++) {
    const x = 1 - cycle(pace, 0.32, k / 9) * 2;
    pen.apart(() =>
      pen
        .move(x, FLOOR + 0.004, -0.02)
        .draw('block', 0.055, 0.003, 0.011, { tone: 0, look: 'flat' }),
    );
  }

  // The runner, turned a little toward the eye, so the leading foot leaves the paper
  const step = pace * TAU * 0.92;
  pen.apart(() => {
    const bounce = abs(sin(step)) * 0.035;
    pen
      .move(-0.03, FLOOR + 0.24 + bounce, -0.12)
      .yaw(-0.55)
      .roll(pull * sin(time * 17) * 0.16)
      .scale(0.98);
    // x runs ahead
    pen.apart(() => pen.draw('ball', 0.062, 0.05, 0.072, kit));
    pen.apart(() => {
      pen.limb(0.045, 0.13, 0, 0.062, 0.075, { tone: 0.62 });
      for (const side of [-1, 1]) {
        pen.apart(() => {
          // Arms swing, and go up at the tape
          const swing = sin(step + (side > 0 ? Math.PI : 0)) * 0.95 * (1 - won) + won * 2.75;
          pen.move(0, 0.03, side * 0.078);
          pen.limb(sin(swing) * 0.1, -cos(swing) * 0.1, side * 0.015, 0.027, 0.024, skin);
          const bend = swing + 1.55 - won * 1.35;
          pen.limb(sin(bend) * 0.095, -cos(bend) * 0.095, -side * 0.01, 0.024, 0.021, skin);
          pen.ball(0.03, skin);
        });
      }
      // Head, headband and a flying tuft
      pen.move(0.035, 0.155, 0).draw('ball', 0.088, 0.095, 0.085, skin);
      pen.apart(() => pen.move(0, 0.03, 0).draw('can', 0.0905, 0.026, 0.088, kit));
      for (let k = 0; k < 4; k++) {
        pen.apart(() => {
          pen.move(-0.075 - k * 0.022, 0.042 + sin(step * 2 - k) * 0.012 * k, 0);
          pen.ball(0.02 - k * 0.002, kit);
        });
      }
      pen.move(0.078, 0.004, 0);
      for (const side of [-1, 1]) {
        pen.apart(() =>
          pen.move(0, 0, side * 0.034).draw('ball', 0.011, 0.018, 0.011, { tone: 0, look: 'flat' }),
        );
      }
    });
    for (const side of [-1, 1]) {
      const at = step + (side > 0 ? 0 : Math.PI);
      const thigh = sin(at) * 0.92 + 0.22;
      const knee = thigh - 0.3 - max(0, cos(at + 0.5)) * 1.55;
      pen.apart(() => {
        pen.move(0, -0.02, side * 0.04);
        pen.limb(sin(thigh) * 0.125, -cos(thigh) * 0.125, 0, 0.05, 0.036, kit);
        pen.limb(sin(knee) * 0.13, -cos(knee) * 0.13, 0, 0.032, 0.025, skin);
        pen.roll(knee * 0.75 + 0.12);
        pen.apart(() => pen.move(0.034, -0.026, 0).draw('pillow', 0.075, 0.03, 0.038, shoe));
        pen.move(0.036, -0.054, 0).draw('pillow', 0.085, 0.014, 0.042, kit);
      });
    }
  });
  // Puffs of dust where the feet push off
  for (let k = 0; k < 4; k++) {
    const t = cycle(step / Math.PI, 1, k / 4);
    pen.apart(() => {
      pen.move(-0.1 - t * 0.35, FLOOR + 0.02 + t * 0.05, -0.12);
      pen.ball(0.028 * (1 - t) * smooth(t * 6), { tone: 1 });
    });
  }
  // The tape, broken at the chest and trailing to both sides
  if (done === 0) return;
  for (const side of [-1, 1]) {
    pen.apart(() => {
      pen.move(0.02, FLOOR + 0.38, 0.06).yaw(side > 0 ? 0 : Math.PI);
      for (let k = 0; k < 9; k++) {
        const wave = sin(time * 13 - k * 0.9) * 0.02 * k ** 0.5;
        pen.move(0.05, wave - done * 0.004 * k, 0);
        pen.apart(() => {
          pen.roll(wave * 6);
          pen.draw('block', 0.028, 0.02, 0.004, { tone: k % 2 ? 1 : 0.1, look: 'light' });
        });
      }
    });
  }
};
