// The first picture

import { BACK, cycle, FLOOR, smooth, stage, type Draw } from './room.ts';

const { sin, cos, max, min, abs } = Math;

/** A cat that leans out of its picture to be fed. */
export const cat: Draw = (pen, { time, look, pull, done, sway }) => {
  const fur = { tone: 0.42 };
  const white = { tone: 1.05 };
  const pad = { tone: 0.2 };
  const black = { tone: 0, look: 'flat' } as const;
  stage(pen, 0.9);

  // A window behind, and the bowl it wants filled
  pen.apart(() => {
    pen.move(0.36, 0.2, -BACK + 0.03).draw('block', 0.18, 0.21, 0.02, { tone: 0.7 });
    pen.move(0, 0, 0.012).draw('block', 0.135, 0.165, 0.02, { tone: 0.22, look: 'flat' });
    pen.move(0, 0, 0.012).draw('block', 0.012, 0.165, 0.02, { tone: 0.95 });
    pen.draw('block', 0.135, 0.012, 0.02, { tone: 0.95 });
  });

  const breath = sin(time * 2.4) * 0.006;
  // It leans out of the frame to see who is there
  const out = smooth((time - 0.35) / 0.7);
  // The tear startles it, then its bowl fills
  const tense = max(pull, done > 0 ? 1 - done * 3 : 0);
  const fed = smooth((done - 0.95) / 0.2);
  const glad = smooth((done - 0.2) / 0.22);
  const down = glad * (1 - fed);
  const lean =
    0.02 + out * (0.2 - tense * 0.16) + sin(time * 1.3) * 0.03 * out * (1 - tense) - 0.2 * fed;

  // Tail, a chain that swishes
  pen.apart(() => {
    pen.move(0.15, FLOOR + 0.07, -0.36);
    for (let k = 0; k < 11; k++) {
      const swish = sin(time * 2.6 - k * 0.42) * 0.028 * (k / 5) + sway * 0.006 * k;
      const r = (0.047 - k * 0.0014) * (1 + tense * 0.35);
      pen.limb(
        0.024 - k * 0.002 + swish * 0.6,
        0.012 + k * 0.0052,
        swish * 0.4,
        r,
        r,
        k > 8 ? white : fur,
      );
    }
  });

  // Body and chest
  pen.apart(() => {
    pen.move(0, FLOOR + 0.17, -0.27).draw('ball', 0.2, 0.2 + breath, 0.18, fur);
    pen.move(0, 0.02, 0.12).draw('ball', 0.115, 0.14, 0.08, white);
  });

  // Paws: one holds the frame, the other bats at whoever is looking
  const bat = max(0, sin(time * 2.5 - 2.4)) ** 2 * (done > 0 ? 0 : 1 - tense);
  // At its farthest it lands on the glass and flattens there
  const hit = smooth((bat - 0.86) / 0.14);
  for (const side of [-1, 1]) {
    pen.apart(() => {
      const up = side > 0 ? bat : 0;
      const paw = [
        // Between the words of the title, then back in the room
        (side < 0 ? -0.118 : 0.179 + up * 0.02) + side * tense * 0.03,
        -0.385 + up * 0.26 + up * sin(time * 15) * 0.03 * (1 - hit) + glad * 0.055,
        0.075 + up * (0.38 + 0.08 * hit) - glad * 0.15,
      ] as const;
      pen.move(side * 0.1, FLOOR + 0.17, -0.13);
      pen.limb(paw[0] - side * 0.1, paw[1] - FLOOR - 0.17, paw[2] + 0.1, 0.055, 0.045, fur);
      pen
        .scale(1 + up * 0.3)
        .move(0, 0, 0.03)
        .draw('ball', 0.064 + up * hit * 0.008, 0.05 + up * hit * 0.012, 0.066 - up * hit * 0.012, {
          tone: 0.85,
        });
      for (const toe of [-1, 0, 1]) {
        pen.apart(() => {
          pen.move(toe * 0.034, 0.012 - abs(toe) * 0.008, 0.056);
          pen.draw('ball', 0.021, 0.026, 0.016, { tone: 0.95 });
          // Its pads show once it is raised
          if (up > 0.02)
            pen.move(0, 0.002, 0.008).scale(up).draw('ball', 0.0125, 0.015, 0.0105, pad);
        });
      }
      if (up > 0.02) pen.move(0, -0.024, 0.055).scale(up).draw('ball', 0.029, 0.017, 0.012, pad);
    });
  }

  // A neck that stretches after the head
  pen.apart(() => {
    pen.move(-0.09 * down, FLOOR + 0.3 - 0.04 * down, -0.17 + lean * 0.5);
    pen.pitch(0.35 + lean * 1.6).roll(0.35 * down);
    pen.draw('ball', 0.12, 0.19, 0.115, fur);
  });

  // Head, turned toward whoever is looking
  pen.apart(() => {
    pen.move(-0.19 * down, FLOOR + 0.42 + breath + out * 0.02 - 0.1 * down, -0.12 + lean);
    pen
      .yaw(look[0] * 0.5 * (1 - down) - 0.2 * down)
      .pitch(
        look[1] * 0.28 * (1 - down) + 0.06 - 0.12 * fed + down * (0.42 + 0.14 * sin(done * 19)),
      )
      .roll(sin(time * 1.1) * 0.09);
    // Its poles are at the nose and the nape, so its fur runs back from the nose
    pen.apart(() => pen.pitch(Math.PI / 2 + 0.3).draw('ball', 0.215, 0.165, 0.172, fur));
    for (const side of [-1, 1]) {
      const twitch = max(0, sin(time * 3.1 + side)) ** 12 * 0.25;
      pen.apart(() => {
        pen
          .move(side * 0.125, 0.09, -0.01)
          .roll(-side * (0.32 + twitch + tense * 0.75))
          .pitch(-tense * 0.4);
        pen.draw('cone', 0.078, 0.155, 0.052, fur);
        pen.move(0, 0.012, 0.03).draw('cone', 0.044, 0.105, 0.03, white);
      });
      // Eyes that blink now and then
      const shut = max(0, 1 - abs(cycle(time, 0.31, 0.3) - 0.5) * 34) * (1 - tense);
      pen.apart(() => {
        pen.move(side * 0.083, 0.018, 0.122);
        if (fed > 0.4) {
          // Closed for joy, two arches
          pen.move(-0.038, -0.012, 0.028).limb(0.038, 0.034, 0.008, 0.008, 0.009, black);
          pen.limb(0.038, -0.034, -0.008, 0.009, 0.008, black);
          return;
        }
        const wide = 1 + tense * 0.2;
        pen.draw('ball', 0.056 * wide, 0.056 * wide * (1 - shut) + 0.004, 0.034, {
          tone: 1,
          look: 'flat',
        });
        pen.move(look[0] * 0.018, look[1] * -0.012, 0.022);
        pen.draw('ball', 0.03, 0.043 * (1 - shut) + 0.002, 0.02, black);
        pen.move(-0.01, 0.017, 0.014);
        if (shut < 0.3) pen.draw('ball', 0.0095, 0.0095, 0.008, { tone: 1, look: 'flat' });
      });
      pen.apart(() => pen.move(side * 0.036, -0.062, 0.14).draw('ball', 0.05, 0.038, 0.036, white));
      for (const row of [-1, 0, 1]) {
        pen.apart(() => {
          pen.move(side * 0.07, -0.06 + row * 0.012, 0.15);
          pen.limb(
            side * 0.16,
            row * 0.045 + sin(time * 5 + row) * 0.004 + side * sway * 0.03,
            0.03,
            0.0028,
            0.0018,
            black,
          );
        });
      }
    }
    pen.apart(() => pen.move(0, -0.034, 0.172).draw('ball', 0.021, 0.015, 0.013, black));
    // Its tabby stripes
    for (const k of [-1, 0, 1]) {
      pen.apart(() => {
        pen.move(k * 0.05, 0.128 - abs(k) * 0.008, 0.088).pitch(-0.85);
        pen.draw('ball', 0.012, 0.042, 0.012, black);
      });
    }
  });

  // The bowl is empty until the task is done
  pen.apart(() => {
    pen.move(-0.29, FLOOR, -0.08).draw('can', 0.135, 0.07, 0.135, { tone: 0.8 });
    pen.move(0, 0.068, 0).draw('can', 0.112, 0.006, 0.112, { tone: 0, look: 'flat' });
    if (done === 0) return;
    for (let k = 0; k < 5; k++) {
      const fall = min((done - k * 0.05) / 0.22, 1);
      if (fall <= 0) continue;
      pen.apart(() => {
        const around = k * 2.4;
        const off = 0.031 * Math.sqrt(k) * (1 + (1 - fall) * 0.6);
        pen.move(cos(around) * off, 0.022 + (k < 2 ? 0.028 : 0) + (1 - fall * fall) * 0.5, 0);
        pen
          .move(0, 0, sin(around) * off)
          .yaw(around)
          .pitch(1 - fall);
        pen.draw('pillow', 0.052, 0.032, 0.042, { tone: 0.95, look: 'light' });
      });
    }
  });
};
