// The first picture

import { BACK, cycle, FLOOR, smooth, stage, type Draw } from './room.ts';

const { sin, max, abs } = Math;

/** A cat that leans out of its picture to be fed. */
export const cat: Draw = (pen, { time, look, pull, fright, sway }) => {
  const fur = { tone: 0.42 };
  const white = { tone: 1.05 };
  const black = { tone: 0, look: 'flat' } as const;
  stage(pen, 0.9);

  // A window behind, and the bowl it wants filled
  pen.apart(() => {
    pen.move(0.36, 0.2, -BACK + 0.03).draw('block', 0.17, 0.2, 0.02, { tone: 0.95 });
    pen.move(0, 0, 0.012).draw('block', 0.135, 0.165, 0.02, { tone: 0.22, look: 'flat' });
    pen.move(0, 0, 0.012).draw('block', 0.012, 0.165, 0.02, { tone: 0.95 });
    pen.draw('block', 0.135, 0.012, 0.02, { tone: 0.95 });
  });

  const breath = sin(time * 2.4) * 0.006;
  // It leans out of the frame to see who is there
  const out = smooth((time - 0.35) / 0.7);
  const tense = max(pull, fright);
  const lean = 0.02 + out * (0.2 - tense * 0.16) + sin(time * 1.3) * 0.03 * out * (1 - tense);

  // Tail, a chain that swishes
  pen.apart(() => {
    pen.move(0.15, FLOOR + 0.07, -0.36);
    for (let k = 0; k < 11; k++) {
      const swish = sin(time * 2.6 - k * 0.42) * 0.028 * (k / 5) + sway * 0.006 * k;
      pen.move(0.024 - k * 0.002 + swish * 0.6, 0.012 + k * 0.0052, swish * 0.4);
      pen.ball((0.047 - k * 0.0014) * (1 + tense * 0.35), k > 8 ? white : fur);
    }
  });

  // Body and chest
  pen.apart(() => {
    pen.move(0, FLOOR + 0.17, -0.27).draw('ball', 0.2, 0.2 + breath, 0.18, fur);
    pen.move(0, 0.02, 0.12).draw('ball', 0.115, 0.14, 0.08, white);
  });

  // Paws: one holds the frame, the other bats at whoever is looking
  const bat = max(0, sin(time * 2.5 - 1.1)) ** 2 * (1 - tense);
  for (const side of [-1, 1]) {
    pen.apart(() => {
      const up = side > 0 ? bat : 0;
      const paw = [
        side * (0.15 + up * 0.05 + tense * 0.05),
        -0.385 + up * 0.3 + up * sin(time * 15) * 0.045,
        0.075 + up * 0.36,
      ] as const;
      pen.move(side * 0.1, FLOOR + 0.17, -0.13);
      pen.limb(paw[0] - side * 0.1, paw[1] - FLOOR - 0.17, paw[2] + 0.1, 0.055, 0.045, fur);
      pen
        .scale(1 + up * 0.25)
        .move(0, 0, 0.03)
        .draw('ball', 0.064, 0.05, 0.066, white);
      for (const toe of [-1, 0, 1]) {
        pen.apart(() => pen.move(toe * 0.03, 0.004, 0.056).draw('ball', 0.02, 0.026, 0.016, white));
      }
    });
  }

  // A neck that stretches after the head
  pen.apart(() => {
    pen.move(0, FLOOR + 0.3, -0.17 + lean * 0.5).pitch(0.35 + lean * 1.6);
    pen.draw('ball', 0.12, 0.19, 0.115, fur);
  });

  // Head, turned toward whoever is looking
  pen.apart(() => {
    pen.move(0, FLOOR + 0.42 + breath + out * 0.02, -0.12 + lean);
    pen
      .yaw(look[0] * 0.5)
      .pitch(look[1] * 0.28 + 0.06)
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
            row * 0.032 + sin(time * 5 + row) * 0.004 + side * sway * 0.03,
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

  // An empty bowl, tapped by nobody
  pen.apart(() => {
    pen.move(-0.32, FLOOR, -0.12).draw('can', 0.1, 0.062, 0.1, { tone: 0.8 });
    pen.move(0, 0.06, 0).draw('can', 0.08, 0.006, 0.08, { tone: 0, look: 'flat' });
  });
};
