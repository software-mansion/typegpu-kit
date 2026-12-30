// The pictures on the tickets: little stages the size of the paper, with x right, y up and z out
// of it. What stands beyond z 0 reaches out of the print

import type { Pen } from './pen.ts';

/** Height of the stage's floor, and how far back its wall stands, in paper widths. */
export const FLOOR = -0.33;
const BACK = 0.62;

const TAU = Math.PI * 2;
const { sin, cos, max, min, abs, floor } = Math;

const smooth = (t: number) => {
  const s = min(max(t, 0), 1);
  return s * s * (3 - 2 * s);
};
/** 0 to 1 and round again, `rate` times a second. */
const cycle = (seconds: number, rate: number, offset = 0) => {
  const at = seconds * rate + offset;
  return at - floor(at);
};

/** What a picture sees of the world. */
export interface Mood {
  /** Seconds since it woke. */
  readonly time: number;
  /** Where the eye or the pointer is, from -1 to 1. */
  readonly look: readonly [number, number];
}

export type Draw = (pen: Pen, mood: Mood) => void;

/** The room all pictures share: a floor running up into a wall. */
function stage(pen: Pen, tone: number) {
  pen.apart(() => {
    pen.move(0, FLOOR, 0.0).draw('stage', 1.15, 1.25, BACK, { tone, look: 'stage' });
  });
}

const cat: Draw = (pen, { time, look }) => {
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
  const lean = 0.05 + sin(time * 0.9) * 0.02;

  // Tail, a chain that swishes
  pen.apart(() => {
    pen.move(0.15, FLOOR + 0.07, -0.36);
    for (let k = 0; k < 11; k++) {
      const sway = sin(time * 2.6 - k * 0.42) * 0.028 * (k / 5);
      pen.move(0.024 - k * 0.002 + sway * 0.6, 0.012 + k * 0.0052, sway * 0.4);
      pen.ball(0.047 - k * 0.0014, k > 8 ? white : fur);
    }
  });

  // Body and chest
  pen.apart(() => {
    pen.move(0, FLOOR + 0.17, -0.27).draw('ball', 0.2, 0.2 + breath, 0.18, fur);
    pen.move(0, 0.02, 0.12).draw('ball', 0.115, 0.14, 0.08, white);
  });

  // Paws: one holds the frame, the other bats at whoever is looking
  const bat = max(0, sin(time * 2.1 - 0.6)) ** 3;
  for (const side of [-1, 1]) {
    pen.apart(() => {
      const up = side > 0 ? bat : 0;
      const paw = [
        side * (0.15 + up * 0.03),
        -0.385 + up * 0.25 + up * sin(time * 14) * 0.02,
        0.075 + up * 0.2,
      ] as const;
      pen.move(side * 0.1, FLOOR + 0.17, -0.13);
      pen.limb(paw[0] - side * 0.1, paw[1] - FLOOR - 0.17, paw[2] + 0.1, 0.055, 0.045, fur);
      pen.move(0, 0, 0.03).draw('ball', 0.064, 0.05, 0.066, white);
      for (const toe of [-1, 0, 1]) {
        pen.apart(() => pen.move(toe * 0.03, 0.004, 0.056).draw('ball', 0.02, 0.026, 0.016, white));
      }
    });
  }

  // Head, turned toward whoever is looking
  pen.apart(() => {
    pen.move(0, FLOOR + 0.42 + breath, -0.1 + lean);
    pen.yaw(look[0] * 0.5).pitch(look[1] * 0.28 + 0.06).roll(sin(time * 1.1) * 0.09);
    pen.draw('ball', 0.215, 0.172, 0.165, fur);
    for (const side of [-1, 1]) {
      const twitch = max(0, sin(time * 3.1 + side)) ** 12 * 0.25;
      pen.apart(() => {
        pen.move(side * 0.125, 0.09, -0.01).roll(-side * (0.32 + twitch));
        pen.draw('cone', 0.078, 0.155, 0.052, fur);
        pen.move(0, 0.012, 0.03).draw('cone', 0.044, 0.105, 0.03, white);
      });
      // Eyes that blink now and then
      const shut = max(0, 1 - abs(cycle(time, 0.31, 0.3) - 0.5) * 34);
      pen.apart(() => {
        pen.move(side * 0.083, 0.018, 0.122);
        pen.draw('ball', 0.056, 0.056 * (1 - shut) + 0.004, 0.034, { tone: 1, look: 'flat' });
        pen.move(look[0] * 0.018, look[1] * -0.012, 0.022);
        pen.draw('ball', 0.03, 0.043 * (1 - shut) + 0.002, 0.02, black);
        pen.move(-0.01, 0.017, 0.014);
        if (shut < 0.3) pen.draw('ball', 0.0095, 0.0095, 0.008, { tone: 1, look: 'flat' });
      });
      pen.apart(() => pen.move(side * 0.036, -0.062, 0.14).draw('ball', 0.05, 0.038, 0.036, white));
      for (const row of [-1, 0, 1]) {
        pen.apart(() => {
          pen.move(side * 0.07, -0.06 + row * 0.012, 0.15);
          pen.limb(side * 0.16, row * 0.032 + sin(time * 5 + row) * 0.004, 0.03, 0.0028, 0.0018, black);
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
    pen.move(0, 0.06, 0).draw('can', 0.08, 0.006, 0.08, { tone: 0.05, look: 'flat' });
  });
};

const plant: Draw = (pen, { time }) => {
  const clay = { tone: 0.72 };
  stage(pen, 0.95);
  // Thirsty leaves hang, then perk up as the can pours
  const pour = smooth((time - 0.5) / 0.6);
  const perk = smooth((time - 1.1) / 1.4);

  pen.apart(() => {
    pen.move(-0.08, FLOOR, -0.26);
    pen.draw('pot', 0.155, 0.155, 0.155, clay);
    pen.move(0, 0.165, 0);
    const leaves = 9;
    for (let k = 0; k < leaves; k++) {
      pen.apart(() => {
        const inner = k >= 6;
        const around = inner ? (k - 6) * (TAU / 3) + 0.4 : k * (TAU / 6) + 0.25;
        const sway = sin(time * 1.7 + k * 1.9) * 0.05;
        const sag = (1 - perk) * 0.62;
        const tilt = (inner ? 0.22 : 0.72) + sag + sway;
        const size = (inner ? 0.4 : 0.33) * (0.86 + 0.14 * perk);
        const stem = inner ? 0.12 : 0.08;
        pen.yaw(around).pitch(tilt * 0.55);
        pen.limb(0, stem, 0, 0.011, 0.009, { tone: 0.35 });
        // A leaf's front faces +z, up once it leans out
        pen.pitch(tilt * 0.6);
        pen.yaw(Math.PI).draw('leaf', size, size, size, { tone: k % 2 ? 0.34 : 0.52 });
      });
    }
  });

  // The can, tipping in from the right, its rose out of the frame
  pen.apart(() => {
    pen.move(0.3, 0.17 + sin(time * 2.2) * 0.012, -0.05).yaw(-0.35).roll(0.2 + pour * 0.42);
    const tin = { tone: 0.8 };
    pen.draw('can', 0.115, 0.17, 0.1, tin);
    pen.apart(() => pen.move(0, 0.165, 0).draw('can', 0.09, 0.012, 0.08, { tone: 0.06, look: 'flat' }));
    pen.apart(() => pen.move(0.125, 0.1, 0).draw('ring', 0.075, 0.08, 0.07, tin));
    pen.apart(() => {
      pen.move(-0.09, 0.04, 0).limb(-0.17, 0.13, 0.0, 0.024, 0.017, tin);
      pen.roll(0.95 + Math.PI).move(0, -0.045, 0).draw('cone', 0.05, 0.06, 0.05, tin);
    });
  });
  if (pour > 0.4) {
    for (let k = 0; k < 9; k++) {
      const fall = cycle(time, 1.5, k / 9);
      pen.apart(() => {
        const spread = ((k * 7) % 5) / 5 - 0.4;
        pen.move(0.035 - fall * 0.07 + spread * 0.05, 0.215 - fall * fall * 0.37, -0.1 - fall * 0.1);
        pen.move(0, 0, spread * 0.06);
        const r = 0.014 * smooth(fall * 8) * (1 - smooth(fall * 8 - 7));
        pen.draw('drop', r, r * 1.1, r, { tone: 1 });
      });
    }
  }
};

const mum: Draw = (pen, { time }) => {
  const shell = { tone: 0.3 };
  const white = { tone: 1 };
  stage(pen, 0.88);
  // Two rings, a pause, two rings
  const beat = cycle(time, 0.62);
  const ring = beat < 0.6 && !(beat > 0.26 && beat < 0.34) ? 1 : 0;
  const shake = ring * sin(time * 75);

  pen.apart(() => {
    pen.move(-0.02, FLOOR, -0.26).yaw(-0.22 + shake * 0.012);
    pen.apart(() => pen.move(0, 0.045, 0).draw('pillow', 0.25, 0.045, 0.19, shell));
    pen.apart(() => pen.move(0, 0.12, -0.03).draw('pillow', 0.19, 0.1, 0.13, shell));
    // The dial, on a face that leans back
    pen.apart(() => {
      pen.move(0, 0.13, 0.085).pitch(-0.72);
      pen.apart(() => pen.pitch(Math.PI / 2).draw('can', 0.112, 0.03, 0.112, white));
      const wind = smooth(sin(time * 1.2) * 1.4) * 1.8;
      pen.roll(-wind);
      for (let k = 0; k < 10; k++) {
        pen.apart(() => {
          const a = 0.5 + k * 0.53;
          pen.move(cos(a) * 0.08, sin(a) * 0.08, 0.033);
          pen.draw('ball', 0.0165, 0.0165, 0.006, { tone: 0, look: 'flat' });
        });
      }
      pen.move(0, 0, 0.03).draw('ball', 0.042, 0.042, 0.012, { tone: 0.45 });
    });
    for (const side of [-1, 1]) {
      pen.apart(() => pen.move(side * 0.1, 0.235, -0.04).draw('block', 0.016, 0.035, 0.05, shell));
    }
    // The handset leaps off its cradle
    pen.apart(() => {
      const hop = ring * (0.045 + abs(sin(time * 21)) * 0.035);
      pen.move(0, 0.29 + hop, -0.02 + ring * 0.05).roll(shake * 0.05 + ring * 0.12);
      pen.limb(-0.2, 0, 0, 0.036, 0.036, shell);
      pen.move(0, -0.03, 0.01).draw('ball', 0.072, 0.05, 0.072, shell);
      pen.move(0.4, 0, 0).draw('ball', 0.072, 0.05, 0.072, shell);
      pen.move(0, 0.03, -0.01).limb(-0.2, 0, 0, 0.036, 0.036, shell);
    });
  });
  // The cord, coiling out of the frame
  pen.apart(() => {
    pen.move(-0.26, FLOOR + 0.05, -0.2);
    for (let k = 0; k < 13; k++) {
      pen.move(-0.008, sin(k * 0.6) * 0.004 - 0.002, 0.026);
      pen.apart(() => pen.yaw(0.2).pitch(0.35).draw('ring', 0.03, 0.03, 0.045, { tone: 0.35 }));
    }
  });
  // Love, on its way out of the paper
  for (let k = 0; k < 4; k++) {
    const rise = cycle(time, 0.34, k / 4);
    const size = 0.055 * smooth(rise * 5) * (1 - smooth(rise * 5 - 4)) * (1 + (k % 2) * 0.35);
    pen.apart(() => {
      const side = k % 2 ? 1 : -1;
      pen.move(
        side * (0.24 + rise * 0.1) + sin(time * 2 + k) * 0.02,
        -0.02 + rise * 0.42,
        -0.12 + rise * 0.36,
      );
      heart(pen.yaw(sin(time * 1.6 + k) * 0.5).roll(side * -0.2), size);
    });
  }
};

function heart(pen: Pen, size: number) {
  const red = { tone: 0.5 };
  for (const side of [-1, 1]) {
    pen.apart(() => {
      pen.move(side * size * 0.42, size * 0.3, 0).roll(side * 0.78);
      pen.draw('ball', size * 0.62, size * 0.98, size * 0.5, red);
    });
  }
}

const coffee: Draw = (pen, { time }) => {
  const china = { tone: 1.02 };
  stage(pen, 0.72);
  pen.apart(() => {
    pen.move(-0.02, FLOOR, -0.2);
    pen.draw('saucer', 0.29, 0.22, 0.29, china);
    pen.move(0, 0.035, 0);
    const bob = max(0, 1 - abs(cycle(time, 0.42) - 0.42) * 12);
    pen.draw('mug', 0.165, 0.175 - bob * 0.006, 0.165, china);
    pen.apart(() => pen.move(0.19, 0.15, 0).draw('ring', 0.075, 0.09, 0.09, china));
    // A band round the china
    pen.apart(() => pen.move(0, 0.1, 0).draw('can', 0.1685, 0.055, 0.1685, { tone: 0.3 }));
    pen.apart(() =>
      pen.move(0, 0.259, 0).draw('can', 0.146, 0.006, 0.146, { tone: 0.08, look: 'flat' }),
    );
    // Sugar hops in
    const hop = cycle(time, 0.42);
    if (hop < 0.42) {
      const t = hop / 0.42;
      pen.apart(() => {
        pen.move(0.36 - t * 0.33, 0.2 + sin(t * Math.PI) * 0.34 + t * 0.06, 0.14 - t * 0.14);
        pen.roll(t * 5).yaw(t * 3).draw('block', 0.033, 0.033, 0.033, { tone: 1 });
      });
    } else {
      for (let k = 0; k < 5; k++) {
        const t = (hop - 0.42) * 3.4;
        const r = 0.013 * max(0, 1 - t);
        pen.apart(() => {
          const a = (k / 5) * TAU;
          pen.move(cos(a) * (0.05 + t * 0.12), 0.27 + t * 0.32 - t * t * 0.42, sin(a) * (0.05 + t * 0.12));
          pen.ball(r, { tone: 0.15 });
        });
      }
    }
  });
  // A spoon that hangs over the frame
  pen.apart(() => {
    pen.move(-0.26, FLOOR + 0.045, -0.1).yaw(0.35);
    pen.draw('ball', 0.042, 0.014, 0.06, china);
    pen.limb(0, 0.012, 0.3, 0.009, 0.013, china);
  });
  // Steam curls up and leans out of the paper
  for (let plume = 0; plume < 3; plume++) {
    for (let k = 0; k < 15; k++) {
      const t = (k + cycle(time, 1.5)) / 15;
      const r = 0.034 * sin(Math.PI * t ** 0.7) * (0.75 + 0.35 * t);
      pen.apart(() => {
        const curl = sin(t * 7.5 - time * 1.5 + plume * 2.1) * 0.075 * t ** 0.6;
        pen.move(-0.02 + (plume - 1) * 0.095 + curl, -0.03 + t * 0.52, -0.2 + t * t * 0.42);
        pen.ball(max(r, 0.001), { tone: 1.1 });
      });
    }
  }
};

const run: Draw = (pen, { time }) => {
  const skin = { tone: 0.95 };
  const kit = { tone: 0.3 };
  const shoe = { tone: 1 };
  stage(pen, 0.97);
  const pace = time * 1.55;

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
      pen.move(x, FLOOR + 0.004, -0.02).draw('block', 0.055, 0.003, 0.011, { tone: 0, look: 'flat' }),
    );
  }

  // The runner, turned a little toward the eye, so the leading foot leaves the paper
  const step = pace * TAU * 0.92;
  pen.apart(() => {
    const bounce = abs(sin(step)) * 0.035;
    pen.move(-0.03, FLOOR + 0.27 + bounce, -0.12).yaw(-0.55).scale(1.12);
    // x runs ahead
    pen.apart(() => pen.draw('ball', 0.062, 0.05, 0.072, kit));
    pen.apart(() => {
      pen.limb(0.045, 0.13, 0, 0.062, 0.075, { tone: 0.62 });
      const chest = 0.0;
      for (const side of [-1, 1]) {
        pen.apart(() => {
          const swing = sin(step + (side > 0 ? Math.PI : 0)) * 0.95;
          pen.move(0, 0.03 + chest, side * 0.078);
          pen.limb(sin(swing) * 0.1, -cos(swing) * 0.1, side * 0.015, 0.027, 0.024, skin);
          const bend = swing + 1.55;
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
        pen.limb(sin(thigh) * 0.125, -cos(thigh) * 0.125, 0, 0.05, 0.036, thigh > 9 ? skin : kit);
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
};

export interface Task {
  readonly title: string;
  readonly draw: Draw;
}

/** The to-do list, in the order it prints. */
export const TASKS: readonly Task[] = [
  { title: 'FEED THE CAT', draw: cat },
  { title: 'WATER THE PLANT', draw: plant },
  { title: 'CALL MUM', draw: mum },
  { title: 'MAKE COFFEE', draw: coffee },
  { title: 'GO FOR A RUN', draw: run },
];
