// The pictures on the tickets: little stages the size of the paper. What stands beyond z 0 reaches
// out of the print

import { cat } from './cat.ts';
import type { Pen } from './pen.ts';
import { run } from './runner.ts';
import { cycle, FLOOR, smooth, stage, type Draw } from './room.ts';

const TAU = Math.PI * 2;
const { sin, cos, max, min, abs } = Math;

/** A plant that hangs its leaves until it is watered, then blooms. */
const plant: Draw = (pen, { time, pull, done, sway }) => {
  const clay = { tone: 0.72 };
  stage(pen, 0.95);
  const pour = smooth(done / 0.2);
  const perk = smooth((done - 0.25) / 0.5);

  pen.apart(() => {
    pen.move(-0.08, FLOOR, -0.18);
    pen.draw('pot', 0.155, 0.155, 0.155, clay);
    pen.move(0, 0.165, 0);
    const leaves = 9;
    for (let k = 0; k < leaves; k++) {
      pen.apart(() => {
        const inner = k >= 6;
        const around = inner ? (k - 6) * (TAU / 3) + 0.4 : k * (TAU / 6) + 0.25;
        const stir = sin(time * 1.7 + k * 1.9) * 0.05 + sway * 0.3 * sin(around);
        const sag = (1 - perk) * 0.5 + pull * 0.35;
        const tilt = (inner ? 0.22 : 0.72) + sag + stir;
        const size = inner ? 0.4 : 0.37;
        const stem = inner ? 0.12 : 0.08;
        pen.yaw(around).pitch(tilt * 0.55);
        pen.limb(0, stem, 0, 0.011, 0.009, { tone: 0.35 });
        // A leaf's front faces +z, up once it leans out
        pen.pitch(tilt * 0.6);
        pen
          .yaw(Math.PI)
          .scale(0.95 + 0.17 * perk)
          .draw('leaf', size, size, size, { tone: k % 2 ? 0.7 : 0.95, look: 'light' });
      });
    }
    // A flower opens
    const open = smooth((done - 0.5) / 0.4);
    if (open === 0) return;
    pen
      .move(-0.02, 0, 0.05)
      .roll(0.28)
      .pitch(0.5)
      .limb(0, 0.38 * open, 0, 0.013, 0.011, { tone: 0.35 });
    // Its face turns up to whoever looks
    pen.pitch(-0.85).scale(max(open, 0.01));

    for (let k = 0; k < 7; k++) {
      pen.apart(() => {
        pen.roll((k / 7) * TAU).move(0, 0.1, 0);
        pen.draw('ball', 0.055, 0.082, 0.018, { tone: 1.1, look: 'light' });
      });
    }
    pen.move(0, 0, 0.012).draw('ball', 0.052, 0.052, 0.03, { tone: 0.12 });
  });

  // The can, tipping in from the right, its rose out of the frame
  pen.apart(() => {
    pen
      .move(0.27, 0.13 + sin(time * 2.2) * 0.014, 0.08)
      .yaw(-0.35)
      .roll(0.2 + sin(time * 1.6) * 0.06 + pour * 0.42);
    const tin = { tone: 0.8, look: 'light' } as const;
    pen.draw('can', 0.115, 0.17, 0.1, tin);
    pen.apart(() =>
      pen.move(0, 0.165, 0).draw('can', 0.09, 0.012, 0.08, { tone: 0.06, look: 'flat' }),
    );
    pen.apart(() => pen.move(0.125, 0.1, 0).draw('ring', 0.075, 0.08, 0.07, tin));
    pen.apart(() => {
      pen.move(-0.09, 0.04, 0).limb(-0.17, 0.13, 0.0, 0.024, 0.017, tin);
      pen
        .roll(0.95 + Math.PI)
        .move(0, -0.045, 0)
        .draw('cone', 0.05, 0.06, 0.05, tin);
    });
  });
  // One drop now and then, and a shower once the task is done
  const drops = done > 0 ? 12 : 1;
  for (let k = 0; k < drops; k++) {
    const fall = cycle(time, done > 0 ? 1.9 : 0.8, k / drops);
    pen.apart(() => {
      const spread = done > 0 ? ((k * 7) % 5) / 5 - 0.4 : 0;
      pen.move(0.005 - fall * 0.06 + spread * 0.07, 0.175 - fall * fall * 0.33, 0.06 - fall * 0.14);
      pen.move(0, 0, spread * 0.06);
      const r = 0.021 * smooth(fall * 8) * (1 - smooth(fall * 8 - 7));
      pen.scale(r).draw('drop', 1, 1.1, 1, { tone: 1, look: 'light' });
    });
  }
};

/** A phone that rings until it is answered. */
const mum: Draw = (pen, { time, pull, done, sway }) => {
  const shell = { tone: 0.42 };
  const white = { tone: 1 };
  stage(pen, 0.88);
  // Two rings, a pause, two rings
  const beat = cycle(time, 0.62);
  const ring = done === 0 && beat < 0.6 && !(beat > 0.26 && beat < 0.34) ? 1 : 0;
  const shake = (ring + pull) * sin(time * 75);
  const lifted = smooth(done / 0.25);

  pen.apart(() => {
    pen
      .move(-0.02, FLOOR, -0.26)
      .yaw(-0.22 + shake * 0.012)
      .scale(1.2);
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
      pen.move(0, 0.29 + hop + lifted * 0.1, -0.02 + ring * 0.05 + lifted * 0.22);
      pen.roll(shake * 0.05 + ring * 0.12 + lifted * 0.5).yaw(lifted * 0.4);
      pen.limb(-0.2, 0, 0, 0.036, 0.036, shell);
      pen.move(0, -0.03, 0.01).draw('ball', 0.072, 0.05, 0.072, shell);
      pen.move(0.4, 0, 0).draw('ball', 0.072, 0.05, 0.072, shell);
      pen.move(0, 0.03, -0.01).limb(-0.2, 0, 0, 0.036, 0.036, shell);
    });
  });
  // The cord, coiling out of the frame
  pen.apart(() => {
    pen.move(-0.32, FLOOR + 0.05, -0.2);
    for (let k = 0; k < 9; k++) {
      pen.move(-0.012, sin(k * 0.6) * 0.004 - 0.002, 0.026);
      pen.apart(() => pen.yaw(0.2).pitch(0.35).draw('ring', 0.03, 0.03, 0.045, { tone: 0.35 }));
    }
  });
  // Love bursts out of the paper once somebody answers, and seeps out before
  const count = done > 0 ? 10 : 2;
  for (let k = 0; k < count; k++) {
    const side = k % 2 ? 1 : -1;
    const rise = done > 0 ? min(max(done - (k % 4) * 0.06, 0) / 1.3, 1) : cycle(time, 0.34, k / 2);
    const size = 0.07 * smooth(rise * 6) * (1 - smooth(rise * 5 - 4)) * (1 + (k % 3) * 0.2);
    if (size < 0.004) continue;
    const out = 1 - (1 - rise) ** 2;
    const across = done > 0 ? 0.14 + ((k * 3) % 5) * 0.085 : 0.18;
    pen.apart(() => {
      pen.move(
        side * across * (0.4 + out) + sin(time * 2 + k) * 0.02 + sway * rise * 0.16,
        -0.04 + out * (0.2 + (((k >> 1) * 3) % 5) * 0.075),
        -0.1 + out * 0.42,
      );
      pen
        .yaw(sin(time * 1.6 + k) * 0.5)
        .roll(side * -0.2)
        .scale(size);
      heart(pen);
    });
  }
};

/** A heart of radius about 1. */
function heart(pen: Pen) {
  const red = { tone: 0.42, look: 'red' } as const;
  for (const side of [-1, 1]) {
    pen.apart(() => {
      pen.move(side * 0.42, 0.3, 0).roll(-side * 0.72);
      pen.draw('ball', 0.6, 1, 0.5, red);
    });
  }
}

/** The cat again, fed and loved, once there is nothing left to do. */
const rest: Draw = (pen, mood) => {
  const { time, sway } = mood;
  cat(pen, { ...mood, done: 9 + mood.done });
  for (let k = 0; k < 6; k++) {
    const rise = cycle(time, 0.3, k / 6);
    const size = 0.062 * smooth(rise * 5) * (1 - smooth(rise * 5 - 4)) * (1 + (k % 3) * 0.2);
    if (size < 0.004) continue;
    pen.apart(() => {
      const side = k % 2 ? 1 : -1;
      const across = 0.24 + (k % 3) * 0.07 + sin(time * 2 + k) * 0.02 + sway * rise * 0.1;
      pen.move(side * across, -0.2 + rise * 0.62, -0.14 + rise * 0.34);
      pen
        .yaw(sin(time * 1.6 + k) * 0.5)
        .roll(side * -0.2)
        .scale(size);
      heart(pen);
    });
  }
};

/** The balls of a puff of steam: where each is and how big, over the puff's size. */
const CLOUD = [
  [0, 0.1, 0, 0.72],
  [-0.72, -0.12, 0.1, 0.5],
  [0.7, -0.1, -0.1, 0.54],
  [0.15, -0.2, 0.5, 0.5],
  [-0.3, 0.5, 0.05, 0.42],
] as const;

/** A cup that waits with its sugar until coffee pours in. */
const coffee: Draw = (pen, { time, pull, done, sway }) => {
  const china = { tone: 1.02 };
  const vapour = { tone: 1.12, look: 'light' } as const;
  stage(pen, 0.5);
  pen.apart(() => {
    pen.move(-0.02, FLOOR, -0.2);
    pen.draw('saucer', 0.29, 0.22, 0.29, china);
    pen.move(0, 0.035, 0);
    const bob = max(0, 1 - abs(cycle(time, 0.42) - 0.42) * 12);
    pen.draw('mug', 0.165, 0.175 - bob * 0.006, 0.165, china);
    pen.apart(() => pen.move(0.19, 0.15, 0).draw('ring', 0.075, 0.09, 0.09, china));
    // A band round the china
    pen.apart(() => pen.move(0, 0.1, 0).draw('can', 0.1685, 0.055, 0.1685, { tone: 0.3 }));
    // What is in it comes to the brim as it fills
    const full = smooth((done - 0.12) / 0.6);
    pen.apart(() => {
      pen.move(0, 0.259, 0).roll(sin(time * 9) * pull * 0.12);
      pen.draw('can', 0.146, 0.006, 0.146, { tone: 0.55 - 0.5 * full, look: 'flat' });
    });
    if (done > 0) {
      const from = smooth((done - 0.65) / 0.25);
      const to = smooth(done / 0.16);
      pen.apart(() => {
        pen.move(0, 0.95 - 0.69 * to, 0);
        const wobble = 0.026 + sin(time * 40) * 0.002;
        pen.draw('rod', wobble, max(0.69 * (to - from), 0.001), wobble, {
          tone: 0.12,
          look: 'light',
        });
      });
    }
    // Sugar hops in
    const hop = cycle(time, 0.42);
    if (hop < 0.42) {
      const t = hop / 0.42;
      pen.apart(() => {
        pen.move(0.36 - t * 0.33, 0.2 + sin(t * Math.PI) * 0.34 + t * 0.06, 0.14 - t * 0.14);
        pen
          .roll(t * 5)
          .yaw(t * 3)
          .draw('block', 0.033, 0.033, 0.033, { tone: 1 });
      });
    } else {
      for (let k = 0; k < 5; k++) {
        const t = (hop - 0.42) * 3.4;
        const r = 0.013 * max(0, 1 - t);
        pen.apart(() => {
          const a = (k / 5) * TAU;
          pen.move(
            cos(a) * (0.05 + t * 0.12),
            0.27 + t * 0.32 - t * t * 0.42,
            sin(a) * (0.05 + t * 0.12),
          );
          pen.ball(r, { tone: 0.15 });
        });
      }
    }
  });
  // Puffs of steam swell, rise out of the frame and shrink away
  const steam = 0.7 + 0.6 * smooth((done - 0.2) / 0.5);
  for (let puff = 0; puff < 5; puff++) {
    const t = cycle(time, 0.3, puff / 5);
    const size = 0.085 * steam * smooth(t * 3.5) * (1 - smooth(t * 3.2 - 2.2)) * (0.75 + 0.5 * t);
    pen.apart(() => {
      const drift = sin(t * 6 + puff * 2.4) * 0.07 + sway * t * 0.2;
      pen.move(-0.02 + drift, -0.02 + t * 0.62, -0.2 + t * t * 0.5).yaw(time * 0.4 + puff * 2);
      pen.scale(size);
      for (const [x, y, z, r] of CLOUD) {
        pen.apart(() => pen.move(x, y, z).ball(r, vapour));
      }
    });
  }
};

export interface Task {
  readonly title: string;
  /** Seconds after its print is done when something in it lands on the glass. */
  readonly hit?: number;
  readonly draw: Draw;
  /** Whether it ends the list instead of being a task on it. */
  readonly finale?: boolean;
}

/** The to-do list, in the order it prints. */
export const TASKS: readonly Task[] = [
  { title: 'FEED THE CAT', draw: cat, hit: 1.56 },
  { title: 'WATER THE PLANT', draw: plant },
  { title: 'CALL MUM', draw: mum },
  { title: 'MAKE COFFEE', draw: coffee },
  { title: 'GO FOR A RUN', draw: run },
  { title: 'ALL DONE', draw: rest, finale: true },
];
