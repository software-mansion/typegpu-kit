// The dam gives, and the flood takes the beaver through Done on one of its own logs

import * as coroutines from '@typegpu/kit/coroutines';
import type { Acting } from './acting.ts';
import type { Sound } from './audio.ts';
import type { Cues, Hinge } from './cues.ts';
import type { Gauge } from './gauge.ts';
import type { Logs } from './logs.ts';
import { DONE } from './models.ts';
import { DAM, DEPTH } from './relief.ts';
import type { Report } from './report.ts';
import type { Spray } from './spray.ts';

interface Parts {
  readonly cues: Cues;
  readonly hinge: Hinge;
  readonly acting: Acting;
  readonly logs: Logs;
  readonly gauge: Gauge;
  readonly spray: Spray;
  readonly report: Report;
  readonly hear: (sound: Sound) => void;
}

export function createRide({ cues, hinge, acting, logs, gauge, spray, report, hear }: Parts) {
  const { goal } = acting;

  /** Runs until it is out of sight, sooner once `hurried`. */
  return function* ride(hurried: () => boolean) {
    report.free();
    cues.close = 0.6;
    cues.shake = 1.5;
    cues.rain = 1;
    hear('burst');
    acting.soak(0.7);
    // One log is its boat. The rest go on their own
    const boat = logs.inCourse(1) ?? logs.inCourse(0) ?? logs.inCourse(2) ?? logs.take(1);
    for (const log of logs.all) {
      if (log !== boat && log.state === 'set') {
        // The top one high to the left, the one under it hard and flat to the right
        const top = log.slot === 2;
        logs.free(log, top ? [-2.7, 4.1, 0.5] : [3.3, 2.1, 1], top ? 7 : -3);
      }
    }
    boat.state = 'held';
    for (const way of [-1, 1]) {
      const from = [DAM.x + way * 0.3, logs.bed + 0.3, DAM.z + 0.05] as const;
      spray.splash(from, [way * 2.1, 2.6, 1.2], 1.3, 0.04);
      spray.splash(from, [way * 1.2, 1.7, 0.7], 1, 0.014, 1);
      // And a fan of it behind the rider's back
      const behind = [DAM.x + way * 0.2, logs.bed + 0.55, DAM.z - 0.45] as const;
      spray.splash(behind, [way * 0.9, 3.9, 0.1], 1.1, 0.038);
    }
    acting.pose('shock', {}, 2);

    const lip = DEPTH / 2 + 0.3;
    let z = DAM.z - 0.1;
    let y = logs.courseAt(1)[1];
    let fast = 0.3;
    let up = 0.5;
    let time = 0;
    let past = false;
    let over = false;
    let spurt = 0.1;
    let side = 1;
    while (y > -4.2) {
      const dt = (yield* coroutines.nextFrame()) * (past && hurried() ? 2.5 : 1);
      time += dt;
      // The lake runs off sooner than the gorge alone would let it
      cues.dry = 0.011;
      spurt -= dt;
      if (spurt < 0 && time < 1.5) {
        // Off the gorge's walls, clear of the rider
        spurt = 0.09;
        side = -side;
        const from = [DAM.x + side * 0.42, logs.bed + 0.2, Math.min(z + 0.25, lip)] as const;
        spray.splash(from, [side * 1.6, 2.1, 0.9], 0.9, 0.034);
      }
      if (time > 0.3 && !past) acting.pose('ride', { headRoll: Math.sin(time * 7) * 0.12 });
      fast = Math.min(fast + dt * (z < lip ? 1.5 : 0.7), 1.75);
      z += fast * dt;
      if (z < lip) {
        const level = Math.max(gauge.levelAt(z), logs.bed - 0.1) + 0.06;
        up += ((level - y) * 95 - up * 9) * dt;
        y += up * dt;
        // Done lights up just before the log is on it, and is read before it falls
        if (z > DONE.z - 0.72) cues.lit = 1;
        if (z > DONE.z - 0.42 && !hinge.down) {
          cues.hold = 0.2;
          cues.tempo = 0.62;
          cues.shake = 0.8;
          cues.close = 0;
          hinge.fall();
          up = 1.5;
          report.done();
          hear('done');
        }
      } else {
        if (!past) {
          past = true;
          report.announce();
          up = 0.95;
          acting.pose('ride', { jaw: 1, brow: -1.2, lids: -0.1 }, 1.4);
        }
        // Slow while it hangs there, and no slower than it must be on the way down
        if (y < 0) cues.tempo = 1;
        up -= 5.8 * dt;
        y += up * dt;
        if (y < -1.7 && !over) {
          over = true;
          report.restart();
        }
      }
      const rock = Math.sin(time * 9) * 0.07;
      const bow = Math.sin(time * 6.1) * 0.12;
      // It swings round on its way out, until it lies across under its rider's knees
      const turned = Math.min(Math.max((z - DAM.z) / 0.55, 0), 1);
      const yaw = Math.PI * 1.05 - (1 - turned) ** 2 * 1.1;
      // And rides up on the button
      const high = y + turned * 0.2;
      logs.hold(boat, [DAM.x + bow * 0.3, high, z + 0.12 + turned * 0.2], rock * 0.8, yaw + bow);
      Object.assign(goal, {
        x: DAM.x + bow * 0.3,
        y: high + boat.radius - 0.16,
        z: z - 0.1,
        roll: rock,
        pitch: past ? Math.min((z - lip) * 0.5, 0.5) : -0.08,
        yaw: bow,
      });
    }
    boat.state = 'gone';
    cues.tempo = 1;
    Object.assign(goal, { roll: 0, pitch: 0, yaw: 0 });
  };
}
