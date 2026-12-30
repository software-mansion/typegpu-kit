// What happens: the river comes, the beaver dams it at 99 %, the lake swallows the village and the
// percentage runs backwards, until the dam gives and carries the beaver through Done

import * as coroutines from '@typegpu/kit/coroutines';
import type { Acting, PoseName, Stance } from './acting.ts';
import type { Sound } from './audio.ts';
import type { Gauge } from './gauge.ts';
import { SLOTS, type Log, type Logs } from './logs.ts';
import { DONE } from './models.ts';
import { DAM, DEPTH } from './relief.ts';
import type { Report } from './report.ts';
import type { Spray } from './spray.ts';

/** Where it stands: in the river, behind its dam. */
const HOME = { x: DAM.x, z: DAM.z - 0.5 } as const;
/** Where it drops in, on the bank. */
const BANK = 1.05;
/** The percentage at which it drops in, and the one it has been waiting for. */
const CUE = { enter: 60, dam: 96.6 } as const;
/** Seconds without headway before the ground heals and the rain comes home. */
const STALLS = 4;
/** The dam gives once the lake stands this far over its bed and the last line has been read, and
 * after so many seconds anyway. */
const HOLDS = { lake: 0.46, read: 1.4, most: 3 } as const;
/** How many times the usual river must get past the dam to tear it down, and for how long. */
const TEARS = { flow: 1.75, seconds: 0.4 } as const;

interface Parts {
  readonly scheduler: coroutines.Coroutines;
  readonly acting: Acting;
  readonly logs: Logs;
  readonly gauge: Gauge;
  readonly spray: Spray;
  readonly report: Report;
  readonly height: (x: number, z: number) => number;
  readonly hear: (sound: Sound, at?: number) => void;
}

export function createStory(parts: Parts) {
  const { scheduler, acting, logs, gauge, spray, report, height, hear } = parts;
  /** What the scene reads each frame. */
  const stage = {
    /** The camera's way in, from 0 to 1, and how hard it shakes. */
    close: 0,
    shake: 0,
    /** Real seconds that all but stand still, and how fast time runs otherwise. */
    hold: 0,
    tempo: 1,
    /** The rain, over the usual, and the share of ground and water a step puts back. */
    rain: 1,
    heal: 0,
    dry: 0,
    /** A push down on the water: x, z, radius and world units, which the scene takes. */
    push: [0, 0, 0.3, 0] as [number, number, number, number],
    /** The Done button's turn, and how lit it is. */
    button: 0,
    lit: 0,
    /** Runs true for one frame when the river must start again from the cloud. */
    fresh: false,
  };
  /** Where the pointer is, in the beaver's sight, or undefined. */
  let seen: readonly [number, number, number] | undefined;
  let tickled = false;
  let held: Log | undefined;
  let patience = 1;
  let walking = 0;
  /** Seconds it still shakes its head. */
  let refusing = 0;
  /** Seconds it still looks up at what the dialog says. */
  let reading = 0;
  /** Whether someone pressed the lit Done and wants the next update. */
  let hurry = false;
  let turnTo = 0;
  let swing = 0;
  let spinning = 0;

  const { goal, now } = acting;
  const at = (x: number, y: number, z: number) => Object.assign(goal, { x, y, z });
  const rest = (name: PoseName, changes: Partial<Stance> = {}, pace = 1) =>
    acting.pose(name, changes, pace);

  const drop = () => {
    if (held) logs.free(held, [0.5, 2.4, -0.6], 3);
    held = undefined;
  };

  function* giggle() {
    tickled = false;
    drop();
    hear('giggle');
    const { x, y, z } = goal;
    rest('giggle', {}, 1.3);
    yield* coroutines.seconds(1.35, (t) => {
      goal.roll = Math.sin(t * 34) * 0.09 * (1 - t);
      goal.headRoll = Math.sin(t * 27) * 0.16 * (1 - t);
      at(x + Math.sin(t * 30) * 0.02, y, z);
    });
    goal.roll = 0;
    patience = Math.min(patience + 0.15, 1);
  }

  /** Waits, and returns true after a tickle, which made it lose what it held. */
  function* wait(seconds: number) {
    let left = seconds;
    while (left > 0) {
      left -= yield* coroutines.nextFrame();
      if (tickled) {
        yield* giggle();
        return true;
      }
    }
    return false;
  }

  const impact = (slot: number, strength: number) => {
    const [x, y, z] = logs.courseAt(slot);
    for (const side of [-1, 1]) {
      const from = [x + side * 0.2, y + 0.05, z + 0.02] as const;
      spray.splash(from, [side * 0.9, 1.6 * strength, 0.9], 0.9 * strength, 0.017, 0, 0.4);
    }
    stage.push = [x, z - 0.2, 0.42, 0.1 * strength];
    stage.shake = Math.max(stage.shake, strength);
    hear('slam', slot);
  };

  /** Brings a log down on the dam. Starts again if it is made to drop it. */
  function* build(slot: number, pace: number, ready = false) {
    let inPaws = ready;
    for (;;) {
      if (!inPaws) {
        rest('fetch', {}, pace);
        if (yield* wait(0.3 / pace)) continue;
        held = logs.take(slot);
        rest('hoist', { smile: 0.1, brow: 0.6 }, pace);
        if (yield* wait(0.36 / pace)) continue;
      }
      inPaws = false;
      rest('windup', {}, pace * 1.2);
      if (yield* wait(0.19 / pace)) continue;
      const low = 0.12 + (logs.courseAt(slot)[1] - logs.bed) * 0.62;
      rest('slam', { leftY: low, rightY: low }, 2.3);
      yield* coroutines.seconds(0.085);
      if (held) logs.set(held);
      held = undefined;
      impact(slot, slot === 0 ? 1.25 : 0.85);
      return;
    }
  }

  /** Pats the top of the dam, as one does. */
  function* pat(times: number) {
    for (let k = 0; k < times; k++) {
      rest('stare', { leftY: 0.62, rightY: 0.62, lids: 0.4, headPitch: 0.1 }, 1.4);
      if (yield* wait(0.13)) return;
      rest('stare', { leftY: 0.47, rightY: 0.47, lids: 0.5, headPitch: 0.16 }, 1.8);
      if (yield* wait(0.11)) return;
      hear('pat');
      stage.shake = Math.max(stage.shake, 0.12);
    }
  }

  /** Drops onto the bank with a log, has a look at you, and waddles down into the river. */
  function* enter() {
    const x = HOME.x + BANK;
    const ground = height(x, HOME.z);
    let y = ground + 3;
    let fast = 5;
    at(x, y, HOME.z);
    rest('hoist', { crouch: -0.04, lids: -0.05 });
    acting.soak(0);
    acting.jump();
    held = logs.take(0);
    while (y > ground) {
      const dt = yield* coroutines.nextFrame();
      fast += 16 * dt;
      y = Math.max(y - fast * dt, ground);
      at(x, y, HOME.z);
    }
    stage.shake = 0.7;
    hear('land');
    spray.splash([x, ground + 0.05, HOME.z + 0.2], [0, 0.9, 0.3], 1.1, 0.015, 1);
    rest('hoist', { crouch: 0.2, headPitch: 0.12, lids: 0.7 }, 1.6);
    yield* coroutines.seconds(0.12);
    rest('hoist', { lids: 0.35, smile: 0 });
    walking = 7;
    yield* coroutines.seconds(0.5, (t) => {
      const to = x - BANK * t;
      at(to, Math.max(height(to, HOME.z), logs.bed), HOME.z);
      goal.yaw = -0.5 * Math.sin(Math.PI * t);
    });
    walking = 0;
    goal.yaw = 0;
    at(HOME.x, logs.bed, HOME.z);
    stage.push = [HOME.x, HOME.z, 0.4, 0.05];
  }

  function* burst() {
    report.free();
    stage.close = 0.6;
    stage.shake = 1.5;
    stage.rain = 1;
    hear('burst');
    drop();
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
    rest('shock', {}, 2);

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
      const dt = (yield* coroutines.nextFrame()) * (hurry && past ? 2.5 : 1);
      tickled = false;
      time += dt;
      // The lake runs off sooner than the gorge alone would let it
      stage.dry = 0.011;
      spurt -= dt;
      if (spurt < 0 && time < 1.5) {
        // Off the gorge's walls, clear of the rider
        spurt = 0.09;
        side = -side;
        const from = [DAM.x + side * 0.42, logs.bed + 0.2, Math.min(z + 0.25, lip)] as const;
        spray.splash(from, [side * 1.6, 2.1, 0.9], 0.9, 0.034);
      }
      if (time > 0.3 && !past) rest('ride', { headRoll: Math.sin(time * 7) * 0.12 });
      fast = Math.min(fast + dt * (z < lip ? 1.5 : 0.7), 1.75);
      z += fast * dt;
      if (z < lip) {
        const level = Math.max(gauge.levelAt(z), logs.bed - 0.1) + 0.06;
        up += ((level - y) * 95 - up * 9) * dt;
        y += up * dt;
        // Done lights up just before the log is on it, and is read before it falls
        if (z > DONE.z - 0.72) stage.lit = 1;
        if (z > DONE.z - 0.42 && turnTo === 0) {
          stage.hold = 0.2;
          stage.tempo = 0.62;
          stage.shake = 0.8;
          stage.close = 0;
          turnTo = 1.75;
          up = 1.5;
          report.done();
          hear('done');
        }
      } else {
        if (!past) {
          past = true;
          report.announce();
          up = 0.95;
          rest('ride', { jaw: 1, brow: -1.2, lids: -0.1 }, 1.4);
        }
        // Slow while it hangs there, and no slower than it must be on the way down
        if (y < 0) stage.tempo = 1;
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
      at(DAM.x + bow * 0.3, high + boat.radius - 0.16, z - 0.1);
      goal.roll = rock;
      goal.pitch = past ? Math.min((z - lip) * 0.5, 0.5) : -0.08;
      goal.yaw = bow;
    }
    boat.state = 'gone';
    stage.tempo = 1;
    Object.assign(goal, { roll: 0, pitch: 0, yaw: 0 });
  }

  /** Waits for the river to come so far, and helps it when someone led it astray. */
  function* arrives(percent: number, each?: () => Generator<coroutines.Wait, void, number>) {
    let best = 0;
    let stalled = 0;
    while (gauge.percent < percent) {
      const dt = yield* coroutines.nextFrame();
      stalled = gauge.percent > best ? 0 : stalled + dt;
      best = Math.max(best, gauge.percent);
      stage.heal = stalled > STALLS ? 0.03 : 0;
      if (each) yield* each();
    }
    stage.heal = 0;
  }

  /** Puts right what is missing, a little quicker each time, once it has seen who did it. */
  function* repair() {
    rest('glare', {}, 0.55);
    if (yield* wait(0.25 + 0.75 * patience)) return;
    patience = Math.max(patience * 0.72, 0.16);
    const slot = empty();
    if (slot !== undefined) yield* build(slot, 1 + (1 - patience) * 0.9);
    yield* wait(0.2);
  }

  const empty = () => {
    for (let slot = 0; slot < SLOTS; slot++) if (!logs.inCourse(slot)) return slot;
    return undefined;
  };

  /** Minds the dam until it goes. */
  function* tend() {
    let torn = 0;
    let stood = 0;
    let settled = false;
    let read = false;
    for (;;) {
      if (empty() !== undefined) {
        // It can't mend what the flood already runs through
        const work = scheduler.start(repair());
        while (!work.done) {
          const dt = yield* coroutines.nextFrame();
          torn = gauge.through > TEARS.flow || gauge.out > TEARS.flow ? torn + dt : 0;
          if (torn > TEARS.seconds) {
            work.cancel();
            return;
          }
        }
        stood = 0;
        settled = false;
        continue;
      }
      if (!settled) rest('smug', {}, 0.7);
      settled = true;
      const dt = yield* coroutines.nextFrame();
      if (tickled) {
        yield* giggle();
        settled = false;
        continue;
      }
      torn = gauge.out > TEARS.flow ? torn + dt : 0;
      stood += dt;
      if (torn > TEARS.seconds) return;
      if (report.told > 0 && !read) {
        // It reads the last line too, and agrees with it
        read = true;
        reading = 0.5;
        rest('smug', { lids: 0.05, brow: -0.7, headPitch: -0.24 }, 1.3);
        yield* wait(0.55);
        yield* pat(1);
        settled = false;
        continue;
      }
      const full = gauge.lake > logs.bed + HOLDS.lake && report.told > HOLDS.read;
      if (full || stood > HOLDS.most) {
        // The dam groans, and it knows
        hear('creak');
        rest('brace', {}, 1);
        for (let left = 0.95; left > 0;) {
          left -= yield* coroutines.nextFrame();
          if (left < 0.6 && stage.close === 0) {
            stage.close = 0.7;
            report.hush();
          }
          logs.tremble(1 - left / 0.95);
          if (empty() !== undefined) break;
          if (left < 0.4) rest('shock', {}, 1);
        }
        logs.tremble(0);
        return;
      }
    }
  }

  function* round() {
    hurry = false;
    report.begin();
    stage.close = 0;
    yield* arrives(CUE.enter);
    yield* enter();

    stage.close = 0.2;
    let ready = true;
    yield* arrives(CUE.dam, function* () {
      if (!tickled) return;
      yield* giggle();
      ready = false;
      rest('smug');
    });
    // In for the face it makes, and out again for what it did
    stage.close = 0.82;
    yield* build(0, 1.25, ready);
    report.dam();
    stage.rain = 3.3;
    yield* coroutines.seconds(0.16);
    rest('stare', {}, 0.8);
    // Closer still, and one blink, unless someone has the log out already
    let blinked = false;
    for (let stared = 0; stared < 1.5 && logs.inCourse(0);) {
      stared += yield* coroutines.nextFrame();
      if (tickled) yield* giggle();
      if (stared > 0.3) stage.close = 1;
      if (stared > 0.85 && !blinked) {
        blinked = true;
        acting.blink();
      }
    }
    stage.close = 0;
    yield* wait(0.32);
    report.regret();
    for (let slot = 0; slot < SLOTS; slot++) {
      if (logs.inCourse(slot)) continue;
      yield* build(slot, 1.6);
      yield* wait(0.12);
    }
    yield* pat(2);
    yield* tend();
    yield* burst();

    stage.close = 0;
    yield* coroutines.seconds(hurry ? 0.05 : 0.35);
    logs.clear();
    // The landscape heals and dries while nobody is on it
    turnTo = 0;
    yield* coroutines.seconds(0.75, (t) => {
      stage.heal = 0.07 + t * 0.14;
      stage.dry = 0.03 + t * 0.2;
      stage.lit = 1 - t;
      stage.rain = 0;
    });
    Object.assign(stage, { heal: 0, dry: 0, rain: 1, fresh: true });
    gauge.reset();
    patience = 1;
  }

  function* play() {
    for (;;) yield* round();
  }
  at(HOME.x, 9, HOME.z);
  acting.jump();
  scheduler.start(play());

  return {
    stage,

    tickle() {
      tickled = true;
    },
    /** Someone pressed Done, which works only once it is lit. */
    pressDone() {
      if (stage.lit > 0) {
        hurry = true;
        return;
      }
      spinning += 5;
      refusing = 0.9;
      hear('pat');
    },
    /** Where the pointer is, for its eyes to follow. */
    watch(point: readonly [number, number, number] | undefined) {
      seen = point;
    },

    update(dt: number) {
      stage.fresh = false;
      scheduler.run(dt);

      // Its eyes follow the pointer, then its head
      const eyes = acting.toWorld(0, 0.8, 0.2);
      let across = goal.sit > 0.5 ? 0 : -0.12;
      let upward = 0.25;
      reading -= dt;
      if (reading > 0) {
        across = -1.1;
        upward = 0.75;
      } else if (seen) {
        across = Math.min(Math.max((seen[0] - eyes[0]!) * 0.55, -1), 1);
        upward = Math.min(Math.max((seen[1] - eyes[1]!) * 0.55, -0.8), 0.8);
      } else if (!logs.standing && report.percent > 92 && report.percent < 98) {
        // Upstream, where the river comes from
        across = -0.75;
        upward = -0.25;
      }
      refusing = Math.max(refusing - dt, 0);
      goal.lookX = across * 0.62;
      goal.lookY = upward * 0.8;
      goal.headYaw = across * 0.5 + Math.sin(refusing * 24) * Math.min(refusing, 0.4);
      acting.update(dt, walking);

      if (held) {
        const left = acting.toWorld(now.leftX, now.leftY + 0.05, now.leftZ);
        const right = acting.toWorld(now.rightX, now.rightY + 0.05, now.rightZ);
        const middle = [0, 1, 2].map((k) => (left[k]! + right[k]!) / 2);
        const tilt = Math.atan2(right[1]! - left[1]!, right[0]! - left[0]!);
        logs.hold(held, middle, tilt, 0);
      }

      // The button falls on its hinge, with a bounce, and stands up again
      const pieces = Math.max(1, Math.ceil(dt * 120));
      for (let k = 0; k < pieces; k++) {
        spinning += ((turnTo - swing) * (turnTo > 0 ? 130 : 90) - spinning * 7) * (dt / pieces);
        swing += spinning * (dt / pieces);
      }
      if (Math.abs(spinning) + Math.abs(turnTo - swing) < 1e-4) {
        swing = turnTo;
        spinning = 0;
      }
      stage.button = swing;
      stage.shake *= Math.exp(-dt * 6.5);
      report.follow(dt, gauge.percent);
    },
  };
}

export type Story = ReturnType<typeof createStory>;
