// What happens: the river comes, the beaver dams it at 99 %, the lake swallows the village and the
// percentage runs backwards, until the dam gives and carries the beaver through Done

import * as coroutines from '@typegpu/kit/coroutines';
import type { Acting, PoseName, Stance } from './acting.ts';
import type { Gauge } from './gauge.ts';
import { SLOTS, type Log, type Logs } from './logs.ts';
import { DONE } from './models.ts';
import { DAM, DEPTH } from './relief.ts';
import type { Signs } from './signs.ts';
import type { Spray } from './spray.ts';

const UPDATES = 214;
/** Where it stands: in the river, behind its dam. */
const HOME = { x: DAM.x, z: DAM.z - 0.5 } as const;
/** Seconds the finished dam holds when nobody meddles. */
const HOLDS = 3.1;
/** How many times the usual river must get past the dam to tear it down, and for how long. */
const TEARS = { flow: 1.75, seconds: 0.4 } as const;
/** What is said once this many percent are lost, each for a while before the next. */
const WAITS = [
  [0, 'About 1 second remaining'],
  [1.2, 'About 12 minutes remaining'],
  [6, 'About 3 hours remaining'],
  [15, 'About 2 days remaining'],
  [30, 'About 6 years remaining'],
  [62, 'Please do not turn off the river'],
] as const;
const SAYS = 0.75;

interface Parts {
  readonly acting: Acting;
  readonly logs: Logs;
  readonly gauge: Gauge;
  readonly spray: Spray;
  readonly signs: Signs;
  readonly hear: (
    sound: 'slam' | 'pat' | 'burst' | 'giggle' | 'creak' | 'done' | 'land',
    at?: number,
  ) => void;
}

export function createStory({ acting, logs, gauge, spray, signs, hear }: Parts) {
  const scheduler = coroutines.create();
  /** What the scene reads each frame. */
  const stage = {
    /** The camera's way in, from 0 to 1, and how hard it shakes. */
    close: 0,
    shake: 0,
    /** The rain, over the usual, and the share of ground and water a step puts back. */
    rain: 1,
    heal: 0,
    dry: 0,
    /** A push down on the water: x, z, radius and world units. */
    push: [0, 0, 0.3, 0] as [number, number, number, number],
    /** The Done button's turn, and how lit it is. */
    button: 0,
    lit: 0,
    /** Runs true for one frame when the river must start again from the cloud. */
    fresh: false,
    percent: 0,
  };
  /** Where the pointer is, in the beaver's sight, or undefined. */
  let seen: readonly [number, number, number] | undefined;
  let tickled = false;
  let held: Log | undefined;
  let patience = 1;
  let update = 1;
  let best = 0;
  /** The last wait told, and for how long. */
  let told = 0;
  let telling = 0;
  let walking = 0;
  let turnTo: number | undefined;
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
    spray.splash([x - 0.2, y + 0.05, z + 0.02], [-0.5, 1.7 * strength, 1], 1.1 * strength, 0.02);
    spray.splash([x + 0.2, y + 0.05, z + 0.02], [0.5, 1.7 * strength, 1], 1.1 * strength, 0.02);
    spray.splash([x, y + 0.1, z + 0.08], [0, 1.2, 0.7], 1.1, 0.011, 1);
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
      const { up } = { up: logs.courseAt(slot)[1] };
      rest(
        'slam',
        { leftY: 0.12 + (up - logs.bed) * 0.62, rightY: 0.12 + (up - logs.bed) * 0.62 },
        2.3,
      );
      yield* coroutines.seconds(0.085);
      if (held) logs.set(held);
      held = undefined;
      impact(slot, slot === 0 ? 1.25 : 0.85);
      if (yield* wait(0.2)) return;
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

  function* burst() {
    stage.close = 0.62;
    hear('burst');
    stage.shake = 1.5;
    drop();
    // One log is its boat. The rest go on their own
    const boat = logs.inCourse(1) ?? logs.inCourse(0) ?? logs.inCourse(2) ?? logs.take(1);
    for (const log of logs.all) {
      if (log !== boat && log.state === 'set') {
        const way = log.slot === 2 ? -1 : 1;
        logs.free(log, [way * 1.5, 3.4 + log.slot * 0.5, 0.9], way * -5);
      }
    }
    boat.state = 'held';
    for (const way of [-1, 0, 1]) {
      spray.splash(
        [DAM.x + way * 0.25, logs.bed + 0.35, DAM.z + 0.05],
        [way * 1.3, 2.5, 1.9],
        1.5,
        0.045,
      );
    }
    spray.splash([DAM.x, logs.bed + 0.4, DAM.z + 0.1], [0, 2, 1.4], 1.5, 0.017, 1);
    rest('shock', {}, 2);

    let z = DAM.z + 0.05;
    let y = logs.courseAt(1)[1];
    let fast = 0.35;
    let up = 0.5;
    let time = 0;
    let past = false;
    let spurt = 0.1;
    while (y > -5.5) {
      const dt = yield* coroutines.nextFrame();
      tickled = false;
      time += dt;
      const lip = DEPTH / 2 + 0.3;
      stage.dry = 0.007;
      spurt -= dt;
      if (spurt < 0 && time < 1.5) {
        spurt = 0.13;
        const side = Math.sin(time * 40) * 0.25;
        const front = Math.min(z + 0.2, lip);
        spray.splash([DAM.x + side, logs.bed + 0.25, front], [side * 4, 1.9, 1.5], 1.1, 0.036);
      }
      if (time > 0.32 && !past) rest('ride', { headRoll: Math.sin(time * 7) * 0.12 });
      fast = Math.min(fast + dt * (z < lip ? 1.5 : 0.7), 1.75);
      z += fast * dt;
      if (z < lip) {
        const level = Math.max(gauge.levelAt(z), logs.bed - 0.1) + 0.06;
        up += ((level - y) * 95 - up * 9) * dt;
        y += up * dt;
        if (z > DONE.z - 0.32 && stage.lit === 0) {
          stage.lit = 1;
          signs.say('title', 'Done');
          signs.say('wait', 'About 0 seconds remaining');
        }
        if (z > DONE.z - 0.24) turnTo = 1.75;
      } else {
        if (!past) {
          past = true;
          up = 0.75;
          hear('done');
          spray.splash([DAM.x, 0.25, lip], [0, 1.9, 1.7], 1.4, 0.026);
          rest('ride', { jaw: 1, brow: -1.2, lids: -0.1 }, 1.4);
        }
        up -= 5.4 * dt;
        y += up * dt;
      }
      const rock = Math.sin(time * 9) * 0.09;
      const bow = Math.sin(time * 6.1) * 0.13;
      logs.hold(boat, [DAM.x + bow * 0.3, y, z], rock, bow);
      at(DAM.x + bow * 0.3, y + boat.radius - 0.17, z - 0.03);
      goal.roll = rock;
      goal.pitch = past ? Math.min((z - lip) * 0.5, 0.5) : -0.08;
      goal.yaw = bow;
    }
    boat.state = 'gone';
    goal.roll = 0;
    goal.pitch = 0;
    goal.yaw = 0;
  }

  /** Puts right what is missing, a little quicker each time, once it has seen who did it. */
  function* repair(slot: number) {
    rest('glare', {}, 0.55);
    if (yield* wait(0.25 + 0.75 * patience)) return;
    patience = Math.max(patience * 0.72, 0.16);
    yield* build(slot, 1 + (1 - patience) * 0.9);
  }

  const empty = () => {
    for (let slot = 0; slot < SLOTS; slot++) if (!logs.inCourse(slot)) return slot;
    return undefined;
  };

  /** Minds the dam until it goes. */
  function* tend() {
    let torn = 0;
    let stood = 0;
    let idle = 0;
    for (;;) {
      const slot = empty();
      if (slot !== undefined) {
        // It can't mend what the flood already runs through
        const work = scheduler.start(repair(slot));
        while (!work.done) {
          const dt = yield* coroutines.nextFrame();
          torn = gauge.through > TEARS.flow || gauge.out > TEARS.flow ? torn + dt : 0;
          if (torn > TEARS.seconds) {
            work.cancel();
            return;
          }
        }
        stood = Math.min(stood, HOLDS - 2.5);
        idle = 0;
        continue;
      }
      if (idle <= 0) {
        rest('smug', {}, 0.7);
        idle = 1;
      }
      const dt = yield* coroutines.nextFrame();
      if (tickled) {
        yield* giggle();
        idle = 0;
        continue;
      }
      torn = gauge.out > TEARS.flow ? torn + dt : 0;
      stood += dt;
      stage.close = 0.55 * Math.max(1 - stood / 3, 0);
      if (torn > TEARS.seconds) return;
      if (stood > HOLDS - 1.25) {
        // The dam groans, and it knows
        hear('creak');
        rest('brace', {}, 1);
        stage.close = 0.8;
        for (let left = 1.25; left > 0;) {
          left -= yield* coroutines.nextFrame();
          logs.tremble(1 - left / 1.25);
          if (empty() !== undefined) break;
          if (left < 0.4) rest('shock', {}, 1);
        }
        logs.tremble(0);
        return;
      }
    }
  }

  /** Lands with a log, just in time. */
  function* arrive() {
    let y = 5.6;
    let fast = 0;
    at(HOME.x, y, HOME.z);
    rest('ride', { sit: 0, smile: 0.4 });
    acting.jump();
    held = logs.take(0);
    rest('hoist', { headPitch: 0.25 });
    while (y > logs.bed) {
      const dt = yield* coroutines.nextFrame();
      fast += 11 * dt;
      y = Math.max(y - fast * dt, logs.bed);
      at(HOME.x, y, HOME.z);
    }
    stage.shake = 0.9;
    stage.push = [HOME.x, HOME.z, 0.4, 0.08];
    spray.splash([HOME.x, logs.bed + 0.1, HOME.z + 0.2], [0, 1.3, 0.3], 1.3, 0.016, 1);
    hear('land');
    rest('hoist', { crouch: 0.22, headPitch: 0.2, lids: 0.8 }, 1.6);
    yield* coroutines.seconds(0.14);
    rest('hoist');
  }

  function* round(first: boolean) {
    signs.say('bar', `Update ${update} of ${UPDATES}`);
    signs.say('title', 'Installing Meander');
    signs.say('wait', 'About 3 minutes remaining');
    if (first) {
      at(HOME.x, logs.bed, HOME.z);
      held = logs.take(0);
      rest('hoist');
      acting.jump();
    } else {
      yield* coroutines.when(() => stage.percent > 55);
      yield* arrive();
    }

    stage.close = 0.35;
    let ready = true;
    while (gauge.percent < 98.4) {
      yield* coroutines.nextFrame();
      if (stage.percent > 90) stage.close = 0.85;
      if (tickled) {
        yield* giggle();
        ready = false;
        rest('smug');
      }
      if (gauge.percent > 99.8) break;
    }
    stage.close = 1;
    yield* build(0, 1.15, ready);
    stage.rain = 3.2;
    rest('stare');
    yield* wait(1.05);
    for (let slot = 1; slot < SLOTS; slot++) if (!logs.inCourse(slot)) yield* build(slot, 1.25);
    yield* pat(3);
    yield* tend();
    yield* burst();

    signs.say('wait', `Restarting to finish update ${update + 1}`);
    stage.close = 0;
    stage.rain = 1;
    yield* coroutines.seconds(1.5);
    logs.clear();
    // The landscape heals and dries while nobody is on it
    turnTo = 0;
    yield* coroutines.seconds(1.1, (t) => {
      stage.heal = 0.06 + t * 0.1;
      stage.dry = 0.05 + t * 0.2;
      stage.lit = 1 - t;
      stage.rain = 0;
    });
    Object.assign(stage, { heal: 0, dry: 0, rain: 1, fresh: true, percent: 0 });
    gauge.reset();
    patience = 1;
    best = 0;
    told = 0;
    update = (update % UPDATES) + 1;
  }

  function* play() {
    for (let first = true; ; first = false) yield* round(first);
  }
  scheduler.start(play());

  return {
    stage,

    tickle() {
      tickled = true;
    },
    /** Where the pointer is, for its eyes to follow. */
    watch(point: readonly [number, number, number] | undefined) {
      seen = point;
    },
    /** Whether the beaver sits on its log, out of reach. */
    get riding() {
      return goal.sit > 0.5;
    },

    update(dt: number) {
      stage.fresh = false;
      stage.push[3] = 0;
      scheduler.run(dt);

      // Its eyes follow the pointer, then its head
      const eyes = acting.toWorld(0, 0.8, 0.2);
      let across = goal.sit > 0.5 ? 0 : -0.12;
      let upward = 0.25;
      if (seen) {
        across = Math.min(Math.max((seen[0] - eyes[0]!) * 0.55, -1), 1);
        upward = Math.min(Math.max((seen[1] - eyes[1]!) * 0.55, -0.8), 0.8);
      } else if (!logs.standing && stage.percent < 97 && goal.sit < 0.5) {
        // Upstream, where the river comes from
        across = -0.75;
        upward = -0.25;
      }
      goal.lookX = across * 0.62;
      goal.lookY = upward * 0.8;
      goal.headYaw = across * 0.5;
      acting.update(dt, walking);

      if (held) {
        const left = acting.toWorld(now.leftX, now.leftY + 0.05, now.leftZ);
        const right = acting.toWorld(now.rightX, now.rightY + 0.05, now.rightZ);
        const middle = [0, 1, 2].map((k) => (left[k]! + right[k]!) / 2);
        const tilt = Math.atan2(right[1]! - left[1]!, right[0]! - left[0]!);
        logs.hold(held, middle, tilt, 0);
      }

      // The button falls on its hinge, with a bounce, and stands up again
      if (turnTo !== undefined) {
        spinning += ((turnTo - swing) * (turnTo > 0 ? 130 : 45) - spinning * 7) * dt;
        swing += spinning * dt;
      }
      stage.button = swing;
      stage.shake *= Math.exp(-dt * 6.5);

      // Quick to follow the river in, and slow to give up what the lake takes back
      const dammed = logs.standing > 0;
      const rate = gauge.percent < stage.percent ? (dammed ? 0.5 : 1.5) : dammed ? 0.8 : 11;
      stage.percent += (gauge.percent - stage.percent) * (1 - Math.exp(-dt * rate));
      const whole = stage.lit > 0.5 ? 100 : Math.min(Math.floor(stage.percent), 99);
      signs.say('percent', `${whole}%`);
      best = Math.max(best, stage.percent);
      if (dammed && !stage.lit) {
        const lost = best - stage.percent;
        const next = WAITS[told + 1];
        const back = WAITS[told]![0] - 5;
        telling += dt;
        if (telling > SAYS && ((next && lost > next[0]) || lost < back)) {
          told += lost < back ? -1 : 1;
          telling = 0;
        }
        signs.say('wait', WAITS[told]![1]);
      }
    },
  };
}

export type Story = ReturnType<typeof createStory>;
