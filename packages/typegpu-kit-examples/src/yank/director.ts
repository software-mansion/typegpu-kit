// Who pulls the cloth and when: the pointer's hand, or the idle one that shows the trick, the slow
// motion round a yank, and the laying of the next wallpaper. Plain numbers, no GPU

import { clock } from '@typegpu/kit';
import { PACE } from './screen.ts';
import { PLAYERS, type V3 } from './stage.ts';
import { sweepAt } from './sweep.ts';

export type Phase = 'rest' | 'tug' | 'held' | 'slack' | 'whip' | 'after' | 'lift' | 'lay' | 'drop';

/** How the cloth is to be taken hold of this frame. */
export type Take =
  | { readonly by: 'handle' }
  | { readonly by: 'hem' }
  | { readonly by: 'ray'; readonly origin: V3; readonly direction: V3 };

/** Seconds of the viewer's time each phase lasts. */
const LASTS = {
  rest: 0.3,
  tug: 0.7,
  slack: 5,
  after: 4.6,
  spill: 2.1,
  lift: 0.45,
  lay: 1.05,
  drop: 0.75,
};
/** Seconds after the last touch before the idle hand pulls again. */
const PATIENCE = 6;
/** Where the idle hand tugs and yanks, towards the viewer and to the right. */
const AWAY: V3 = [0.5, -0.02, 0.866];
/** The idle hand's slow pull, which takes everything with it, in metres per second. */
const SLOW = 1.35;
/** Of every so many idle rounds, the second is too slow. */
const FAILS_EVERY = 3;
/** Seconds of its own time the slow pull lasts, and how fast time runs once things fall. */
const DRAWN = 2.3;
const FALLING = 0.3;
/** Seconds in which it gathers speed, slowly enough for the cloth to take everything along. */
const GATHERS = 1.4;
/** So many things still standing are as good as none. */
const FEW = 2;
/** Seconds after a slow pull that dropped only some of them until its verdict. */
const PARTLY = 1.6;
/** Seconds a verdict is safe from the next press. */
const READ = 1.4;
/** How fast a yank reaches its speed, in metres per second squared, and how far it goes on. */
const SNATCH = { rate: 160, reach: 5.5 };
/** Seconds after a flick begins in which its top speed still counts. */
const MEASURE = 0.055;
/** Seconds over which a pointer's speed is measured. */
const WINDOW = 0.05;
/** The fastest a pointer pulls, in metres per second. */
const FASTEST = 14;
/** Metres the things hover over the glass while a cloth is laid. */
const HOVER = 0.36;
/** Seconds after a yank until the coin starts to lean. */
const TIRES = 1.2;
/** Seconds a verdict stays after the coin has fallen. */
const LINGERS = 0.9;
/** The share of the drop in which they come down, before they are let go. */
const DOWN = 0.62;

const smooth = (t: number) => t * t * (3 - 2 * t);
const clamp = (x: number, low = 0, high = 1) => Math.min(Math.max(x, low), high);

export interface Tempo {
  /** Speed of the idle hand's yank, in metres per second. */
  pull: number;
  /** How fast time runs during a yank. */
  slow: number;
}

export function createDirector(tempo: Tempo) {
  let phase: Phase = 'rest';
  let since = 0;
  let round = 0;
  /** Seconds since the pointer last touched anything. */
  let quiet = Infinity;
  /** How fast time runs. */
  let scale = 1;
  /** Seconds the cloth moves on by this frame, which come in whole steps, and of the slow pull. */
  let run = 0;
  let drawn = 0;
  /** Some have fallen. */
  let tumbling = false;
  const hand: V3 = [0, 0, 0];
  const goal: V3 = [0, 0, 0];
  const way: V3 = [0, 0, 0];
  /** Where the pointer is on the glass, and the frames it came through: seconds, x and z. */
  const finger: V3 = [0, 0, 0];
  const trail: V3[] = [];
  const heading: V3 = [0, 0, 0];
  let pressed = false;
  /** Whether the pointer let go since the last frame. */
  let released = false;
  /** The fastest the pointer has gone since it took the cloth. */
  let fastest = 0;
  let mine = false;
  let speed = 0;
  /** The speed a yank was measured at. */
  let measured = 0;
  let travelled = 0;
  /** The hand's own speed this frame. */
  let pulling = 0;
  let grip = 0;
  let take: Take | undefined;
  let stack = false;
  let turnedOver = false;
  /** Whether the cloth was yanked away, and whether it is off the glass. */
  let clear = false;
  let off = false;
  /** Whether next to nothing stands any more. */
  let spilt = false;
  /** Seconds since the coin lay down. */
  let settled = 0;

  const enter = (next: Phase) => {
    phase = next;
    since = 0;
  };
  const whip = (velocity: V3, fast: number) => {
    const far = Math.max(Math.hypot(velocity[0], velocity[2]), 1e-4);
    // A yank goes level or a little down, whichever way the pointer came
    way[0] = velocity[0] / far;
    way[1] = -0.02;
    way[2] = velocity[2] / far;
    measured = Math.min(fast, FASTEST);
    travelled = 0;
    enter('whip');
  };
  const reach = (by: Take) => {
    take = by;
    grip = 1;
  };
  /**
   * The pointer's speed over the last `WINDOW` seconds, as its events come unevenly, which leaves
   * its velocity in `heading`.
   */
  const clocked = (dt: number) => {
    trail.push([dt, finger[0], finger[2]]);
    let took = 0;
    let k = trail.length - 1;
    while (k > 0 && took < WINDOW) took += trail[k--]![0];
    const [, x, z] = trail[k]!;
    trail.splice(0, k);
    if (took === 0) return 0;
    heading[0] = (finger[0] - x) / took;
    heading[2] = (finger[2] - z) / took;
    return Math.hypot(heading[0], heading[2]);
  };
  /** The idle hand is too slow this round. */
  const clumsy = () => round % FAILS_EVERY === 1;

  /** Carries the hand on the way it was yanked, until the cloth is well out of the picture. */
  const follow = () => {
    if (grip === 0) return;
    speed = Math.min(speed + SNATCH.rate * run, measured);
    for (let i = 0; i < 3; i++) goal[i] = hand[i]! + way[i]! * speed * run;
    travelled += speed * run;
    if (travelled > SNATCH.reach) grip = 0;
  };

  const phases: Record<Phase, (dt: number) => void> = {
    rest() {
      if (since < LASTS.rest || quiet < PATIENCE) return;
      hand[0] = hand[1] = hand[2] = 0;
      goal[0] = goal[1] = goal[2] = 0;
      reach({ by: 'handle' });
      mine = false;
      drawn = 0;
      enter('tug');
    },
    tug() {
      if (clumsy()) {
        drawn += run;
        const pace = SLOW * smooth(clamp(drawn / GATHERS));
        for (let i = 0; i < 3; i++) goal[i] = goal[i]! + AWAY[i]! * pace * run;
        measured = pace;
        if (drawn > DRAWN) {
          grip = 0;
          enter('after');
        }
        return;
      }
      // A tug that the whole cloth feels, then the yank
      const t = since / LASTS.tug;
      const strain = 0.11 * Math.sin(clamp(t) * Math.PI) ** 2;
      for (let i = 0; i < 3; i++) goal[i] = AWAY[i]! * strain;
      if (t >= 1) whip(AWAY, tempo.pull);
    },
    held(dt) {
      speed = clocked(dt);
      for (let i = 0; i < 3; i++) goal[i] = finger[i]!;
      measured = speed;
      fastest = Math.max(fastest, speed);
      mine = true;
      if (speed > PACE.rides * 1.15) whip(heading, speed);
      else if (released) {
        grip = 0;
        enter('slack');
      }
      released = false;
    },
    slack() {
      // What the pointer dragged off the phone gets its verdict too
      if (spilt || (tumbling && since > PARTLY)) {
        measured = fastest;
        enter('after');
      } else if (since > LASTS.slack) enter('lift');
    },
    whip(dt) {
      if (pressed && since < MEASURE) {
        measured = Math.min(Math.max(measured, clocked(dt)), FASTEST);
      }
      follow();
      if (grip === 0 || (off && travelled > 0.6)) {
        clear = true;
        enter('after');
      }
    },
    after() {
      if (clear) follow();
      const done = spilt
        ? since > LASTS.spill
        : since > LASTS.after || (settled > LINGERS && since > READ);
      if (done) enter('lift');
    },
    lift() {
      if (!clear && since > 0.3) {
        // Whatever is left of the old cloth goes the way of the idle hand's
        if (grip === 0) {
          for (let i = 0; i < 3; i++) hand[i] = goal[i] = 0;
          reach({ by: 'handle' });
        }
        for (let i = 0; i < 3; i++) goal[i] = goal[i]! + AWAY[i]! * 8 * run;
      }
      if (since < LASTS.lift + (clear ? 0 : 0.7)) return;
      clear = false;
      round++;
      stack = true;
      turnedOver = true;
      sweepAt(0, hand);
      sweepAt(0, goal);
      reach({ by: 'hem' });
      enter('lay');
    },
    lay() {
      sweepAt(clamp(since / LASTS.lay), goal);
      if (since < LASTS.lay) return;
      grip = 0;
      enter('drop');
    },
    drop() {
      if (since > LASTS.drop) {
        measured = 0;
        speed = 0;
        enter('rest');
      }
    },
  };

  return {
    hand,
    goal,
    get phase() {
      return phase;
    },
    get since() {
      return since;
    },
    get scale() {
      return scale;
    },
    get grip() {
      return grip;
    },
    get round() {
      return round;
    },
    /** The speed of this round's pull so far, in metres per second. */
    get speed() {
      return measured;
    },
    /** The idle hand is pulling too slowly, and everything is on its way down. */
    get slipping() {
      return phase === 'tug' && clumsy() && drawn > 0.8;
    },
    /** Whether next to nothing stands any more. */
    get spilt() {
      return spilt;
    },
    /** Whether the coin may tire of spinning. */
    get tiring() {
      return phase === 'after' && clear && since > TIRES;
    },
    /** Whether the last yank was the pointer's. */
    get mine() {
      return mine;
    },
    /** How fast the cloth runs over the edge now, in metres per second of its own time. */
    get running() {
      if (phase === 'lay') return 2.2;
      return grip > 0 && phase !== 'lift' ? pulling : 0;
    },
    /** How strongly the glass draws the cloth into place. */
    get cling() {
      if (phase === 'lay') return 14 * clamp(since / LASTS.lay - 0.55);
      if (phase === 'drop') return 9 + 40 * clamp(since / LASTS.drop);
      return 0;
    },
    /** How soon the cloth comes to rest: a flutter lasts while it flies, and dies as it lies. */
    get calm() {
      if (phase === 'whip' || phase === 'after' || phase === 'lay') return 0.35;
      return phase === 'held' ? 2.5 : 5;
    },
    /** Height the things hover at, below 0 while they stand by themselves. */
    get hover() {
      if (phase === 'lift') return HOVER * smooth(clamp(since / LASTS.lift));
      if (phase === 'lay') return HOVER;
      if (phase === 'drop') return HOVER * (1 - smooth(clamp(since / LASTS.drop / DOWN)));
      return -1;
    },

    /** The pointer takes the cloth. Returns whether there is any to take. */
    grab(origin: V3, direction: V3, at: V3) {
      quiet = 0;
      if (phase === 'after' && since > READ) enter('lift');
      if (phase !== 'rest' && phase !== 'tug' && phase !== 'slack') return false;
      for (let i = 0; i < 3; i++) hand[i] = goal[i] = finger[i] = at[i]!;
      // Where a stroke starts counts, as the next frame may be the last it lasts
      trail.length = 0;
      trail.push([0, at[0], at[2]]);
      pressed = true;
      released = false;
      fastest = 0;
      for (let i = 0; i < 3; i++) way[i] = 0;
      speed = 0;
      reach({ by: 'ray', origin, direction });
      enter('held');
      return true;
    },
    drag(at: V3) {
      quiet = 0;
      for (let i = 0; i < 3; i++) finger[i] = at[i]!;
    },
    letGo() {
      quiet = 0;
      pressed = false;
      released = true;
    },
    /** Lays the next wallpaper now. */
    next() {
      quiet = 0;
      if (phase === 'lift' || phase === 'lay' || phase === 'drop') return;
      if (phase === 'after' && since < READ) return;
      grip = 0;
      enter('lift');
    },

    /**
     * Moves on by `dt` seconds of the viewer's time, of which the cloth steps `stepped`, with the glass `bare` or not and so many things
     * `standing`, whether the coin `lies` flat, and says what to do to the cloth.
     */
    update(dt: number, stepped: number, bare: boolean, standing: number, lies: boolean) {
      off = bare;
      run = stepped * scale;
      tumbling = standing < PLAYERS;
      spilt = standing <= FEW;
      settled = lies && phase === 'after' ? settled + dt : 0;
      since += dt;
      quiet += dt;
      phases[phase](dt);
      const gone = Math.hypot(goal[0] - hand[0], goal[2] - hand[2]);
      pulling = gone / Math.max(run, 1e-3);
      // The clock drops as a yank bites, and picks up once the cloth is gone
      const biting = phase === 'whip' && since > MEASURE;
      const lingering = phase === 'after' && clear && since < 1.1;
      const falling =
        standing < PLAYERS - 2 && !spilt && !clear && (phase === 'tug' || phase === 'after');
      const wanted = biting || lingering ? tempo.slow : falling ? FALLING : 1;
      scale += (wanted - scale) * clock.ease(dt, wanted < scale ? 26 : 1.7);
      const said = { take, stack, turnedOver };
      take = undefined;
      stack = false;
      turnedOver = false;
      return said;
    },
    /** Says the hand is where it was going, once the cloth has been stepped there. */
    arrive() {
      for (let i = 0; i < 3; i++) hand[i] = goal[i]!;
    },
  };
}

export type Director = ReturnType<typeof createDirector>;
