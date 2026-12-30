// Who pulls the cloth and when: the pointer's hand, or the idle one that shows the trick, the slow
// motion round a yank, and the laying of the next wallpaper. Plain numbers, no GPU

import { clock } from '@typegpu/kit';
import { PACE } from './screen.ts';
import { PLAYERS, type V3 } from './stage.ts';
import { createStroke } from './stroke.ts';
import { sweepAt } from './sweep.ts';
import {
  AWAY,
  CLEAN,
  DOWN,
  DRAWN,
  FAILS_EVERY,
  FALLING,
  FASTEST,
  FEW,
  GATHERS,
  HOVER,
  LASTS,
  LINGERS,
  MEASURE,
  PARTLY,
  PATIENCE,
  READ,
  RISE,
  SLOW,
  SNATCH,
  SUSPENSE,
  TIRES,
} from './timing.ts';

export type Phase = 'rest' | 'tug' | 'held' | 'slack' | 'whip' | 'after' | 'lift' | 'lay' | 'drop';

/** How the cloth is to be taken hold of this frame. */
export type Take =
  | { readonly by: 'handle' }
  | { readonly by: 'hem' }
  | { readonly by: 'ray'; readonly origin: V3; readonly direction: V3 };

const smooth = (t: number) => t * t * (3 - 2 * t);
/** Metres the hand is flicked up, so far into a yank. */
const height = (far: number) => Math.sin(far * SNATCH.often * 2 * Math.PI) * SNATCH.flick;
const clamp = (x: number, low = 0, high = 1) => Math.min(Math.max(x, low), high);

export interface Tempo {
  /** Speed of the idle hand's yank, in metres per second. */
  pull: number;
  /** How fast time runs during a yank. */
  slow: number;
}

export function createDirector(tempo: Tempo) {
  let phase: Phase = 'tug';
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
  const stroke = createStroke();
  /** How near the viewer it took the cloth. */
  let taken = 0;
  let pressed = false;
  /** Whether the pointer let go since the last frame. */
  let released = false;
  /** The fastest the pointer has gone since it took the cloth. */
  let fastest = 0;
  let mine = false;
  /** The ray of a press that came while there was no cloth to take. */
  let eager: { origin: V3; direction: V3 } | undefined;
  let speed = 0;
  /** The speed a yank was measured at. */
  let measured = 0;
  let travelled = 0;
  /** The hand's own speed this frame. */
  let pulling = 0;
  let grip = 1;
  let take: Take | undefined = { by: 'handle' };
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
  /** The pointer takes the cloth where the ray it last came along meets it. */
  const hold = (origin: V3, direction: V3) => {
    for (let i = 0; i < 3; i++) hand[i] = goal[i] = stroke.at[i]!;
    stroke.start();
    taken = stroke.at[2];
    released = false;
    fastest = 0;
    for (let i = 0; i < 3; i++) way[i] = 0;
    speed = 0;
    eager = undefined;
    reach({ by: 'ray', origin, direction });
    enter('held');
  };
  /** Whether the things a cloth was laid under have been let go. */
  const landed = () => phase === 'drop' && since > LASTS.drop * DOWN;
  /** Whether a verdict has been up long enough to be cut short, as the idle hand's may be at once. */
  const read = () => !mine || since > READ;
  /** The idle hand is too slow this round. */
  const clumsy = () => round % FAILS_EVERY === 1;

  /** Carries the hand on the way it was yanked, until the cloth is well out of the picture. */
  const follow = () => {
    if (grip === 0) return;
    speed = Math.min(speed + SNATCH.rate * run, measured);
    for (let i = 0; i < 3; i++) goal[i] = hand[i]! + way[i]! * speed * run;
    goal[1] += height(travelled + speed * run) - height(travelled);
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
      const strain = 0.09 * Math.sin(clamp(t) * Math.PI) ** 2;
      for (let i = 0; i < 3; i++) goal[i] = AWAY[i]! * strain;
      if (t >= 1) whip(AWAY, tempo.pull);
    },
    held(dt) {
      speed = stroke.clock(dt);
      for (let i = 0; i < 3; i++) goal[i] = stroke.at[i]!;
      goal[1] += clamp((taken - stroke.at[2]) * RISE.by, 0, RISE.most);
      measured = speed;
      fastest = Math.max(fastest, speed);
      mine = true;
      if (speed > PACE.rides * 1.15) whip(stroke.heading, speed);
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
        measured = Math.min(Math.max(measured, stroke.clock(dt)), FASTEST);
      }
      follow();
      if (grip === 0 || (off && travelled > 0.6)) {
        clear = true;
        enter('after');
      }
    },
    after() {
      if (clear) follow();
      const done =
        (eager && read()) ||
        (spilt ? since > LASTS.spill : since > LASTS.after || (settled > LINGERS && since > READ));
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
      measured = 0;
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
      if (eager && landed()) {
        hold(eager.origin, eager.direction);
        return;
      }
      if (since > LASTS.drop) {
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
    /** Whether the coin may tire of spinning, which it does not after a perfect yank. */
    get tiring() {
      return phase === 'after' && clear && since > TIRES && !(mine && measured > CLEAN);
    },
    /** Whether the verdict still waits for the coin. */
    get waiting() {
      return phase === 'after' && clear && settled === 0 && since < SUSPENSE;
    },
    /** Whether the idle hand is too slow this round. */
    get clumsy() {
      return clumsy();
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

    /** The pointer takes the cloth, or the next one as soon as it lies if there is none to take. */
    grab(origin: V3, direction: V3, at: V3) {
      quiet = 0;
      stroke.move(at);
      if (phase === 'rest' || phase === 'tug' || phase === 'slack' || landed())
        hold(origin, direction);
      else eager = { origin, direction };
      pressed = true;
    },
    drag(origin: V3, direction: V3, at: V3) {
      quiet = 0;
      stroke.move(at);
      if (eager) eager = { origin, direction };
    },
    letGo() {
      quiet = 0;
      pressed = false;
      released = true;
      eager = undefined;
    },
    /** Lays the next wallpaper now. */
    next() {
      quiet = 0;
      if (phase === 'lift' || phase === 'lay' || phase === 'drop') return;
      if (phase === 'after' && !read()) return;
      grip = 0;
      enter('lift');
    },

    /**
     * Moves on by `dt` seconds of the viewer's time, of which the cloth steps `stepped`, with the
     * glass `bare` or not, so many things `standing` and the coin that `lies` flat or not, and
     * says what to do to the cloth.
     */
    update(dt: number, stepped: number, bare: boolean, standing: number, lies: boolean) {
      off = bare;
      tumbling = standing < PLAYERS;
      spilt = standing <= FEW;
      settled = lies && phase === 'after' ? settled + dt : 0;
      since += dt;
      quiet += dt;
      // The clock drops as a yank bites, and picks up once the cloth is gone
      const biting = phase === 'whip' && since > MEASURE;
      const lingering = phase === 'after' && clear && since < 1.1;
      const falling =
        standing < PLAYERS - 4 && !spilt && !clear && (phase === 'tug' || phase === 'after');
      const wanted = biting || lingering ? tempo.slow : falling ? FALLING : 1;
      scale += (wanted - scale) * clock.ease(dt, wanted < scale ? 26 : 1.7);
      run = stepped * scale;
      phases[phase](dt);
      const gone = Math.hypot(goal[0] - hand[0], goal[2] - hand[2]);
      pulling = gone / Math.max(run, 1e-3);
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
