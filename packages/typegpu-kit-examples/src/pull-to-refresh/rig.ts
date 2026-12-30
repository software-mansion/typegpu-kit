import { ANIMALS } from './animals.ts';
import type { Layout } from './layout.ts';
import { STEP, type Cloth } from './cloth.ts';
import type { Grip } from './grip.ts';
import { createHooks } from './hooks.ts';

/** The finger lifts the cloth it holds towards the eye, more the farther it pulls. */
const LIFT = { least: 0.1, most: 0.5, over: 0.9 };
/** How fast the hold follows the finger, per second, and its top speed in units per second. */
const FOLLOW = { rate: 26, most: 16 };
/** The roll holds up to a strain, then slips by the strain past it, per second. */
const SLIP = { strain: 0.42, rate: 22, most: 7 };
/** World units of page that have to come off the roll to refresh. */
const ENOUGH = 0.3;
/** How dizzy a plain pull makes the animals, for a yank's 1. */
const PLAIN = 0.42;
/** Clicks the roll makes for each row of posts. */
const NOTCHES = 9;
/** The spring that winds the page to whole rows of posts, and its kick when let go. */
const WIND = { stiffness: 420, damping: 17, kick: 2.6 };
/** A finger moving down this fast as it lets go, in units per second, sets the roll spinning. */
const YANK = { speed: 3.2, spin: 9, friction: 1.35, rows: 9 };
/** Sideways pull that starts to take hooks off, as a share of the page's width, and all it takes. */
const SIDEWAYS = { from: 0.2, over: 0.42, share: 0.5 };
/** Rows of posts, or height of the finger with this much page pulled out, past which every hook gives. */
const TOO_FAR = { rows: 1.35, height: -0.68, least: 0.38 };
/** Seconds between hooks as they give, as they all give and the last one holds on, and as they are hooked back up. */
const PACE = { pop: 0.055, off: 0.03, last: 0.32, zip: 0.05 };
/** Seconds the page takes to fall out of view, the wall to load, and the pull of a fresh page. */
const GONE = {
  fall: 0.62,
  load: 0.25,
  weight: 2.4,
  gravity: 26,
  most: 4.8,
  whip: 1.5,
  breath: 1.1,
};
/** Seconds that the app says for that the page is a new one. */
const NEWS = 1.2;
/** Seconds after the last touch from which the page is ironed flat, and how hard. */
const IRON = { after: 1.1, over: 1.6, most: 5 };

export type Mode =
  | 'calm'
  | 'held'
  | 'winding'
  | 'spinning'
  | 'hanging'
  | 'fallen'
  | 'loading'
  | 'fresh';
export type Happening = 'grab' | 'slip' | 'let go' | 'snap' | 'pop' | 'off' | 'hook' | 'fresh';

/** A point where the pointer's ray crosses depth `z`. */
export type Aim = (z: number) => readonly [number, number, number];

const approach = (from: number, to: number, most: number) =>
  from + Math.min(Math.max(to - from, -most), most);

/** The finger, the roll and the hooks: what a pull does to the page, told to the cloth each frame. */
export function createRig(
  cloth: Cloth,
  grip: Grip,
  first: Layout,
  happen: (what: Happening, how: number) => void,
) {
  let layout = first;
  let mode: Mode = 'calm';
  let aim: Aim | undefined;
  let hand: [number, number, number] = [0, 0, 0];
  let from: [number, number, number] = [0, 0, 0];
  let hold = 0;
  let speed = 0;
  /** Where the finger took hold, and the length of cloth between it and the slot then. */
  let start: [number, number] = [0, 0];
  let length = 1;
  let fed = 0;
  let fedFrom = 0;
  let spin = 0;
  let goal = 0;
  /** Rows of posts pulled out since the start, by the last pull, and while the finger holds on. */
  let rows = 0;
  let brought = 0;
  let turned = 0;
  let origin = 0;
  let fresh = 0;
  let moved = 0;
  let serial = 0;
  let since = 10;
  /** Set to tell the cloth of a new layout, whether or not a step is due. */
  let refit = false;
  let wait = 0;
  let pace = 0;
  let breath = 0;
  let notch = 0;
  let strain = 0;
  /** Whether the finger goes more sideways than down, and whether the page is a new one. */
  let askew = false;
  let renewed = false;
  /** Whether it has just been hooked back up. */
  let mended = false;
  /** How wildly the page is flung, which makes its animals dizzy: less in a plain pull. */
  let whirl = 1;
  let poke: [number, number, number, number] = [0, 0, 0, 0];
  const hooks = createHooks(cloth, happen);
  let side = 1;
  /** Whether every hook is giving, which no longer stops. */
  let giving = false;

  /** Takes the hooks off, farthest from the finger first, until the last one lets go too. */
  const give = (dt: number) => {
    pace -= dt;
    if (!giving || pace > 0) return;
    hooks.give((hand[0] / layout.reach + 1) / 2, layout.size.x);
    pace = hooks.last ? PACE.last : PACE.off;
    if (hooks.loose < 1) return;
    giving = false;
    happen('off', 1);
    if (mode !== 'held') mode = 'fallen';
    wait = 0;
  };

  /** Drops whole rows of posts off the page's lower edge, which leaves room on the roll. */
  const turnOver = () => {
    while (fed >= layout.pitch && hooks.loose === 0) {
      fed -= layout.pitch;
      fedFrom -= layout.pitch;
      goal -= layout.pitch;
      length += layout.pitch;
      turned++;
      origin = (origin - layout.turn + layout.size.y) % layout.size.y;
      fresh += layout.turn;
      moved += layout.turn;
      rows++;
    }
  };

  /** Rows of posts, and parts of one, pulled out since the finger took hold. */
  const pulled = () => fed / layout.pitch + turned;

  const letGo = () => {
    aim = undefined;
    askew = false;
    since = 0;
    if (mode !== 'held') return;
    if (hooks.loose === 1) {
      mode = 'fallen';
      wait = 0;
    } else if (hooks.loose > 0 || giving) {
      mode = 'hanging';
      whirl = 1;
      if (!giving) pace = 0.35;
    } else if (speed > YANK.speed && fed > 0) {
      mode = 'spinning';
      whirl = 1;
      spin = YANK.spin * Math.min(speed / YANK.speed, 1.5);
      happen('let go', 1);
    } else {
      const share = pulled();
      const whole = share * layout.pitch < ENOUGH ? 0 : Math.max(1, Math.floor(share + 0.35));
      goal = (whole - turned) * layout.pitch;
      mode = 'winding';
      spin = -WIND.kick * Math.min(1, share * 2 + strain * 3);
      happen('let go', Math.min(1, share));
    }
  };

  const drag = (dt: number) => {
    const reached = Math.hypot(hand[0] - start[0], hand[1] - start[1]);
    const z = LIFT.least + (LIFT.most - LIFT.least) * Math.min(1, reached / LIFT.over);
    const [x, y] = aim!(z);
    const ease = 1 - Math.exp(-FOLLOW.rate * dt);
    const before = hand[1];
    const most = FOLLOW.most * dt;
    hand = [
      approach(hand[0], hand[0] + (x - hand[0]) * ease, most),
      approach(hand[1], hand[1] + (y - hand[1]) * ease, most),
      approach(hand[2], hand[2] + (z - hand[2]) * ease, most),
    ];
    hold = Math.min(1, hold + dt * 14);
    speed += ((before - hand[1]) / dt - speed) * (1 - Math.exp(-18 * dt));

    // The roll slips once the page between the slot and the finger is stretched enough
    const aside = (hand[0] - start[0]) * 0.35;
    const span = Math.hypot(layout.slot - hand[1], hand[2], aside);
    strain = Math.max(0, span / (length + fed) - 1);
    if (hooks.loose === 0) {
      const slip = Math.min(Math.max(0, strain - SLIP.strain) * SLIP.rate, SLIP.most);
      fed += slip * (length + fed) * dt;
      const click = Math.floor(pulled() * NOTCHES);
      if (click > notch) happen('slip', pulled());
      notch = click;
    }

    const sideways =
      (Math.abs(hand[0] - start[0]) - SIDEWAYS.from * layout.half * 2) /
      (SIDEWAYS.over * layout.half * 2);
    const mostly = Math.abs(hand[0] - start[0]) > Math.abs(hand[1] - start[1]) * 0.9;
    askew = mostly && sideways > -0.25;
    const share = pulled();
    const low = hand[1] < TOO_FAR.height && share * layout.pitch > TOO_FAR.least;
    const far = share > TOO_FAR.rows || low;
    if (far && hooks.loose < 1) giving = true;
    give(dt);
    if (!giving && mostly && sideways > 0 && pace <= 0) {
      side = Math.sign(hand[0] - start[0]);
      if (hooks.loose < Math.min(sideways, 1) * SIDEWAYS.share) {
        hooks.pop(side, layout.size.x);
        pace = PACE.pop;
      }
    }
  };

  /** Moves the roll, the hooks and what follows a fall by `dt` seconds. */
  const run = (dt: number) => {
    if (mode === 'held' && aim) {
      drag(dt);
      turnOver();
      return;
    }
    hold = Math.max(0, hold - dt * 30);
    strain = Math.max(0, strain - dt * 3);
    if (mode === 'winding') {
      const steps = Math.ceil(dt / 0.004);
      for (let i = 0; i < steps; i++) {
        spin += ((goal - fed) * WIND.stiffness - spin * WIND.damping) * (dt / steps);
        fed += spin * (dt / steps);
      }
      if (Math.abs(goal - fed) < 0.0004 && Math.abs(spin) < 0.01) {
        fed = goal;
        mode = 'calm';
      }
    } else if (mode === 'spinning') {
      spin *= Math.exp(-YANK.friction * dt);
      fed += spin * dt;
      const click = Math.floor(pulled() * NOTCHES);
      if (click !== notch) happen('slip', 0.4);
      notch = click;
      if (spin < 3.4) {
        let further = Math.ceil(fed / layout.pitch + 0.25);
        // Never back to the page it opened with
        if (((rows + further) * layout.columns) % ANIMALS.length === 0) further++;
        goal = further * layout.pitch;
        mode = 'winding';
        happen('snap', 1);
      }
    } else if (mode === 'hanging') {
      give(dt);
      if (!giving && pace <= 0) {
        pace = PACE.zip;
        if (!hooks.zip(side, layout.size.x)) {
          mode = 'winding';
          goal = Math.round(fed / layout.pitch) * layout.pitch;
          spin = 0;
          mended = true;
          happen('snap', 0.5);
        }
      }
      since = 0;
    } else if (mode === 'fallen') {
      wait += dt;
      since = 0;
      if (wait > GONE.fall) {
        mode = 'loading';
        wait = 0;
      }
    } else if (mode === 'loading') {
      wait += dt;
      since = 0;
      if (wait > GONE.load) {
        hooks.reset();
        // Rows come round every so many posts, so the page opens as it began
        rows = (Math.floor(rows / ANIMALS.length) + 1) * ANIMALS.length;
        fed = layout.rolled - layout.size.y * layout.spacing;
        fedFrom = fed;
        goal = 0;
        spin = 0;
        mode = 'fresh';
        renewed = true;
        whirl = 1;
        cloth.relay();
        happen('fresh', 1);
      }
    } else if (mode === 'fresh') {
      since = 0;
      spin = Math.min(spin + GONE.gravity * dt, GONE.most);
      fed += spin * dt;
      if (fed >= 0) {
        // Caught at speed, the page overshoots and whips
        goal = 0;
        spin = GONE.whip;
        fed = 0;
        mode = 'winding';
        happen('snap', 1);
      }
    }
    if (mode === 'winding' || mode === 'spinning') turnOver();
  };

  return {
    get mode() {
      return mode;
    },
    get rows() {
      return rows;
    },
    /** Rows of posts the last pull brought, or is bringing. */
    get brought() {
      return brought + (mode === 'winding' ? Math.round(goal / layout.pitch) : 0);
    },
    /** Whether the hooks are giving for good. */
    get giving() {
      return giving;
    },
    get strain() {
      return strain;
    },
    get hand(): readonly [number, number, number] {
      return hand;
    },
    get holding() {
      return mode === 'held' && aim !== undefined;
    },
    /** Share of a row of posts pulled out so far. */
    get share() {
      return pulled();
    },
    /** Whether the finger pulls the wrong way. */
    get askew() {
      return askew;
    },
    /** Whether the page has just been replaced. */
    get renewed() {
      return renewed;
    },
    get mended() {
      return mended;
    },
    get whirl() {
      return whirl;
    },
    /** Whether letting go now brings new posts. */
    get enough() {
      return pulled() * layout.pitch >= ENOUGH;
    },
    get loose() {
      return hooks.loose;
    },
    /** Seconds since the page was last touched or moved. */
    get since() {
      return since;
    },
    /** Takes hold of the page, or as soon as there is one to hold. */
    grab(at: Aim, eye: ArrayLike<number>) {
      if (giving || mode === 'fallen' || mode === 'loading' || mode === 'fresh') return;
      renewed = mended = false;
      whirl = PLAIN;
      aim = at;
      const [x, y, z] = at(0);
      start = [x, y];
      hand = [x, y, z];
      from = [x, y, z];
      hold = 0;
      speed = 0;
      pace = 0;
      turned = 0;
      brought = 0;
      notch = Math.floor(pulled() * NOTCHES);
      length = Math.max(layout.slot - y - fed, 0.06);
      mode = 'held';
      grip.grab(eye);
      happen('grab', 0);
    },
    /** Moves the finger. */
    drag(at: Aim) {
      aim = at;
    },
    letGo,
    /** Takes the last `grab` back, which found no cloth under the finger. */
    miss() {
      if (mode !== 'held') return;
      aim = undefined;
      askew = false;
      since = 0;
      mode = hooks.loose > 0 || giving ? 'hanging' : 'winding';
      goal = Math.round(fed / layout.pitch) * layout.pitch;
      spin = 0;
    },
    /** Pushes the cloth at a point, away from the eye below 0. */
    poke(x: number, y: number, push: number, radius: number) {
      poke = [x, y, push, radius];
      since = Math.min(since, 0.2);
    },
    fit(next: Layout) {
      layout = next;
      hooks.reset();
      aim = undefined;
      mode = 'calm';
      giving = false;
      fed = fedFrom = goal = spin = hold = 0;
      origin = rows = turned = brought = notch = 0;
      strain = speed = pace = wait = breath = 0;
      since = 10;
      whirl = PLAIN;
      askew = renewed = mended = false;
      refit = true;
    },
    /** Advances `steps` steps of the clock and tells the cloth. */
    update(steps: number, seconds: number, { wind, stretch }: { wind: number; stretch: number }) {
      if (steps === 0 && !refit) return;
      refit = false;
      const dt = steps * STEP;
      const was = rows;
      run(dt);
      brought = renewed ? 0 : brought + rows - was;
      if (mode === 'calm' && since > 3) {
        brought = 0;
        mended = false;
      }
      if (since > NEWS) renewed = false;
      since += dt;
      breath = mode === 'fresh' ? GONE.breath : breath * Math.exp(-dt * 2);
      const ironing =
        mode === 'calm' || mode === 'winding'
          ? IRON.most * Math.min(Math.max(since - IRON.after, 0) / IRON.over, 1) ** 2
          : 0;
      cloth.rig.write({
        handFrom: from,
        handTo: hand,
        hold,
        substeps: cloth.substepsIn(steps),
        poke,
        fedFrom,
        fedTo: fed,
        serial: ++serial,
        origin,
        fresh,
        moved,
        ironing: wind > 0 ? ironing * 0.25 : ironing,
        // A fresh page comes down on a breath of air, which shapes its whip
        wind: wind + breath,
        seconds,
        weight: mode === 'fallen' ? GONE.weight : 1,
        give: stretch,
      });
      from = [...hand];
      fedFrom = fed;
      fresh = 0;
      moved = 0;
      poke = [0, 0, 0, 0];
    },
  };
}
export type Rig = ReturnType<typeof createRig>;
