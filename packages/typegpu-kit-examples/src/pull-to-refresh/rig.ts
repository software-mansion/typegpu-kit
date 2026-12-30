import { ANIMALS } from './animals.ts';
import { ACROSS, type Layout } from './layout.ts';
import { STEP, type Cloth } from './cloth.ts';

/** Hooks the page hangs from. */
export const HOOKS = 13;

/** The finger lifts the cloth it holds towards the eye, more the farther it pulls. */
const LIFT = { least: 0.1, most: 0.5, over: 0.9 };
/** How fast the hold follows the finger, per second, and its top speed in units per second. */
const FOLLOW = { rate: 26, most: 16 };
/** The roll holds up to a strain, then slips by the strain past it, per second. */
const SLIP = { strain: 0.42, rate: 22, most: 7 };
/** Share of a row of posts that has to come off the roll to refresh. */
const ENOUGH = 0.3;
/** Clicks the roll makes for each row of posts. */
const NOTCHES = 9;
/** The spring that winds the page to whole rows of posts, and its kick when let go. */
const WIND = { stiffness: 420, damping: 17, kick: 2.6 };
/** A finger moving down this fast as it lets go, in units per second, sets the roll spinning. */
const YANK = { speed: 3.2, spin: 9, friction: 1.15, rows: 9 };
/** Sideways pull that starts to take hooks off, as a share of the page's width, and all it takes. */
const SIDEWAYS = { from: 0.2, over: 0.42, share: 0.72 };
/** Rows of posts, or height of the finger, past which every hook gives. */
const TOO_FAR = { rows: 1.35, height: -0.72, least: 0.75 };
/** Seconds between hooks as they give, as they all give and the last one holds on, and as they are hooked back up. */
const PACE = { pop: 0.055, off: 0.03, last: 0.32, zip: 0.05 };
/** Seconds the page takes to fall out of view, the wall to load, and the pull of a fresh page. */
const GONE = { fall: 1.05, load: 0.75, gravity: 26 };
/** Seconds after the last touch from which the page is ironed flat, and how hard. */
const IRON = { after: 1.1, over: 1.6, most: 5 };

export type Mode = 'calm' | 'held' | 'winding' | 'spinning' | 'hanging' | 'fallen' | 'loading' | 'fresh';
export type Happening = 'grab' | 'slip' | 'let go' | 'snap' | 'pop' | 'off' | 'hook' | 'fresh';

/** A point where the pointer's ray crosses depth `z`. */
export type Aim = (z: number) => readonly [number, number, number];

const approach = (from: number, to: number, most: number) =>
  from + Math.min(Math.max(to - from, -most), most);

/** The finger, the roll and the hooks: what a pull does to the page, told to the cloth each frame. */
export function createRig(cloth: Cloth, first: Layout, happen: (what: Happening, how: number) => void) {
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
  let wait = 0;
  let clock = 0;
  let pace = 0;
  let notch = 0;
  let strain = 0;
  let poke: [number, number, number, number] = [0, 0, 0, 0];
  const attached = Array<boolean>(HOOKS).fill(true);

  const setHook = (hook: number, on: boolean) => {
    if (attached[hook] === on) return;
    attached[hook] = on;
    const across = layout.size.x;
    for (let column = 0; column < across; column++) {
      if (Math.floor((column / across) * HOOKS) === hook) cloth.hook(column, on);
    }
  };
  const allHooks = (on: boolean) => {
    for (let column = 0; column < ACROSS; column++) cloth.hook(column, on);
    attached.fill(on);
  };
  const loose = () => attached.filter((on) => !on).length;

  /** Takes the next hook off or puts it on, from the side that pulls hardest. */
  const next = (on: boolean, side: number) => {
    const order = attached.map((_, hook) => hook);
    if (side > 0 !== on) order.reverse();
    // Off from the side the finger leaves; on from the side that still hangs
    const hook = order.reverse().find((k) => attached[k] !== on);
    if (hook === undefined) return false;
    setHook(hook, on);
    happen(on ? 'hook' : 'pop', hook / HOOKS);
    return true;
  };
  let side = 1;
  /** Whether every hook is giving, which no longer stops. */
  let giving = false;

  /** Takes off the hook farthest from the finger, until the last one, above it, lets go too. */
  const give = (dt: number) => {
    pace -= dt;
    if (!giving || pace > 0) return;
    const finger = ((hand[0] / layout.reach + 1) / 2) * HOOKS;
    let farthest = -1;
    for (let hook = 0; hook < HOOKS; hook++) {
      if (!attached[hook]) continue;
      if (farthest < 0 || Math.abs(hook + 0.5 - finger) > Math.abs(farthest + 0.5 - finger)) {
        farthest = hook;
      }
    }
    setHook(farthest, false);
    happen('pop', farthest / HOOKS);
    pace = loose() === HOOKS - 1 ? PACE.last : PACE.off;
    if (loose() < HOOKS) return;
    giving = false;
    happen('off', 1);
    if (mode !== 'held') mode = 'fallen';
    wait = 0;
  };

  /** Drops whole rows of posts off the page's lower edge, which leaves room on the roll. */
  const turnOver = () => {
    while (fed >= layout.pitch && loose() === 0) {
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
    since = 0;
    if (mode !== 'held') return;
    if (loose() === HOOKS) {
      mode = 'fallen';
      wait = 0;
    } else if (loose() > 0 || giving) {
      mode = 'hanging';
      if (!giving) pace = 0.35;
    } else if (speed > YANK.speed && fed > 0) {
      mode = 'spinning';
      spin = YANK.spin * Math.min(speed / YANK.speed, 1.5);
      happen('let go', 1);
    } else {
      const share = pulled();
      const whole = share < ENOUGH ? 0 : Math.max(1, Math.floor(share + 0.35));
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
    if (loose() === 0) {
      const slip = Math.min(Math.max(0, strain - SLIP.strain) * SLIP.rate, SLIP.most);
      fed += slip * (length + fed) * dt;
      const click = Math.floor(pulled() * NOTCHES);
      if (click > notch) happen('slip', pulled());
      notch = click;
    }

    const sideways = (Math.abs(hand[0] - start[0]) - SIDEWAYS.from * layout.half * 2) /
      (SIDEWAYS.over * layout.half * 2);
    const mostly = Math.abs(hand[0] - start[0]) > Math.abs(hand[1] - start[1]) * 0.9;
    const share = pulled();
    const far = share > TOO_FAR.rows || (hand[1] < TOO_FAR.height && share > TOO_FAR.least);
    if (far && loose() < HOOKS) giving = true;
    give(dt);
    if (!giving && mostly && sideways > 0 && pace <= 0) {
      side = Math.sign(hand[0] - start[0]);
      if (loose() < Math.min(sideways, 1) * SIDEWAYS.share * HOOKS) {
        next(false, side);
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
        goal = Math.ceil(fed / layout.pitch + 0.25) * layout.pitch;
        mode = 'winding';
        happen('snap', 1);
      }
    } else if (mode === 'hanging') {
      give(dt);
      if (!giving && pace <= 0) {
        pace = PACE.zip;
        if (!next(true, side)) {
          mode = 'winding';
          goal = Math.round(fed / layout.pitch) * layout.pitch;
          spin = 0;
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
        allHooks(true);
        // Rows come round every so many posts, so the page opens as it began
        rows = (Math.floor(rows / ANIMALS.length) + 1) * ANIMALS.length;
        fed = -(layout.size.y * layout.spacing);
        fedFrom = fed;
        goal = 0;
        spin = 0;
        mode = 'fresh';
        cloth.relay();
        happen('fresh', 1);
      }
    } else if (mode === 'fresh') {
      since = 0;
      spin += GONE.gravity * dt;
      fed += spin * dt;
      if (fed >= 0) {
        // Caught at speed, the page overshoots and whips
        goal = 0;
        spin = Math.min(spin, 7);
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
    /** Rows of posts the last pull brought. */
    get brought() {
      return brought;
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
    get loose() {
      return loose() / HOOKS;
    },
    /** Seconds since the page was last touched or moved. */
    get since() {
      return since;
    },
    grab(at: Aim, eye: ArrayLike<number>) {
      if (giving || mode === 'fallen' || mode === 'loading' || mode === 'fresh') return;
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
      cloth.grab(eye);
      happen('grab', 0);
    },
    drag(at: Aim) {
      if (mode === 'held') aim = at;
    },
    letGo,
    /** Pushes the cloth at a point, away from the eye below 0. */
    poke(x: number, y: number, push: number, radius: number) {
      poke = [x, y, push, radius];
      since = Math.min(since, 0.2);
    },
    fit(next: Layout) {
      layout = next;
      allHooks(true);
      aim = undefined;
      mode = 'calm';
      giving = false;
      fed = fedFrom = goal = spin = hold = 0;
      origin = 0;
    },
    /** Advances `steps` steps of the clock and tells the cloth. */
    update(steps: number, seconds: number, { wind, give }: { wind: number; give: number }) {
      if (steps === 0) return;
      const dt = steps * STEP;
      const was = rows;
      run(dt);
      if (mode === 'calm' && since > 3) brought = 0;
      brought += rows - was;
      since += dt;
      clock += dt;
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
        wind,
        seconds,
        give,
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
