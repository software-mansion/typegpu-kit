import { Body, FREE, HIDDEN, Order, PARKED, REST, type Fleet } from './canopy.ts';
import type { createCards } from './cards.ts';
import { CELLS, COWARD, HEAVY, type Entry } from './files.ts';
import { BIN } from './ground.ts';
import { cellAt, COLUMNS, ICON, ROWS } from './layout.ts';
import type { createWindow } from './window.ts';
import { d } from 'typegpu';

type Vec3 = [number, number, number];

/** Seconds a file takes to fly back to its cell, and more for each unit of the way, and its canopy to fold away. */
const RETURN = 0.75;
const FAR = 0.008;
const FOLDING = 0.75;
/** Seconds before it opens that a canopy is laid in its pack. */
const PACKING = 0.1;
/** Seconds that a file from further down the list takes to come up in an empty cell. */
const RISING = 0.3;
/** Files in the air that all aim for the bin; a larger crowd lands round it. */
export const FEW = 3;

interface File {
  place: 'window' | 'hand' | 'air' | 'back';
  /** When it falls out of the window, and when its canopy opens, in seconds of the desk's time. */
  fallAt: number;
  openAt: number;
  /** When it started back, and from where. */
  since: number;
  turned: boolean;
  start: Vec3;
  /** When its canopy was folded away. */
  foldedAt: number;
  open: boolean;
  scale: number;
  shine: number;
  chosen: number;
  choose: boolean;
  kick: Vec3;
  spin: readonly [number, number];
  /** Where on the ground it steers: the bin, or its own place in a crowd. */
  goal: readonly [number, number];
}

/** When a wave that sweeps the window from its right foot reaches a file, in seconds. */
const waveAt = (i: number) => {
  const cell = i % CELLS;
  return (COLUMNS - 1 - (cell % COLUMNS)) * 0.16 + (ROWS - 1 - Math.floor(cell / COLUMNS)) * 0.07;
};
const copy = (to: { [k: number]: number }, from: readonly number[]) => {
  for (let k = 0; k < from.length; k++) to[k] = from[k]!;
};
const ease = (t: number) => t * t * (3 - 2 * t);
const clamp = (x: number) => Math.min(Math.max(x, 0), 1);

export type Desk = ReturnType<typeof createDesk>;

/** Keeps track of every file: in its cell, in the hand, in the air, or on its way back. */
export function createDesk(
  entries: readonly Entry[],
  fleet: Fleet,
  cards: ReturnType<typeof createCards>,
  panel: ReturnType<typeof createWindow>,
  random: () => number,
) {
  const files = entries.map((_, i): File => ({
    place: 'window',
    fallAt: Infinity,
    openAt: Infinity,
    since: -9,
    turned: false,
    start: [0, 0, 0],
    foldedAt: -9,
    open: false,
    scale: i < CELLS ? ICON : 0,
    shine: 1,
    chosen: 0,
    choose: false,
    kick: [0, 0, 0],
    spin: [0, 0],
    goal: [BIN.x, BIN.z],
  }));
  const homes = entries.map((_, i) => cellAt(i));
  const orders = entries.map(() => Order());
  const moods = entries.map(() => d.vec4f(1, 0, 0, 0));
  const live = Array.from({ length: entries.length }, () => 0);
  const cells = Array.from({ length: CELLS }, () => d.vec4f());
  const pressed = { all: 0, bin: 0, undo: 0, welcome: 0 };
  fleet.bodies.write(entries.map(() => Object.assign(Body(), { stowed: 9 })));

  let time = 0;
  /** What the last read of the bodies said of each file. */
  let seen: readonly d.Infer<typeof Body>[] | undefined;
  /** How frightened the one that will not jump is, and where it has been pushed to. */
  const coward = { fear: 0, goal: 0, x: 0, hung: 0, look: [0, -1] as [number, number] };
  /** Whether everything is chosen, with what is further down the list. */
  let all = false;

  const count = () => files.reduce((sum, { place }) => sum + (place === 'air' ? 1 : 0), 0);
  const aloft = (i: number) => files[i]!.place === 'air' && (seen?.[i]?.landed ?? 0) === 0;
  /** Files in the air and those about to fall. */
  const crowd = () =>
    files.reduce(
      (sum, { place, fallAt }) => sum + (place === 'air' || fallAt < Infinity ? 1 : 0),
      0,
    );
  const fall = (
    i: number,
    kick: Vec3,
    spin: readonly [number, number],
    delay = entries[i]!.delay,
  ) => {
    const file = files[i]!;
    file.goal = crowd() > FEW ? entries[i]!.target : [BIN.x, BIN.z];
    file.place = 'air';
    file.fallAt = Infinity;
    file.openAt = file.open ? time : time + delay;
    file.kick = kick;
    file.spin = spin;
    file.choose = false;
    if (i === COWARD) coward.hung = 0;
  };
  /** Starts a file's way back from where it is now. */
  const turn = (i: number) => {
    const at = seen?.[i];
    const home = homes[i]!;
    files[i]!.start = at
      ? ([0, 1, 2].map((k) => (at.at[0]![k]! + at.at[1]![k]!) / 2 - (k === 1 ? 0.8 : 0)) as Vec3)
      : [home[0] + 6, home[1] - 12, home[2] - 9];
  };
  const back = (i: number, wait = 0) => {
    const file = files[i]!;
    if (file.place === 'window') return;
    file.place = 'back';
    file.since = time + wait;
    if (!file.open) file.openAt = Infinity;
    file.turned = false;
    file.choose = false;
  };

  return {
    files,
    coward,
    pressed,
    get time() {
      return time;
    },
    /** Where a file was when the GPU last said. */
    body: (i: number) => seen?.[i],
    see(bodies: readonly d.Infer<typeof Body>[] | undefined) {
      seen = bodies;
    },
    /** Files that have left the window or are about to. */
    get gone() {
      return crowd();
    },
    /** Files that are not in the window. */
    get out() {
      return count();
    },
    /** Whether a file is still on its way down. */
    get falling() {
      return files.some((_, i) => aloft(i) || files[i]!.fallAt < Infinity);
    },
    /** Whether files can be called back, or are on their way. */
    get away() {
      return files.some(
        ({ place, fallAt }) => place === 'air' || place === 'back' || fallAt < Infinity,
      );
    },
    get inside() {
      return files.reduce((sum, { place }) => sum + (place === 'window' ? 1 : 0), 0);
    },
    fall,
    back,
    /** Takes a file off the page, or out of the air with its canopy as it is. */
    lift(i: number, at?: Vec3) {
      const file = files[i]!;
      if (at) file.start = at;
      else if (file.place === 'window') file.start = [...homes[i]!];
      file.place = 'hand';
      file.fallAt = Infinity;
      if (!file.open) file.openAt = Infinity;
      file.kick = [0, 0, 0];
      file.spin = [0, 0];
      file.choose = false;
    },
    choose(i: number, on = !files[i]!.choose) {
      if (files[i]!.place !== 'window' || files[i]!.fallAt < Infinity) return;
      files[i]!.choose = on;
      all = false;
    },
    chooseAll() {
      all = true;
      for (const [i, file] of files.entries())
        if (i < CELLS) file.choose = file.place === 'window' && file.fallAt === Infinity;
    },
    /** Drops the chosen files in a wave, and every file further down the list after the last cells. */
    discard() {
      const chosen = files.flatMap((file, i) =>
        file.choose && file.place === 'window' ? [i] : [],
      );
      const shy = files[COWARD]!.choose && files[COWARD]!.place === 'window';
      const drop = (i: number, wait: number) => {
        const file = files[i]!;
        file.fallAt = time + wait;
        file.choose = false;
        // Those at the right clear the way for the rest
        const side = (i % COLUMNS) / (COLUMNS - 1);
        file.kick = [side * 17 - 3.5 + random() * 4, 0.8 + random() * 3.4, 1.8 + random() * 5.2];
        file.spin = [-1.2 - random() * 2.4, (random() - 0.5) * 2.4];
      };
      for (const i of chosen) {
        if (i === COWARD) {
          coward.fear = 0.01;
          files[i]!.choose = false;
          continue;
        }
        drop(i, all ? waveAt(i) + random() * 0.2 : random() * 0.25);
      }
      if (all) {
        for (let i = CELLS; i < files.length; i++) {
          if (files[i]!.place !== 'window' || files[i]!.fallAt < Infinity) continue;
          drop(i, 1.25 + waveAt(i) * 1.2 + random() * 0.8);
        }
      }
      const more = all
        ? files.flatMap((file, i) => (i >= CELLS && file.fallAt < Infinity ? [i] : []))
        : [];
      all = false;
      return { chosen: [...chosen.filter((i) => i !== COWARD), ...more], shy };
    },
    /** Whether the heavy file has hit the ground, from where only an undo of its own brings it back. */
    get broken() {
      return files[HEAVY]!.place === 'air' && (seen?.[HEAVY]?.landed ?? 0) > 0;
    },
    /** Calls back every file but `kept`. */
    undo(kept = -1) {
      all = false;
      coward.goal = 0;
      coward.hung = 0;
      coward.fear = 0;
      for (const [i, file] of files.entries()) {
        file.fallAt = Infinity;
        file.choose = false;
        if (i === kept) continue;
        const { place } = file;
        if (place === 'air' || place === 'hand') back(i, (i % CELLS) * 0.012 + random() * 0.2);
      }
    },
    /**
     * Moves everything on by `dt` seconds and returns how many canopies are open, how many
     * move with those being packed or folded, and how many show. One that has lain on the ground for a while rests unless it is `windy` or `held`.
     */
    update(dt: number, windy: boolean, held: number) {
      time += dt;
      const settle = (rate: number) => 1 - Math.exp(-dt * rate);
      if (coward.fear > 0) coward.fear = Math.min(coward.fear + dt * 1.6, 1);
      coward.x += (coward.goal - coward.x) * settle(16);

      let shown = 0;
      const open: number[] = [];
      const awake: number[] = [];
      const asleep: number[] = [];
      for (const [i, file] of files.entries()) {
        const entry = entries[i]!;
        const home = homes[i]!;
        const order = orders[i]!;
        const extra = i >= CELLS;
        if (file.place === 'window' && file.fallAt <= time) fall(i, file.kick, file.spin);
        const waiting = file.place === 'window';
        if (file.place === 'air' && !file.open && file.openAt <= time) file.open = true;

        const cell: Vec3 = [...home];
        let size = extra ? 0 : ICON;
        if (extra && waiting && file.fallAt < Infinity) {
          size = ICON * ease(clamp((time - file.fallAt + RISING + 0.15) / RISING));
        }
        if (file.place === 'back') {
          if (!file.turned && time >= file.since) {
            turn(i);
            file.turned = true;
          }
          const t = clamp(
            (time - file.since) /
              (RETURN +
                FAR *
                  Math.hypot(
                    home[0] - file.start[0],
                    home[1] - file.start[1],
                    home[2] - file.start[2],
                  )),
          );
          if (t > 0 && file.open) {
            file.open = false;
            file.foldedAt = time;
            file.openAt = Infinity;
          }
          const s = ease(t);
          // Up in an arc, and in from the front of the window
          for (const k of [0, 1, 2] as const)
            cell[k] = file.start[k] + (home[k] - file.start[k]) * s;
          cell[1] += Math.sin(s * Math.PI) * 2.2;
          cell[2] += Math.sin(s * Math.PI) * 3.5;
          size = entry.bulk + (size - entry.bulk) * s;
          if (t >= 1) file.place = 'window';
        } else if (!waiting) {
          size = entry.bulk;
          if (file.place === 'hand') for (const k of [0, 1, 2] as const) cell[k] = file.start[k];
        }
        if (i === COWARD && waiting) {
          const shake = coward.fear * (1 - 0.3 * Math.sin(time * 2.1));
          cell[0] += coward.x + Math.sin(time * 47) * 0.035 * shake;
          cell[1] += Math.sin(time * 39 + 1) * 0.025 * shake;
          order.lean = Math.sin(time * 31) * 0.035 * shake - Math.min(coward.x * 0.09, 0.3);
        }
        file.scale += (size - file.scale) * (extra ? 1 : settle(14));
        const dark = waiting ? 1 : 0;
        file.shine += (dark - file.shine) * settle(waiting ? 9 : 5);
        file.chosen += ((file.choose ? 1 : 0) - file.chosen) * settle(22);
        if (waiting && file.chosen > 0.01) cell[2] += file.chosen * 0.25;

        const flying = file.place === 'back' && time < file.since;
        copy(order.cell, cell);
        order.mode =
          file.place === 'air' || file.place === 'hand' || flying
            ? FREE
            : file.scale < 0.02
              ? HIDDEN
              : PARKED;
        copy(order.kick, file.kick);
        copy(order.spin, file.spin);
        order.open = file.open ? 1 : 0;
        copy(order.goal, file.goal);
        order.mass = entry.mass;
        order.size = entry.size;
        order.scale = file.scale;
        if (file.open || file.openAt - time < PACKING || time - file.foldedAt < FOLDING) {
          (!windy && i !== held && (seen?.[i]?.landed ?? 0) > REST
            ? asleep
            : file.open
              ? open
              : awake
          ).push(i);
        }
        moods[i]!.x = file.shine;
        if (i === COWARD) {
          moods[i]!.y = coward.fear;
          moods[i]!.z += (coward.look[0] - moods[i]!.z) * settle(12);
          moods[i]!.w += (coward.look[1] - moods[i]!.w) * settle(12);
        }
      }
      for (const [k, cell] of cells.entries()) {
        const file = files[k]!;
        const more = files[k + CELLS];
        const here = file.place === 'window' ? 1 - Math.abs(k === COWARD ? coward.x : 0) : 0;
        cell.x = file.chosen;
        cell.y = Math.max(here, more?.place === 'window' ? more.scale / ICON : 0, 0);
      }
      for (const list of [open, awake, asleep]) for (const i of list) live[shown++] = i;
      fleet.orders.write(orders);
      fleet.live.write(live);
      cards.moods.write(moods);
      panel.desk.write({ ...pressed, cells });
      return { open: open.length, awake: open.length + awake.length, shown };
    },
  };
}
