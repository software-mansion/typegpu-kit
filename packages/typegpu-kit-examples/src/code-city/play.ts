// Who has the pointer: the reader, or the show that plays until they take it

import { cameras, clock } from '@typegpu/kit';
import type { Pointing } from '../contract.ts';
import { AVENUE, LINE, type Building } from './city.ts';
import { standing } from './towers.ts';
import { slipsOf, type Bug } from './bug.ts';
import { ramp } from './curves.ts';
import type { Flight, Steer } from './flight.ts';
import type { Layout, Rect } from './layout.ts';
import { SPILL, type Spill } from './spill.ts';

/**
 * The show, in seconds. It leans in on the squiggle until `back`, grabs the map, has its cursor in
 * the middle by `middle` and hides it, comes down on the bug from `over` it to `eye` its eyes, aims
 * and treads. The word flies home by itself. Then it leans in again and errs.
 */
const SHOW = {
  back: 0.55,
  grab: 0.95,
  hide: 2.2,
  middle: 2.6,
  over: 3,
  aim: 4.1,
  eye: 4.7,
  tread: 5.2,
  lean: 10.9,
  slip: 11.6,
  loop: 12.5,
};
/** Seconds before the show goes on after a press and after a mere move, and where, over the page. */
const REST = { press: 9, move: 3, page: -1.2 };
/** A tread, in seconds: the cursor swells, comes down, and is itself again; and how it swells. */
const TREAD = { fall: 0.3, over: 0.85, most: 6, least: 3.4 };
/** Seconds after a word is put right that a reader's next slip comes, and between its keys. */
const RELAPSE = 2.4;
/** Seconds the show can still be heard after a press, two loops of it. */
const HEARD = 2 * SHOW.loop;
/** World units over its height that the cursor aims at the bug, not to cover its eyes. */
const CROWN = 3.6;
/** Seconds after which nothing of a squashed bug is left to see. */
const CLEARED = 9;
/** Seconds a word that has come home stays green. */
const RIGHTED = 0.9;
const KEY = 0.13;
/** How far the dive may have gone for the page to count as flat, and as landed on. */
const FLAT = { still: 0.06, landed: 0.2 };
/** World units from the bug the show sets down, and how far a dive elsewhere does. */
const RUNWAY = { show: 34, reader: 16 };
/** Seconds between treading on the bug and going home to see the word put right. */
const ADMIRE = SPILL.going;

export type Sound = 'lift' | 'land' | 'squash' | 'right' | 'type';

const inside = ([left, top, right, bottom]: Rect, x: number, y: number) =>
  x >= left && x <= right && y >= top && y <= bottom;

export function createPlay(options: {
  readonly city: readonly Building[];
  readonly lines: number;
  readonly view: cameras.CpuView;
  readonly flight: Flight;
  readonly bug: Bug;
  readonly spill: Spill;
  readonly layout: () => Layout;
  readonly size: { readonly width: number; readonly height: number };
  /** Misspells or corrects a word. */
  readonly spell: (building: number, text: string) => void;
  /** Lets sound start, from a press. */
  readonly wake: () => void;
  readonly sound: (sound: Sound) => void;
}) {
  const { city, lines, view, flight, bug, spill, layout, size, spell, wake } = options;
  const slips = slipsOf(city);
  let slip = 0;
  let show = 0;
  /** Seconds the reader keeps the pointer without touching it, or undefined while the show plays. */
  let kept: number | undefined;
  /** Seconds since the cursor began to tread on the bug, and seconds until the next slip. */
  let treading: number | undefined;
  let relapse: number | undefined;
  /** Seconds since the slip began to be typed, while it is. */
  let typing: number | undefined;
  let hovering = true;
  let holding: { x: number; y: number } | undefined;
  /** Whether what is held has left the page. */
  let lifted = false;
  /** Where the pointer was last, 0 to 1 across the surface. */
  let last = { x: 0, y: 0 };
  /** The layout the page is scrolled for. */
  let laid = layout();
  let goingHome: number | undefined;
  /** Whether the word in the air has been heard to come right. */
  let rung = false;
  /** Whether the page is still to light the line landed on. */
  let landing = false;
  /** Where the page is scrolling to. */
  let scrollTo = 0;

  /** Where the avenue is half way, which the show grabs the map at. */
  const hub = (lines / 2) * LINE;
  const steer: Steer = { x: 0, y: 0, yaw: 0, pitch: 0 };
  const state = {
    /** The show's cursor, in pixels, whether it shows, and seconds since it pressed. */
    cursor: { x: 0, y: 0, shown: 1, pressed: 9, heft: 1 },
    /** The point of the map under the pointer, in world units, and how far roofs swell to it. */
    swell: { x: AVENUE.x, z: 0, by: 0 },
    grab: { x: AVENUE.x, z: 0 },
    quake: { x: 0, z: 0, since: 99 },
    scroll: 0,
    caret: { column: 0, row: 0 },
    /** How lit the caret's line is after a landing. */
    landed: 0,
    /** How green the word just put right still is. */
    righted: 0,
    /** How much of the squiggle is drawn. */
    squiggle: 1,
    /** Whether the slip's word is still wrong. */
    wrong: true,
    /** Whether the view leans in on the slip, and how far its squiggle has stirred there. */
    leaning: true,
    stirred: 0,
    /** Whether the bug lives, and whether it sees what is coming. */
    alive: true,
    startled: false,
    /** Bugs squashed. */
    score: 0,
  };
  /** Seconds the show can still be heard: it goes on for as long as the page is open. */
  let heard = 0;
  const sound = (name: Sound) => {
    if (kept !== undefined || heard > 0) options.sound(name);
  };

  const showing = () => {
    const { code, line } = layout();
    return (code[3] - code[1]) / line;
  };
  const centred = (row: number) => {
    const most = Math.max(0, lines - showing() + 1);
    return Math.min(most, Math.max(0, row - showing() * 0.45));
  };
  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  /** The point of the page under the pointer: in the world, and in pixels of the flat page. */
  const pageAt = ({ x, y }: { readonly x: number; readonly y: number }) => {
    view.rayAt(x, y, ray);
    const { origin, scale } = layout();
    const far = -ray.origin[1]! / Math.min(ray.direction[1]!, -1e-5);
    const [east, south] = [0, 2].map((k) => ray.origin[k]! + ray.direction[k]! * far);
    return {
      x: east!,
      z: south!,
      across: origin[0] + east! * scale,
      down: origin[1] + south! * scale,
    };
  };
  const current = () => slips[slip]!;

  /** Sees to it that there is a bug in the city: a word still on its way home is home at once. */
  const infest = () => {
    if (!bug.alive && state.wrong) correct();
    if (!bug.alive) err();
    if (typing !== undefined) type(typing, Infinity);
  };
  const dive = (x: number, z: number, from: number) => {
    infest();
    state.grab = { x, z };
    flight.enter(from);
    flight.head(1);
    landing = false;
    goingHome = undefined;
    sound('lift');
  };
  const land = (row: number, column: number) => {
    state.caret = { row, column };
    scrollTo = centred(row);
    landing = true;
    flight.head(0);
    goingHome = undefined;
  };
  /** Types the wrong letters of the slip that fall between two moments since it began. */
  const type = (before: number, now: number) => {
    const { building, wrong, column, odd } = current();
    const [had, keys] = [before, now].map((at) => Math.min(odd.length, Math.floor(at / KEY)));
    if (had === keys) return;
    const waiting = odd.slice(keys);
    spell(
      building,
      Array.from(wrong, (letter, i) => (waiting.includes(i) ? ' ' : letter)).join(''),
    );
    state.caret.column = column + odd[keys! - 1]! + 1;
    typing = keys === odd.length ? undefined : now;
    sound('type');
  };
  /** Slips again: the show on the same word, so that it ends where it began. */
  const err = () => {
    if (kept !== undefined) slip = (slip + 1) % slips.length;
    const { row, column, odd } = current();
    state.caret = { row, column: column + odd[0]! };
    if (row < scrollTo + 1 || row > scrollTo + showing() - 3) scrollTo = centred(row);
    state.wrong = true;
    state.squiggle = 0;
    typing = 0;
    relapse = undefined;
    bug.hatch();
  };
  const correct = () => {
    const { building, right } = current();
    spell(building, right);
    typing = undefined;
    state.wrong = false;
    state.squiggle = 0;
    state.score++;
    relapse = RELAPSE;
  };
  const tread = () => {
    if (bug.alive) treading ??= 0;
  };
  const squash = () => {
    const { x, z } = bug.at;
    bug.squash();
    flight.jolt();
    spill.throw(current(), [x, 1, z]);
    state.quake = { x, z, since: 0 };
    spell(current().building, ' '.repeat(current().wrong.length));
    goingHome = ADMIRE;
    rung = false;
    sound('squash');
  };
  /**
   * Where the bug is on the surface, in pixels, so far over its feet, or undefined while it is
   * behind the eye.
   */
  const bugAt = (up: number) => {
    const at = [0, 0, 0];
    if (!view.projectAt([bug.at.x, bug.at.y + up, bug.at.z], at)) return undefined;
    return { x: at[0]! * size.width, y: at[1]! * size.height };
  };

  spell(current().building, current().wrong);
  state.caret = { row: current().row, column: current().column + current().odd.at(-1)! + 1 };
  state.scroll = scrollTo = centred(current().row);
  state.grab = { x: AVENUE.x, z: hub };
  state.swell.z = state.grab.z;

  /** What a tap in the city lands on: the bug, a building, or the page. */
  const tapped = (x: number, y: number) => {
    view.rayAt(x, y, ray);
    const [ox, oy, oz] = ray.origin as [number, number, number];
    const [dx, dy, dz] = ray.direction as [number, number, number];
    let bugFar = Infinity;
    if (bug.alive) {
      const [cx, cy, cz] = [bug.at.x - ox, bug.at.y + bug.height + 1 - oy, bug.at.z - oz];
      const along = cx * dx + cy * dy + cz * dz;
      const miss = Math.sqrt(Math.max(0, cx * cx + cy * cy + cz * cz - along * along));
      if (along > 0 && miss < 5.5 * bug.at.size) bugFar = along - 4 * bug.at.size;
    }
    let nearest = Infinity;
    let hit: Building | undefined;
    for (const building of city) {
      const west = building.column + building.aside;
      const height = building.height * standing(flight.whole);
      const spans = [
        [west - ox, west + building.text.length - ox, dx],
        [-oy, height - oy, dy],
        [building.row * LINE - oz, (building.row + 1) * LINE - oz, dz],
      ] as const;
      let [enter, leave] = [0, nearest];
      for (const [low, high, slope] of spans) {
        const [a, b] = [low / slope, high / slope];
        enter = Math.max(enter, Math.min(a, b));
        leave = Math.min(leave, Math.max(a, b));
      }
      if (enter < leave) {
        nearest = enter;
        hit = building;
      }
    }
    return bugFar < nearest ? 'bug' : hit;
  };

  /** Whether the bug is being trodden on, or its word put right, which nothing cuts short. */
  const busy = () => treading !== undefined || goingHome !== undefined;

  /** The reader has the pointer, for at least so many seconds. */
  const take = (x: number, y: number, seconds: number) => {
    kept = Math.max(kept ?? 0, seconds);
    last = { x, y };
  };

  const pointing = {
    move(x, y) {
      take(x, y, flight.dive > 0.5 ? REST.press : REST.move);
      hovering = true;
      steer.x = x * 2 - 1;
      steer.y = 1 - y * 2;
    },
    leave() {
      hovering = false;
      steer.x = 0;
      steer.y = 0;
    },
    press(x, y) {
      take(x, y, REST.press);
      wake();
      heard = HEARD;
      const { code, map, line, advance, text } = layout();
      if (flight.dive > 0.5) {
        if (busy() || flight.goal === 0) return;
        const hit = tapped(x, y);
        if (hit === 'bug') tread();
        else if (hit) land(hit.row, hit.column);
        return;
      }
      if (flight.dive > FLAT.still && !holding) return;
      const at = pageAt(last);
      if (inside(map, at.across, at.down)) {
        // A host may have begun a drag with the same press, which this settles
        holding = undefined;
        dive(at.x, at.z, at.z + RUNWAY.reader);
      } else if (inside(code, at.across, at.down)) {
        const row = Math.floor((at.down - text[1]) / line + state.scroll);
        const column = Math.round((at.across - text[0]) / advance);
        state.caret = {
          row: Math.min(lines - 1, Math.max(0, row)),
          column: Math.max(0, column),
        };
        const { right, column: from } = current();
        const near = column >= from - 1 && column <= from + right.length;
        if (row === current().row && near && bug.alive) {
          bug.squash(CLEARED);
          correct();
          state.righted = 1;
          sound('type');
        }
      }
    },
    drag(x, y, start) {
      const before = last;
      take(x, y, REST.press);
      hovering = true;
      const { map, line } = layout();
      if (start) {
        wake();
        const at = pageAt(last);
        holding =
          flight.dive < FLAT.still && inside(map, at.across, at.down) ? { ...last } : undefined;
        if (holding) {
          state.grab = { x: at.x, z: at.z };
          flight.enter(at.z + RUNWAY.reader);
          lifted = false;
        }
        return;
      }
      const [dx, dy] = [last.x - before.x, last.y - before.y];
      const { width, height } = size;
      if (holding) {
        const moved = Math.hypot((x - holding.x) * width, (y - holding.y) * height);
        if (!lifted && moved > 2) {
          lifted = true;
          infest();
          sound('lift');
        }
        flight.hold(Math.min(0.62, (moved / Math.min(width, height)) * 0.95));
      } else if (flight.dive > 0.5) {
        steer.yaw += dx * 2.6;
        steer.pitch -= dy * 1.5;
      } else {
        scrollTo -= (dy * height) / line;
        state.scroll = scrollTo;
      }
    },
    end() {
      if (holding) flight.head(flight.dive > 0.08 ? 1 : 0);
      holding = undefined;
    },
    zoom(by) {
      kept = REST.press;
      const at = pageAt(last);
      if (flight.dive > 0.5) {
        if (by > 1.01 && !busy()) land(state.caret.row, state.caret.column);
      } else if (inside(layout().map, at.across, at.down) && by < 1) {
        if (flight.goal === 0 && !landing) dive(at.x, at.z, at.z + RUNWAY.reader);
      } else {
        scrollTo += Math.log(by) * 25;
      }
    },
  } satisfies Pointing;

  /** Moves the show on by `dt`, and the cursor it shows. */
  const perform = (dt: number) => {
    const before = show;
    show += dt;
    const looped = show >= SHOW.loop;
    if (looped) show -= SHOW.loop;
    const { map } = layout();
    const { width, height } = size;
    const passes = (at: number) => (looped ? before < at || show >= at : before < at && show >= at);
    const rest = {
      x: map[0] + (map[2] - map[0]) * 0.42,
      y: layout().origin[1] + state.grab.z * layout().scale,
    };

    if (passes(SHOW.grab) && flight.dive < 0.3) {
      state.cursor.pressed = 0;
      dive(AVENUE.x, hub, hub + RUNWAY.show);
    }
    if (passes(SHOW.tread)) {
      if (flight.dive > 0.9) tread();
      else land(current().row, current().column);
    }
    if (passes(SHOW.slip) && !bug.alive) err();

    let to = rest;
    let pace = 5;
    if (show > SHOW.grab && show < SHOW.aim) {
      const off = ramp(SHOW.grab, SHOW.middle, show);
      to = {
        x: rest.x + (width * 0.6 - rest.x) * off,
        y: rest.y + (height * 0.62 - rest.y) * off,
      };
      pace = 6;
    } else if (show >= SHOW.aim && flight.goal === 1) {
      to = bugAt(bug.height + CROWN) ?? to;
      pace = 5;
    } else if (show >= SHOW.aim && flight.dive > FLAT.landed) {
      to = { x: width * 0.52, y: height * 0.66 };
      pace = 2;
    }
    state.cursor.heft = 1 + 0.8 * ramp(SHOW.aim, SHOW.aim + 0.5, show) * flight.dive;
    const near = clock.ease(dt, pace);
    state.cursor.x += (to.x - state.cursor.x) * near;
    state.cursor.y += (to.y - state.cursor.y) * near;
    const above = ramp(SHOW.eye, SHOW.over, show);
    const narrow = Math.min(1, width / height);
    steer.x = (0.42 * above - 0.1 * Math.sin(show * 0.8)) * narrow;
    steer.y = 0.04 + 0.42 * above;
  };

  const start = () => {
    const { map, origin, scale } = layout();
    state.cursor.x = map[0] + (map[2] - map[0]) * 0.42;
    state.cursor.y = origin[1] + state.grab.z * scale;
    last = { x: state.cursor.x / size.width, y: state.cursor.y / size.height };
  };
  start();

  return {
    state,
    steer,
    pointing,
    current,
    /** Shakes the city from where something heavy came down. */
    shake({ x, z }: { readonly x: number; readonly z: number }) {
      state.quake = { x, z, since: 0 };
    },
    bugAt,
    get holding() {
      return holding !== undefined;
    },

    update(dt: number) {
      if (layout() !== laid) {
        laid = layout();
        scrollTo = centred(state.caret.row);
        state.scroll = scrollTo;
      }
      let over: { readonly x: number; readonly y: number } | undefined;
      if (kept === undefined) {
        heard = Math.max(0, heard - dt);
        perform(dt);
      } else {
        kept -= dt;
        if (hovering && flight.dive < 0.5) over = last;
        // Only once the word is right and the page back does the show go on
        const owed = busy() || landing || (!bug.alive && state.wrong);
        if (kept < 0 && !holding && !owed) {
          kept = undefined;
          relapse = undefined;
          if (flight.goal === 0) {
            show = bug.alive ? REST.page : SHOW.lean;
          } else if (bug.alive && flight.north && flight.pilot.z > bug.at.z + 8) {
            show = SHOW.aim - 1.5;
          } else {
            show = SHOW.tread + 0.1;
            land(current().row, current().column);
          }
          state.cursor.x = last.x * size.width;
          state.cursor.y = last.y * size.height;
          state.grab = { x: AVENUE.x, z: hub };
        }
      }
      const { cursor, swell, quake } = state;
      cursor.pressed += dt;
      const performing =
        kept === undefined &&
        ((show > SHOW.grab - 0.3 && show < SHOW.hide) ||
          (show > SHOW.aim && show < SHOW.tread + 1));
      const shows = performing || treading !== undefined;
      cursor.shown += ((shows ? 1 : 0) - cursor.shown) * clock.ease(dt, 8);
      if (treading !== undefined) {
        const before = treading;
        treading += dt;
        if (before < TREAD.fall && treading >= TREAD.fall) squash();
        const up = Math.sin(Math.min(1, treading / TREAD.fall) ** 0.6 * Math.PI);
        const landed = Math.max(0, treading - TREAD.fall);
        const rest = treading < TREAD.fall ? treading / TREAD.fall : Math.exp(-landed * 4);
        cursor.heft = 1 + (TREAD.least - 1) * rest + (TREAD.most - TREAD.least) * up;
        const at = bugAt(treading < TREAD.fall ? bug.height + CROWN : 0.6);
        if (at) {
          cursor.x = at.x;
          cursor.y = at.y - up * size.height * 0.12;
        }
        if (treading > TREAD.over) {
          treading = undefined;
          if (kept !== undefined) cursor.heft = 1;
        }
      }
      if (!bug.alive && state.wrong && bug.squashed > SPILL.right && !rung) {
        rung = true;
        sound('right');
      }
      if (relapse !== undefined && kept !== undefined && flight.dive < 0.05) {
        relapse -= dt;
        if (relapse < 0) {
          relapse = undefined;
          err();
        }
      }

      state.alive = bug.alive;
      const { width, height } = size;
      const its = bugAt(bug.height);
      const close =
        its && Math.hypot(last.x * width - its.x, last.y * height - its.y) < height * 0.2;
      const seen =
        kept === undefined ? show > SHOW.aim + 0.35 && show < SHOW.tread + 1 : hovering && close;
      state.startled = flight.dive > 0.9 && (treading !== undefined || seen === true);

      const at = over && pageAt(over);
      const on = at !== undefined && inside(layout().map, at.across, at.down);
      if (on) {
        const near = clock.ease(dt, 14);
        swell.x += (at.x - swell.x) * near;
        swell.z += (at.z - swell.z) * near;
      }
      swell.by += ((on ? 1 : 0) - swell.by) * clock.ease(dt, 6);
      quake.since += dt;
      const relax = clock.ease(dt, 0.9);
      steer.yaw -= steer.yaw * relax;
      steer.pitch -= steer.pitch * relax;

      if (goingHome !== undefined) {
        goingHome -= dt;
        if (goingHome <= 0) land(current().row, current().column);
      }
      if (landing && flight.goal === 0 && flight.dive < FLAT.landed) {
        landing = false;
        state.landed = 1;
        sound('land');
        // The word is put right where it can be seen, once the page is back
        if (!bug.alive && state.wrong) {
          correct();
          state.righted = 1;
        }
      }
      state.righted = Math.max(0, state.righted - dt / RIGHTED);
      state.landed -= state.landed * clock.ease(dt, 1.1);
      if (typing !== undefined) {
        const before = typing;
        typing += dt;
        type(before, typing);
      }
      state.leaning =
        kept === undefined && flight.goal === 0 && (show < SHOW.back || show > SHOW.lean);
      const stirring = kept === undefined && show < SHOW.aim ? ramp(0.1, 0.85, show) : 0;
      state.stirred += (stirring - state.stirred) * clock.ease(dt, 16);
      const drawn = state.wrong && typing === undefined ? 1 : 0;
      state.squiggle += (drawn - state.squiggle) * clock.ease(dt, 5);

      const most = Math.max(0, lines - showing() + 1);
      scrollTo = Math.min(most, Math.max(0, scrollTo));
      state.scroll += (scrollTo - state.scroll) * clock.ease(dt, 7);
    },
  };
}
