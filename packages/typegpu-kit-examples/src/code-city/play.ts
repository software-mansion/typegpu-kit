// Who has the pointer: the reader, or the show that plays until they take it

import { cameras, clock } from '@typegpu/kit';
import type { Pointing } from '../contract.ts';
import { AVENUE, LINE, type Building } from './city.ts';
import { standing } from './towers.ts';
import { slipsOf, type Bug } from './bug.ts';
import { ramp, type Flight, type Steer } from './flight.ts';
import { GUTTER, type Layout, type Rect } from './layout.ts';
import { SPILL, type Spill } from './spill.ts';

/**
 * The show, in seconds: when it grabs the map, hides its cursor, aims at the bug, treads on it, goes
 * home, points at the map again and errs again.
 */
const SHOW = {
  grab: 0.02,
  hide: 1.4,
  aim: 4.8,
  tread: 5.9,
  home: 9.4,
  back: 11.9,
  slip: 13.1,
  loop: 14,
};
/** Seconds before the show goes on after a press and after a mere move, and where, over the page. */
const REST = { press: 9, move: 3, page: -1.2 };
/** A tread, in seconds: the cursor swells, comes down, and is itself again; and how it swells. */
const TREAD = { fall: 0.3, over: 0.85, most: 6, least: 3.4 };
/** Seconds after a word is put right that a reader's next slip comes. */
const RELAPSE = 2.4;
/** World units from the bug the show sets down, and how far a dive elsewhere does. */
const RUNWAY = { show: 38, reader: 16 };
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
  let hovering = true;
  let holding: { x: number; y: number } | undefined;
  /** Whether what is held has left the page. */
  let lifted = false;
  let last = { x: 0, y: 0 };
  let goingHome: number | undefined;
  /** Whether the page is still to light the line landed on. */
  let landing = false;
  /** Where the page is scrolling to. */
  let scrollTo = 0;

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
    /** How much of the squiggle is drawn. */
    squiggle: 1,
    /** Whether the slip's word is still wrong. */
    wrong: true,
    /** Whether the bug lives, and whether it sees what is coming. */
    alive: true,
    startled: false,
    /** Bugs squashed. */
    score: 0,
  };
  /** The show is silent: it goes on for as long as the page is open. */
  const sound = (name: Sound) => {
    if (kept !== undefined) options.sound(name);
  };

  const showing = () => {
    const { code, line } = layout();
    return (code[3] - code[1]) / line;
  };
  const centred = (row: number) => {
    const most = Math.max(0, lines - showing() + 1);
    return Math.min(most, Math.max(0, row - showing() * 0.45));
  };
  const toWorld = (x: number, y: number) => {
    const { origin, scale } = layout();
    return { x: (x - origin[0]) / scale, z: (y - origin[1]) / scale };
  };
  const current = () => slips[slip]!;

  const dive = (x: number, z: number, from: number) => {
    state.grab = { x, z };
    flight.enter(from);
    flight.goal = 1;
    landing = false;
    goingHome = undefined;
    sound('lift');
  };
  const land = (row: number, column: number) => {
    state.caret = { row, column };
    scrollTo = centred(row);
    landing = true;
    flight.goal = 0;
    goingHome = undefined;
  };
  /** Slips again: the show on the same word, so that it ends where it began. */
  const err = () => {
    if (kept !== undefined) slip = (slip + 1) % slips.length;
    const { building, wrong, row, column } = current();
    spell(building, wrong);
    state.caret = { row, column };
    if (row < scrollTo + 1 || row > scrollTo + showing() - 3) scrollTo = centred(row);
    state.wrong = true;
    state.squiggle = 0;
    bug.hatch();
    sound('type');
  };
  const correct = () => {
    const { building, right } = current();
    spell(building, right);
    state.wrong = false;
    state.squiggle = 0;
    if (kept !== undefined) state.score++;
    relapse = RELAPSE;
  };
  const tread = () => {
    if (bug.alive) treading ??= 0;
  };
  const squash = () => {
    const { x, z } = bug.at;
    bug.squash();
    flight.jolt();
    spill.throw(current().wrong, current().right, [x, 1, z]);
    state.quake = { x, z, since: 0 };
    // The word's letters are in the air, and gone from the code
    spell(current().building, ' '.repeat(current().wrong.length));
    goingHome = ADMIRE;
    sound('squash');
  };
  const bugAt = (up: number) => {
    const at = [0, 0, 0];
    view.projectAt([bug.at.x, up, bug.at.z], at);
    return { x: at[0]! * size.width, y: at[1]! * size.height };
  };

  spell(current().building, current().wrong);
  state.caret = { row: current().row, column: current().column };
  state.scroll = scrollTo = centred(current().row);
  state.grab = { x: AVENUE.x, z: current().row * LINE };
  state.swell.z = state.grab.z;

  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  /** What a tap in the city lands on: the bug, a building, or the page. */
  const tapped = (x: number, y: number) => {
    view.rayAt(x, y, ray);
    const [ox, oy, oz] = ray.origin as [number, number, number];
    const [dx, dy, dz] = ray.direction as [number, number, number];
    let bugFar = Infinity;
    if (bug.alive) {
      const [cx, cy, cz] = [bug.at.x - ox, bug.height + 1 - oy, bug.at.z - oz];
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

  /** The reader has the pointer, for at least so many seconds. */
  const take = (x: number, y: number, seconds: number) => {
    kept = Math.max(kept ?? 0, seconds);
    last = { x: x * size.width, y: y * size.height };
  };

  const pointing = {
    move(x, y) {
      take(x, y, REST.move);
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
      const { code, map, line, advance } = layout();
      if (flight.dive > 0.5) {
        // The word is put right first
        if (goingHome !== undefined) return;
        const hit = tapped(x, y);
        if (hit === 'bug') tread();
        else if (hit) land(hit.row, hit.column);
        return;
      }
      if (inside(map, last.x, last.y)) {
        // A host may have begun a drag with the same press, which this settles
        holding = undefined;
        const at = toWorld(last.x, last.y);
        dive(at.x, at.z, at.z + RUNWAY.reader);
      } else if (inside(code, last.x, last.y)) {
        const row = Math.floor((last.y - code[1]) / line - 0.5 + state.scroll);
        const column = Math.round((last.x - code[0]) / advance - GUTTER);
        state.caret = {
          row: Math.min(lines - 1, Math.max(0, row)),
          column: Math.max(0, column),
        };
        const { right, column: from } = current();
        const near = column >= from - 1 && column <= from + right.length;
        if (row === current().row && near && bug.alive) {
          bug.squash();
          correct();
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
        holding = flight.dive < 0.5 && inside(map, last.x, last.y) ? last : undefined;
        if (holding) {
          const at = toWorld(last.x, last.y);
          state.grab = at;
          flight.enter(at.z + RUNWAY.reader);
          lifted = false;
        }
        return;
      }
      const [dx, dy] = [last.x - before.x, last.y - before.y];
      if (holding) {
        const moved = Math.hypot(last.x - holding.x, last.y - holding.y);
        if (!lifted && moved > 2) {
          lifted = true;
          sound('lift');
        }
        flight.hold(Math.min(0.62, (moved / Math.min(size.width, size.height)) * 0.95));
      } else if (flight.dive > 0.5) {
        steer.yaw += (dx / size.width) * 2.6;
        steer.pitch -= (dy / size.height) * 1.5;
      } else {
        scrollTo -= dy / line;
        state.scroll = scrollTo;
      }
    },
    end() {
      if (holding) flight.goal = flight.dive > 0.08 ? 1 : 0;
      holding = undefined;
    },
    zoom(by) {
      kept = REST.press;
      if (flight.dive > 0.5) {
        if (by > 1.01) land(state.caret.row, state.caret.column);
      } else if (inside(layout().map, last.x, last.y) && by < 1) {
        const at = toWorld(last.x, last.y);
        if (flight.goal === 0) dive(at.x, at.z, at.z + RUNWAY.reader);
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

    if (looped) state.grab.z = current().row * LINE;
    if (passes(SHOW.grab) && flight.dive < 0.3) {
      state.cursor.pressed = 0;
      const z = current().row * LINE;
      dive(AVENUE.x, z, z + RUNWAY.show);
    }
    if (passes(SHOW.tread) && flight.dive > 0.9) tread();
    if (passes(SHOW.home) && flight.goal === 1) land(current().row, current().column);
    if (passes(SHOW.slip)) err();

    // Where the cursor is bound: the map, the middle of the view, the bug, and back to the map
    let to = rest;
    let pace = 5;
    if (show > SHOW.grab && show < SHOW.aim) {
      const off = ramp(SHOW.grab, 2.6, show);
      to = {
        x: rest.x + (width * 0.6 - rest.x) * off,
        y: rest.y + (height * 0.62 - rest.y) * off,
      };
      pace = 6;
    } else if (show >= SHOW.aim && show < SHOW.home) {
      to = bugAt(bug.height + 1.5);
      pace = 5;
    } else if (show >= SHOW.home && show < SHOW.back) {
      to = { x: width * 0.52, y: height * 0.66 };
      pace = 2;
    }
    const near = clock.ease(dt, pace);
    state.cursor.x += (to.x - state.cursor.x) * near;
    state.cursor.y += (to.y - state.cursor.y) * near;
    // Over the bug and to one side of it, then down before its eyes
    const above = ramp(5.2, 3.4, show);
    const narrow = Math.min(1, width / height);
    steer.x = (0.42 * above - 0.1 * Math.sin(show * 0.8)) * narrow;
    steer.y = 0.04 + 0.42 * above;
    return show > SHOW.slip ? rest : undefined;
  };

  const start = () => {
    const { map, origin, scale } = layout();
    state.cursor.x = map[0] + (map[2] - map[0]) * 0.42;
    state.cursor.y = origin[1] + state.grab.z * scale;
    last = { x: state.cursor.x, y: state.cursor.y };
  };
  start();

  return {
    state,
    steer,
    pointing,
    current,
    /** Brings the cursor down on the bug. */
    tread,
    get holding() {
      return holding !== undefined;
    },

    update(dt: number) {
      let over: { readonly x: number; readonly y: number } | undefined;
      if (kept === undefined) {
        over = perform(dt);
      } else {
        kept -= dt;
        if (hovering && flight.dive < 0.5) over = last;
        if (kept < 0 && !holding) {
          kept = undefined;
          relapse = undefined;
          if (flight.goal === 0) {
            show = REST.page;
            if (!bug.alive) err();
          } else if (bug.alive && flight.north && flight.pilot.z > bug.at.z + 8) {
            show = SHOW.aim - 1.5;
          } else {
            show = SHOW.home;
            land(current().row, current().column);
          }
          state.cursor.x = last.x;
          state.cursor.y = last.y;
          state.grab = { x: AVENUE.x, z: current().row * LINE };
        }
      }
      const { cursor, swell, quake } = state;
      cursor.pressed += dt;
      const performing =
        kept === undefined && (show < SHOW.hide || (show > SHOW.aim && show < SHOW.tread + 1));
      const shows =
        performing || treading !== undefined || (kept === undefined && show > SHOW.home);
      cursor.shown += ((shows ? 1 : 0) - cursor.shown) * clock.ease(dt, 8);
      if (treading !== undefined) {
        // Up towards the eye and down on the bug, and only then is it squashed
        const before = treading;
        treading += dt;
        if (before < TREAD.fall && treading >= TREAD.fall) squash();
        const up = Math.sin(Math.min(1, treading / TREAD.fall) ** 0.6 * Math.PI);
        const landed = Math.max(0, treading - TREAD.fall);
        const rest = treading < TREAD.fall ? treading / TREAD.fall : Math.exp(-landed * 4);
        cursor.heft = 1 + (TREAD.least - 1) * rest + (TREAD.most - TREAD.least) * up;
        const at = bugAt(treading < TREAD.fall ? bug.height + 1 : 0.6);
        cursor.x = at.x;
        cursor.y = at.y - up * size.height * 0.12;
        if (treading > TREAD.over) {
          treading = undefined;
          cursor.heft = 1;
        }
      }
      if (!bug.alive && state.wrong) {
        if (bug.squashed > SPILL.right && bug.squashed - dt <= SPILL.right) sound('right');
      }
      if (relapse !== undefined && kept !== undefined && flight.dive < 0.05) {
        relapse -= dt;
        if (relapse < 0) {
          relapse = undefined;
          err();
        }
      }

      state.alive = bug.alive;
      const { x: bugX, y: bugY } = bugAt(bug.height);
      const close = Math.hypot(last.x - bugX, last.y - bugY) < size.height * 0.2;
      const seen =
        kept === undefined ? show > SHOW.aim + 0.35 && show < SHOW.home : hovering && close;
      state.startled = flight.dive > 0.9 && (treading !== undefined || seen);

      const on = over !== undefined && inside(layout().map, over.x, over.y);
      if (on) {
        const at = toWorld(over!.x, over!.y);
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
      if (landing && flight.goal === 0 && flight.dive < 0.12) {
        landing = false;
        state.landed = 1;
        sound('land');
        // The word is put right where it can be seen, once the page is back
        if (!bug.alive && state.wrong) correct();
      }
      state.landed -= state.landed * clock.ease(dt, 1.1);
      const drawn = bug.alive || state.wrong ? 1 : 0;
      state.squiggle += (drawn - state.squiggle) * clock.ease(dt, 5);

      const most = Math.max(0, lines - showing() + 1);
      scrollTo = Math.min(most, Math.max(0, scrollTo));
      state.scroll += (scrollTo - state.scroll) * clock.ease(dt, 7);
    },
  };
}
