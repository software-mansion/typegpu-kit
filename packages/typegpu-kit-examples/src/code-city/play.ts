// Who has the pointer: the reader, or the show that plays until they take it

import { cameras, clock } from '@typegpu/kit';
import type { Pointing } from '../contract.ts';
import { AVENUE, LINE, type Building } from './city.ts';
import { slipsOf, type Bug } from './bug.ts';
import { ramp, type Flight, type Steer } from './flight.ts';
import { GUTTER, type Layout, type Rect } from './layout.ts';

/** The show, in seconds: when it grabs the map, treads on the bug, goes home and errs again. */
const SHOW = { grab: 0.12, aim: 7.2, tread: 8.8, home: 10.6, slip: 15.8, loop: 17.2 };
/** Seconds without the reader before the show goes on, and where in it, over page and city. */
const REST = { after: 9, page: -1.6, city: 4 };
/** World units from the bug the show sets down, and how far a dive elsewhere does. */
const RUNWAY = { show: 45, reader: 16 };
/** Seconds between treading on the bug and going home to see the word put right. */
const ADMIRE = 1.8;

export type Sound = 'lift' | 'land' | 'squash' | 'type';

const inside = ([left, top, right, bottom]: Rect, x: number, y: number) =>
  x >= left && x <= right && y >= top && y <= bottom;

export function createPlay(options: {
  readonly city: readonly Building[];
  readonly lines: number;
  readonly view: cameras.CpuView;
  readonly flight: Flight;
  readonly bug: Bug;
  readonly layout: () => Layout;
  readonly size: { readonly width: number; readonly height: number };
  /** Misspells or corrects a word. */
  readonly spell: (building: number, text: string) => void;
  /** Lets sound start, from a press. */
  readonly wake: () => void;
  readonly sound: (sound: Sound) => void;
}) {
  const { city, lines, view, flight, bug, layout, size, spell, wake, sound } = options;
  const slips = slipsOf(city);
  let slip = 0;
  let show = 0;
  /** Seconds since the reader last touched anything, or undefined while the show plays. */
  let rested: number | undefined;
  let hovering = true;
  let holding: { x: number; y: number } | undefined;
  let last = { x: 0, y: 0 };
  let goingHome: number | undefined;
  /** Whether the page is still to light the line landed on. */
  let landing = false;
  /** Where the page is scrolling to. */
  let scrollTo = 0;

  const steer: Steer = { x: 0, y: 0, yaw: 0, pitch: 0 };
  const state = {
    /** The show's cursor, in pixels, whether it shows, and seconds since it pressed. */
    cursor: { x: 0, y: 0, shown: 1, pressed: 9 },
    /** The point of the map under the pointer, in world units, and how far roofs swell to it. */
    swell: { x: AVENUE.x, z: 0, by: 0.9 },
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
  const err = () => {
    slip = (slip + 1) % slips.length;
    spell(current().building, current().wrong);
    state.wrong = true;
    state.squiggle = 0;
    bug.hatch();
    sound('type');
  };
  const tread = () => {
    if (!bug.alive) return;
    bug.squash();
    state.quake = { x: bug.at.x, z: bug.at.z, since: 0 };
    goingHome = ADMIRE;
    sound('squash');
  };

  spell(current().building, current().wrong);
  state.caret = { row: current().row, column: current().column };
  state.scroll = scrollTo = centred(current().row);
  state.grab = { x: AVENUE.x, z: current().row * LINE };
  state.swell.z = state.grab.z;

  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  /** What a tap in the city lands on: the bug, a building, or the page. */
  const tapped = (x: number, y: number) => {
    view.rayAt(x * size.width, y * size.height, ray);
    const [ox, oy, oz] = ray.origin as [number, number, number];
    const [dx, dy, dz] = ray.direction as [number, number, number];
    if (bug.alive) {
      const [cx, cy, cz] = [bug.at.x - ox, bug.height + 1 - oy, bug.at.z - oz];
      const along = cx * dx + cy * dy + cz * dz;
      const miss = Math.sqrt(Math.max(0, cx * cx + cy * cy + cz * cz - along * along));
      if (along > 0 && miss < 5.5 * bug.at.size) return 'bug';
    }
    let nearest = Infinity;
    let hit: Building | undefined;
    for (const building of city) {
      const west = building.column + building.aside;
      const spans = [
        [west - ox, west + building.text.length - ox, dx],
        [-oy, building.height - oy, dy],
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
    return hit;
  };

  /** The reader has the pointer. */
  const take = (x: number, y: number) => {
    rested = 0;
    last = { x: x * size.width, y: y * size.height };
  };

  const pointing: Pointing = {
    move(x, y) {
      take(x, y);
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
      take(x, y);
      wake();
      const { code, map, line, advance } = layout();
      if (flight.dive > 0.5) {
        const hit = tapped(x, y);
        if (hit === 'bug') tread();
        else if (hit) land(hit.row, hit.column);
        else land(state.caret.row, state.caret.column);
        return;
      }
      if (inside(map, last.x, last.y)) {
        const at = toWorld(last.x, last.y);
        dive(at.x, at.z, at.z + RUNWAY.reader);
      } else if (inside(code, last.x, last.y)) {
        const row = Math.floor((last.y - code[1]) / line - 0.5 + state.scroll);
        const column = Math.round((last.x - code[0]) / advance - GUTTER);
        state.caret = {
          row: Math.min(lines - 1, Math.max(0, row)),
          column: Math.max(0, column),
        };
        const { building, right } = current();
        const near = column >= current().column - 1 && column <= current().column + right.length;
        if (row === current().row && near && bug.alive) {
          bug.squash();
          spell(building, right);
          state.wrong = false;
          sound('type');
        }
      }
    },
    drag(x, y, start) {
      const before = last;
      take(x, y);
      hovering = true;
      const { map, line } = layout();
      if (start) {
        wake();
        holding = flight.dive < 0.5 && inside(map, last.x, last.y) ? last : undefined;
        if (holding) {
          const at = toWorld(last.x, last.y);
          state.grab = at;
          flight.enter(at.z + RUNWAY.reader);
          sound('lift');
        }
        return;
      }
      const [dx, dy] = [last.x - before.x, last.y - before.y];
      if (holding) {
        const moved = Math.hypot(last.x - holding.x, last.y - holding.y);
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
      rested = 0;
      if (flight.dive > 0.5) {
        if (by > 1.01) land(state.caret.row, state.caret.column);
      } else if (inside(layout().map, last.x, last.y) && by < 1) {
        const at = toWorld(last.x, last.y);
        if (flight.goal === 0) dive(at.x, at.z, at.z + RUNWAY.reader);
      } else {
        scrollTo += Math.log(by) * 25;
      }
    },
  };

  /** Moves the show on by `dt`, and the cursor it shows. */
  const perform = (dt: number) => {
    const before = show;
    show += dt;
    const { map } = layout();
    const { width, height } = size;
    const passes = (at: number) => before < at && show >= at;
    const rest = {
      x: map[0] + (map[2] - map[0]) * 0.42,
      y: layout().origin[1] + state.grab.z * layout().scale,
    };

    if (passes(SHOW.grab) && flight.dive < 0.3) {
      state.cursor.pressed = 0;
      const z = current().row * LINE;
      dive(AVENUE.x, z, z + RUNWAY.show);
    }
    if (passes(SHOW.tread) && bug.alive) {
      state.cursor.pressed = 0;
      tread();
    }
    if (passes(SHOW.home) && flight.goal === 1) land(current().row, current().column);
    if (passes(SHOW.slip)) err();
    if (show >= SHOW.loop) {
      show -= SHOW.loop;
      state.grab.z = current().row * LINE;
    }

    // Where the cursor is bound: the map, the middle of the view, the bug, and back to the map
    let to = rest;
    let pace = 4;
    if (show > SHOW.grab && show < SHOW.aim) {
      const lifted = ramp(SHOW.grab, 2.6, show);
      to = {
        x: rest.x + (width * 0.6 - rest.x) * lifted,
        y: rest.y + (height * 0.62 - rest.y) * lifted,
      };
      pace = 6;
    } else if (show >= SHOW.aim && show < SHOW.home) {
      const at = [0, 0, 0];
      view.projectAt([bug.at.x, bug.height + 1.5, bug.at.z], at);
      to = { x: at[0]! * width, y: at[1]! * height };
      pace = 3.6;
    } else if (show >= SHOW.home && show < 14.2) {
      to = { x: width * 0.52, y: height * 0.66 };
      pace = 2;
    }
    const near = clock.ease(dt, pace);
    state.cursor.x += (to.x - state.cursor.x) * near;
    state.cursor.y += (to.y - state.cursor.y) * near;
    steer.x = Math.sin(show * 0.8) * 0.35;
    steer.y = 0.05 + 0.22 * ramp(4.6, 3, show);
    return show < SHOW.grab + 1.5 || show > 14.8 ? rest : undefined;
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
    get holding() {
      return holding !== undefined;
    },
    get homing() {
      return scrollTo;
    },

    update(dt: number) {
      let over: { readonly x: number; readonly y: number } | undefined;
      if (rested === undefined) {
        over = perform(dt);
      } else {
        rested += dt;
        if (hovering && flight.dive < 0.5) over = last;
        if (rested > REST.after && !holding) {
          rested = undefined;
          show = flight.goal === 1 ? REST.city : REST.page;
          if (!bug.alive && flight.goal === 0) err();
          state.cursor.x = last.x;
          state.cursor.y = last.y;
          state.grab = { x: AVENUE.x, z: current().row * LINE };
        }
      }
      const { cursor, swell, quake } = state;
      cursor.pressed += dt;
      cursor.shown += ((rested === undefined ? 1 : 0) - cursor.shown) * clock.ease(dt, 8);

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
        if (!bug.alive && state.wrong) {
          spell(current().building, current().right);
          state.wrong = false;
        }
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
