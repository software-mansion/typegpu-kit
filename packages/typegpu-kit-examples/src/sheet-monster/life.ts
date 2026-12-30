// The budget, the cat in it and the visitor: everything that happens, and none of the drawing

import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { createSound } from './audio.ts';
import { createBudget, type Place } from './budget.ts';
import { eyesOf, type Point } from './cat.ts';
import { type Crumbs, HOME } from './crumbs.ts';
import { LEFT, MENU, type PageSize, PITCH, ROW, TABS, TOP } from './layout.ts';
import { createMind } from './mind.ts';
import { createShow, type Spot } from './show.ts';
import { columnsOf, linesFor, monthsFor } from './writing.ts';

/** The cell that is selected as the file opens. */
const HOME_CELL: Place = { column: 2, row: 9 };
/** Figures a click types into an empty cell. */
const TREATS = [9_999, 404, 1_250, 88, 5_318, 777, 42_000];
/** Seconds without a touch before the show goes on, and seconds a cage holds. */
const PATIENCE = 6;
const HOLD = 8;

interface Range {
  readonly from: Place;
  readonly to: Place;
}

interface Stage {
  size: PageSize;
  readonly crumbs: Crumbs;
  readonly sound: ReturnType<typeof createSound>;
  readonly settings: { readonly sound: boolean };
}

/** A budget that a cat lives in, and what a visitor may do to both. */
export function createLife({ size, crumbs, sound, settings }: Stage) {
  /** Points to a unit of the cat, whose head and body fill most of the page. */
  const grown = () =>
    Math.min(size.width / (size.width < size.height ? 3.7 : 4.6), size.height / 3.3);
  let budget = createBudget(monthsFor(size), linesFor(size));
  let columns = columnsOf(size, budget.months);
  let selected: Range = { from: HOME_CELL, to: HOME_CELL };
  /** The sheet no longer says what the budget does. */
  let dirty = true;
  /** How pressed the undo button is, and seconds until what it takes back has landed. */
  let pressed = 0;
  let landing = Infinity;
  /** The cell being hunted, and what was eaten from where. */
  let hunted: Place | undefined;
  let eaten: { place: Place; text: string }[] = [];
  /** Seconds since a visitor touched the page, and since the pointer came to its cell. */
  let idle = Infinity;
  let resting = 0;
  let hovered: Place | undefined;
  /** The show's pointer, and how much of it shows. */
  let hand = { x: 0, y: 0, pressed: 0, angle: 0 };
  let handed = 1;
  /** What it hunts once it has landed. */
  let queued: Place | undefined;
  /** The two cells that stand in for the cat's eyes as it wakes. */
  let lights: readonly d.v4f[] | undefined;
  /** The cage's cells and how long it has held. */
  let cage: { range: Range; held: number } | undefined;
  let caged = 0;

  const boxOf = ({ from, to }: Range) =>
    d.vec4f(
      LEFT + columns[from.column]! * PITCH,
      TOP + from.row * ROW,
      LEFT + columns[to.column + 1]! * PITCH,
      TOP + (to.row + 1) * ROW,
    );
  /** Where a cell's figure is. */
  const figureAt = (place: Place): Point => {
    const box = boxOf({ from: place, to: place });
    return { x: box.z - 26, y: (box.y + box.w) / 2 };
  };
  /** The cell at a point of the page, if there is one. */
  const cellAt = (x: number, y: number): Place | undefined => {
    const [px, py] = [x * size.width, y * size.height];
    if (px < LEFT || py < TOP || py > size.height - TABS) return undefined;
    const slot = (px - LEFT) / PITCH;
    const column = columns.findIndex((start, k) => slot >= start && slot < (columns[k + 1] ?? 0));
    return column < 0 ? undefined : { column, row: Math.floor((py - TOP) / ROW) };
  };

  /** Whether what it bit last was the sum of everything. */
  let grand = false;
  let morsel = '';
  let showing = true;
  const mind = createMind({
    bite(at) {
      if (!hunted) return;
      const text = budget.eat(hunted) ?? '0';
      eaten.push({ place: hunted, text });
      morsel = text;
      grand = hunted.column === budget.total && hunted.row === budget.totals;
      if (grand && showing) mind.shake();
      // Digit by digit, the first out is the nearest
      const digits = [...text];
      digits.forEach((digit, k) => {
        const from = { x: at.x + 21 - (digits.length - 1 - k) * 7.8, y: at.y };
        const order = from.x > cat.x ? k : digits.length - 1 - k;
        const options = {
          wait: order * 0.03,
          long: 0.26,
          rise: 14,
          em: grand ? 19 : 15,
          red: grand,
        };
        crumbs.send(digit, from, mind.mouthAt, options);
      });
      hunted = undefined;
      dirty = true;
      sound.bite();
    },
    gulp() {
      crumbs.burst(grand ? morsel : morsel.slice(0, 3), mind.mouthAt(), {
        red: grand,
        em: grand ? 22 : 14,
      });
      sound.purr(1.2);
    },
    leap: () => sound.leap(),
    step: () => sound.step(),
    bump: () => sound.bars(0.4),
  });
  const { cat } = mind;
  mind.fit(grown(), size.width);

  const select = (from: Place, to: Place) => {
    selected = { from, to };
    dirty = true;
  };
  const hunt = (place: Place) => {
    if (!budget.edible(place)) return;
    if (cage) {
      const { from, to } = cage.range;
      const { column, row } = place;
      if (column < from.column || column > to.column || row < from.row || row > to.row) return;
    }
    if (mind.busy) {
      queued = place;
      return;
    }
    hunted = place;
    select(place, place);
    mind.hunt(figureAt(place));
  };
  const free = () => {
    if (!cage) return;
    const box = boxOf(cage.range);
    // Each bar breaks where it stood
    for (const start of columns) {
      const x = LEFT + start * PITCH;
      if (x < box.x || x > box.z) continue;
      for (let y = box.y + ROW; y < box.w; y += ROW * 3) {
        crumbs.burst('|', { x, y }, { em: 26, wide: 6 });
      }
    }
    cage = undefined;
    mind.fit(grown(), size.width);
    sound.bars(1);
  };
  const undo = () => {
    pressed = 1;
    dirty = true;
    hunted = undefined;
    queued = undefined;
    mind.calm();
    mind.empty();
    free();
    const mouth = mind.mouthAt();
    eaten.forEach(({ place, text }, k) => {
      if (k < 24) {
        const home = figureAt(place);
        crumbs.send(text, mouth, () => home, { wait: k * 0.05 });
      }
    });
    landing = HOME + Math.min(eaten.length, 24) * 0.05;
    if (eaten.length > 0) sound.undo();
    eaten = [];
  };
  const wake = (at: Point) => {
    const right = at.x > size.width * 0.42;
    const ground = TOP + (budget.favourite.row + 9.5) * ROW;
    mind.wake(
      { x: size.width * (right ? 0.4 : 0.6), y: Math.min(size.height * 0.88, ground) },
      right ? 1 : -1,
    );
    mind.watch(at);
    lights = undefined;
  };

  /** Where the show's pointer goes, wherever that is on a page of this size. */
  const figure = () => budget.favourite;
  const total = () => ({ column: budget.total, row: budget.totals });
  const spot = (name: Spot): Point => {
    const { width, height } = size;
    if (name === 'figure' || name === 'total') {
      const { x, y } = figureAt(name === 'figure' ? figure() : total());
      return { x: x - 6, y: y + 2 };
    }
    if (name === 'mouth') return mind.mouthAt();
    if (name === 'undo') return { x: width - 46, y: MENU / 2 };
    const [x, y] = {
      start: [0.42, 0.9],
      aside: [0.93, 0.42],
      clear: [0.8, 0.2],
    }[name]!;
    return { x: width * x!, y: height * y! };
  };
  /** The figure that the show types, as the budget has it. */
  let typed = '';
  const show = createShow({
    mind,
    spot,
    open() {
      budget.undo();
      typed = String(budget.valueOf(figure().column, figure().row));
      budget.type(figure(), 0);
      select(HOME_CELL, HOME_CELL);
    },
    type(digits) {
      budget.type(figure(), Number(typed.slice(0, digits)));
      dirty = true;
    },
    /** Takes the typing back too, so that the show ends as it began. */
    close() {
      budget.type(figure(), 0);
      select(HOME_CELL, HOME_CELL);
    },
    eaten(name) {
      const { column, row } = name === 'figure' ? figure() : total();
      return eaten.some(({ place }) => place.column === column && place.row === row);
    },
    select(name) {
      const place = name === 'figure' ? figure() : total();
      select(place, place);
    },
    wake: () => wake({ x: hand.x, y: hand.y }),
    hunt: (name) => hunt(name === 'figure' ? figure() : total()),
    undo,
  });

  /** Lays out a page of a new size, with a new budget on it. */
  const fit = (next: PageSize) => {
    size = next;
    budget = createBudget(monthsFor(size), linesFor(size));
    columns = columnsOf(size, budget.months);
    eaten = [];
    hunted = undefined;
    cage = undefined;
    select(HOME_CELL, HOME_CELL);
    mind.calm();
    mind.fit(grown(), size.width);
  };

  /** A visitor takes over from the show. */
  const touched = () => {
    idle = 0;
    show.restart();
  };
  let dragged: Place | undefined;
  const pointing: Pointing = {
    move(x, y) {
      touched();
      const at = cellAt(x, y);
      if (at?.column !== hovered?.column || at?.row !== hovered?.row) resting = 0;
      hovered = at;
      if (mind.mood === 'hidden') wake({ x: x * size.width, y: y * size.height });
      mind.watch({ x: x * size.width, y: y * size.height });
    },
    leave() {
      hovered = undefined;
      mind.watch('reader');
    },
    press(x, y) {
      touched();
      if (settings.sound) sound.wake();
      if (y * size.height < MENU && x * size.width > size.width - 80) {
        undo();
        return;
      }
      const at = cellAt(x, y);
      if (!at) return;
      select(at, at);
      sound.key();
      if (mind.mood === 'hidden') wake({ x: x * size.width, y: y * size.height });
      if (!budget.edible(at)) {
        if (!budget.open(at)) return;
        budget.type(at, TREATS[(at.row * 5 + at.column) % TREATS.length]!);
        crumbs.burst('+', figureAt(at));
      }
      hunt(at);
    },
    drag(x, y, start) {
      touched();
      if (settings.sound) sound.wake();
      const at = cellAt(x, y);
      if (!at) return;
      if (start || !dragged) {
        dragged = at;
        if (cage) free();
      }
      const [c, r] = [dragged.column, dragged.row];
      select(
        { column: Math.min(c, at.column), row: Math.min(r, at.row) },
        { column: Math.max(c, at.column), row: Math.max(r, at.row) },
      );
    },
    end() {
      dragged = undefined;
      const { from, to } = selected;
      if (to.column - from.column < 1 || to.row - from.row < 4) return;
      // Everything selected gets borders, and what is in them stays in them
      cage = { range: selected, held: 0 };
      const box = boxOf(selected);
      const [wide, high] = [box.z - box.x, box.w - box.y];
      hunted = undefined;
      mind.calm();
      const fitting = Math.min(grown(), wide / 3.6, high / 2.4);
      mind.fit(fitting, size.width, { left: box.x, top: box.y, right: box.z, bottom: box.w });
      if (mind.mood === 'hidden') wake({ x: (box.x + box.z) / 2, y: box.w });
      mind.watch('reader');
      sound.bars(1);
    },
  };
  /** The cells or the eyes they turn into, with the middle and half the size of each. */
  const standIns = () => {
    const eyes = eyesOf(cat);
    if (!lights) {
      const left = eyes.at[0];
      const from = cellAt(left.x / size.width, left.y / size.height) ?? HOME_CELL;
      const to = { ...from, column: from.column + 1 };
      lights = [from, to].map((place) => boxOf({ from: place, to: place }));
    }
    const { round } = cat;
    const mix = (a: number, b: number) => a + (b - a) * round;
    return lights.map((cell, k) => {
      const eye = eyes.at[k]!;
      return d.vec4f(
        mix((cell.x + cell.z) / 2, eye.x),
        mix((cell.y + cell.w) / 2, eye.y),
        mix((cell.z - cell.x) / 2, eyes.size),
        mix(ROW / 2, eyes.size) * Math.max(0.06, cat.stance.eyes),
      );
    });
  };

  return {
    cat,
    pointing,
    undo,
    fit,
    boxOf,
    get budget() {
      return budget;
    },
    get columns(): readonly number[] {
      return columns;
    },
    get selected() {
      return selected;
    },
    get hovered() {
      return hovered;
    },
    /** The cage's box, and how much of it is there. */
    get cage() {
      return { box: cage && boxOf(cage.range), shut: caged < 0.01 ? 0 : caged };
    },
    /** The show's pointer, and how much of it shows. */
    get hand() {
      return { ...hand, shown: handed };
    },
    standIns,
    /** How pressed the undo button is. */
    get pressed() {
      return pressed;
    },
    /** Whether the sheet has changed since this was last asked. */
    changed() {
      const was = dirty;
      dirty = false;
      return was;
    },
    update(dt: number, seconds: number) {
      idle += dt;
      resting += dt;
      if (idle > PATIENCE) {
        // Whatever a visitor left behind is taken back before the show goes on
        if (Number.isFinite(idle)) {
          idle = Infinity;
          hovered = undefined;
          if (eaten.length > 0 || cage) undo();
          mind.leave();
        }
        if (mind.mood === 'hidden' || showing) {
          showing = true;
          hand = show.update(dt);
          hovered = cellAt(hand.x / size.width, hand.y / size.height);
        }
      } else {
        showing = false;
        // The cell under a pointer that rests is a mouse that stopped
        if (hovered && resting > 1.1 && !dragged && !hunted) {
          resting = 0;
          hunt(hovered);
        }
      }
      if (queued && !mind.busy) {
        const place = queued;
        queued = undefined;
        hunt(place);
      }
      if (cage) {
        cage.held += dt;
        if (cage.held > HOLD) free();
      }
      caged += ((cage ? 1 : 0) - caged) * (1 - Math.exp(-dt * 16));
      mind.update(dt);
      crumbs.update(dt);
      handed += ((idle > PATIENCE ? 1 : 0) - handed) * (1 - Math.exp(-dt * 14));
      sound.hush(idle > PATIENCE);
      landing -= dt;
      if (landing < 0) {
        landing = Infinity;
        budget.undo();
        dirty = true;
      }
      if (pressed > 0) {
        pressed = Math.max(0, pressed - dt * 1.7);
      }
      if (budget.update(seconds)) dirty = true;
    },
  };
}
