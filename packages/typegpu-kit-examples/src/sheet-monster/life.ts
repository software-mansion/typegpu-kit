// The budget, the cat in it and the visitor: everything that happens, and none of the drawing

import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { createSound } from './audio.ts';
import { createBudget, type Place, TOTALS } from './budget.ts';
import type { Point } from './cat.ts';
import { type Crumbs, HOME } from './crumbs.ts';
import { LEFT, MENU, type PageSize, PITCH, ROW, TABS, TOP } from './layout.ts';
import { createMind } from './mind.ts';
import { createShow } from './show.ts';
import { columnsOf, monthsFor } from './writing.ts';

/** The cell that is selected as the file opens. */
const HOME_CELL: Place = { column: 5, row: 9 };
/** Figures a click types into an empty cell. */
const TREATS = [9_999, 404, 1_250, 88, 5_318, 777, 42_000];
/** Points down the page that the cat wakes at, over the figures of a tall page. */
const GROUND = TOP + (TOTALS + 8) * ROW;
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
  let budget = createBudget(monthsFor(size));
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

  const mind = createMind({
    bite(at) {
      if (!hunted) return;
      const text = budget.eat(hunted) ?? '0';
      eaten.push({ place: hunted, text });
      crumbs.burst(text + text.slice(0, 4), at, { red: text.length > 7 });
      hunted = undefined;
      dirty = true;
      sound.bite();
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
    hunted = place;
    select(place, place);
    mind.hunt(figureAt(place));
  };
  const free = () => {
    if (!cage) return;
    const box = boxOf(cage.range);
    for (let k = 0; k <= 8; k++) {
      const at = { x: box.x + ((box.z - box.x) * k) / 8, y: box.y + (box.w - box.y) * 0.5 };
      crumbs.burst('||/', at, { em: 30, wide: 40 });
    }
    cage = undefined;
    mind.fit(grown(), size.width);
    sound.bars(1);
  };
  const undo = () => {
    pressed = 1;
    dirty = true;
    hunted = undefined;
    mind.calm();
    mind.empty();
    free();
    const mouth = mind.mouthAt();
    eaten.forEach(({ place, text }, k) => {
      if (k < 24) crumbs.send(text, mouth, figureAt(place), k * 0.05);
    });
    landing = HOME + Math.min(eaten.length, 24) * 0.05;
    if (eaten.length > 0) sound.undo();
    eaten = [];
  };
  const wake = (at?: Point) => {
    const right = !at || at.x > size.width * 0.42;
    mind.wake(
      { x: size.width * (right ? 0.44 : 0.56), y: Math.min(size.height * 0.85, GROUND) },
      right ? 1 : -1,
    );
    mind.watch(at ?? { x: size.width * 0.96, y: size.height * 0.62 });
  };
  const show = createShow({ mind, budget: () => budget, wake: () => wake(), hunt, undo });

  /** Lays out a page of a new size, with a new budget on it. */
  const fit = (next: PageSize) => {
    size = next;
    budget = createBudget(monthsFor(size));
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
      if (at.column === 0) return;
      if (!budget.edible(at)) {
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
      const fitting = Math.min(grown(), wide / 3.3, high / 2.25);
      mind.fit(fitting, size.width, { left: box.x, top: box.y, right: box.z, bottom: box.w });
      if (mind.mood === 'hidden') wake({ x: (box.x + box.z) / 2, y: box.w });
      mind.watch('reader');
      sound.bars(1);
    },
  };
  let showing = true;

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
          show.update(dt);
        }
      } else {
        showing = false;
        // The cell under a pointer that rests is a mouse that stopped
        if (hovered && resting > 1.1 && !dragged && !hunted) {
          resting = 0;
          hunt(hovered);
        }
      }
      if (cage) {
        cage.held += dt;
        if (cage.held > HOLD) free();
      }
      caged += ((cage ? 1 : 0) - caged) * (1 - Math.exp(-dt * 16));
      mind.update(dt);
      crumbs.update(dt);
      landing -= dt;
      if (landing < 0) {
        landing = Infinity;
        budget.undo();
        dirty = true;
      }
      if (pressed > 0) {
        pressed = Math.max(0, pressed - dt * 1.7);
        dirty = true;
      }
      if (budget.update(seconds)) dirty = true;
    },
  };
}
