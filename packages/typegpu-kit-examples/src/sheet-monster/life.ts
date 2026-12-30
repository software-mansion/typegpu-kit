// The budget, the cat in it and the visitor: everything that happens, and none of the drawing

import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { createSound } from './audio.ts';
import { type Place, treatFor } from './budget.ts';
import { ease, eyesOf, over, type Point, standIns } from './cat.ts';
import { type Crumbs, HOME } from './crumbs.ts';
import { LEFT, MENU, type PageSize, PITCH, ROW, TOP } from './layout.ts';
import { createMind } from './mind.ts';
import { createSheet, createTheft, holds, HOME_CELL, type Range } from './sheet.ts';
import { createShow, type Spot } from './show.ts';
import type { Flag } from './writing.ts';

/** Seconds without a touch before the show goes on, and seconds a cage holds. */
const PATIENCE = 6;
const HOLD = 8;

interface Stage {
  readonly size: PageSize;
  readonly crumbs: Crumbs;
  readonly sound: ReturnType<typeof createSound>;
  readonly settings: { readonly sound: boolean };
}

/** A budget that a cat lives in, and what a visitor may do to both. */
export function createLife({ size: first, crumbs, sound, settings }: Stage) {
  const sheet = createSheet(first);
  const { boxOf, cellAt, figureAt, select } = sheet;
  /** Points to a unit of the cat, whose head and body fill most of the page. */
  const grown = ({ width, height } = sheet.size) =>
    Math.min(width / (width < height ? 4.9 : 4.6), height / 3.45);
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
  /** The cell that a selection is being dragged from. */
  let dragged: Place | undefined;
  /** The show's pointer, and how much of it shows. */
  let hand = { x: 0, y: 0, pressed: 0, angle: 0, size: 1, held: 0 };
  let handed = 1;
  /** What it hunts once it has landed. */
  let queued: Place | undefined;
  /** The two cells that stand in for the cat's eyes as it wakes. */
  let lights: readonly d.v4f[] | undefined;
  /** Whether it still wears the flag that it came with, until it first hunts. */
  let flying = false;
  /** The cage's cells and how long it has held. */
  let cage: { range: Range; held: number } | undefined;
  let caged = 0;

  /** Puts back all that was eaten or typed. */
  const land = () => {
    landing = Infinity;
    sheet.budget.undo();
    sheet.touch();
  };

  const theft = createTheft(sheet, crumbs);
  /** The cell whose figure it is eating. */
  let eating: Place | undefined;
  /** Whether what it bit last was the sum of everything. */
  let grand = false;
  let morsel = '';
  let showing = true;
  const mind = createMind({
    bite() {
      if (!hunted) return 0;
      if (landing < Infinity) land();
      const place = hunted;
      grand = place.column === sheet.budget.total && place.row === sheet.budget.totals;
      if (grand && showing) mind.shake();
      const { text, long } = theft.begin(place, mind.mouthAt());
      eaten.push({ place, text });
      morsel = text;
      eating = place;
      hunted = undefined;
      sound.bite();
      return long;
    },
    gulp() {
      eating = undefined;
      sheet.touch();
      const [text, em] = grand ? [morsel, 22] : [morsel.slice(0, 3), 14];
      crumbs.burst(text, mind.mouthAt(), { red: grand, em });
      sound.purr(1.2);
    },
    leap: () => sound.leap(),
    step: () => sound.step(),
    bump: () => sound.bars(0.4),
  });
  const { cat } = mind;
  mind.fit(grown(), sheet.size.width);

  const hunt = (place: Place) => {
    if (!sheet.budget.edible(place)) return;
    if (cage && !holds(cage.range, place)) return;
    if (mind.busy) {
      queued = place;
      return;
    }
    hunted = place;
    flying = false;
    select(place);
    // The show goes from one bite to a worse one
    mind.hunt(figureAt(place), showing && eaten.length > 0);
  };
  const free = () => {
    if (!cage) return;
    const { from, to } = cage.range;
    crumbs.shatter(
      sheet.columns.slice(from.column, to.column + 2).map((slot) => LEFT + slot * PITCH),
      boxOf(cage.range),
    );
    cage = undefined;
    mind.fit(grown(), sheet.size.width);
    sound.bars(1);
  };
  /** Has it give up on whatever it was after. */
  const drop = () => {
    hunted = undefined;
    queued = undefined;
    eating = undefined;
    mind.calm();
  };
  const undo = () => {
    pressed = 1;
    // Nothing stays selected, or letting go of the button would cage it again
    select(sheet.selected.from);
    drop();
    theft.stop();
    mind.empty();
    free();
    const mouth = mind.mouthAt();
    const returned = eaten.slice(0, 24);
    returned.forEach(({ place, text }, k) => {
      const home = figureAt(place);
      crumbs.send(text, mouth, () => home, { wait: k * 0.05 });
    });
    landing = HOME + returned.length * 0.05;
    if (eaten.length > 0) sound.undo();
    eaten = [];
  };
  const wake = (at: Point) => {
    const right = at.x > sheet.size.width * 0.42;
    const ground = TOP + (sheet.budget.favourite.row + 9.5) * ROW;
    mind.wake(
      { x: sheet.size.width * (right ? 0.4 : 0.6), y: Math.min(sheet.size.height * 0.875, ground) },
      right ? 1 : -1,
    );
    mind.watch(at);
    lights = undefined;
    flying = true;
  };

  /** Where the show's pointer goes, wherever that is on a page of this size. */
  const figure = () => sheet.budget.favourite;
  const preyOf = (name: 'figure' | 'total') =>
    name === 'figure' ? figure() : { column: sheet.budget.total, row: sheet.budget.totals };
  const spot = (name: Spot): Point => {
    const { width, height } = sheet.size;
    if (name === 'figure' || name === 'total') {
      const { x, y } = figureAt(preyOf(name));
      return { x: x - 6, y: y + 2 };
    }
    if (name === 'mouth') {
      // Its tip is well inside
      const { x, y } = mind.mouthAt();
      return { x: x - 6, y: y - 15 };
    }
    if (name === 'undo') return { x: width - 46, y: MENU / 2 };
    const [x, y] = {
      start: [0.42, 0.9],
      aside: [0.972, 0.42],
      flinch: [0.98, 0.36],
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
      sheet.budget.undo();
      typed = String(sheet.budget.valueOf(figure().column, figure().row));
      sheet.budget.type(figure(), 0);
      select(HOME_CELL);
    },
    type(digits) {
      sheet.budget.type(figure(), Number(typed.slice(0, digits)));
      sheet.touch();
    },
    close: () => select(HOME_CELL),
    eaten(name) {
      const from = preyOf(name);
      return eaten.some(({ place }) => holds({ from, to: from }, place));
    },
    select: (name) => select(preyOf(name)),
    wake: () => wake({ x: hand.x, y: hand.y }),
    hunt: (name) => hunt(preyOf(name)),
    undo,
  });

  /** Lays out a page of a new size, with a new budget on it. */
  const fit = (next: PageSize) => {
    sheet.fit(next);
    crumbs.clear();
    dragged = undefined;
    hovered = undefined;
    caged = 0;
    eaten = [];
    drop();
    lights = undefined;
    flying = false;
    cage = undefined;
    landing = Infinity;
    theft.stop();
    show.restart();
    mind.vanish();
    mind.fit(grown(), sheet.size.width);
  };

  const pointOf = (x: number, y: number): Point => ({
    x: x * sheet.size.width,
    y: y * sheet.size.height,
  });
  /** A visitor takes over from the show, and from what it had not typed yet. */
  const touched = (pressing = false) => {
    if (pressing && settings.sound) sound.wake();
    if (showing && eaten.length === 0) land();
    mind.stay();
    showing = false;
    idle = 0;
    show.restart();
  };
  const pointing: Pointing = {
    move(x, y) {
      touched();
      const at = cellAt(pointOf(x, y));
      if (at?.column !== hovered?.column || at?.row !== hovered?.row) resting = 0;
      hovered = at;
      if (mind.mood === 'hidden') wake(pointOf(x, y));
      mind.watch(pointOf(x, y));
    },
    leave() {
      hovered = undefined;
      mind.watch('reader');
    },
    press(x, y) {
      touched(true);
      if (y * sheet.size.height < MENU && x * sheet.size.width > sheet.size.width - 80) {
        undo();
        return;
      }
      const at = cellAt(pointOf(x, y));
      if (!at) return;
      // What is still on its way home is there already
      if (landing < Infinity) land();
      select(at);
      sound.key();
      if (mind.mood === 'hidden') wake(pointOf(x, y));
      if (!sheet.budget.edible(at)) {
        if (!sheet.budget.open(at)) return;
        sheet.budget.type(at, treatFor(at));
        crumbs.burst('+', figureAt(at));
      }
      hunt(at);
    },
    drag(x, y, start) {
      touched(true);
      if (start) dragged = undefined;
      const at = cellAt(pointOf(x, y));
      if (!at) return;
      dragged ??= at;
      // A press inside a cage feeds what is in it, and only another selection opens it
      if (at.column !== dragged.column || at.row !== dragged.row) free();
      const [c, r] = [dragged.column, dragged.row];
      select(
        { column: Math.min(c, at.column), row: Math.min(r, at.row) },
        { column: Math.max(c, at.column), row: Math.max(r, at.row) },
      );
    },
    end() {
      if (!dragged) return;
      dragged = undefined;
      const { from, to } = sheet.selected;
      if (to.column - from.column < 1 || to.row - from.row < 4) return;
      // Everything selected gets borders, and what is in them stays in them
      cage = { range: sheet.selected, held: 0 };
      const box = boxOf(sheet.selected);
      const [wide, high] = [box.z - box.x, box.w - box.y];
      drop();
      const fitting = Math.min(grown(), wide / 3.6, high / 2.4);
      mind.fit(fitting, sheet.size.width, { left: box.x, top: box.y, right: box.z, bottom: box.w });
      if (mind.mood === 'hidden') wake({ x: (box.x + box.z) / 2, y: box.w });
      mind.watch('reader');
      sound.bars(1);
    },
  };
  /** The cells or the eyes they turn into, with the middle and half the size of each. */
  const eyes = () => {
    if (!lights) {
      const from = cellAt(eyesOf(cat).at[0]) ?? HOME_CELL;
      const column = Math.min(from.column, sheet.columns.length - 3);
      lights = [column, column + 1]
        .map((k) => ({ ...from, column: k }))
        .map((place) => boxOf({ from: place, to: place }));
    }
    return standIns(cat, lights);
  };

  return {
    cat,
    pointing,
    /** Takes back everything, for a visitor. */
    undo() {
      touched(true);
      undo();
    },
    fit,
    sheet,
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
    eyes,
    /** The cell whose figure is being eaten. */
    get eating() {
      return eating;
    },
    /** A flag over the first cell to light up, then over its head, with the name it goes by. */
    get flag(): Flag | undefined {
      if (!lights || !flying) return undefined;
      const { x, y } = over(cat, lights[0]!);
      const name = cat.slit > 0.5 ? 'Anonymous cat' : 'Anonymous editor';
      return { box: d.vec4f(x, y - 14, x + 100, y), name };
    },
    /** How pressed the undo button is. */
    get pressed() {
      return pressed;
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
          hovered = hand.held > 0 ? undefined : cellAt(hand);
          if (hand.pressed > 0.9 && hand.y < MENU) pressed = 1;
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
        hunt(queued);
        queued = undefined;
      }
      if (cage && (cage.held += dt) > HOLD) free();
      caged += ((cage ? 1 : 0) - caged) * ease(dt, 16);
      mind.update(dt);
      theft.update(dt, mind.mouthAt);
      crumbs.update(dt);
      handed += ((showing ? 1 : 0) - handed) * ease(dt, 14);
      sound.hush(idle > PATIENCE);
      landing -= dt;
      if (landing < 0) land();
      pressed = Math.max(0, pressed - dt * 1.7);
      if (sheet.budget.update(seconds)) sheet.touch();
    },
  };
}
