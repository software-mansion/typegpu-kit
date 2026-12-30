import { bindings, targets, text, type Baked, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createSound } from './audio.ts';
import { createBudget, type Place, TOTALS } from './budget.ts';
import { createCreature, PICTURE } from './creature.ts';
import { createCrumbs, HOME } from './crumbs.ts';
import { createPen, type Desk } from './glyphs.ts';
import {
  EDGES,
  LEFT,
  MENU,
  Page,
  pageOf,
  PITCH,
  ROW,
  SLOTS,
  TABS,
  TEXELS,
  TOP,
} from './layout.ts';
import { createMatcher } from './matcher.ts';
import { createMembrane } from './membrane.ts';
import { createMind, type Point } from './mind.ts';
import { createPaper } from './paper.ts';
import { createShow } from './show.ts';
import { columnsOf, createSheetOfMarks, monthsFor, writeBars, writeSheet } from './writing.ts';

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

export interface SceneOptions {
  readonly font: Baked;
}

/** A budget with a cat in it, drawn in nothing but the sheet's own digits and signs. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = {
    zoom: 100,
    relief: 1,
    match: 'shape' as 'shape' | 'brightness',
    /** Shows the picture the glyphs are matched to in their place. */
    source: false,
    sound: true,
  };
  let size = pageOf(surface, 1);
  /** Points to a unit of the cat, whose head and body fill most of the page. */
  const grown = () => Math.min(size.width / (size.width < size.height ? 3.7 : 4.6), size.height / 3.3);
  const page = root.createUniform(Page);
  const font = text.font(root, options.font);
  const slotted = {
    get width() {
      return size.across * TEXELS.x;
    },
    get height() {
      return size.down * TEXELS.y;
    },
  };
  const views = targets.create(root, slotted, { picture: { format: PICTURE, sampled: true } });
  const { picture } = views;
  const creature = createCreature(root, page);
  const matcher = createMatcher(root, { font, page, picture });
  const membrane = createMembrane(root, { page, size: () => size, picture });
  const shared = bindings.share(root, [membrane.skin, picture]);
  const fills = shared.inject();
  const { format } = surface;
  const paper = createPaper(root, { page, membrane, picture, creature, fills, format });

  const bodies = matcher.marks.as('readonly');
  const over = (p: d.v2f) => {
    'use gpu';
    const at = (p - d.vec2f(LEFT, TOP)) / d.vec2f(PITCH, ROW);
    let covered = d.f32(0);
    if (at.x >= 0 && at.y >= 0 && at.x < d.f32(page.$.slots.x) && at.y < d.f32(page.$.slots.y)) {
      const slot = d.vec2u(at);
      covered = bodies.$[slot.y * page.$.slots.x + slot.x].color.w;
    }
    return d.vec2f(std.saturate(covered * 1.4), std.saturate(membrane.at(p).y * 1.6));
  };
  const desk: Desk = { font, page, membrane, format, fills, over };
  const cells = createSheetOfMarks(root, font, 1 << 13);
  const bars = createSheetOfMarks(root, font, 512);
  const figures = createPen(root, desk, cells.marks);
  const body = createPen(root, desk, matcher.marks);
  const labels = createPen(root, desk, bars.marks);
  const crumbs = createCrumbs(root, font);
  const flying = createPen(root, desk, crumbs.marks);
  const sound = createSound();
  await root.compile();
  root.add(() => sound.destroy());

  const first = root.createCommandEncoder();
  const measuring = first.beginComputePass();
  matcher.begin(measuring);
  measuring.end();
  first.submit();

  let budget = createBudget(monthsFor(size));
  let columns = columnsOf(size, budget.months);
  let selected: Range = { from: HOME_CELL, to: HOME_CELL };
  let dirty = true;
  let seconds = 0;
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
    mind.wake({ x: size.width * (right ? 0.44 : 0.56), y: Math.min(size.height * 0.85, GROUND) }, right ? 1 : -1);
    mind.watch(at ?? { x: size.width * 0.96, y: size.height * 0.62 });
  };
  const show = createShow({ mind, budget: () => budget, wake: () => wake(), hunt, undo });

  const layOut = () => {
    paper.edges.write(Array.from({ length: EDGES }, (_, k) => (columns.includes(k) ? 1 : 0)));
  };
  layOut();
  const fit = () => {
    const next = pageOf(surface, values.zoom / 100);
    if (next.width === size.width && next.height === size.height) return;
    size = next;
    budget = createBudget(monthsFor(size));
    columns = columnsOf(size, budget.months);
    eaten = [];
    hunted = undefined;
    cage = undefined;
    select(HOME_CELL, HOME_CELL);
    mind.calm();
    mind.fit(grown(), size.width);
    layOut();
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
      if (values.sound) sound.wake();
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
      if (values.sound) sound.wake();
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

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      zoom: { label: 'zoom (%)', min: 75, max: 200, step: 5 },
      relief: { min: 0, max: 2, step: 0.05 },
      source: { label: 'show the source' },
      match: { label: 'match glyphs by', options: ['shape', 'brightness'] },
      sound: {},
    },
    write(key) {
      if (key === 'sound' && !values.sound) sound.destroy();
    },
    actions: { undo },
  };
  let showing = true;

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 1 / 20);
      seconds += dt;
      fit();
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

      page.write({
        size: d.vec2f(size.width, size.height),
        slots: d.vec2u(size.across, size.down),
        seconds,
        gap: dt,
        relief: values.relief,
        shape: values.match === 'shape' ? 1 : 0,
        source: values.source ? 1 : 0,
      });
      if (dirty) {
        dirty = false;
        writeSheet(cells, budget, size, columns, selected);
        const grand = budget.valueOf(budget.total, TOTALS);
        writeBars(bars, size, {
          cell: selected.from,
          formula: budget.formula(selected.from),
          says: `Year to date: ${grand === undefined ? '#REF!' : budget.grouped(grand)}`,
          undo: pressed,
        });
        const wide = (row: number) =>
          boxOf({ from: { column: 0, row }, to: { column: budget.total, row } });
        paper.look.patch({
          ranges: { 0: wide(3), 1: wide(TOTALS) },
          fills: { 0: d.vec4f(0.88, 0.94, 0.905, 1), 1: d.vec4f(0.93, 0.945, 0.955, 1) },
          selected: boxOf(selected),
          picked: 1,
          undo: pressed,
        });
      }
      paper.look.patch({
        hovered: hovered ? boxOf({ from: hovered, to: hovered }) : d.vec4f(-99, -99, -98, -98),
        ...(cage && { cage: boxOf(cage.range) }),
        caged: caged < 0.01 ? 0 : caged,
      });
      creature.set(cat.pose, cat.stance, cat);

      const { encoder } = frame;
      const drawing = encoder.beginRenderPass({ colorAttachments: { view: picture.view } });
      if (cat.ink > 0 || cat.glow > 0) creature.draw(drawing);
      drawing.end();
      membrane.record(encoder);
      const compute = encoder.beginComputePass();
      matcher.record(compute, size.across, size.down);
      compute.end();

      const pass = encoder.beginRenderPass({ colorAttachments: { view: surface.view(frame) } });
      shared.bind(pass);
      paper.under(pass);
      figures.draw(pass, cells.count);
      if (!values.source) body.draw(pass, Math.min(SLOTS, size.across * size.down));
      paper.upon(pass);
      paper.around(pass);
      labels.draw(pass, bars.count);
      flying.draw(pass, crumbs.count);
      pass.end();
    },
  };
}
