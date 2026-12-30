import { bindings, targets, text, type Baked, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createBudget, type Place, TOTALS } from './budget.ts';
import { createCreature, PICTURE } from './creature.ts';
import { createPen, type Desk } from './glyphs.ts';
import { LEFT, Page, pageOf, PITCH, ROW, SLOTS, TEXELS, TOP } from './layout.ts';
import { createMatcher } from './matcher.ts';
import { createMembrane } from './membrane.ts';
import { createMind, type Point } from './mind.ts';
import { createPaper } from './paper.ts';
import { columnsOf, createSheetOfMarks, monthsFor, writeBars, writeSheet } from './writing.ts';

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
  };
  let size = pageOf(surface, 1);
  /** Points to a unit of the cat, whose head and body fill most of the page. */
  const grown = () => Math.min(size.width / 4.6, size.height / 3.3);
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
  const paper = createPaper(root, { page, membrane, picture, fills, format });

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
  await root.compile();

  const first = root.createCommandEncoder();
  const measuring = first.beginComputePass();
  matcher.begin(measuring);
  measuring.end();
  first.submit();

  let budget = createBudget(monthsFor(size));
  let columns = columnsOf(size, budget.months);
  let selected = { from: { column: 5, row: 9 }, to: { column: 5, row: 9 } };
  let dirty = true;
  let seconds = 0;
  let undo = 0;

  const boxOf = (from: Place, to: Place) =>
    d.vec4f(
      LEFT + columns[from.column]! * PITCH,
      TOP + from.row * ROW,
      LEFT + columns[to.column + 1]! * PITCH,
      TOP + (to.row + 1) * ROW,
    );
  /** Where a cell's figure is. */
  const figureAt = (place: Place): Point => {
    const box = boxOf(place, place);
    return { x: box.z - 26, y: (box.y + box.w) / 2 };
  };

  const mind = createMind({
    bite() {
      const place = hunted;
      if (!place) return;
      budget.eat(place);
      dirty = true;
    },
  });
  const { cat } = mind;
  mind.fit(grown());
  let hunted: Place | undefined;

  const fit = () => {
    const next = pageOf(surface, values.zoom / 100);
    if (next.width === size.width && next.height === size.height) return;
    size = next;
    mind.fit(grown());
    budget = createBudget(monthsFor(size));
    columns = columnsOf(size, budget.months);
    dirty = true;
  };
  const layOut = () => {
    paper.edges.write(new Uint32Array(512).map((_, slot) => (columns.includes(slot) ? 1 : 0)));
  };
  layOut();

  const hunt = (place: Place) => {
    hunted = place;
    selected = { from: place, to: place };
    dirty = true;
    mind.hunt(figureAt(place));
  };

  /** Seconds into the show, and which of its moments have passed. */
  let shown = 0;
  let step = 0;
  const show = (dt: number) => {
    shown += dt;
    const moments: [number, () => void][] = [
      [
        0.25,
        () => {
          mind.wake({ x: size.width * 0.44, y: size.height * 0.85 }, 1);
          mind.watch(figureAt(selected.from));
        },
      ],
      [1.35, () => mind.watch('reader')],
      [2.7, () => hunt({ column: Math.min(10, budget.months - 1), row: 19 })],
      [7.2, () => hunt({ column: budget.total, row: TOTALS })],
      [
        11.2,
        () => {
          undo = 1;
          budget.undo();
          dirty = true;
          mind.leave();
        },
      ],
      [
        12.6,
        () => {
          shown = 0;
          step = -1;
        },
      ],
    ];
    while (step >= 0 && moments[step] && shown >= moments[step]![0]) moments[step++]![1]();
    if (step < 0) step = 0;
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      zoom: { label: 'zoom (%)', min: 75, max: 200, step: 5 },
      relief: { min: 0, max: 2, step: 0.05 },
      source: { label: 'show the source' },
      match: { label: 'match glyphs by', options: ['shape', 'brightness'] },
    },
  };
  const pointing: Pointing = {};

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 1 / 20);
      seconds += dt;
      fit();
      show(dt);
      mind.update(dt);
      undo = Math.max(0, undo - dt * 1.6);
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
        layOut();
        writeSheet(cells, budget, size, columns, selected);
        const grand = budget.valueOf(budget.total, TOTALS);
        writeBars(bars, size, {
          cell: selected.from,
          formula: budget.formula(selected.from),
          says: `Year to date: ${grand === undefined ? '#REF!' : budget.grouped(grand)}`,
          undo,
        });
        const table = boxOf({ column: 0, row: 3 }, { column: budget.total, row: 3 });
        const foot = boxOf({ column: 0, row: TOTALS }, { column: budget.total, row: TOTALS });
        paper.look.patch({
          ranges: { 0: table, 1: foot },
          fills: { 0: d.vec4f(0.88, 0.94, 0.905, 1), 1: d.vec4f(0.93, 0.945, 0.955, 1) },
          selected: boxOf(selected.from, selected.to),
          picked: 1,
        });
      }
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
      pass.end();
    },
  };
}
