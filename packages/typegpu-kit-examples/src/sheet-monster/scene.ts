import {
  bindings,
  targets,
  text,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Settings } from '../settings.ts';
import { createSound } from './audio.ts';
import { TOTALS } from './budget.ts';
import { createCreature, PICTURE } from './creature.ts';
import { createCrumbs } from './crumbs.ts';
import { createPen, type Desk } from './glyphs.ts';
import { EDGES, LEFT, Page, pageOf, PITCH, ROW, SLOTS, TEXELS, TOP } from './layout.ts';
import { createLife } from './life.ts';
import { createMatcher } from './matcher.ts';
import { createMembrane } from './membrane.ts';
import { createPaper } from './paper.ts';
import { createSheetOfMarks, writeBars, writeSheet } from './writing.ts';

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

  const life = createLife({ size, crumbs, sound, settings: values });
  const { cat, boxOf } = life;
  let seconds = 0;
  const begin = () => {
    const { columns } = life;
    paper.edges.write(Array.from({ length: EDGES }, (_, k) => (columns.includes(k) ? 1 : 0)));
  };
  begin();

  /** Writes what the sheet and the bars around it say. */
  const write = () => {
    const { budget, columns, selected, pressed } = life;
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
    actions: { undo: life.undo },
  };

  return {
    settings,
    pointing: life.pointing,

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 1 / 20);
      seconds += dt;
      const next = pageOf(surface, values.zoom / 100);
      if (next.width !== size.width || next.height !== size.height) {
        size = next;
        life.fit(size);
        begin();
      }
      life.update(dt, seconds);
      page.write({
        size: d.vec2f(size.width, size.height),
        slots: d.vec2u(size.across, size.down),
        seconds,
        gap: dt,
        relief: values.relief,
        shape: values.match === 'shape' ? 1 : 0,
        source: values.source ? 1 : 0,
      });
      if (life.changed()) write();
      const { hovered, cage } = life;
      paper.look.patch({
        hovered: hovered ? boxOf({ from: hovered, to: hovered }) : d.vec4f(-99, -99, -98, -98),
        ...(cage.box && { cage: cage.box }),
        caged: cage.shut,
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
