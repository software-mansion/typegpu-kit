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
import { nameOf } from './budget.ts';
import { createCreature, PICTURE } from './creature.ts';
import { createCrumbs } from './crumbs.ts';
import { createPen, type Desk } from './glyphs.ts';
import { ACROSS, FILLED, LEFT, Page, pageOf, PITCH, ROW, SLOTS, TEXELS, TOP } from './layout.ts';
import { createLife } from './life.ts';
import { createMatcher } from './matcher.ts';
import { createMembrane } from './membrane.ts';
import { createPaper, numberOf } from './paper.ts';
import { createPointer } from './pointer.ts';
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
    const skin = membrane.at(p);
    // The page keeps clear of the creature, a character's width around it
    const clear = std.smoothstep(0.08, 0.3, skin.z);
    return d.vec2f(std.max(std.saturate(covered * 1.4), clear), std.saturate(skin.y * 1.6));
  };
  const desk: Desk = { font, page, membrane, format, fills, over };
  const cells = createSheetOfMarks(root, font, 1 << 13);
  const bars = createSheetOfMarks(root, font, 512);
  const figures = createPen(root, desk, cells.marks);
  const body = createPen(root, desk, matcher.marks);
  const labels = createPen(root, desk, bars.marks);
  const pointer = createPointer(root, page, format);
  const crumbs = createCrumbs(root, font);
  const flying = createPen(root, desk, crumbs.marks);
  const sound = createSound();
  await root.compile();
  root.add(() => sound.destroy());

  const first = root.createCommandEncoder();
  const measuring = first.beginComputePass();
  matcher.measure(measuring);
  measuring.end();
  first.submit();

  const life = createLife({ size, crumbs, sound, settings: values });
  const { cat, sheet } = life;
  const { boxOf } = sheet;
  let seconds = 0;
  /** How pressed the undo button was as it was last written. */
  let button = 0;
  let flagged = false;
  const begin = () => {
    let column = -1;
    paper.columns.write(
      Array.from({ length: ACROSS }, (_, slot) => {
        const begins = sheet.columns[column + 1] === slot;
        if (begins) column++;
        return column * 2 + (begins ? 1 : 0);
      }),
    );
  };
  begin();

  const filling = new Uint32Array(FILLED * FILLED);
  /** Writes what the bars around the sheet say. */
  const writeAround = () => {
    const { budget, selected } = sheet;
    const { pressed } = life;
    const grand = budget.valueOf(budget.total, budget.totals);
    writeBars(bars, size, {
      cell: selected.from,
      formula: life.eating ? `=EAT(${nameOf(life.eating)})` : budget.formula(selected.from),
      says: `Year to date: ${grand === undefined ? '#REF!' : budget.grouped(grand)}`,
      undo: pressed,
      flag: life.flag,
    });
    paper.look.patch({
      undo: pressed,
      flagged: life.flag ? 1 : 0,
      ...(life.flag && { flag: life.flag }),
    });
  };
  /** Writes what the sheet says. */
  const write = () => {
    const { budget, columns, selected } = sheet;
    writeSheet(cells, budget, size, columns, selected);
    filling.fill(0);
    for (let row = 0; row < Math.min(budget.rows, FILLED); row++) {
      for (let column = 0; column <= budget.total; column++) {
        filling[row * FILLED + column] = numberOf(budget.fillOf(column, row));
      }
    }
    paper.filling.write(filling);
    paper.look.patch({ selected: boxOf(selected) });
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
        relief: values.relief * (1 + 0.8 * life.cage.shut),
        shape: values.match === 'shape' ? 1 : 0,
        source: values.source ? 1 : 0,
      });
      const changed = sheet.changed();
      if (changed) write();
      if (changed || life.pressed !== button || flagged !== (life.flag !== undefined))
        writeAround();
      button = life.pressed;
      flagged = life.flag !== undefined;
      const { hovered, cage } = life;
      paper.look.patch({
        hovered: hovered ? boxOf({ from: hovered, to: hovered }) : d.vec4f(-99, -99, -98, -98),
        ...(cage.box && { cage: cage.box }),
        caged: cage.shut,
        lit: cat.lit,
      });
      if (cat.lit > 0) {
        const eyes = life.standIns();
        const from = (eyes[0]!.x + eyes[1]!.x) / 2;
        const { x } = cat.focus;
        paper.look.patch({
          eyes,
          gaze: (x - from) / (Math.abs(x - from) + 60),
          slit: cat.slit,
          round: cat.round,
        });
      }
      const { hand } = life;
      pointer.write(hand, hand);
      creature.write(cat.pose, cat.stance, cat);

      const { encoder } = frame;
      const drawing = encoder.beginRenderPass({ colorAttachments: { view: picture.view } });
      creature.draw(drawing, cat.ink > 0 || cat.glow > 0);
      drawing.end();
      membrane.record(encoder);
      const compute = encoder.beginComputePass();
      matcher.prepare(compute, size.across, size.down);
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
      pointer.draw(pass);
      pass.end();
    },
  };
}
