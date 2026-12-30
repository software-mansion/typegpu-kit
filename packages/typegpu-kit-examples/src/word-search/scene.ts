import { passes, text, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { CREATURES } from './creatures.ts';
import { createDirector, MARKS } from './director.ts';
import { CELL, createFigures } from './figures.ts';
import { createInk } from './ink.ts';
import { layPage } from './layout.ts';
import { CHARACTERS, letterforms } from './letterforms.ts';
import { createLetters } from './letters.ts';
import { createMatching } from './matching.ts';
import { createPen } from './pen.ts';
import { createSheet } from './sheet.ts';
import { createStage } from './stage.ts';

/** Texels of the atlas a letter's distances reach across. */
const RANGE = 16;

/** A word search whose words come true, made of nothing but the page's own letters. */
export async function createScene(root: Scope, surface: Surface) {
  const values = { contrast: 1, bold: 1, sound: true };

  const font = text.font(root, text.bake(letterforms, CHARACTERS, { pixelRange: RANGE }));
  const aspectOf = () => surface.width / Math.max(surface.height, 1);
  let edition = 0;
  let page = layPage(font, aspectOf(), edition);

  const stage = createStage(root, surface);
  const sheet = createSheet(root);
  const figures = createFigures(root, sheet, CREATURES);
  const matching = createMatching(root, font, figures, CELL);
  const letters = createLetters(root, font, { sheet, figures, matching });
  const ink = createInk(root, sheet, MARKS);
  const pen = createPen(root, sheet);

  const picture = passes.create(root, { color: surface, camera: stage.camera });
  picture.add(
    sheet.paper,
    ink.drawing,
    letters.printed,
    letters.shadows,
    letters.flying,
    pen.shadow,
    pen.drawing,
  );
  await root.compile();

  const audio = createAudio();

  const director = createDirector({
    stage,
    ink,
    shuffle() {
      edition++;
      page = layPage(font, aspectOf(), edition);
      return page;
    },
    release: (found) => matching.print(page, found),
    sound: audio.play,
  });
  const fitted = { width: 0, height: 0 };
  /** Fits the page to the view, laid out again when it turns. */
  const fit = () => {
    const { width, height } = surface;
    if (width === fitted.width && height === fitted.height) return;
    Object.assign(fitted, { width, height });
    page = layPage(font, aspectOf(), edition);
    stage.fit(page.half);
    sheet.lay(page);
    director.lay(page);
    matching.print(page, director.found);
    letters.settle();
  };
  fit();
  director.begin();

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      contrast: { min: 0, max: 3, step: 0.05, label: 'edge contrast' },
      bold: { min: 0, max: 2, step: 0.05, label: 'ink swell' },
      sound: {},
    },
    write() {
      figures.look.write({ contrast: values.contrast });
      letters.bold = values.bold;
      audio.on = values.sound;
    },
    actions: { 'find the next word': () => director.next() },
  };

  const pointing: Pointing = {
    move: (x, y) => director.hover(...stage.pageAt(x, y)),
    leave: () => director.leave(),
    press(x, y) {
      audio.wake();
      director.tap(...stage.pageAt(x, y));
    },
    drag(x, y, start) {
      audio.wake();
      director.draw(...stage.pageAt(x, y), start);
    },
    end: () => void director.lift(),
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const { dt } = frame;
      fit();
      const way = director.update(dt);
      stage.update(dt);
      const [x, y, z] = director.hand.tip;
      pen.pose.write({ tip: d.vec3f(x, y, z), size: 1, way: d.vec3f(...way), shown: 1 });
      figures.figures.write(director.bodies);

      const under = frame.encoder.beginComputePass();
      sheet.step(under, dt, director.pushes(dt));
      under.end();
      figures.record(frame.encoder, director.shown);
      const over = frame.encoder.beginComputePass();
      matching.record(over);
      letters.record(over, dt, director.shown.some(Boolean) ? 1 : 0);
      over.end();
      picture.record(frame);
    },

    destroy: audio.destroy,
  };
}
