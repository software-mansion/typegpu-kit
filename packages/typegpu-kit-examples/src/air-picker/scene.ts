import {
  passes,
  readback,
  text,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { ExampleScene } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAir } from './air.ts';
import { createAudio } from './audio.ts';
import { layoutOf, riseOf, type Box } from './layout.ts';
import { createField } from './field.ts';
import { createMix, hexOf } from './mix.ts';
import { createPage } from './page.ts';
import { createPick } from './pick.ts';
import { Sheet } from './sheet.ts';
import { BEADS, createStory, MOST } from './story.ts';
import { createWords } from './words.ts';

export interface SceneOptions {
  readonly font: Baked;
}

/** A colour picker whose field is a computed sky and whose handle is the sun. */
export async function createScene(
  root: Scope,
  surface: Surface,
  options: SceneOptions,
): Promise<ExampleScene> {
  const values = { dust: 1, ozone: 300, altitude: 0, sound: true };
  const tables = createAir(root, { dust: 1, ozone: 1, height: 0.02, sun: 0.7 });
  const mix = createMix(root, tables);
  const sheet = root.createUniform(Sheet);
  const field = createField(tables, mix, sheet);
  const pick = createPick(root, field, sheet);
  const { page, flying } = createPage(field, mix, pick, sheet);
  const words = createWords(root, text.font(root, options.font), mix, sheet);
  const canvas = passes.create(root, { color: surface });
  canvas.add(page, words.drawing, flying);
  const read = readback.create(root, pick.buffer, { hz: 60 });
  await root.compile();

  let width = 0;
  let height = 0;
  let layout = { ...layoutOf(1280, 800), stop: [0, 0] as readonly [number, number] };
  let stopRadius = 12;
  let note: Box = [0, 0, 0, 0];
  let answer: Box = [0, 0, 0, 0];
  const place = () => {
    if (surface.width === width && surface.height === height) return;
    [width, height] = [surface.width, surface.height];
    const next = layoutOf(width, height);
    const stop = words.stopOf(next);
    stopRadius = stop.r;
    layout = { ...next, stop: stop.at };
    const [x, y] = stop.at;
    note = next.upright ? [x - 22, y + 27, 316, 72] : [x + 18, y - 45, 221, 50];
    answer = next.upright ? [x + 22, y + 109, 272, 72] : [x + 32, y + 13, 206, 50];
  };

  const audio = createAudio(() => values.sound && !story.alone);
  /** The colour under the dropper as last read, or with `bead` the one that bead left with. */
  const picked = (bead = -1) => {
    const { x = 0, y = 0, z = 0 } = read.latest?.[bead + 1] ?? {};
    return [x, y, z] as const;
  };
  const story = createStory({
    air: values,
    layout: () => layout,
    picked,
    left: audio.leave,
    landed: audio.land,
  });

  let time = 0;
  let first = true;

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      dust: { min: 0, max: MOST.dust, step: 0.1, live: true },
      ozone: { label: 'ozone (DU)', min: 0, max: MOST.ozone, step: 10, live: true },
      altitude: { label: 'altitude (km)', min: 0, max: MOST.altitude, step: 0.1, live: true },
      sound: {},
    },
  };

  const at = (x: number, y: number) => {
    place();
    return [x * layout.size[0] + layout.origin[0], y * layout.size[1] + layout.origin[1]] as const;
  };

  return {
    settings,
    destroy: audio.destroy,
    pointing: {
      move: (x, y) => story.move(...at(x, y)),
      press(x, y) {
        audio.wake();
        story.press(...at(x, y));
      },
      drag(x, y, start) {
        audio.wake();
        story.drag(...at(x, y), start);
      },
      end: () => story.end(),
    },

    frame(frame: Frame) {
      place();
      const dt = Math.min(frame.dt, 0.1);
      time += dt;
      story.update(dt);

      const { sun, dropper, hand, dot, air } = story;
      const rise = riseOf(sun.v);
      const above = Math.max(air.altitude, 0.02);
      tables.set({
        dust: air.dust,
        ozone: air.ozone / 300,
        height: above,
        sun: rise - Math.acos(6360 / (6360 + above)),
      });
      mix.asked.write({
        sun: d.vec2f(sun.u, sun.v),
        dropper: d.vec2f(dropper.u, dropper.v),
        adapt: first ? 1 : 1 - Math.exp(-dt * 7),
        follow: first ? 1 : 1 - Math.exp(-dt * 20),
        pins: story.pins.map(({ color: [r, g, b], on }) => d.vec4f(r!, g!, b!, on)),
        most: d.vec3f(MOST.dust, MOST.ozone / 300, MOST.altitude),
      });
      first = false;

      const beads = Array.from({ length: BEADS }, (_, i) => story.beadAt(i));
      sheet.write({
        unit: layout.unit,
        time,
        field: layout.field,
        upright: layout.upright ? 1 : 0,
        origin: d.vec2f(...layout.origin),
        size: d.vec2f(...layout.size),
        panel: d.vec4f(...layout.panel),
        poster: d.vec4f(...layout.poster),
        sun: d.vec2f(sun.u, sun.v),
        disc: story.disc,
        rim: story.rim,
        rise,
        height: above,
        loupe: story.loupe,
        green: story.green,
        left: story.left,
        glass: d.vec4f(...story.glass),
        dropper: d.vec2f(dropper.u, dropper.v),
        knobs: d.vec4f(
          Math.sqrt(air.dust / MOST.dust),
          air.ozone / MOST.ozone,
          Math.sqrt(air.altitude / MOST.altitude),
          stopRadius,
        ),
        held: d.vec4f(story.held[0]!, story.held[1]!, story.held[2]!, story.chosen ? 1 : 0),
        stop: d.vec4f(...layout.stop, dot.size, dot.on ? Math.min(dot.since / 0.7, 1) % 1 : 0),
        note: d.vec4f(...note),
        answer: d.vec4f(...answer),
        noted: story.noted,
        answered: story.answered,
        hand: d.vec4f(hand.x, hand.y, hand.shown, hand.pressed),
        beads: beads.map((bead) => (bead ? d.vec4f(bead.x, bead.y, bead.r, 0) : d.vec4f())),
        ways: beads.map((bead) =>
          bead ? d.vec4f(...bead.way, bead.stretch, 0) : d.vec4f(0, 1, 0, 0),
        ),
        taken: beads.map((bead) => (bead?.fresh ? d.vec4f(...bead.at, 1, bead.green) : d.vec4f())),
        rung: story.pins.map(({ rang, on }) =>
          d.vec4f(Math.exp(-rang * 5) * Math.cos(rang * 19) * (rang < 3 ? 1 : 0), on, 0, 0),
        ),
      });
      words.update({
        layout,
        note,
        answer,
        hex: hexOf(d.vec3f(...picked())),
        under: story.under,
        green: story.chosen,
        morning: story.morning,
        caught: dot.on,
        air,
      });

      const compute = frame.encoder.beginComputePass();
      tables.bake(compute);
      mix.record(compute);
      pick.record(compute);
      compute.end();
      canvas.record(frame);
      read.capture(frame);
    },
  };
}
