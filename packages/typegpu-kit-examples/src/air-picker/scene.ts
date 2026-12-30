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
import { createMix, hexOf, Mixed } from './mix.ts';
import { createPage } from './page.ts';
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
  const { page, note, flying } = createPage(tables, mix, sheet);
  const words = createWords(root, text.font(root, options.font), mix, sheet);
  const canvas = passes.create(root, { color: surface });
  canvas.add(page, note, words.drawing, flying);
  const { offset } = d.memoryLayoutOf(Mixed, (mixed) => mixed.picked);
  const read = readback.create(root, mix.buffer, {
    bytes: true,
    offset,
    size: 12,
    hz: 60,
    decode: (bytes) => new Float32Array(bytes.slice(0)),
  });
  await root.compile();

  let width = 0;
  let height = 0;
  let layout = { ...layoutOf(1280, 800), stop: [0, 0] as readonly [number, number] };
  let stopRadius = 12;
  let bubble: Box = [0, 0, 0, 0];
  const place = () => {
    if (surface.width === width && surface.height === height) return;
    [width, height] = [surface.width, surface.height];
    const next = layoutOf(width, height);
    const stop = words.stopOf(next);
    stopRadius = stop.r;
    layout = { ...next, stop: stop.at };
    const [x, y] = stop.at;
    bubble = next.upright ? [x + 26, y + 22, 262, 58] : [x + 14, y + 12, 216, 44];
  };

  const audio = createAudio(() => values.sound && !story.alone);
  const story = createStory(values, () => layout, {
    left: audio.leave,
    landed: audio.land,
    picked: () => {
      const [r = 0, g = 0, b = 0] = read.latest ?? [];
      return [r, g, b];
    },
  });

  const baked = { dust: -1, ozone: -1 };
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
      leave: story.leave,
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

      const { sun, dropper, hand } = story;
      const rise = riseOf(sun.v);
      const high = Math.max(values.altitude, 0.02);
      if (baked.dust !== values.dust || baked.ozone !== values.ozone) {
        Object.assign(baked, { dust: values.dust, ozone: values.ozone });
        tables.renew();
      }
      tables.air.write({
        dust: values.dust,
        ozone: values.ozone / 300,
        height: high,
        sun: rise - Math.acos(6360 / (6360 + high)),
      });
      // While the rim is green, the dropper is on it
      mix.asked.write({
        sun: d.vec2f(sun.u, sun.v),
        dropper: d.vec2f(dropper.u, dropper.v),
        adapt: first ? 1 : 1 - Math.exp(-dt * 7),
        green: story.green,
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
        height: high,
        loupe: story.loupe,
        green: story.green,
        dropper: d.vec2f(dropper.u, dropper.v),
        knobs: d.vec4f(
          Math.sqrt(values.dust / MOST.dust),
          values.ozone / MOST.ozone,
          Math.sqrt(values.altitude / MOST.altitude),
          stopRadius,
        ),
        held: d.vec4f(story.held[0]!, story.held[1]!, story.held[2]!, 0),
        stop: d.vec4f(...layout.stop, story.filled, story.ripple),
        note: d.vec4f(...bubble),
        hand: d.vec4f(hand.x, hand.y, hand.shown, hand.pressed),
        beads: beads.map((bead) =>
          bead ? d.vec4f(bead.x, bead.y, bead.r, bead.green ? 1 : 0) : d.vec4f(),
        ),
        ways: beads.map((bead) =>
          bead ? d.vec4f(...bead.way, bead.stretch, 0) : d.vec4f(0, 1, 0, 0),
        ),
        rung: story.pins.map(({ rang, on }) =>
          d.vec4f(Math.exp(-rang * 5) * Math.cos(rang * 19) * (rang < 3 ? 1 : 0), on, 0, 0),
        ),
      });
      const picked = read.latest ?? [0, 0, 0];
      words.update({
        layout,
        note: bubble,
        hex: hexOf(d.vec3f(picked[0]!, picked[1]!, picked[2]!)),
        u: sun.u,
        v: sun.v,
        sets: story.sets,
        caught: story.caught,
        air: values,
      });

      const compute = frame.encoder.beginComputePass();
      tables.bake(compute);
      mix.record(compute);
      compute.end();
      canvas.record(frame);
      read.capture(frame);
    },
  };
}
