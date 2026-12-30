// A code editor whose minimap stands up as a city: the frame, from the world's picture through its
// characters to the page

import {
  bloom,
  cameras,
  finish,
  passes,
  targets,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Settings } from '../settings.ts';
import { createSounds } from './audio.ts';
import { createBeasts } from './beasts.ts';
import { createBug } from './bug.ts';
import { raise } from './city.ts';
import { ramp } from './curves.ts';
import { createFlight } from './flight.ts';
import { createFace, glyphOf } from './glyphs.ts';
import { layOut, mapCell } from './layout.ts';
import { CELLS, createMatcher } from './matcher.ts';
import { createPage } from './page.ts';
import { Palette, paletteOf, themes, type ThemeName } from './palette.ts';
import { createPlay } from './play.ts';
import source from './source.json';
import { createSpill } from './spill.ts';
import { createTowers, Shaded } from './towers.ts';
import { createWords } from './words.ts';
import { createAir, World } from './world.ts';

/** Rows of pixels the city is rendered in before it is set in type, at least and at most, and at most
 * how many times as many as a small screen has. */
const PICTURE = { least: 900, most: 1300, times: 2 };
/** A cell in the city, in units of the design: a map's character grows to this and no further. */
const LETTER = 9.2;
/** How many times larger each size of characters is than the last, as they grow to that. */
const SIZES = 1.35;
const GLOW = 0.16;

/** What a character is picked by. */
const matches = ['shape', 'brightness'] as const;
type Match = (typeof matches)[number];

export interface SceneOptions {
  readonly theme?: ThemeName;
}

/**
 * A code editor whose minimap is a city built from the code on show, which is this example's own
 * `city.ts`. The picture is set in the source's characters, matched by shape.
 */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions = {}) {
  const values = {
    theme: options.theme ?? 'dusk',
    letters: 1,
    match: 'shape' as Match,
    contrast: 1.7,
    pace: 1,
    sound: true,
  };
  let layout = layOut(surface.width, surface.height, source.length);

  const city = raise(source);
  const lines = source.length;
  const world = root.createUniform(World);
  const palette = root.createUniform(Palette, paletteOf(values.theme));
  const view = cameras.custom(root, { reversed: true });
  const face = createFace(root);
  const air = createAir(world, palette);

  const picture = targets.create(
    root,
    targets.scaled(surface, () => {
      const least = Math.min(PICTURE.least, surface.height * PICTURE.times);
      return Math.min(PICTURE.most, Math.max(least, surface.height)) / surface.height;
    }),
    {
      color: { format: 'rgba16float', sampled: true },
      shows: { format: 'r32uint', sampled: true },
      depth: { format: 'depth32float' },
    },
  );
  const street = source.findIndex((line, row) => line === '' && row > 26);
  const towers = createTowers(root, world, palette, { city, lines, bridge: street, face, air });
  const beasts = createBeasts(root, world, palette, { city, air });
  const scene = passes.create(root, {
    camera: view,
    color: picture.color,
    depth: picture.depth,
    outputs: {
      shows: {
        target: picture.shows,
        write: (_color: d.v4f, _vertex: unknown, pixel: { readonly shows: number }) => {
          'use gpu';
          return d.vec4u(pixel.shows);
        },
      },
    },
  });
  const backdrop = passes.drawing({
    ...passes.fullScreen,
    pixelOf: (corner) => {
      'use gpu';
      const w = world.$;
      const pixel = corner.uv * w.size;
      const ray = cameras.rayOf(
        cameras.current.$,
        d.vec2f(corner.uv.x * 2 - 1, 1 - corner.uv.y * 2),
      );
      const reach = -ray.origin.y / std.min(ray.direction.y, -0.00001);
      const ground = ray.origin + ray.direction * reach;
      const land = air.groundAt(ground, d.f32(0));
      const sky = air.skyAt(ray.direction, pixel);
      const onPage =
        ray.direction.y < 0 &&
        ground.x > w.page.x &&
        ground.z > w.page.y &&
        ground.x < w.page.z &&
        ground.z < w.page.w;
      let shade = d.vec4f(sky);
      if (onPage) shade = d.vec4f(land);

      // The sun, over the page while it is still the tab's dot
      const p = palette.$;
      const inside = std.saturate(w.sun.z - std.length(pixel - w.sun.xy) + 0.5);
      const over = std.select(d.f32(1), std.smoothstep(0.75, 0.45, w.city), onPage);
      const flank = (pixel.y - w.sun.y) / w.sun.z;
      const disc = d.vec4f(std.mix(p.glow, p.inks[11]!, std.saturate(flank * 0.5 + 0.5)) * 1.25, 1);
      shade = std.mix(shade, disc, inside * over * std.smoothstep(0.02, 0.2, w.city));
      shade = std.mix(
        shade,
        d.vec4f(p.sheet, 0),
        std.max(0.4 * w.hush.x, 0.48 * inside * w.hush.y),
      );
      return Shaded({ color: shade, shows: d.u32(0) });
    },
    depthStencil: { depthCompare: 'always', depthWriteEnabled: false },
  });
  scene.add(backdrop);
  scene.add(towers.shadows);
  scene.add(beasts.shadows);
  scene.add(towers.solids);
  scene.add(beasts.solids);

  const matcher = createMatcher(root, picture, {
    characters: new Set(Array.from(source.join(''), glyphOf)),
    boxes: towers.boxes,
    letters: towers.letters,
    camera: view,
    cornerAt: towers.cornerAt,
  });
  const words = createWords(root, source);
  const page = createPage(root, world, palette, { ...picture, matcher, words, face });
  const screen = targets.create(root, surface, { hdr: { format: 'rgba16float', sampled: true } });
  const front = passes.create(root, {
    color: screen.hdr,
    camera: view,
    shared: [picture.color, picture.shows],
  });
  front.add(page.drawing);
  const glow = bloom.create(root, {
    source: screen.hdr,
    settings: { threshold: 0.75, knee: 0.4 },
  });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: null,
    settings: { glowIntensity: GLOW },
  });

  const flight = createFlight(view, lines);
  const bug = createBug(lines);
  const spill = createSpill();
  const sounds = root.add(createSounds(() => values.sound));
  const spell = (building: number, text: string) => {
    const { row, column } = city[building]!;
    const line = source[row]!;
    towers.spell(building, text);
    words.setLine(row, line.slice(0, column) + text + line.slice(column + text.length));
  };
  const play = createPlay({
    city,
    lines,
    view,
    flight,
    bug,
    spill,
    layout: () => layout,
    size: surface,
    spell,
    wake: () => sounds.wake(),
    sound: (name) => sounds.play(name),
  });
  await root.compile();

  let time = 0;
  let baked = false;
  /** The size the window was last laid out for. */
  const laid = { width: surface.width, height: surface.height };
  /** Where the grid of characters was last pinned to the map. */
  const pinned = { x: 0, y: 0 };

  /** Lays the characters' grid over the screen: on the map's own while it is flat. */
  const setGrid = (dive: number) => {
    const { width, height } = surface;
    const wanted = LETTER * layout.unit * values.letters;
    const near = layout.scale * flight.closeness(layout, height);
    // In steps, as every character is picked anew when its cell changes size
    const steps = Math.log(wanted / near) / Math.log(SIZES);
    const rising = ramp(0.05, 0.34, dive);
    const taken = steps > 0 ? Math.min(steps, Math.round(steps * rising + 0.2)) : steps * rising;
    const [slim, high] = mapCell(layout);
    // No more cells than there are, with a tenth to spare for those cut by the edges
    const least = Math.sqrt((width * height * slim) / high / (CELLS * 0.9));
    const cell = Math.max(near * SIZES ** taken, least);
    const tall = (cell / slim) * high;
    if (dive < 0.35) {
      const at = [0, 0, 0];
      view.projectAt([0, 0, 0], at);
      pinned.x = at[0]! * width;
      pinned.y = at[1]! * height;
    }
    const x = (((pinned.x % cell) + cell) % cell) - cell;
    const y = (((pinned.y % tall) + tall) % tall) - tall;
    const columns = Math.min(CELLS, Math.ceil((width - x) / cell));
    const rows = Math.min(Math.ceil((height - y) / tall), Math.floor(CELLS / columns));
    matcher.grid.write({
      cell: d.vec2f(cell, tall),
      origin: d.vec2f(x, y),
      size: d.vec2f(width, height),
      count: d.vec2u(columns, rows),
      contrast: values.contrast,
      exact: 1 - ramp(0.04, 0.3, dive),
      plain: values.match === 'shape' ? 0 : 1,
    });
    return { columns, rows, cell };
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      theme: { options: themes },
      match: { label: 'characters by', options: matches },
      letters: { label: 'letter size', min: 0.7, max: 2.4, step: 0.05 },
      contrast: { label: 'shape contrast', min: 1, max: 4, step: 0.05 },
      pace: { label: 'flying speed', min: 0, max: 3, step: 0.05 },
      sound: {},
    },
    write(key) {
      if (key !== undefined && key !== 'theme') return;
      const colours = paletteOf(values.theme);
      palette.write(colours);
      // A light page is all brighter than the glow's threshold
      final.settings.patch({ glowIntensity: GLOW * (1 - colours.paper) });
    },
  };

  return {
    settings,
    pointing: play.pointing,
    flight,
    play,

    frame(frame: Frame) {
      const { width, height } = surface;
      const dt = Math.min(frame.dt, 0.1);
      time += dt;
      if (width !== laid.width || height !== laid.height) {
        layout = layOut(width, height, lines);
        laid.width = width;
        laid.height = height;
      }
      const { origin, scale, window, code, unit } = layout;

      play.update(dt);
      const { state } = play;
      const slip = play.current();
      const wide = slip.right.length;
      words.write(layout, state.scroll);
      const [textX, textY] = layout.text;
      const home = {
        x: (textX + (slip.column + wide / 2) * layout.advance - origin[0]) / scale,
        z: (textY + (slip.row + 0.9 - state.scroll) * layout.line - origin[1]) / scale,
        half: (wide * layout.advance) / 2 / scale,
      };
      flight.update(dt, layout, surface, play.steer, {
        held: play.holding,
        pace: values.pace,
        bug: bug.alive ? bug.at.z : undefined,
        word: { x: home.x, z: home.z },
        lean: state.leaning,
        slowly: !bug.alive && state.wrong,
      });
      const { dive, sun } = flight;
      const rise = ramp(0, 0.32, dive);
      if (bug.update(dt, dive, home, state.stirred, state.startled)) play.shake(bug.at);
      beasts.clear(rise > 0.4);
      bug.addTo(beasts, time);
      const reading = !bug.alive && state.wrong;
      if (reading) {
        const eye = {
          at: flight.eye,
          axes: flight.axes,
          across: (width / height) * flight.lens,
          high: flight.lens,
          dive,
        };
        spill.addTo(beasts, bug.squashed, eye, {
          x: home.x,
          z: home.z - (0.4 * layout.line) / scale,
          letter: layout.advance / scale,
        });
      }
      beasts.flush();
      words.say(state.wrong ? 1 : 0, state.caret.row, state.caret.column, state.score);

      const { columns, rows, cell } = setGrid(dive);
      const density = picture.height / height;
      const { whole } = flight;
      world.write({
        time,
        rise,
        city: ramp(0.12, 0.6, dive),
        whole,
        hush: d.vec2f(...(reading ? spill.hush(bug.squashed, dive) : ([0, 0] as const))),
        lines,
        grab: d.vec2f(state.grab.x, state.grab.z),
        swell: d.vec3f(state.swell.x, state.swell.z, state.swell.by),
        quake: d.vec3f(state.quake.x, state.quake.z, state.quake.since),
        sun: d.vec3f(sun[0] * density, sun[1] * density, sun[2] * density),
        size: d.vec2f(picture.width, picture.height),
        pen: 0.2 * cell * density,
        scale,
        origin: d.vec2f(...origin),
        page: d.vec4f(
          (window[0] - origin[0]) / scale,
          (window[1] - origin[1]) / scale,
          (window[2] - origin[0]) / scale,
          (window[3] - origin[1]) / scale,
        ),
      });
      const { cursor } = state;
      page.marks.write({
        window: d.vec4f(...window),
        code: d.vec4f(...code),
        unit,
        dot: d.vec2f(...layout.dot),
        scroll: state.scroll,
        showing: (code[3] - code[1]) / layout.line,
        caret: d.vec2f(state.caret.column, state.caret.row),
        landed: state.landed,
        righted: Math.min(1, state.righted * 1.6),
        squiggle: d.vec4f(slip.column, slip.row, wide, bug.alive && !bug.up ? state.squiggle : 0),
        restless: bug.alive ? 0.25 + 1.2 * ramp(0, 0.08, dive) : 0,
        cursor: d.vec4f(cursor.x, cursor.y, cursor.shown > 0.02 ? cursor.shown : 0, cursor.pressed),
        heft: cursor.heft,
      });

      if (!baked) face.baking.record(frame.encoder);
      baked = true;
      scene.record(frame, { discard: ['depth'] });
      matcher.record(frame, columns, rows);
      front.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
