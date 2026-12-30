import { passes, pipelines, type Font } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import {
  d,
  std,
  tgpu,
  type TgpuBuffer,
  type TgpuComputePass,
  type TgpuMutable,
  type TgpuReadonly,
  type TgpuRoot,
  type TgpuUniform,
  type StorageFlag,
} from 'typegpu';
import { Body, turned } from './bodies.ts';
import { BLANK, CELL, CELLS, COLUMNS, HELD, ROWS } from './grid.ts';
import { bentAt, Stance } from './creatures.ts';
import type { Cell } from './matching.ts';

/** Every letter on the page, those that never leave their lines too. */
export const LETTERS = 1408;
/** A letter that isn't there, and a time that never comes. */
export const NONE = 0xffff;
export const NEVER = 1e6;
/** What a letter is written in: ink, paper on a coloured bubble, muted, or muted while away. */
export const [INK, PAPER, MUTED, NOTE] = [0, 1, 2, 3];

/** What the page says of a letter. */
export const Letter = d.struct({
  /** Where it is held, from the middle of its body, in pixels with y down. */
  home: d.vec2f,
  em: d.f32,
  body: d.u32,
  glyph: d.u32,
  /** When it is written, and how long after the others it lets go and comes back, in seconds. */
  born: d.f32,
  leave: d.f32,
  back: d.f32,
  tone: d.u32,
});

/** Where a letter is and how it moves, in pixels, radians and seconds. */
export const Flight = d.struct({
  at: d.vec2f,
  going: d.vec2f,
  /** Where its place was a frame ago. */
  was: d.vec2f,
  angle: d.f32,
  spin: d.f32,
  size: d.f32,
  /** 1 as a touch tears it off, 0 once it holds its place again. */
  loose: d.f32,
  ink: d.f32,
  hue: d.f32,
  /** 0 as text, 1 as part of the creature. */
  tint: d.f32,
  shown: d.f32,
});

/** Where the creature's grid is: its middle, its turn, and the pixels of an em. */
export const Pose = d.struct({
  at: d.vec2f,
  going: d.vec2f,
  turn: d.vec2f,
  angle: d.f32,
  em: d.f32,
});

/** What happens to the letters. Times are in seconds. */
export const Tale = d.struct({
  now: d.f32,
  dt: d.f32,
  /** When the answer let go of its lines, and when it was called back. */
  freed: d.f32,
  called: d.f32,
  /** The pixels of a unit of the layout. */
  unit: d.f32,
  /** 1 to put held letters straight into place. */
  jump: d.f32,
  /** How present the creature is, from 0 to 1. */
  present: d.f32,
  /** How whole it is, less just after a tap scattered it. */
  whole: d.f32,
  /** How hard the pointer parts the letters. */
  touch: d.f32,
  pointer: d.vec2f,
  /** How hard a tap at the pointer scatters them in this frame. */
  blow: d.f32,
});

export const Palette = d.struct({ deep: d.vec3f, mid: d.vec3f, light: d.vec3f, accent: d.vec3f });

const TAU = Math.PI * 2;
const STEPS = 2;
/** Seconds a letter hangs from its line before it lets go. */
const SLACK = 0.3;
/** How strongly the air carries letters on their way, in units a second squared. */
const AIR = 1500;
/** Reach of the pointer and of a tap, in units. */
const PARTED = 120;
const BLOWN = 250;
/** Thickness added to letters as text, and in the creature's light and dark, in em. */
const WEIGHT = { text: -0.011, light: -0.02, dark: 0.02 };
const COLORS = {
  ink: d.vec3f(0.185, 0.14, 0.13),
  paper: d.vec3f(1, 0.985, 0.955),
  muted: d.vec3f(0.56, 0.495, 0.455),
};

/** Where a cell of the creature is on the page. */
export const Place = d.struct({
  /** In pixels. */
  at: d.vec2f,
  /** The turn of its line there, and of the letter in it, in radians. */
  row: d.f32,
  angle: d.f32,
  /** How large its letter is, beside the creature's others. */
  wide: d.f32,
});

const Vertex = d.struct({
  position: d.vec4f,
  uv: d.vec2f,
  bounds: d.vec4f,
  color: d.vec4f,
  /** The atlas's distance range on screen, and the thickness added, in pixels. */
  span: d.f32,
  thick: d.f32,
});

export interface LettersOptions {
  readonly font: Font;
  readonly bodies: TgpuUniform<d.WgslArray<typeof Body>>;
  /** What the cells hold, and the cell of each letter. */
  readonly cells: TgpuReadonly<d.WgslArray<typeof Cell>>;
  readonly places: TgpuReadonly<d.WgslArray<d.U32>>;
  /** The letter in each cell, or `BLANK`. */
  readonly held: TgpuReadonly<d.WgslArray<d.U32>>;
}

export interface Rows {
  readonly letters: TgpuBuffer<d.WgslArray<typeof Letter>> & StorageFlag;
  readonly flights: TgpuBuffer<d.WgslArray<typeof Flight>> & StorageFlag;
  readonly pose: TgpuUniform<typeof Pose>;
  readonly stance: TgpuUniform<typeof Stance>;
  /** World units of the creature to em. */
  readonly scale: TgpuMutable<d.F32>;
  readonly placeOf: (cell: number) => d.Infer<typeof Place>;
}

/** The rows the letters are kept in, and the creature's place, which the matching reads too. */
export function createRows(root: TgpuRoot): Rows {
  const pose = root.createUniform(Pose);
  const stance = root.createUniform(Stance);
  const scale = root.createMutable(d.f32, 10);
  const fitted = scale.buffer.as('readonly');
  return {
    letters: root.createBuffer(d.arrayOf(Letter, LETTERS)).$usage('storage'),
    flights: root.createBuffer(d.arrayOf(Flight, LETTERS)).$usage('storage'),
    pose,
    stance,
    scale,
    placeOf: (cell) => {
      'use gpu';
      const at = d.vec2f(d.f32(cell % COLUMNS), d.f32(std.intdiv(cell, COLUMNS))) + 0.5;
      const off = (at - d.vec2f(COLUMNS, ROWS) * 0.5) * CELL;
      // The bend is in world units with y up
      const flat = d.vec2f(off.x, -off.y) / fitted.$;
      const bent = bentAt(flat, stance.$);
      const along = bentAt(flat + d.vec2f(0.05, 0), stance.$) - bent;
      const above = bentAt(flat + d.vec2f(0, 0.05), stance.$) - bent;
      const row = pose.$.angle + std.atan2(-along.y, along.x);
      const lean = 0.55 * std.atan2(above.x, above.y);
      const from = d.vec2f(bent.x, -bent.y) * fitted.$ * pose.$.em;
      // Where the bend crowds its cells, letters are smaller
      const area = std.abs(along.x * above.y - along.y * above.x);
      const room = area / std.max(std.length(along), std.length(above), 1e-4) / 0.05;
      const wide = std.clamp(room, 0.55, 1.06);
      return Place({ at: pose.$.at + turned(from, pose.$.turn), row, angle: row + lean, wide });
    },
  };
}

/**
 * Every letter on the page is one object with a place and a speed. Springs hold it in its line, or
 * in the creature's cell the matching gave it, so between the two it only ever moves.
 */
export function createLetters(root: TgpuRoot, rows: Rows, options: LettersOptions) {
  const { font, bodies, cells, places, held } = options;
  const { pose, placeOf } = rows;
  const letters = rows.letters.as('readonly');
  const flights = rows.flights.as('mutable');
  const flown = rows.flights.as('readonly');
  const tale = root.createUniform(Tale);
  const palette = root.createUniform(Palette);

  const advances = root.createReadonly(
    d.arrayOf(d.f32, Object.keys(font.data.glyphs).length + 1),
    [...Object.values(font.data.glyphs), font.data.missing].map(({ advance }) => advance),
  );
  /** How far the letter in `cell` reaches into one `wide` em wide beside it, in em. */
  const crowding = (cell: number, row: number, wide: number) => {
    'use gpu';
    if (cell >= CELLS || std.intdiv(cell, COLUMNS) !== row) return 0;
    const letter = held.$[cell];
    if (letter === BLANK) return 0;
    return std.max((advances.$[letters.$[letter].glyph]! + wide) * 0.5 - CELL.x, 0);
  };

  const fly = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= LETTERS) return;
    const letter = letters.$[gid.x];
    const flight = Flight(flights.$[gid.x]);
    if (letter.glyph === NONE) {
      flights.$[gid.x].shown = 0;
      return;
    }
    const now = tale.$.now;
    const unit = tale.$.unit;
    const body = bodies.$[letter.body];
    const home = body.at + turned(letter.home, body.turn);
    const out = now - tale.$.freed - letter.leave;
    const back = now - tale.$.called - letter.back;
    const away = out > 0 && back < 0;
    if (now < letter.born || (tale.$.jump > 0 && !away)) {
      flights.$[gid.x] = Flight({
        at: home,
        going: d.vec2f(),
        was: home,
        angle: body.angle,
        spin: 0,
        size: letter.em,
        loose: 0,
        ink: 0.5,
        hue: 0,
        tint: 0,
        shown: std.select(d.f32(0), d.f32(1), now >= letter.born),
      });
      return;
    }

    randf.seed2(d.vec2f(d.f32(gid.x), tale.$.freed));
    const luck = randf.sample();
    const aside = randf.sample() * 2 - 1;
    const roll = randf.sample() * 2 - 1;
    const dt = tale.$.dt;
    const cell = cells.$[places.$[gid.x]!]!;

    if (away && out <= dt) flight.going += body.going;
    if (away && tale.$.blow > 0) {
      const gap = flight.at - tale.$.pointer;
      const hit = std.exp(-std.dot(gap, gap) / (BLOWN * BLOWN * unit * unit)) * tale.$.blow;
      const way = gap / std.max(std.length(gap), 1);
      flight.going += (way * (500 + 900 * luck) + d.vec2f(aside, roll) * 380) * hit * unit;
      flight.spin += roll * 22 * hit;
      flight.loose = std.max(flight.loose, std.saturate(hit * 1.35));
    }

    const settled = std.smoothstep(0.05, 0.62 + luck * 0.1, out);
    const caught = std.smoothstep(0, 0.8, back);
    let goal = d.vec2f(home);
    // A held letter is carried by its body, and its speed is what it has beside that
    let carried = d.vec2f();
    let stood = d.vec2f(home);
    if (!away) flight.at += body.going * dt;
    let pull = d.f32(26);
    let upright = d.f32(body.angle);
    let size = letter.em;
    if (away) {
      const place = placeOf(places.$[gid.x]!);
      goal = d.vec2f(place.at);
      stood = d.vec2f(place.at);
      upright = place.angle;
      size = pose.$.em * place.wide;
      // Wide letters lean on narrow ones, and are smaller between two wide ones
      const row = std.intdiv(places.$[gid.x]!, COLUMNS);
      const wide = advances.$[letter.glyph]!;
      const left = crowding(places.$[gid.x]! - 1, row, wide);
      const right = crowding(places.$[gid.x]! + 1, row, wide);
      // It moves as its place does, unless it was just given another one
      const step = goal - flight.was;
      const rides = std.step(std.length(step), pose.$.em * 0.7);
      carried = std.mix(pose.$.going, step / std.max(dt, 1e-3), rides) * settled;
      goal += d.vec2f(std.cos(place.row), std.sin(place.row)) * (left - right) * 0.5 * size;
      size *= 1 - 0.8 * std.min(left, right) - 0.25 * std.abs(left - right);
      pull = std.mix(1.5, 18, settled) * (1 - 0.93 * flight.loose);
    } else if (back > 0) {
      pull = std.mix(3.5, 21, caught);
    } else {
      // The loose end of a line hangs lower than the rest, which still holds
      const slack = std.smoothstep(-SLACK, 0, out);
      goal.y += slack ** 2 * 44 * unit;
      goal.x -= slack ** 3 * 14 * unit;
      upright += slack ** 2 * 0.75;
    }
    flight.was = d.vec2f(stood);
    flight.angle -= std.round((flight.angle - upright) / TAU) * TAU;

    const h = dt / STEPS;
    let turning = d.f32(0);
    const free = std.select(d.f32(0), 1 - settled, away);
    for (let k = 0; k < STEPS; k++) {
      let push = (goal - flight.at) * pull * pull - (flight.going - carried) * 1.8 * pull;
      if (free > 0.001) {
        // One wind for all of them, so words are carried off as ribbons that turn with it
        const p = flight.at / unit;
        const time = now - tale.$.freed;
        const wind = d.vec2f(
          std.sin(p.y * 0.013 + time * 2.6) * 0.9,
          std.cos(p.x * 0.0105 - time * 2.2) - 0.75,
        );
        const lifted = std.smoothstep(0, 0.2, out);
        push += wind * AIR * unit * free * lifted;
        turning = -std.sin(p.x * 0.0105 - time * 2.2) * 2.2 * free * lifted;
      }
      if (away && tale.$.touch > 0) {
        const gap = flight.at - tale.$.pointer;
        const near = std.saturate(1 - std.length(gap) / (PARTED * unit));
        const way = gap / std.max(std.length(gap), 1);
        push += (way * 9000 + d.vec2f(-way.y, way.x) * 4000) * near * tale.$.touch * unit;
        // What a finger has parted closes again behind it, slowly
        flight.loose = std.max(flight.loose, std.sqrt(near) * tale.$.touch);
      }
      push -= flight.going * 5 * flight.loose;
      flight.going += push * h;
      flight.at += flight.going * h;
      const right = (upright - flight.angle) * pull * pull * 0.5 - flight.spin * 1.3 * pull;
      flight.spin += (right + turning * 6) * h;
      flight.angle += flight.spin * h;
    }
    flight.loose *= std.exp(-dt * 1.5);

    // At rest a letter is where its line has it, to the last pixel
    const resting = out < -SLACK || back > 1.2;
    if (!away && resting && std.distance(flight.at, home) < 0.6 * unit) {
      flight.at = d.vec2f(home);
      flight.going = d.vec2f();
      flight.angle = body.angle;
    }

    const eased = 1 - std.exp(-dt * 7);
    const part = std.select(1 - caught, settled, away) * std.step(0, out);
    flight.tint += (part - flight.tint) * std.saturate(eased * 1.6);
    flight.size += (size - flight.size) * eased;
    if (away) {
      flight.ink += (cell.ink - flight.ink) * eased * 1.6;
      flight.hue += (cell.hue - flight.hue) * eased * 1.6;
    }
    flight.shown = 1;
    flights.$[gid.x] = Flight(flight);
  });
  const flying = root.createComputePipeline({ compute: fly });

  const glyphs = font.glyphs.as('readonly');
  const atlas = font.atlas.createView(d.texture2d(d.f32));
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const { distanceRange } = font.data.atlas;
  const { emSize } = font.data.source;

  const drawing = passes.drawing({
    label: 'letters',
    Vertex,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const letter = letters.$[instanceIndex];
      const flight = flown.$[instanceIndex];
      const body = bodies.$[letter.body];
      const tint = std.saturate(flight.tint);
      let shown = flight.shown * std.mix(body.alpha, 1, tint);
      if (letter.tone === NOTE) shown *= std.smoothstep(0.88, 1, tale.$.present);
      if (letter.glyph === NONE || shown < 0.004) {
        return Vertex({
          position: d.vec4f(0, 0, 2, 1),
          uv: d.vec2f(),
          bounds: d.vec4f(),
          color: d.vec4f(),
          span: 0,
          thick: 0,
        });
      }
      const glyph = glyphs.$[letter.glyph];
      const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1));
      const pen = std.mix(glyph.plane.xy, glyph.plane.zw, corner);
      const from = d.vec2f(pen.x - advances.$[letter.glyph]! / 2, HELD - pen.y) * flight.size;
      const angle = flight.angle;
      const pixel = flight.at + turned(from, d.vec2f(std.cos(angle), std.sin(angle)));
      const ndc = (pixel / passes.viewport.$.size) * 2 - 1;

      let text = d.vec3f(COLORS.ink);
      if (letter.tone === PAPER) text = d.vec3f(COLORS.paper);
      if (letter.tone === MUTED || letter.tone === NOTE) text = d.vec3f(COLORS.muted);
      const ink = std.saturate(flight.ink);
      let hue = std.mix(palette.$.light, palette.$.mid, std.smoothstep(0.05, 0.42, ink));
      hue = std.mix(
        hue,
        palette.$.accent * (1.05 - 0.5 * ink),
        std.smoothstep(0.55, 0.95, flight.hue),
      );
      hue = std.mix(hue, palette.$.deep, std.smoothstep(0.42, 0.95, ink));
      const thick = std.mix(WEIGHT.light, WEIGHT.dark, ink);
      return Vertex({
        position: d.vec4f(ndc.x, -ndc.y, 0, 1),
        uv: std.mix(glyph.uv.xw, glyph.uv.zy, corner),
        bounds: glyph.uv,
        color: d.vec4f(std.mix(text, hue, tint), shown),
        span: distanceRange * (flight.size / emSize),
        thick: std.mix(d.f32(WEIGHT.text), thick, tint) * flight.size,
      });
    },
    pixelOf: ({ uv, bounds, color, span, thick }) => {
      'use gpu';
      const texel = std.textureSampleLevel(
        atlas.$,
        sampler.$,
        std.clamp(uv, bounds.xy, bounds.zw),
        0,
      );
      const middle = std.max(
        std.min(texel.x, texel.y),
        std.min(std.max(texel.x, texel.y), texel.z),
      );
      const alpha = std.saturate((middle - 0.5) * span + thick + 0.5) * color.w;
      return d.vec4f(color.xyz * alpha, alpha);
    },
    blend: pipelines.blend.over,
    interpolate: { bounds: 'flat', color: 'flat', span: 'flat', thick: 'flat' },
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4, LETTERS),
  });

  return {
    tale,
    palette,
    drawing,
    fly(pass: TgpuComputePass) {
      flying.with(pass).dispatchWorkgroups(Math.ceil(LETTERS / 64));
    },
  };
}
