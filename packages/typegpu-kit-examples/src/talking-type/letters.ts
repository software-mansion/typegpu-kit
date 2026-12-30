import { passes, pipelines, type Font } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import {
  d,
  std,
  tgpu,
  type TgpuComputePass,
  type TgpuReadonly,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';
import { turned, type Body } from './bodies.ts';
import { BLANK, CELL, CELLS, COLUMNS, HELD, KEPT, LETTER } from './grid.ts';
import { JELLYFISH, WHALE } from './creatures.ts';
import type { Cell } from './matching.ts';
import {
  ANY,
  EYE,
  Flight,
  LETTERS,
  MUTED,
  NONE,
  NOTE,
  Palette,
  PAPER,
  PHRASE,
  Tale,
  type Flock,
} from './flock.ts';

const TAU = Math.PI * 2;
const SUBSTEPS = 2;
/** Seconds a letter hangs from its line before it lets go. */
const SLACK = 0.3;
/** The farthest a turning body takes a letter in a frame beside what it slides, in units. */
const RIDDEN = 8;
/** How strongly the air carries letters on their way, in units a second squared. */
const AIR = 1500;
/** How large the eye is beside the other letters. */
const EYED = 3;
/** Reach of the pointer and of a tap, in units. */
const PARTED = 120;
const BLOWN = 250;
/** Seconds a dragon breathes, and a letter burns, and how far from its mouth it came, in em. */
const BREATHING = 0.7;
const BURNING = 0.75;
const HEADED = 16;
/** Where the mouth is from the eye, in em. */
const MOUTH = d.vec2f(7, 4.6);
/** Thickness added to letters as text, and in the creature's light and dark, in em. */
const WEIGHT = { text: -0.011, light: 0, dark: 0.02 };
const COLORS = {
  ink: d.vec3f(0.185, 0.14, 0.13),
  paper: d.vec3f(1, 0.985, 0.955),
  muted: d.vec3f(0.56, 0.495, 0.455),
};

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

/**
 * Every letter on the page is one object with a place and a speed. Springs hold it in its line, or
 * in the creature's cell the matching gave it, so between the two it only ever moves.
 */
export function createLetters(root: TgpuRoot, flock: Flock, options: LettersOptions) {
  const { font, bodies, cells, places, held } = options;
  const { pose, stance, placeOf, gazeAt } = flock;
  const letters = flock.letters.as('readonly');
  const flights = flock.flights.as('mutable');
  const flown = flock.flights.as('readonly');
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
    const letter = held.$[cell] & LETTER;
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

    // The phrase goes as one sentence, so all of it goes alike
    const whole = letter.part === PHRASE;
    const settled = std.smoothstep(0.05, std.select(0.62 + luck * 0.1, 0.85, whole), out);
    const caught = std.smoothstep(0, 0.8, back);
    let goal = d.vec2f(home);
    // A held letter is carried by its body, and its speed is what it has beside that
    let carried = d.vec2f();
    let stood = d.vec2f(home);
    if (!away) {
      // It rides the turn of its body too, unless it was just given another place
      const ridden = home - flight.was;
      const slid = body.going * dt;
      const rides = std.distance(ridden, slid) < RIDDEN * unit && (back < 0 || back > dt);
      flight.at += std.select(slid, ridden, rides);
    }
    let pull = d.f32(26);
    let upright = d.f32(body.angle);
    let size = letter.em;
    let hot = false;
    if (away) {
      const place = placeOf(places.$[gid.x]!, 0);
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
      const less = 0.8 * std.min(left, right) + 0.25 * std.abs(left - right);
      goal += d.vec2f(std.cos(place.row), std.sin(place.row)) * (left - right) * 0.5 * size;
      size *= 1 - less;
      if (whole && (held.$[places.$[gid.x]!]! & KEPT) !== 0) {
        // A bell stretches its rows evenly, and text must not stretch with them
        const pitch = std.select(d.f32(1), place.pitch, stance.$.kind === JELLYFISH);
        const written = placeOf(places.$[gid.x]!, letter.pens.x / pitch - letter.pens.y);
        goal = d.vec2f(written.at);
        upright = written.angle;
        size = d.f32(pose.$.em);
      }
      if (letter.part === EYE) {
        goal = gazeAt();
        stood = d.vec2f(goal);
        upright = pose.$.angle;
        const lid = std.select(d.f32(0), stance.$.beat, stance.$.kind === WHALE);
        size = pose.$.em * EYED * (1 - 0.75 * lid);
      }
      pull = std.mix(1.5, 18, settled) * (1 - 0.93 * flight.loose);
      // A dragon breathes out letters from inside its head and neck, each once, in three streams
      const lit = std.fract(luck * 31);
      const burnt = tale.$.breath - std.fract(luck * 97) * BREATHING;
      const mouth =
        gazeAt() + turned(d.vec2f(MOUTH.x * tale.$.side, MOUTH.y) * pose.$.em, pose.$.turn);
      const spared = std.distance(place.at, gazeAt()) < 4 * pose.$.em;
      const inner =
        !spared && cell.edge < 0.4 && std.distance(place.at, mouth) < HEADED * pose.$.em;
      if (letter.part === ANY && inner && lit < 0.5 && burnt > 0 && burnt < BURNING) {
        const stream = std.floor(roll * 1.5 + 0.5);
        const curl =
          std.sin(burnt * 11 + stream * 1.7 + tale.$.breath * 3) * 60 + stream * 85 + aside * 55;
        const spread = std.smoothstep(0.02, BURNING, burnt);
        const along = std.max(burnt - 0.08, 0) * (480 + 330 * std.fract(luck * 53));
        const ahead = d.vec2f(along * tale.$.side, curl * spread) * unit;
        goal = mouth + turned(ahead, pose.$.turn);
        carried = d.vec2f();
        pull = d.f32(20);
        size = pose.$.em * (1 + 0.8 * spread);
        flight.loose = 0.55;
        hot = true;
      }
    } else if (back >= 0) {
      pull = std.mix(3.5, 21, caught);
    } else {
      // The loose end of a line hangs lower than the rest, which still holds
      const slack = std.smoothstep(-SLACK, 0, out);
      goal.y += slack ** 2 * 44 * unit;
      goal.x -= slack ** 3 * 14 * unit;
      if (!whole) upright += slack ** 2 * 0.75;
    }
    flight.was = d.vec2f(stood);
    flight.angle -= std.round((flight.angle - upright) / TAU) * TAU;

    const h = dt / SUBSTEPS;
    let turning = d.f32(0);
    const free = std.select(d.f32(0), 1 - settled, away);
    for (let k = 0; k < SUBSTEPS; k++) {
      let push = (goal - flight.at) * pull * pull - (flight.going - carried) * 1.8 * pull;
      if (free > 0.001) {
        // One wind for all of them, so words are carried off as ribbons that turn with it
        const p = flight.at / unit;
        const time = now - tale.$.freed;
        let wind = d.vec2f(
          std.sin(p.y * 0.013 + time * 2.6) * 0.9,
          std.cos(p.x * 0.0105 - time * 2.2) - 0.75,
        );
        if (whole) wind = d.vec2f(0.5, -0.8);
        const lifted = std.smoothstep(0, 0.2, out);
        push += wind * AIR * unit * free * lifted;
        if (!whole) turning = -std.sin(p.x * 0.0105 - time * 2.2) * 2.2 * free * lifted;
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
      let ink = std.select(cell.ink, d.f32(1), letter.part !== ANY);
      let hue = std.select(cell.hue, d.f32(0), letter.part !== ANY);
      // Letters glow until they are on their way home
      if (hot) ink = 0.2;
      if (hot) hue = 1;
      const cooled = eased * std.select(1.6 - 1.4 * flight.loose, d.f32(3), hot);
      flight.ink += (ink - flight.ink) * cooled;
      flight.hue += (hue - flight.hue) * cooled;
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
      if (letter.tone === NOTE) shown *= tale.$.noted;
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
      if (letter.part === PHRASE) text = std.mix(palette.$.mid, COLORS.ink, 0.15);
      if (letter.tone === MUTED) text = d.vec3f(COLORS.muted);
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
