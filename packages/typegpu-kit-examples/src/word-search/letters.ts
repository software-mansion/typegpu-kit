// The letters themselves: how they travel between the page and the figures, their shadows and
// their ink

import { cameras, passes, pipelines, type Font } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { HOLD } from './acting.ts';
import { acrossOf, CELL_EM, COLUMNS, ROWS, upOf, type FiguresOf } from './figures.ts';
import { LETTERS, LOOSE } from './layout.ts';
import type { Matching } from './matching.ts';
import { RED } from './ink.ts';
import { INK, PAPER, SUN, type Sheet } from './sheet.ts';
import { TOWARD } from './stage.ts';

/** How letters fly: springs' rates to a figure and back home, and how far flights arch. */
const FLIGHT = { out: 13, home: 8.5, arch: 0.3, step: 1.4 };
/** The most height that moves a shadow away, which keeps it by its figure. */
const FALL = 1.8;
const toward = d.vec3f(...TOWARD);

const Moving = d.struct({
  /** Where it is, without the arch of its flight. */
  at: d.vec3f,
  em: d.f32,
  /** How far it still is from where it belongs, and its speed. */
  off: d.vec3f,
  arch: d.f32,
  velocity: d.vec3f,
  /** How much bolder than printed, in em. */
  weight: d.f32,
  right: d.vec3f,
  /** How wet the ink is, and how far it is over the paper. */
  wet: d.f32,
  up: d.vec3f,
  lift: d.f32,
  /** The cell it had last frame, one past the index. */
  was: d.u32,
  away: d.f32,
  /** How far its print has paled, for what is up to stand out. */
  pale: d.f32,
  /** How much of a burst it still feels, which keeps its home from pulling it. */
  wild: d.f32,
  /** How far the pen's red has run into it, once its word is found. */
  red: d.f32,
});

const Clock = d.struct({
  dt: d.f32,
  bold: d.f32,
  /** 1 on the frame letters are put where they belong at once. */
  start: d.f32,
  busy: d.f32,
  /** 1 on the frame every loose letter is blown off the page from `source`, for a new home. */
  burst: d.f32,
  source: d.vec2f,
  /** Seconds since a ring set off from `source`, and how high it throws letters. */
  since: d.f32,
  loud: d.f32,
});

const Vertex = d.struct({
  position: d.vec4f,
  uv: d.vec2f,
  world: d.vec3f,
  weight: d.f32,
  wet: d.f32,
  away: d.f32,
  pale: d.f32,
  red: d.f32,
  soft: d.f32,
  /** How much of its shadow it casts: strays cast little. */
  heavy: d.f32,
  /** Where in its quad, from -1 to 1. */
  local: d.vec2f,
});

export function createLetters(
  root: TgpuRoot,
  font: Font,
  parts: { sheet: Sheet; figures: FiguresOf; matching: Matching },
) {
  const { sheet, figures, matching } = parts;
  const { glyphs, printed, cellOf } = matching;
  const moving = root.createMutable(d.arrayOf(Moving, LETTERS));
  const drawn = moving.buffer.as('readonly');
  const tick = root.createUniform(Clock);
  const cells = figures.cells.buffer.as('readonly');
  const atlas = font.atlas.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  /** Atlas texels to an em, and the em its distances reach either way. */
  const { width, height, distanceRange } = font.data.atlas;
  const texels = font.data.source.emSize;
  const reach = distanceRange / texels;

  const fly = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= LETTERS) return;
    const print = printed.$[gid.x];
    const own = Moving(moving.$[gid.x]);
    const dt = tick.$.dt;
    const chance = std.fract(d.f32(gid.x) * 0.61803);
    const other = std.fract(d.f32(gid.x) * 0.75488);
    const held = cellOf.$[gid.x];

    // Home, on the paper as it lies now
    const lie = sheet.at(print.at);
    let goal = d.vec3f(print.at, lie.x);
    let right = std.normalize(d.vec3f(1, 0, lie.y));
    let up = std.normalize(d.vec3f(0, 1, lie.z));
    let em = print.em;
    let weight = d.f32(0);
    let rate = d.f32(FLIGHT.home);
    if (held > 0) {
      const cell = cells.$[held - 1];
      const roll = figures.poses.$[std.intdiv(held - 1, COLUMNS * ROWS)].roll;
      goal = d.vec3f(cell.at);
      const slope = std.clamp(cell.slope, d.vec2f(-1), d.vec2f(1)) * 0.4;
      right = std.normalize(acrossOf(roll) + toward * slope.x);
      up = std.normalize(upOf(roll) + toward * slope.y);
      em = CELL_EM * std.mix(0.88, 1.06, std.saturate(cell.want * 1.6));
      right *= glyphs.$[print.glyph].narrow;
      weight = std.clamp(
        (cell.want - glyphs.$[print.glyph].mean) * 0.26 * tick.$.bold,
        -0.045,
        0.1,
      );
      rate = d.f32(FLIGHT.out);
    }

    // The word that was found hops off the paper letter by letter, then a ring runs out from it
    let hop = d.f32(0);
    if (held === 0 && tick.$.since < 3) {
      const ring = (tick.$.since - HOLD) * 10 - 1 - std.distance(print.at, tick.$.source);
      const ringing = std.exp(-ring * ring * 1.6) * tick.$.loud;
      hop = ringing * std.select(std.max(tick.$.loud - 0.4, 0), d.f32(1), print.kind === LOOSE);
      if (print.turn > 0) {
        // Up one after the other, and held there until the figure takes them
        const since = tick.$.since - d.f32(print.turn - 1) * 0.045;
        const raised = std.smoothstep(0, 0.2, since) * std.smoothstep(1.5, 1, since);
        hop = std.max(hop, raised);
        em *= 1 + raised * 0.4;
      }
      // Straight at the reader, to stay over the place it left
      goal += (toward / toward.z) * hop;
    }

    if (tick.$.start > 0) {
      own.at = d.vec3f(goal);
      own.em = em;
      own.right = d.vec3f(right);
      own.up = d.vec3f(up);
    }
    if (held !== own.was || tick.$.start + tick.$.burst > 0) {
      own.off = own.at - goal;
      if (held === 0 && own.was > 0) {
        // Let go: thrown off like spray
        const angle = chance * Math.PI * 2;
        own.velocity +=
          d.vec3f(std.cos(angle), std.sin(angle), 0) * (1 + 3 * other) + d.vec3f(0, 0, 5 * other);
      }
      if (held > 0 && own.was === 0) own.wet = 1;
      own.was = held;
    }
    if (tick.$.burst > 0 && print.kind === LOOSE) {
      // Nearest highest, and none quite the same way
      const from = own.at.xy - tick.$.source;
      const away = std.length(from);
      const angle = other * Math.PI * 2;
      const strength = (0.45 + 0.75 * chance) * (0.5 + std.exp(-away * 0.22));
      own.velocity =
        d.vec3f(
          (from / std.max(away, 0.4)) * 13 + d.vec2f(std.cos(angle), std.sin(angle)) * 7,
          44,
        ) * strength;
      own.wild = 1;
      own.wet = 1;
    }
    own.wild = std.max(own.wild - dt * 0.62, 0);
    rate *= 0.75 + 0.5 * chance;
    rate = std.mix(rate, 2.7, std.smoothstep(0, 0.45, own.wild));
    // A step to the next cell is quicker than a flight
    if (held > 0) rate *= 1 + FLIGHT.step * std.exp(-std.dot(own.off, own.off) * 1.5);
    // The quickest spring would shake itself apart in the steps of a slow display
    const step = dt / 3;
    for (let i = 0; i < 3; i++) {
      own.velocity += (own.off * (-rate * rate) - own.velocity * (2 * rate * 0.86)) * step;
      own.off += own.velocity * step;
    }
    if (
      tick.$.start > 0 ||
      std.dot(own.off, own.off) + std.dot(own.velocity, own.velocity) < 1e-7
    ) {
      own.off = d.vec3f();
      own.velocity = d.vec3f();
    }
    own.at = goal + own.off;
    const far = std.length(own.off);
    const ease = 1 - std.exp(-dt * 11);
    own.arch += (std.min(far, 3.5) * FLIGHT.arch * (0.5 + other) - own.arch) * ease;

    // It turns over on the way
    const spin = std.min(far * 0.9, 2.6) * std.select(d.f32(-1), d.f32(1), other > 0.5);
    const c = std.cos(spin);
    const s = std.sin(spin);
    const turnedRight = right * c + up * s;
    const turnedUp = up * c - right * s;
    if (far < 0.002) {
      own.right = d.vec3f(right);
      own.up = d.vec3f(up);
    } else {
      own.right = std.mix(own.right, turnedRight, ease);
      own.up = std.mix(own.up, turnedUp, ease);
    }
    own.em += (em - own.em) * ease;
    own.weight += (weight - own.weight) * ease;
    const here = own.at + toward * own.arch;
    own.lift = std.max(here.z - sheet.at(here.xy).x, 0);
    own.away = std.select(d.f32(0), d.f32(1), held > 0 || far > 0.01 || hop > 0.01);
    own.wet = std.select(std.max(own.wet - dt * 0.35, 0), std.max(own.wet, 1), own.away > 0.5);
    const paling = std.select(
      d.f32(0),
      tick.$.busy * 0.62,
      print.kind === LOOSE && held === 0 && print.found === 0,
    );
    own.pale += (paling - own.pale) * (1 - std.exp(-dt * 3.5));
    own.red += (d.f32(print.found) - own.red) * (1 - std.exp(-dt * 16));
    moving.$[gid.x] = Moving(own);
  });
  const flying = root.createComputePipeline({ compute: fly });

  /** A letter's quad, or one thrown on the paper as its shadow. */
  const corner = (vertexIndex: number, instanceIndex: number, wanted: number, shadow: boolean) => {
    'use gpu';
    const letter = drawn.$[instanceIndex];
    const glyph = glyphs.$[printed.$[instanceIndex].glyph];
    const t = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1));
    const flat = std.mix(glyph.plane.xy, glyph.plane.zw, t);
    let world =
      letter.at + toward * letter.arch + (letter.right * flat.x + letter.up * flat.y) * letter.em;
    let soft = d.f32(0);
    if (shadow) {
      const drop = std.max(letter.lift, 0);
      const wide = 1 + std.min(drop * 0.9, 3.2);
      world += (letter.right * flat.x + letter.up * flat.y) * letter.em * (wide - 1);
      const across =
        world.xy - (SUN.xy / SUN.z) * std.clamp(world.z - sheet.at(world.xy).x, 0, FALL);
      world = d.vec3f(across, sheet.at(across).x);
      soft = drop;
    }
    let position = cameras.toClip(world);
    if (letter.away !== d.f32(wanted)) position = d.vec4f(0, 0, 0, 1);
    return Vertex({
      position,
      uv: d.vec2f(std.mix(glyph.uv.x, glyph.uv.z, t.x), std.mix(glyph.uv.w, glyph.uv.y, t.y)),
      world,
      weight: letter.weight,
      wet: letter.wet,
      away: letter.away,
      pale: letter.pale,
      red: letter.red,
      heavy: std.select(d.f32(0.35), d.f32(1), letter.was > 0),
      soft,
      local: t * 2 - 1,
    });
  };

  /** Distance to the letter's edge at `uv`, in em, positive inside. */
  const edgeAt = (uv: d.v2f) => {
    'use gpu';
    return (std.textureSampleLevel(atlas.$, smooth.$, uv, 0).x - 0.5) * reach;
  };

  const inked = (vertex: d.InferGPU<typeof Vertex>) => {
    'use gpu';
    const size = d.vec2f(width, height) / texels;
    const across = std.dpdx(vertex.uv) * size;
    const down = std.dpdy(vertex.uv) * size;
    const pixel = std.max(std.sqrt((std.dot(across, across) + std.dot(down, down)) * 0.5), 1e-5);
    const edge = edgeAt(vertex.uv) + vertex.weight;
    const cover = std.saturate(edge / pixel + 0.5);
    // Printed ink skips where the pulp is rough. Wet ink stands proud and catches the light
    const rough =
      perlin2d.sample(vertex.world.xy * 38) * 0.5 + perlin2d.sample(vertex.world.xy * 11);
    const worn = std.saturate(0.93 - std.max(rough - 0.25, 0) * 0.55);
    const step = 0.03 / size;
    const slope = d.vec2f(
      edgeAt(vertex.uv + d.vec2f(step.x, 0)) - edgeAt(vertex.uv - d.vec2f(step.x, 0)),
      edgeAt(vertex.uv + d.vec2f(0, step.y)) - edgeAt(vertex.uv - d.vec2f(0, step.y)),
    );
    const round = std.smoothstep(0.1, 0.01, edge);
    const gleam =
      std.pow(std.saturate(std.dot(slope / 0.06, d.vec2f(0.6, 0.8))), 3) * round * vertex.wet;
    const black = std.mix(INK, d.vec3f(0.02, 0.018, 0.03), vertex.wet);
    const color = std.mix(black, RED, vertex.red) + d.vec3f(0.36, 0.36, 0.42) * gleam;
    const alpha = cover * std.mix(worn, 1, vertex.wet) * (1 - vertex.pale);
    // A sliver of bare paper keeps letters in the air apart from what is behind them
    const trap = std.saturate((edge + 0.06) / pixel + 0.5) * vertex.away * 0.55;
    const under = PAPER * trap;
    return d.vec4f(std.mix(under, color, alpha), alpha + trap * (1 - alpha));
  };

  const drawing = (label: string, wanted: 0 | 1) =>
    passes.drawing({
      label,
      Vertex,
      primitive: { topology: 'triangle-strip' },
      draw: (pass) => pass.draw(4, LETTERS),
      at: (vertexIndex: number, instanceIndex: number) => {
        'use gpu';
        return corner(vertexIndex, instanceIndex, wanted, false);
      },
      pixelOf: (vertex) => {
        'use gpu';
        return inked(vertex);
      },
      blend: pipelines.blend.over,
    });

  const shadows = passes.drawing({
    label: 'letter shadows',
    Vertex,
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4, LETTERS),
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      return corner(vertexIndex, instanceIndex, 1, true);
    },
    pixelOf: (vertex) => {
      'use gpu';
      // The sun is as wide as a thumb: a letter near the paper casts itself, a high one a soft spot
      const blur = 0.03 + vertex.soft * 0.11;
      const sharp = std.smoothstep(-blur, blur, edgeAt(vertex.uv));
      const spot = std.smoothstep(1, 0, std.length(vertex.local)) * 0.2;
      const high = std.smoothstep(0.25, 0.95, vertex.soft);
      const dark = (0.62 * std.smoothstep(0, 0.12, vertex.soft)) / (1 + vertex.soft * 0.3);
      const alpha = std.mix(sharp, spot, high) * dark * vertex.heavy;
      return d.vec4f(d.vec3f(0.13, 0.1, 0.14) * alpha, alpha);
    },
    blend: pipelines.blend.over,
  });

  let started = false;
  const state = {
    dt: 0,
    bold: 1,
    start: 1,
    busy: 0,
    burst: 0,
    source: d.vec2f(),
    since: 9,
    loud: 0,
  };

  /** Throws the word found last up, and then a ring out through the print from there, `loud` high. */
  const ring = (x: number, y: number, loud = 0.16, since = 0) => {
    state.source = d.vec2f(x, y);
    state.since = since;
    state.loud = loud;
  };

  return {
    printed: drawing('letters', 0),
    flying: drawing('letters in the air', 1),
    shadows,

    set bold(value: number) {
      state.bold = value;
    },

    /** Moves every letter at once to where it belongs, on the next frame. */
    settle() {
      started = false;
    },

    /** Blows every loose letter off the page from a point of it, on the next frame. */
    burst(x: number, y: number) {
      state.burst = 1;
      ring(x, y, 1.1, HOLD);
    },

    ring,

    /** `busy` is 1 while a figure is up. */
    prepare(pass: TgpuComputePass, dt: number, busy: number) {
      state.busy = busy;
      state.since += dt;
      state.dt = Math.min(dt, 1 / 30);
      state.start = started ? 0 : 1;
      started = true;
      tick.write(state);
      state.burst = 0;
      flying.with(pass).dispatchWorkgroups(Math.ceil(LETTERS / 64));
    },
  };
}
