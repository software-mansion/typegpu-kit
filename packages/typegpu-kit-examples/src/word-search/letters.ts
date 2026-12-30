// The letters themselves: how they travel between the page and the figures, their shadows and
// their ink

import { cameras, passes, pipelines, type Font } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { acrossOf, CELL_EM, COLUMNS, ROWS, upOf, type FiguresOf } from './figures.ts';
import { LETTERS, LOOSE } from './layout.ts';
import type { Matching } from './matching.ts';
import { INK, PAPER, SUN, type Sheet } from './sheet.ts';
import { TOWARD } from './stage.ts';

/** How letters fly: springs' rates to a figure and back home, and how far flights arch. */
const FLIGHT = { out: 13, home: 8.5, arch: 0.3, step: 1.4 };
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
});

const Clock = d.struct({ dt: d.f32, time: d.f32, bold: d.f32, start: d.f32, busy: d.f32 });

const Vertex = d.struct({
  position: d.vec4f,
  uv: d.vec2f,
  world: d.vec3f,
  weight: d.f32,
  wet: d.f32,
  away: d.f32,
  pale: d.f32,
  soft: d.f32,
  bounds: d.vec4f,
});

export function createLetters(
  root: TgpuRoot,
  font: Font,
  parts: { sheet: Sheet; figures: FiguresOf; matching: Matching },
) {
  const { sheet, figures, matching } = parts;
  const { glyphs, printed, post } = matching;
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
    const held = post.$[gid.x];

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
      const roll = figures.figures.$[std.intdiv(held - 1, COLUMNS * ROWS)].roll;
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

    if (tick.$.start > 0) {
      own.at = d.vec3f(goal);
      own.em = em;
      own.right = d.vec3f(right);
      own.up = d.vec3f(up);
    }
    if (held !== own.was || tick.$.start > 0) {
      own.off = own.at - goal;
      if (held === 0 && own.was > 0) {
        // Let go: thrown off like spray
        const angle = chance * Math.PI * 2;
        own.velocity +=
          d.vec3f(std.cos(angle), std.sin(angle), 0) * (1 + 3 * other) + d.vec3f(0, 0, 5 * other);
      }
      if (own.was === 0) own.wet = 1;
      own.was = held;
    }
    rate *= 0.75 + 0.5 * chance;
    // A step to the next cell is quicker than a flight
    if (held > 0) rate *= 1 + FLIGHT.step * std.exp(-std.dot(own.off, own.off) * 1.5);
    own.velocity += (own.off * (-rate * rate) - own.velocity * (2 * rate * 0.86)) * dt;
    own.off += own.velocity * dt;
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
    own.away = std.select(d.f32(0), d.f32(1), held > 0 || far > 0.01);
    own.wet = std.select(std.max(own.wet - dt * 0.35, 0), std.max(own.wet, 1), own.away > 0.5);
    // Letters of words still to be found stay as black as they were
    const paling = std.select(
      d.f32(0),
      tick.$.busy * 0.62,
      print.kind === LOOSE && print.kept === 0 && held === 0,
    );
    own.pale += (paling - own.pale) * (1 - std.exp(-dt * 3.5));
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
      const across = world.xy - (SUN.xy / SUN.z) * std.max(world.z - sheet.at(world.xy).x, 0);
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
      soft,
      bounds: glyph.uv,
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
    const color =
      std.mix(INK, d.vec3f(0.02, 0.018, 0.03), vertex.wet) + d.vec3f(0.36, 0.36, 0.42) * gleam;
    const alpha = cover * std.mix(worn, 1, vertex.wet) * (1 - vertex.pale);
    // A sliver of bare paper keeps letters in the air apart from what is behind them
    const trap = std.saturate((edge + 0.06) / pixel + 0.5) * vertex.away * 0.55;
    const under = PAPER * trap;
    return d.vec4f(std.mix(under, color, alpha), std.max(alpha, trap));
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
      // The sun is as wide as a thumb: higher letters cast softer shadows
      const blur = 0.03 + vertex.soft * 0.11;
      const cover = std.smoothstep(-blur, blur, edgeAt(vertex.uv) - std.max(blur - 0.14, 0) * 0.3);
      const dark = (0.62 * std.smoothstep(0, 0.12, vertex.soft)) / (1 + vertex.soft * 0.35);
      const alpha = cover * dark;
      return d.vec4f(d.vec3f(0.13, 0.1, 0.14) * alpha, alpha);
    },
    blend: pipelines.blend.over,
  });

  let started = false;
  const state = { dt: 0, time: 0, bold: 1, start: 1, busy: 0 };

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

    /** `busy` is 1 while a figure is up. */
    record(pass: TgpuComputePass, dt: number, busy: number) {
      state.busy = busy;
      state.dt = Math.min(dt, 1 / 30);
      state.time += dt;
      state.start = started ? 0 : 1;
      started = true;
      tick.write(state);
      flying.with(pass).dispatchWorkgroups(Math.ceil(LETTERS / 64));
    },
  };
}
