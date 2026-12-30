// The record as a country: its height baked once from the score, and the relief drawn from it.
// The road runs along the groove at the height of the melody, between ranges that stand where a
// record has the walls of its grooves

import { cameras, images, passes } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { dotsAt } from './dither.ts';
import { COUNT, DIP, EIGHTHS, heights, ROAD_SHARE } from './score.ts';
import {
  HEIGHT,
  INK,
  LABEL,
  LIGHT,
  OUTER,
  PAPER,
  PITCH,
  RED,
  shownAt,
  THICKNESS,
  type Stage,
} from './stage.ts';

/** Texels around the record and from the label to the rim. */
const MAP = [4096, 768] as const;
const RIM = 1;
/** Rows of the mesh follow the spiral, so that crests fall on vertices. */
const ROWS = { first: -2, grooves: 13, each: 16 };
const COLUMNS = 1536;
/** Peaks in a unit of the record, at the first octave of the ranges. */
const PEAKS = 13;
/** Half the width of the road, in grooves, and turns until what the needle played has faded. */
const ROAD = 0.062;
const PLAYED = 0.9;
/** How much a scratch smears the dots along the grooves. */
const SMEAR = 2.6;
/** Steps towards the light, and how far the last one reaches. */
const SHADE = { steps: 9, reach: 0.17 };
/** Skylight on the slopes the sun leaves, from the side the camera is on. */
const FILL = d.vec3f(0.36, 0.48, 0.8);
const TURN = Math.PI * 2;

export function createLand(root: TgpuRoot, stage: Stage) {
  const { now } = stage;
  const tune = root.createReadonly(d.arrayOf(d.vec2f, COUNT + 2), [
    ...heights.map(([height, held]) => d.vec2f(height, held)),
    d.vec2f(0, 1),
    d.vec2f(0, 1),
  ]);
  const noise = perlin2d.staticCache({ root, size: d.vec2u(64, 64) });

  /** The road's height `turns` into the side, as `heightAt` has it. */
  const melody = (turns: number) => {
    'use gpu';
    const eighth = turns * EIGHTHS;
    const i = d.i32(std.floor(eighth));
    if (i < 0 || i >= COUNT) return d.f32(0);
    const t = std.fract(eighth);
    const from = tune.$[i]!;
    const to = tune.$[i + 1]!;
    const dip = (1 - from.y) * DIP * std.sin(Math.PI * t) ** 2 * std.min(from.x, to.x);
    return std.mix(from.x, to.x, t * t * (3 - 2 * t)) - dip;
  };

  /** The tune's loudness around `turns`, without its single notes. */
  const swell = (turns: number) => {
    'use gpu';
    let sum = d.f32(0);
    for (const k of std.range(-3, 4)) {
      sum += melody(turns + (d.f32(k) * 1.3) / EIGHTHS);
    }
    return sum / 7;
  };

  /** Height from 0 to about 1 at radius `r`, `turn` along the grooves. */
  const rise = (turn: number, r: number) => {
    'use gpu';
    const angle = -turn * TURN;
    const place = d.vec2f(std.cos(angle), std.sin(angle)) * r + 3;
    const bend = perlin2d.sample(place * 9) * 0.16 * std.smoothstep(LABEL + 0.03, LABEL + 0.12, r);
    const across = (OUTER - r) / PITCH - turn;
    const groove = std.floor(across);
    const off = across - groove - 0.5;
    const turns = groove + turn;

    // The crest between this groove and the next one on that side
    const wall = turns + std.select(d.f32(-0.5), d.f32(0.5), off > 0);
    const ridged = 1 - std.abs(perlin2d.sample(place * PEAKS)) * 1.9;
    const fine = 1 - std.abs(perlin2d.sample(place * PEAKS * 2.7 + 7)) * 1.8;
    const pass = std.smoothstep(-0.42, 0.25, perlin2d.sample(place * 5.3 + 11));
    const loud = 0.45 + 0.75 * (swell(wall - 0.5) + swell(wall + 0.5)) * 0.5;
    const peak =
      loud * (0.16 + pass * (0.5 * ridged * ridged + 0.3 * std.max(fine, 0)) + 0.12 * pass);

    const side = std.saturate((std.abs(off) * 2 - 0.24 + bend) / (0.76 + bend));
    const road = melody(turns) * ROAD_SHARE;
    const high = std.max(peak, 0) + road * 0.35;
    const land = std.mix(road, high, side * std.sqrt(side));
    // Flat at the rim, and by the label where the needle runs out
    const rim = 1 - std.smoothstep(OUTER - 0.012, RIM - 0.004, r);
    const shore = std.smoothstep(LABEL + 0.03, LABEL + 0.115, r);
    return land * rim * shore;
  };

  const map = root
    .createTexture({ size: [...MAP], format: 'rgba16float' })
    .$usage('storage', 'sampled');
  const baked = tgpu.fn(
    [d.vec2f, d.u32],
    d.vec4f,
  )((uv) => {
    'use gpu';
    const r = std.mix(d.f32(LABEL), d.f32(RIM), uv.y);
    const h = 0.0008;
    const around = h / (TURN * r);
    const outward = (rise(uv.x, r + h) - rise(uv.x, r - h)) / (2 * h);
    const along = (rise(uv.x - around, r) - rise(uv.x + around, r)) / (2 * h);
    // How deep the place lies below its surroundings
    let open = d.f32(0);
    for (const k of tgpu.unroll(std.range(8))) {
      const turn = (k * TURN) / 8;
      const far = d.vec2f(std.cos(turn), std.sin(turn)) * 0.02;
      open += rise(uv.x + far.x / (TURN * r), r + far.y);
    }
    return d.vec4f(rise(uv.x, r), outward, along, open / 8);
  });
  const baking = images.baker(root, map, { texel: baked.pipe(noise.inject()) });
  const seen = map.createView();
  const smooth = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'repeat',
  });

  /** Height, slope outward, slope clockwise and the height around, `turn` along at radius `r`. */
  const read = (turn: number, r: number) => {
    'use gpu';
    return std.textureSampleLevel(seen.$, smooth.$, d.vec2f(turn, (r - LABEL) / (RIM - LABEL)), 0);
  };

  const Vertex = d.struct({ position: d.vec4f, world: d.vec3f, along: d.vec2f });
  const relief = passes.drawing({
    label: 'relief',
    Vertex,
    primitive: { topology: 'triangle-strip' },
    at: (vertexIndex, row) => {
      'use gpu';
      const turn = d.f32(vertexIndex >>> 1) / COLUMNS;
      const across = ROWS.first + (d.f32(row) + d.f32(vertexIndex & 1)) / ROWS.each + turn;
      const r = std.clamp(OUTER - PITCH * across, LABEL, RIM);
      const angle = stage.angleOf(turn);
      const flat = d.vec2f(std.cos(angle), std.sin(angle)) * r;
      const world = d.vec3f(flat.x, stage.raised(read(turn, r).x, flat), flat.y);
      return Vertex({ position: cameras.toClip(world), world, along: d.vec2f(turn, r) });
    },
    pixelOf: ({ world, along }) => {
      'use gpu';
      const r = along.y;
      const land = read(along.x, r);
      const flat = world.xz;
      const out = flat / r;
      const round = d.vec2f(-out.y, out.x);
      const risen = stage.risen(flat);
      const tall = now.$.relief * shownAt(risen);
      const slope = (out * land.y + round * land.z) * tall;
      const normal = std.normalize(d.vec3f(-slope.x, 1, -slope.y));

      const uv = stage.welded(flat);
      const dx = std.dpdx(uv);
      const dy = std.dpdy(uv);

      // Towards the light over the height map
      let lit = d.f32(1);
      const toward = d.vec2f(std.dot(LIGHT.xz, round), std.dot(LIGHT.xz, out));
      const climb = LIGHT.y / std.length(LIGHT.xz);
      for (const k of std.range(1, SHADE.steps + 1)) {
        const step = (d.f32(k) / SHADE.steps) ** 1.6 * SHADE.reach;
        const height = read(along.x - (toward.x * step) / (TURN * r), r + toward.y * step).x;
        const over = height * tall - world.y - step * climb;
        lit = std.min(lit, 1 - std.saturate(over / (0.004 + step * 0.06)));
      }
      lit = std.min(lit, stage.underArm(world));
      const eye = cameras.current.$.position - world;
      const distance = std.length(eye);
      const view = eye / distance;
      const sun = std.saturate(std.dot(normal, LIGHT));
      const hollow = std.saturate((land.x - land.w) * 2.2 + 0.62);
      const fill = std.saturate(std.dot(normal, FILL));
      const country =
        0.03 + sun ** 1.25 * lit * 1.25 + hollow * (0.12 * normal.y + 0.2 * fill ** 2);

      // Vinyl shines across its grooves, in two wedges
      const half = std.normalize(view + LIGHT);
      const across = std.dot(half, d.vec3f(round.x, 0, round.y));
      const gloss = std.sqrt(std.max(1 - across * across, 0)) ** 90;
      const groove = std.abs(std.fract((OUTER - r) / PITCH - along.x) - 0.5) * 2;
      const rim = std.step(r, 0.986);
      const vinyl = rim * (0.02 + gloss * (0.25 + 0.6 * groove) + sun * lit * 0.32 * (0.3 + gloss));

      const grown = std.saturate(risen);
      // Haze lies in the valleys far away, once the camera is among them
      const far =
        std.smoothstep(0.45, 1.9, distance) * grown * std.smoothstep(0.45, 1, now.$.country);
      const haze = std.saturate(far * (1.15 - 0.75 * std.saturate(land.x * 1.4)));
      const tone = std.mix(std.mix(vinyl, country, grown), 0.96, haze);

      // Beats run out through the dots, which grow and shrink in place
      const beaten = std.mix(tone, 0.92, stage.beats(flat) * (0.35 + 0.5 * grown));

      const width = std.fwidth(groove);
      // Vinyl has no road yet: it widens as the land rises
      const paved = ROAD * grown;
      const road =
        std.saturate((paved - groove) / std.max(width, 1e-4) + 0.5) *
        std.saturate(paved / width) *
        std.step(LABEL + 0.1, r);
      // The road behind the needle is red, as far back as it is fresh
      const turns = std.floor((OUTER - r) / PITCH - along.x) + along.x;
      const since = now.$.played - turns;
      // It starts before the first groove, so that the cover has its red line from the start
      const fresh = std.step(0, since) * std.step(since, PLAYED);
      // A note swells it behind the needle
      const struck = std.exp(-now.$.struck * 2.6);
      const wide = ROAD * (1.5 + 2.2 * struck * std.exp(-std.max(since, 0) * EIGHTHS * 1.4));
      const inked = std.saturate((wide - groove) / std.max(width, 1e-4) + 0.5) * fresh;
      // Under a scratching hand dots run along the grooves, and the country is a record again
      const smear = (d.vec2f(-uv.y, uv.x) / r) * (SMEAR * now.$.strain);
      const color = std.mix(INK, PAPER, dotsAt(uv, dx, dy, beaten, now.$.spacing, smear));
      return d.vec4f(std.mix(std.mix(color, PAPER, road), RED, inked), 1);
    },
    draw: (pass) => pass.draw((COLUMNS + 1) * 2, ROWS.grooves * ROWS.each),
  });

  /** The edge of the record, down to the paper. */
  const Edge = d.struct({ position: d.vec4f, along: d.vec2f });
  const edge = passes.drawing({
    label: 'edge',
    Vertex: Edge,
    primitive: { topology: 'triangle-strip' },
    at: (vertexIndex) => {
      'use gpu';
      const angle = (d.f32(vertexIndex >>> 1) / 256) * TURN;
      const y = -THICKNESS * d.f32(vertexIndex & 1);
      const world = d.vec3f(std.cos(angle) * RIM, y, std.sin(angle) * RIM);
      return Edge({ position: cameras.toClip(world), along: d.vec2f(angle, y) });
    },
    pixelOf: () => {
      'use gpu';
      return d.vec4f(INK, 1);
    },
    draw: (pass) => pass.draw(257 * 2),
  });

  return { baking, tune, read, relief, edge, height: HEIGHT };
}
