import { cameras, passes, pipelines, text, type Font } from '@typegpu/kit';
import { sdDisk, sdLine, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Model } from './model.ts';
import { PART, PLINTH } from './parts.ts';
import { forecasts, PLEAS, type Forecast } from './weather.ts';

/** The widget's lines. */
const [DAY, DEGREES, FEELS] = [0, 1, 2];
/** Em of each line, and its top left on the plinth's front from the middle, in the globe's units. */
const LINES = [
  { em: 0.112, x: -0.95, y: 0.298, tracking: 0.01 },
  { em: 0.37, x: -0.965, y: 0.158, tracking: -0.035 },
  { em: 0.158, x: -0.95, y: -0.168, tracking: -0.01 },
] as const;
const GLYPH = { x: 0.74, y: 0.06, size: 0.29 };
/** Just off the front, so the lines never fight it for depth. */
const FRONT = PLINTH.depth / 2 + 0.003;
/** Changes of the number and the plea a second while the globe is shaken. */
const SPIN = 18;

/** The degree sign, which the font lacks: its radius, and its middle over the number's top. */
const DEGREE = { radius: 0.053, rise: -0.05, gap: 0.072 };

const GlyphPoint = d.struct({ position: d.vec4f, local: d.vec2f, sign: d.u32 });

/** The weather widget on the plinth: the day, the temperature, how it feels and a glyph. */
export function createWidget(root: TgpuRoot, model: Model, font: Font) {
  const { parts, stage } = model;
  /** The glyph's kind and size, and where the degree sign goes. */
  const glyph = root.createUniform(d.vec4f);
  const marks = d.vec4f(0, 1, 0, 0);

  /** Clip-space place of a point on the plinth's front. */
  const onFront = (at: d.v2f) => {
    'use gpu';
    const world = parts.$[PART.plinth] * d.vec4f(at.x, at.y + PLINTH.y, FRONT, 1);
    return cameras.toClip(world.xyz);
  };

  /** Whether the new inks have reached the front, which its lines wait for together. */
  const taken = () => {
    'use gpu';
    const front = parts.$[PART.plinth] * d.vec4f(0, PLINTH.y, FRONT, 1);
    return std.step(0.5, model.takenAt(front.xyz));
  };

  const lines = text.create(root, font, {
    capacity: LINES.length,
    length: 32,
    place: (position, offset) => {
      'use gpu';
      return onFront(position.xy + offset);
    },
    shade: (fragment) => {
      'use gpu';
      const cover = std.saturate(fragment.distance + 0.5);
      return d.vec4f(cover, cover, cover * taken(), cover);
    },
    label: 'widget lines',
  });
  LINES.forEach(({ x, y }, i) => {
    lines.labels.patch({ [i]: { position: d.vec3f(x, y, 0), color: d.vec4f(1) } });
  });

  /** The glyph's distance at `p`, from -1 to 1 across it. */
  const shapeAt = (p: d.v2f, kind: number) => {
    'use gpu';
    const t = stage.$.time;
    if (kind < 0.5) {
      // A flake: six arms, each with a pair of barbs
      const angle = std.atan2(p.x, p.y) + std.sin(t * 0.6) * 0.3;
      const sixth = Math.PI / 3;
      const turned = std.abs(angle - std.round(angle / sixth) * sixth);
      const q = d.vec2f(std.sin(turned), std.cos(turned)) * std.length(p);
      const arm = sdLine(q, d.vec2f(), d.vec2f(0, 0.82));
      const barb = sdLine(q, d.vec2f(0, 0.44), d.vec2f(0.21, 0.68));
      return std.min(arm, barb) - 0.075;
    }
    if (kind > 3.5) {
      const angle = std.atan2(p.x, p.y) + t * 0.35;
      const eighth = Math.PI / 4;
      const turned = std.abs(angle - std.round(angle / eighth) * eighth);
      const q = d.vec2f(std.sin(turned), std.cos(turned)) * std.length(p);
      return std.min(sdDisk(p, 0.4), sdLine(q, d.vec2f(0, 0.63), d.vec2f(0, 0.84)) - 0.075);
    }
    if (kind > 2.5) {
      let bars = d.f32(9);
      for (const i of tgpu.unroll([0, 1, 2, 3])) {
        const slide = std.sin(t * 1.1 + i * 1.9) * 0.14;
        const half = 0.62 - 0.13 * std.abs(i - 1.4);
        const at = d.vec2f(p.x - slide, p.y - 0.54 + i * 0.36);
        bars = std.min(bars, sdRoundedBox2d(at, d.vec2f(half, 0.085), 0.085));
      }
      return bars;
    }
    const q = p - d.vec2f(0, 0.24);
    let cloud = sdRoundedBox2d(q + d.vec2f(0, 0.16), d.vec2f(0.78, 0.2), 0.2);
    cloud = std.min(cloud, sdDisk(q - d.vec2f(-0.2, 0.09), 0.34));
    cloud = std.min(cloud, sdDisk(q - d.vec2f(0.28, 0.02), 0.26));
    if (kind < 1.5) {
      const high = sdLine(p, d.vec2f(0.12, -0.02), d.vec2f(-0.13, -0.42));
      const middle = sdLine(p, d.vec2f(-0.13, -0.42), d.vec2f(0.15, -0.42));
      const low = sdLine(p, d.vec2f(0.15, -0.42), d.vec2f(-0.08, -0.85));
      const bolt = std.min(high, std.min(middle, low));
      // The bolt cuts a gap out of the cloud
      return std.min(std.max(cloud, 0.17 - bolt), bolt - 0.075);
    }
    let waves = d.f32(9);
    for (const i of tgpu.unroll([0, 1])) {
      const y = -0.42 - i * 0.3 + 0.075 * std.sin(p.x * 9 + t * 3 + i * 1.6);
      waves = std.min(waves, std.max(std.abs(p.y - y) * 0.85 - 0.075, std.abs(p.x) - 0.76));
    }
    return std.min(cloud, waves);
  };

  const mark = passes.drawing({
    label: 'widget glyph',
    Vertex: GlyphPoint,
    draw: (pass) => pass.draw(4, 2),
    primitive: { topology: 'triangle-strip' },
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const local = (d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1)) * 2 - 1) * 1.1;
      let at = d.vec2f(GLYPH.x, GLYPH.y) + local * (GLYPH.size * glyph.$.y);
      if (instanceIndex === 1) {
        at = glyph.$.zw + local * DEGREE.radius;
      }
      return GlyphPoint({ position: onFront(at), local, sign: instanceIndex });
    },
    pixelOf: (point) => {
      'use gpu';
      const ring = std.abs(std.length(point.local) - 0.74) - 0.21;
      const off = std.select(shapeAt(point.local, glyph.$.x), ring, point.sign === 1);
      const pixel = std.max(std.fwidth(point.local.y), 1e-5);
      const cover = std.saturate(0.5 - off / pixel);
      return d.vec4f(cover, cover, cover * taken(), cover);
    },
    blend: pipelines.blend.over,
  });

  const said = ['', '', ''];
  const say = (line: number, words: string) => {
    if (said[line] === words) return;
    said[line] = words;
    const { em, tracking } = LINES[line]!;
    const { width } = lines.write(line, words, { em, tracking, align: 'left', baseline: 'cap' });
    if (line !== DEGREES) return;
    marks.z = LINES[DEGREES].x + width + DEGREE.gap;
    marks.w = LINES[DEGREES].y + DEGREE.rise;
  };

  const draw = (kind: number, size: number) => {
    marks.x = kind;
    marks.y = size;
    glyph.write(marks);
  };

  let pop = 1;
  let tick = 0;
  let plea = 0;
  let spinning = false;

  return {
    drawings: [lines.drawing, mark] as const,

    /** Shows `forecast`, as the `take`-th try at tomorrow. */
    show(forecast: Forecast, take: number) {
      spinning = false;
      pop = 0.35;
      say(DAY, `Tomorrow, take ${take}`);
      say(DEGREES, forecast.temperature);
      const { feels } = forecast;
      say(FEELS, feels[Math.floor((take - 1) / forecasts.length) % feels.length]!);
      draw(forecast.glyph, pop);
    },

    /** Spins the number and pleads while the globe is shaken. */
    spin(dt: number, take: number) {
      if (!spinning) plea++;
      spinning = true;
      const before = Math.floor(tick);
      tick += dt * SPIN;
      if (Math.floor(tick) === before) return;
      const any = Math.floor(tick) * 37;
      say(DAY, `Tomorrow, take ${take}`);
      say(DEGREES, `${(any % 67) - 19}`);
      say(FEELS, PLEAS[plea % PLEAS.length]!);
      draw(Math.floor(tick / 2) % 5, 1);
    },

    /** Lets the glyph spring up after a new forecast. */
    settle(dt: number, kind: number) {
      if (spinning || pop > 0.999) return;
      pop += (1 - pop) * Math.min(1, dt * 11);
      draw(kind, pop);
    },
  };
}
