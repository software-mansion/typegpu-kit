import { passes, pipelines } from '@typegpu/kit';
import { sdLine, sdRoundedBox2d } from '@typegpu/sdf';
import {
  d,
  std,
  tgpu,
  type SampledFlag,
  type TgpuReadonly,
  type TgpuRoot,
  type TgpuTexture,
  type TgpuUniform,
} from 'typegpu';
import { flatAt, type Stance } from './creatures.ts';
import { CELL, COLUMNS, ROWS } from './grid.ts';
import type { Palette, Pose, Tale } from './flock.ts';

/** Bubbles, chips and the box to write in, each a body the creature can bump. */
export const BODIES = 11;
/** What is drawn on a body: nothing, the arrow that sends, the assistant's mark, or a caret. */
export const [PLAIN, SEND, MARK, CARET] = [0, 1, 2, 3];

export const Body = d.struct({
  /** Middle and speed in pixels, with y down. */
  at: d.vec2f,
  going: d.vec2f,
  /** Cosine and sine of its angle, and the angle in radians. */
  turn: d.vec2f,
  /** Where its shape is drawn from its middle, half its size and its corner radius, in pixels. */
  shift: d.vec2f,
  half: d.vec2f,
  radius: d.f32,
  angle: d.f32,
  alpha: d.f32,
  /** Colour in display values, with how much of it there is. */
  fill: d.vec4f,
  edge: d.vec4f,
  /** How far it stands off the page, from 0 to 1. */
  lift: d.f32,
  mark: d.u32,
});

/** `p` turned by the angle `turn` holds the cosine and sine of. */
export const turned = (p: d.v2f, turn: d.v2f) => {
  'use gpu';
  return d.vec2f(turn.x * p.x - turn.y * p.y, turn.y * p.x + turn.x * p.y);
};

const PAGE = d.vec3f(0.963, 0.938, 0.9);
const WARM = d.vec3f(1, 0.977, 0.945);
const SHADOW = d.vec3f(0.34, 0.2, 0.13);
/** How far a body's quad reaches past it for its shadow, in units. */
const SPREAD = 54;
/** How far the creature's shadow falls, in units. */
const DROP = d.vec2f(20, 46);

/** Nine places round a point, with what each counts for. */
const BLUR = [-1, 0, 1].flatMap((y) =>
  [-1, 0, 1].map((x) => d.vec3f(x, y, ((x === 0 ? 2 : 1) * (y === 0 ? 2 : 1)) / 16)),
);

const Vertex = d.struct({ position: d.vec4f, local: d.vec2f, body: d.u32 });
const Shade = d.struct({ position: d.vec4f, local: d.vec2f });

export interface PageOptions {
  readonly bodies: TgpuUniform<d.WgslArray<typeof Body>>;
  readonly tale: TgpuUniform<typeof Tale>;
  readonly pose: TgpuUniform<typeof Pose>;
  readonly stance: TgpuUniform<typeof Stance>;
  readonly scale: TgpuReadonly<d.F32>;
  readonly palette: TgpuUniform<typeof Palette>;
  /** What the creature covers, a texel to a cell. */
  readonly coverage: TgpuTexture<{ size: [number, number]; format: 'rgba8unorm' }> & SampledFlag;
}

const clip = (pixel: d.v2f) => {
  'use gpu';
  const ndc = (pixel / passes.viewport.$.size) * 2 - 1;
  return d.vec4f(ndc.x, -ndc.y, 0, 1);
};

/** The paper, the bubbles on it and the creature's shadow, all under the letters. */
export function createPage(root: TgpuRoot, options: PageOptions) {
  const { bodies, tale, pose, stance, scale, palette, coverage } = options;

  const paper = passes.drawing({
    ...passes.fullScreen,
    label: 'paper',
    pixelOf: ({ uv }) => {
      'use gpu';
      const glow = std.exp(-std.dot(uv - d.vec2f(0.42, 0.3), uv - d.vec2f(0.42, 0.3)) * 3.2);
      return d.vec4f(std.mix(PAGE, WARM, glow), 1);
    },
  });

  const panels = passes.drawing({
    label: 'bubbles',
    Vertex,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const body = bodies.$[instanceIndex];
      const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1)) * 2 - 1;
      const local = corner * (body.half + SPREAD * tale.$.unit);
      const off = std.select(d.f32(0), d.f32(1), body.alpha > 0.004);
      return Vertex({
        position: clip(body.at + turned(body.shift + local * off, body.turn)),
        local,
        body: instanceIndex,
      });
    },
    pixelOf: ({ local, body: index }) => {
      'use gpu';
      const body = bodies.$[index];
      const unit = tale.$.unit;
      const edge = sdRoundedBox2d(local, body.half, body.radius);
      const inside = std.saturate(0.5 - edge);
      const under = sdRoundedBox2d(
        local - d.vec2f(0, 5 + 9 * body.lift) * unit,
        body.half,
        body.radius,
      );
      const soft = (15 + 16 * body.lift) * unit;
      const shadow = (1 - std.smoothstep(-soft, soft, under)) ** 2 * (0.08 + 0.07 * body.lift);
      const line = std.saturate(0.5 + 0.6 * unit - std.abs(edge + 0.6 * unit)) * body.edge.w;
      let color = std.mix(body.fill.xyz, body.edge.xyz, line);
      let cover = inside * std.max(body.fill.w, line);

      const p = local / unit;
      if (body.mark === SEND) {
        const stem = sdLine(p, d.vec2f(0, 7), d.vec2f(0, -7));
        const head = std.min(
          sdLine(p, d.vec2f(0, -7), d.vec2f(-6, -1)),
          sdLine(p, d.vec2f(0, -7), d.vec2f(6, -1)),
        );
        color = std.mix(color, WARM, std.saturate((1.35 - std.min(stem, head)) * unit + 0.5));
      } else if (body.mark === MARK) {
        // Three lines of text, the last one lifting off
        const wave = std.sin(p.x * 0.42 + tale.$.now * 2.4) * 1.1;
        const lines = std.min(
          sdLine(p, d.vec2f(-7, 5), d.vec2f(7, 5)),
          sdLine(p, d.vec2f(-7, 0), d.vec2f(3, 0)),
          sdLine(p, d.vec2f(-3, -5 + wave), d.vec2f(7, -5 + wave)),
        );
        color = std.mix(color, WARM, std.saturate((1.25 - lines) * unit + 0.5));
      } else if (body.mark === CARET) {
        cover *= std.smoothstep(-0.25, 0.25, std.sin(tale.$.now * 6.4) + 0.35);
      }
      const dark = shadow * (1 - cover) * body.fill.w;
      const alpha = (cover + dark) * body.alpha;
      return d.vec4f((color * cover + SHADOW * dark) * body.alpha, alpha);
    },
    blend: pipelines.blend.over,
    interpolate: { local: 'linear' },
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4, BODIES),
  });

  const covers = coverage.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  /** How much of the creature is over a place, in em from the grid's middle, softly. */
  const over = (local: d.v2f, spread: number) => {
    'use gpu';
    const flat = flatAt(d.vec2f(local.x, -local.y) / scale.$, stance.$) * scale.$;
    const at = d.vec2f(flat.x, -flat.y);
    let sum = d.f32(0);
    for (const tap of tgpu.unroll(BLUR)) {
      const uv = (at + tap.xy * spread) / (d.vec2f(COLUMNS, ROWS) * CELL) + 0.5;
      const rim = std.smoothstep(d.vec2f(0.5), d.vec2f(0.46), std.abs(uv - 0.5));
      const on = rim.x * rim.y;
      sum += std.textureSampleLevel(covers.$, smooth.$, uv, 0).x * tap.z * on;
    }
    // It gathers from its lowest letters up, and is called back from its top
    const front = 0.5 - local.y / (ROWS * CELL.y);
    const there = std.smoothstep(0, 0.35, tale.$.present * 1.35 - front);
    // A finger parts it with the letters
    const gap = pose.$.at + turned(local, pose.$.turn) * pose.$.em - tale.$.pointer;
    const parted = std.smoothstep(170, 90, std.length(gap) / tale.$.unit) * tale.$.touch;
    return sum * there * tale.$.whole * (1 - 0.95 * parted);
  };

  const shadeAt = (vertexIndex: number, drop: d.v2f) => {
    'use gpu';
    const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1)) * 2 - 1;
    const local = corner * (d.vec2f(COLUMNS, ROWS) * CELL * 0.5 + 6);
    const on = std.select(d.f32(0), d.f32(1), tale.$.present > 0.004);
    return Shade({
      position: clip(pose.$.at + drop * tale.$.unit + turned(local, pose.$.turn) * pose.$.em * on),
      local,
    });
  };
  /** Where the page shows the creature's shadow, and the ink that soaks through under it. */
  const cast = passes.drawing({
    label: 'creature shadow',
    Vertex: Shade,
    at: (vertexIndex) => {
      'use gpu';
      return shadeAt(vertexIndex, DROP);
    },
    pixelOf: ({ local }) => {
      'use gpu';
      const alpha = std.smoothstep(0, 1, over(local, d.f32(1.5))) * 0.15;
      return d.vec4f(std.mix(SHADOW, palette.$.deep, 0.5) * alpha, alpha);
    },
    blend: pipelines.blend.over,
    interpolate: { local: 'linear' },
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4),
  });
  const wash = passes.drawing({
    label: 'creature wash',
    Vertex: Shade,
    at: (vertexIndex) => {
      'use gpu';
      return shadeAt(vertexIndex, d.vec2f());
    },
    pixelOf: ({ local }) => {
      'use gpu';
      const alpha = std.smoothstep(0.1, 0.9, over(local, d.f32(0.6))) * 0.13;
      return d.vec4f(std.mix(palette.$.light, palette.$.mid, 0.4) * alpha, alpha);
    },
    blend: pipelines.blend.over,
    interpolate: { local: 'linear' },
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4),
  });

  return { drawings: [paper, panels, cast, wash] as const };
}
