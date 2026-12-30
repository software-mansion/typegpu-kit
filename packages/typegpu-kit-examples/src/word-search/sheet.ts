// The newsprint: a sheet that waves pass through, and that swells where something pushes from below

import { cameras, clock, passes } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Page } from './layout.ts';

/** Points of the sheet along each side. */
const SIZE = 224;
const COUNT = SIZE * SIZE;
/** Quads of the drawn sheet along each side. */
const QUADS = 200;
const STEP = 1 / 120;
/** Most steps in a frame. */
const MOST = 5;
/** Units a second a wave travels, how hard the sheet pulls back flat, and what it loses a second. */
const PACE = 4.6;
const STIFF = 26;
const LOSS = 2.1;
/** Paper past the edges of the view. */
const MARGIN = 3.5;
export const PUSHES = 8;
const RULES = 8;

/** Something under the paper. */
const Push = d.struct({
  at: d.align(16, d.vec2f),
  radius: d.f32,
  /** How high it holds the paper, how hard it kicks it a second, and for how many more steps. */
  height: d.f32,
  kick: d.f32,
  left: d.f32,
});
const Pushes = d.arrayOf(Push, PUSHES);
const Rules = d.arrayOf(d.vec4f, RULES);

const Vertex = d.struct({
  position: d.vec4f,
  at: d.vec2f,
  slope: d.vec2f,
  height: d.f32,
});

/** Where the light comes from, low over the top left corner. */
export const SUN = d.vec3f(-0.52, 0.56, 0.645);
export const PAPER = d.vec3f(0.925, 0.878, 0.784);
export const INK = d.vec3f(0.075, 0.066, 0.07);

export function createSheet(root: TgpuRoot) {
  const heights = root.createMutable(d.arrayOf(d.f32, COUNT));
  const speeds = root.createMutable(d.arrayOf(d.f32, COUNT));
  const heightsRead = heights.buffer.as('readonly');
  const half = root.createUniform(d.vec2f, d.vec2f(8 + MARGIN, 5 + MARGIN));
  const pushes = root.createUniform(Pushes);
  const rules = root.createUniform(Rules);
  const time = clock.fixedStep({ step: STEP, maxSteps: MOST });
  const layout = tgpu.bindGroupLayout({ step: { uniform: d.f32 } });
  const counts = Array.from({ length: MOST }, (_, i) => {
    const step = root.createUniform(d.f32, i);
    // Buffers are made on first use, and a slow frame should not be what makes one.
    root.unwrap(step.buffer);
    return root.createBindGroup(layout, { step });
  });

  const positionOf = (x: number, y: number) => {
    'use gpu';
    return (d.vec2f(d.f32(x), d.f32(y)) / (SIZE - 1) - 0.5) * 2 * half.$;
  };

  const spread = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const at = d.vec2i(gid.xy);
    if (at.x >= SIZE || at.y >= SIZE) return;
    const i = gid.y * SIZE + gid.x;
    const h = heights.$[i];
    const west = heights.$[std.max(at.x - 1, 0) + at.y * SIZE];
    const east = heights.$[std.min(at.x + 1, SIZE - 1) + at.y * SIZE];
    const south = heights.$[at.x + std.max(at.y - 1, 0) * SIZE];
    const north = heights.$[at.x + std.min(at.y + 1, SIZE - 1) * SIZE];
    const cell = (half.$ * 2) / (SIZE - 1);
    const bend =
      (west + east - 2 * h) / (cell.x * cell.x) + (south + north - 2 * h) / (cell.y * cell.y);
    const p = positionOf(at.x, at.y);
    let held = d.f32(0);
    let kick = d.f32(0);
    for (const k of tgpu.unroll(std.range(PUSHES))) {
      const push = pushes.$[k];
      const away = (p - push.at) / push.radius;
      const near = std.exp(-std.dot(away, away));
      held += push.height * near;
      kick += std.select(d.f32(0), push.kick * near, layout.$.step < push.left);
    }
    const speed = speeds.$[i];
    speeds.$[i] = speed + (PACE * PACE * bend + STIFF * (held - h) + kick - LOSS * speed) * STEP;
  });

  const move = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= COUNT) return;
    heights.$[gid.x] += speeds.$[gid.x] * STEP;
  });

  const spreading = root.createComputePipeline({ compute: spread });
  const moving = root.createComputePipeline({ compute: move });

  /** The height of the sheet at a point of the page, and its slope along x and y. */
  const at = (p: d.v2f) => {
    'use gpu';
    const cell = (half.$ * 2) / (SIZE - 1);
    const grid = std.clamp((p + half.$) / cell, d.vec2f(1), d.vec2f(SIZE - 2.01));
    const corner = d.vec2u(grid);
    const f = grid - std.floor(grid);
    // Slopes ease from point to point, so light has no seams where heights do
    const g = f * f * (3 - 2 * f);
    const i = corner.y * SIZE + corner.x;
    const a = heightsRead.$[i];
    const b = heightsRead.$[i + 1];
    const c = heightsRead.$[i + SIZE];
    const e = heightsRead.$[i + SIZE + 1];
    const slopeX = std.mix(b - a, e - c, g.y) / cell.x;
    const slopeY = std.mix(c - a, e - b, g.x) / cell.y;
    const h = std.mix(std.mix(a, b, f.x), std.mix(c, e, f.x), f.y);
    return d.vec3f(h, slopeX, slopeY);
  };

  /** The page's point `p` in the world, `lift` above the paper. */
  const place = (p: d.v2f, lift: number) => {
    'use gpu';
    return d.vec3f(p, at(p).x + lift);
  };

  const paper = passes.drawing({
    label: 'paper',
    Vertex,
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4, QUADS * QUADS),
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const x = (instanceIndex % QUADS) + (vertexIndex & 1);
      // From the far edge to the near one, so nearer paper covers what is behind it
      const y = QUADS - 1 - std.intdiv(instanceIndex, QUADS) + (vertexIndex >>> 1);
      const p = (d.vec2f(d.f32(x), d.f32(y)) / QUADS - 0.5) * 2 * half.$;
      const sheet = at(p);
      return Vertex({
        position: cameras.toClip(d.vec3f(p, sheet.x)),
        at: p,
        slope: sheet.yz,
        height: sheet.x,
      });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const p = vertex.at;
      const pixel = std.fwidth(p.y);
      // Folds the paper was delivered in, and the way it never lies quite flat again
      const across = p.y - 0.35;
      const down = p.x + 2.72;
      const crease = std.exp(-std.abs(across) * 7) * std.sign(across) * 0.1;
      const creaseX = std.exp(-std.abs(down) * 7) * std.sign(down) * 0.06;
      const cockle = d.vec2f(perlin2d.sample(p * 0.45), perlin2d.sample(p * 0.45 + 31.7)) * 0.05;
      // Paper only bends so far
      const steep = vertex.slope / (1 + std.length(vertex.slope) * 1.1);
      const slope = steep + cockle + d.vec2f(creaseX, crease);
      const normal = std.normalize(d.vec3f(slope * -1, 1));
      const lit = std.dot(normal, SUN) / SUN.z;
      // Pulp: long fibres and specks, as fine as the pixels allow
      const fibre =
        perlin2d.sample(p * d.vec2f(26, 60)) * 0.5 +
        perlin2d.sample(d.vec2f(p.x * 14 + p.y * 31, p.y * 70 - p.x * 40)) * 0.5;
      const speck = std.smoothstep(0.52, 0.7, perlin2d.sample(p * 21 + 7.3));
      let color = PAPER * (1 + fibre * 0.035 - speck * 0.09);
      color = std.mix(
        color,
        d.vec3f(0.86, 0.77, 0.62),
        std.smoothstep(4, 11, std.length(p)) * 0.35,
      );
      for (const k of tgpu.unroll(std.range(RULES))) {
        const rule = rules.$[k];
        const box = std.abs(p - rule.xy) - rule.zw * 0.5;
        const inked = std.saturate(0.5 - std.max(box.x, box.y) / pixel);
        color = std.mix(color, INK, inked * 0.86);
      }
      const shade = std.mix(
        d.vec3f(0.56, 0.5, 0.47),
        d.vec3f(1.0, 0.985, 0.96),
        std.saturate(lit * 0.86),
      );
      const shine = std.saturate(lit - 1.12) * d.vec3f(0.3, 0.27, 0.2);
      return d.vec4f(color * shade * 1.07 + shine, 1);
    },
  });

  return {
    at,
    place,
    half,
    paper,

    lay(page: Page) {
      half.write(d.vec2f(page.half[0] + MARGIN, page.half[1] + MARGIN));
      rules.write(
        Array.from({ length: RULES }, (_, i) => {
          const { x, y, width, height } = page.rules[i] ?? { x: 0, y: 99, width: 0, height: 0 };
          return d.vec4f(x, y, width, height);
        }),
      );
    },

    /** Steps the sheet with what pushes on it now. Returns how many steps that took. */
    step(pass: TgpuComputePass, dt: number, now: d.InferInput<typeof Pushes>) {
      const steps = time.update(dt);
      if (steps === 0) return 0;
      pushes.write(now);
      for (let i = 0; i < steps; i++) {
        spreading
          .with(pass)
          .with(counts[i]!)
          .dispatchWorkgroups(SIZE / 8, SIZE / 8);
        moving.with(pass).dispatchWorkgroups(Math.ceil(COUNT / 64));
      }
      return steps;
    },
  };
}

export type Sheet = ReturnType<typeof createSheet>;
