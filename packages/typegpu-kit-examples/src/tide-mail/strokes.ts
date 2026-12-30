// What presses the sand: grooves, walls, pads and feet, gathered on the CPU and drawn into a
// texture that the sand then takes its new heights from

import type { Frame } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { BeachParts } from './beach.ts';

/** Heights are stored over this, so that 0 means nothing pressed there. */
export const LIFT = 0.1;
/** The same for pads and walls, small so that half floats hold a pad's slope without steps. */
export const REST = 0.007;
/** The most marks one frame presses, enough for a whole thread. */
const MOST = 4096;

/** What a mark does: a groove with ridges, a dent without, a wall, or a pad with a moat. */
export const KIND = { groove: 0, dent: 1, wall: 2, pad: 3 } as const;

const Mark = d.struct({
  /** A stroke's ends, or a pad's middle and half its size. */
  a: d.vec2f,
  b: d.vec2f,
  /** Half a groove's width, or a pad's corner radius. */
  radius: d.f32,
  /** How far below or above `level` it goes, or 1 for a pad with its moat. */
  depth: d.f32,
  /** The height round it. */
  level: d.f32,
  kind: d.f32,
  /** How far a pad is levelled, as a height gained per metre down the beach. */
  lean: d.f32,
  /** A pad's tail: which side it hangs from, -1 or 1, or 0 for none. */
  tail: d.f32,
});
export type Mark = d.InferInput<typeof Mark>;

/** How far ridges and a moat reach past a mark, in radii and in metres. */
const REACH = 2.6;
const MOAT = 0.105;
/** The groove round a pad: how far out, half its width, its depth, and its ridge. */
const RIM = { out: 0.019, radius: 0.0098, depth: 0.0088, ridge: 0.0042 };

const segment = (p: d.v2f, a: d.v2f, b: d.v2f) => {
  'use gpu';
  const along = b - a;
  const t = std.saturate(std.dot(p - a, along) / std.max(std.dot(along, along), 1e-9));
  return std.length(p - a - along * t);
};

/** A speech bubble: a rounded box with a tail curling from a lower corner. */
const bubble = (p: d.v2f, half: d.v2f, radius: number, tail: number) => {
  'use gpu';
  const box = sdRoundedBox2d(p, half, radius);
  if (tail === 0) {
    return box;
  }
  const q = d.vec2f(p.x * tail - half.x, p.y + half.y);
  const t = std.saturate((q.x + 0.05) / 0.1);
  const spine = 0.02 - 0.034 * t * t;
  const horn = std.max(std.abs(q.y - spine) - 0.026 * (1 - t), std.abs(q.x) - 0.05);
  const blend = 0.018;
  const k = std.saturate(0.5 + (0.5 * (box - horn)) / blend);
  return std.mix(box, horn, k) - blend * k * (1 - k);
};

/** A groove's floor and ridge at `far` radii from its middle. */
const groove = (far: number, level: number, depth: number, ridge: number) => {
  'use gpu';
  const inside = std.saturate(1 - far * far);
  const floor = LIFT - (level - depth * std.pow(inside, 0.75));
  const past = (far - 1.32) / 0.5;
  const raised = LIFT + level + ridge * std.exp(-past * past);
  return d.vec2f(
    std.select(d.f32(0), floor, far < 1),
    std.select(d.f32(0), raised, far < REACH - 0.1),
  );
};

export function createStrokes(
  root: TgpuRoot,
  beach: BeachParts,
  options: { readonly size: number },
) {
  const { size } = options;
  const marks = root.createReadonly(d.arrayOf(Mark, MOST));
  const pressed = root
    .createTexture({ size: [size, size], format: 'rgba16float' })
    .$usage('render', 'sampled');
  const target = pressed.createView('render');
  const view = pressed.createView(d.texture2d(d.f32));

  const vertex = tgpu.vertexFn({
    in: { corner: d.builtin.vertexIndex, index: d.builtin.instanceIndex },
    out: {
      position: d.builtin.position,
      p: d.vec2f,
      index: d.interpolate('flat', d.u32),
    },
  })(({ corner, index }) => {
    'use gpu';
    const mark = marks.$[index];
    let low = std.min(mark.a, mark.b) - mark.radius * REACH;
    let high = std.max(mark.a, mark.b) + mark.radius * REACH;
    if (mark.kind === KIND.pad) {
      low = mark.a - mark.b - MOAT;
      high = mark.a + mark.b + MOAT;
    }
    const share = d.vec2f(d.f32(corner & 1), d.f32(corner >>> 1));
    const p = std.mix(low, high, share);
    const uv = beach.uvAt(p);
    return { position: d.vec4f(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1), p, index };
  });

  // Red holds how low the sand is cut, green how high a ridge, blue how high a wall or a pad,
  // alpha how far the sand is pressed to that height
  const fragment = tgpu.fragmentFn({
    in: { p: d.vec2f, index: d.interpolate('flat', d.u32) },
    out: d.vec4f,
  })(({ p, index }) => {
    'use gpu';
    const mark = marks.$[index];
    // Damp sand breaks in crumbs, not along a line
    const askew = d.vec2f(p.x * 0.83 - p.y * 0.56, p.x * 0.56 + p.y * 0.83);
    const crumb = perlin2d.sample(askew * 190) * 0.6 + perlin2d.sample(askew * 83 + 9) * 0.7;
    if (mark.kind === KIND.pad) {
      // A hand drew it round, and never quite straight
      const drawn = perlin2d.sample(p * 5.3) * 0.0085 + perlin2d.sample(p * 17 + 5) * 0.003;
      const far = bubble(p - mark.a, mark.b, mark.radius, mark.tail) + crumb * 0.0007 + drawn;
      const cut = groove(
        std.abs(far - RIM.out) / RIM.radius,
        d.f32(0),
        RIM.depth * mark.depth,
        RIM.ridge * (1 + crumb * 0.25) * mark.depth,
      );
      const flat = std.smoothstep(0.008, -0.004, far);
      return d.vec4f(
        cut,
        std.select(d.f32(0), REST + mark.level + (mark.a.y - p.y) * mark.lean, flat > 0),
        flat,
      );
    }
    const far = segment(p, mark.a, mark.b) / mark.radius + crumb * 0.085;
    if (mark.kind === KIND.wall) {
      // Heaped by hand: lumps along it, and a foot that has slid
      const heap = perlin2d.sample(p * 11) * 0.3 + perlin2d.sample(askew * 27) * 0.08;
      const near = std.max(0, far + heap * 0.8);
      const height =
        mark.level + (mark.depth * (1 + heap) + crumb * 0.0024) * std.exp(-near * near * 1.5);
      return d.vec4f(0, 0, std.select(d.f32(0), REST + height, far < 2.2), 0);
    }
    const ridge = std.select(std.min(mark.depth * 0.42, 0.0052), d.f32(0), mark.kind === KIND.dent);
    const cut = groove(std.max(far, 0), mark.level, mark.depth, ridge * (1 + crumb * 0.8));
    return d.vec4f(cut.x, std.select(cut.y, d.f32(0), mark.kind === KIND.dent), 0, 0);
  });

  const most = { operation: 'max', srcFactor: 'one', dstFactor: 'one' } as const;
  const pressing = root.createRenderPipeline({
    vertex,
    fragment,
    targets: { format: 'rgba16float', blend: { color: most, alpha: most } },
    primitive: { topology: 'triangle-strip' },
  });

  let waiting: Mark[] = [];
  let blank = false;

  return {
    /** What this step presses: cut, ridge, wall or pad, and how flat. */
    view,

    add(...added: Mark[]) {
      waiting.push(...added);
    },
    clear() {
      waiting = [];
    },

    /** Whether marks wait for a frame to draw them. */
    get waiting() {
      return waiting.length > 0;
    },
    /** Draws the marks waiting, for the sand to take. */
    record(frame: Pick<Frame, 'encoder'>) {
      const count = Math.min(waiting.length, MOST);
      if (count > 0) {
        marks.patch(Object.fromEntries(waiting.slice(0, count).map((mark, i) => [i, mark])));
        waiting = waiting.slice(count);
      }
      if (count === 0 && blank) return;
      const pass = frame.encoder.beginRenderPass({
        colorAttachments: { view: target, clearValue: [0, 0, 0, 0] },
      });
      if (count > 0) {
        pass.setPipeline(pressing);
        pass.draw(4, count);
      }
      pass.end();
      blank = count === 0;
    },
  };
}

export type Strokes = ReturnType<typeof createStrokes>;
