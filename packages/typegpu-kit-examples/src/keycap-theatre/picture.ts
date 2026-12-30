// The scene the keys play, seen from straight above the board: for each texel its matter, its tone
// and how far it stands out. A figure is round cones, whose tops are found in closed form and melted
// together, over a field, the ground the horse runs on, or a sea

import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { Board, TALL, TEXELS, WIDE } from './board.ts';
import type { Bones } from './bones.ts';
import { Matter } from './palette.ts';

const FORMAT = 'rgba16float';
const GROUP = 8;
/** The way to the light that shades the picture, from the board's upper left. */
const LIGHT = std.normalize(d.vec3f(-0.5, 0.62, 0.62));
/** Keys between the samples of a slope. */
const STEP = 0.4;
/** How deep in the board a figure is cut off, and what depth its relief flattens towards. */
const CUT = 5;
const FLATTEN = 9;
/** Keys around a figure in the sea that are foam. */
const LAP = 1.5;
/** Keys the horse, the sea and the ground stand out at most. */
const RELIEF = { figure: 3.5, sea: 0.85, breaker: 5.2, ground: 0.45 };

const Figure = d.struct({
  height: d.f32,
  /** Distance to the outline, below 0 inside. */
  edge: d.f32,
  matter: d.f32,
  tone: d.f32,
});
const Scene = d.struct({
  matter: d.f32,
  tone: d.f32,
  height: d.f32,
  /** Lines engraved along the form, from 0 to 1, for the legends to follow. */
  line: d.f32,
});

/** Joins the higher of two heights to the other with a fillet of about `k`. */
const melted = (a: number, b: number, k: number) => {
  'use gpu';
  const h = std.max(k - std.abs(a - b), 0) / std.max(k, 1e-3);
  return std.max(a, b) + h * h * k * 0.25;
};

/** An engraved line at every whole `phase`, about `width` of the way to the next. */
const lineAt = (phase: number, width: number) => {
  'use gpu';
  const off = std.abs(std.fract(phase) - 0.5) * 2;
  return std.smoothstep(1 - width - 0.12, 1 - width + 0.12, off);
};

/** Renders the scene for the cells of the window. */
export function createPicture(root: TgpuRoot, board: TgpuUniform<typeof Board>, bones: Bones) {
  const texture = root
    .createTexture({
      size: [(WIDE[0] + 1) * TEXELS, TALL[1] * TEXELS],
      format: FORMAT,
    })
    .$usage('storage', 'sampled');
  const into = texture.createView(d.textureStorage2d(FORMAT));
  const view = texture.createView(d.texture2d(d.f32));

  const figureAt = (p: d.v2f) => {
    'use gpu';
    const found = Figure({ height: -60, edge: 60, matter: 0, tone: 0 });
    for (let i = d.u32(0); i < bones.count.$; i++) {
      const bone = bones.buffer.$[i];
      const way = bone.tail.xy - bone.head.xy;
      const along = std.saturate(std.dot(p - bone.head.xy, way) / (std.dot(way, way) + 1e-4));
      const radius = std.mix(bone.head.w, bone.tail.w, along);
      const away = std.distance(p, bone.head.xy + way * along);
      const axis = std.mix(bone.head.z, bone.tail.z, along);
      // Past its outline a bone falls away steeply, so that melting rounds the outline too
      let top = axis - (away - radius) * 3;
      if (away < radius) top = axis + Math.sqrt(radius * radius - away * away);
      if (top > found.height) {
        found.matter = bone.matter;
        found.tone = bone.tone;
      }
      found.height = melted(found.height, top, bone.melt);
      found.edge = -melted(-found.edge, radius - away, bone.melt * 0.7);
    }
    return found;
  };

  const seaAt = (p: d.v2f) => {
    'use gpu';
    const t = board.$.time;
    const long = std.sin(std.dot(p, d.vec2f(0.17, 0.06)) + t * 1.7) * 0.42;
    const cross = std.sin(std.dot(p, d.vec2f(-0.08, 0.2)) + t * 1.3) * 0.3;
    const chop = perlin2d.sample(p * 0.13 + d.vec2f(t * 0.4, t * -0.2)) * 1.1;
    return long + cross + chop;
  };

  /** The breaker from the side, at a height up the board: how far it leans over the land, and
   * from 0 to 1 how much of it is the foam of its crest. */
  const curlAt = (y: number) => {
    'use gpu';
    const up = std.saturate((y + 18) / 40);
    const crest = std.smoothstep(0.42, 0.95, up);
    const hollow = std.sin(std.saturate(up / 0.8) * Math.PI);
    return d.vec2f(crest * 17 - hollow * 8, crest) * board.$.breaker;
  };

  /** Keys past the sea's edge, which laps unevenly, negative on land. */
  const pastShore = (p: d.v2f) => {
    'use gpu';
    const lap = perlin2d.sample(d.vec2f(p.y * 0.07, board.$.time * 0.5)) * 7;
    return p.x - board.$.shore - lap + curlAt(p.y).x;
  };

  const waterAt = (p: d.v2f, past: number) => {
    'use gpu';
    const sea = seaAt(p);
    const slope = d.vec2f(seaAt(p + d.vec2f(STEP, 0)) - sea, seaAt(p + d.vec2f(0, STEP)) - sea);
    let tone = 0.46 - std.dot(slope, LIGHT.xy) * 1.9;
    let height = 0.5 + sea * RELIEF.sea;
    let matter = d.f32(Matter.water);
    // The breaker: a dark face, a lip of foam and the wash it leaves behind
    const roll = (past - 5.5) / 4.2;
    const wall = std.exp(-roll * roll) * board.$.breaker;
    height += wall * RELIEF.breaker;
    const froth = perlin2d.sample(p * 0.42 + board.$.time * 0.9);
    const wash = std.smoothstep(34, 14, past) * board.$.breaker;
    const crest = curlAt(p.y).y;
    const face = std.smoothstep(15, 9, past) * std.smoothstep(0, 1.5, past);
    tone = std.mix(tone, 0.1 + std.fract(past * 0.16 + p.y * 0.05) * 0.3, face * board.$.breaker);
    const lip = past < 1.6 + crest * 9 + froth * (2 + crest * 5);
    const spent = past > 14 && froth * 0.9 + wash > 0.9;
    if ((lip && board.$.breaker > 0.3) || spent || sea > 1.12) {
      matter = Matter.foam;
      tone = 0.62 + froth * 0.7;
      height += 0.2;
    }
    const line = lineAt(p.y * 0.24 + sea * 0.75 + wall * 1.4, 0.3);
    return Scene({ matter, tone, height, line });
  };

  const landAt = (p: d.v2f, past: number) => {
    'use gpu';
    // Spray flies ahead of the crest
    if (past > -11 && curlAt(p.y).y > 0.25) {
      const spray = perlin2d.sample(p * 0.55 + board.$.time * 2);
      if (spray > 0.3 - past * 0.03) {
        return Scene({ matter: Matter.foam, tone: 0.9, height: 1.4 + spray * 3, line: 0 });
      }
    }
    const x = p.x + board.$.run;
    const hill = -17.2 + std.sin(x * 0.085) * 1.1 + std.sin(x * 0.21 + 1) * 0.6;
    if (p.y < hill) {
      const streak = perlin2d.sample(d.vec2f(x * 0.07, p.y * 0.42));
      const lit = std.smoothstep(-1.6, -0.2, p.y - hill) * 0.35;
      return Scene({
        matter: Matter.ground,
        tone: 0.42 + streak * 0.75 + lit,
        height: 0.35 + streak * RELIEF.ground + lit,
        line: lineAt(p.y * 0.3 + streak * 0.8, 0.3),
      });
    }
    const wind = perlin2d.sample(d.vec2f(x * 0.026, p.y * 0.3 + 9));
    const sun = std.distance(p, d.vec2f(7, 3.5)) < 21.5;
    // The sun is cut into bands towards the ground, as printed suns are
    const low = (p.y + 17) / 26;
    const band = std.fract(p.y * 0.2 + board.$.time * 0.12) > 0.28 + low;
    const lit = sun && !band;
    return Scene({
      matter: std.select(d.f32(Matter.field), Matter.sun, lit),
      tone: std.select(std.select(d.f32(0.5), 0.3 + low * 0.5, lit), 0.12, wind > 0.34),
      height: 0.1 + std.select(d.f32(0), 0.42, lit),
      line: 0,
    });
  };

  const sceneAt = (p: d.v2f) => {
    'use gpu';
    const past = pastShore(p);
    const wet = past > 0;
    let found = Scene();
    if (wet) {
      found = waterAt(p, past);
    } else {
      found = landAt(p, past);
    }

    if (past > 5 && board.$.drowns > 0.5) return found;
    const bounds = board.$.figure;
    if (std.any(std.lt(p, bounds.xy - LAP)) || std.any(std.gt(p, bounds.zw + LAP))) return found;
    const figure = figureAt(p);
    if (figure.edge < 0 && figure.height > -CUT) {
      const across = figureAt(p + d.vec2f(STEP, 0)).height - figure.height;
      const up = figureAt(p + d.vec2f(0, STEP)).height - figure.height;
      const normal = std.normalize(d.vec3f(-across, -up, STEP));
      const lit = std.dot(normal, LIGHT);
      const raised = RELIEF.figure * std.tanh((figure.height + CUT) / FLATTEN);
      return Scene({
        matter: figure.matter,
        tone: 0.16 + lit * 0.72 + figure.tone,
        height: std.max(raised, found.height),
        line: lineAt(p.y * 0.2 + figure.height * 0.26, 0.32),
      });
    }
    if (wet && figure.edge < LAP && figure.height > -CUT - 0.5) {
      found.matter = Matter.foam;
      found.tone = 0.8;
    }
    return found;
  };

  const paint = tgpu.computeFn({
    workgroupSize: [GROUP, GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const size = d.vec2u((board.$.size + d.vec2i(1, 0)) * TEXELS);
    if (gid.x >= size.x || gid.y >= size.y) return;
    const at = d.vec2f(board.$.origin) + (d.vec2f(gid.xy) + 0.5) / TEXELS;
    const p = d.vec2f(at.x - board.$.stage.x, board.$.stage.y - at.y);
    const scene = sceneAt(p);
    std.textureStore(into.$, gid.xy, d.vec4f(scene.matter, scene.tone, scene.height, scene.line));
  });
  const painting = root.createComputePipeline({ compute: paint });

  return {
    view,

    /** Renders the window's `size` cells in the open pass. */
    paint(pass: TgpuComputePass, size: readonly [number, number]) {
      painting
        .with(pass)
        .dispatchWorkgroups(
          Math.ceil(((size[0] + 1) * TEXELS) / GROUP),
          Math.ceil((size[1] * TEXELS) / GROUP),
        );
    },
  };
}

export type Picture = ReturnType<typeof createPicture>;
