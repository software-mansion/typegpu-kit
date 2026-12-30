// The letters of the answer: rigid bodies that float where the water is deep enough, go where it
// goes, bump into the relief and each other, and stay where it leaves them

import type { Font } from '@typegpu/kit';
import {
  d,
  std,
  tgpu,
  type TgpuCommandEncoder,
  type TgpuComputePass,
  type TgpuRoot,
} from 'typegpu';
import type { Relief } from './relief.ts';
import { TEXELS, type SheetState } from './sheet.ts';
import type { Water } from './water.ts';

/** Most letters at once. The oldest makes room for the next. */
export const LETTERS = 64;
/** How thick a letter is, and how much of it lies under water, in units. */
const THICKNESS = 0.016;
const DRAFT = 0.006;
/** Texels the distance to a letter's edge reaches. */
const REACH = 24;

const Letter = d.struct({
  at: d.vec2f,
  velocity: d.vec2f,
  /** Where it was typed, and how much it is held there. */
  home: d.vec2f,
  /** Where the water takes it once it is loose, how surely, and the x it goes down by. */
  goal: d.vec4f,
  angle: d.f32,
  spin: d.f32,
  /** Height of its middle, and how fast it rises. */
  z: d.f32,
  lift: d.f32,
  /** Slope of its face along x and y. */
  tip: d.vec2f,
  em: d.f32,
  /** Half its ink's size in units. */
  half: d.vec2f,
  /** Index of its glyph, plus one. 0 for none. */
  glyph: d.u32,
  /** How large it is drawn, from 0 to 1. */
  scale: d.f32,
  /** 1 if it is held where it was typed, 2 if it is pinned there. */
  held: d.f32,
  /** Middle of its ink from the pen, in em. */
  middle: d.vec2f,
  /** 1 if it takes the accent's colour. */
  tint: d.f32,
});

const Drive = d.struct({
  dt: d.f32,
  /** How hard letters stay where they were typed, and whether they are being taken away. */
  held: d.f32,
  shrink: d.f32,
  /** Whether letters that were pinned stay while the others go. */
  pinned: d.f32,
  /** Whether a lid keeps the letters in the field, and the field's middle and half size. */
  shut: d.f32,
  field: d.vec4f,
});

const none = Array.from({ length: LETTERS }, () => Letter());

const turned = (v: d.v2f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec2f(c * v.x - s * v.y, s * v.x + c * v.y);
};

export function createLetters(
  root: TgpuRoot,
  font: Font,
  options: { sheet: SheetState; relief: Relief; water: Water },
) {
  const { sheet, relief, water } = options;
  const letters = root.createMutable(d.arrayOf(Letter, LETTERS));
  const drive = root.createUniform(Drive);
  const before = tgpu.workgroupVar(d.arrayOf(Letter, LETTERS));

  const float = tgpu.computeFn({
    workgroupSize: [LETTERS],
    in: { lid: d.builtin.localInvocationId },
  })(({ lid }) => {
    'use gpu';
    const i = lid.x;
    before.$[i] = Letter(letters.$[i]!);
    std.workgroupBarrier();
    const own = Letter(before.$[i]!);
    if (own.glyph === 0) return;
    const dt = drive.$.dt;
    const size = own.half * own.scale;

    // Eight points around its edge feel for the ground, and for the water that carries it
    let push = d.vec2f(0);
    let ground = d.f32(-1);
    let level = d.f32(0);
    let stream = d.vec2f(0);
    let wet = d.f32(0);
    let turn = d.f32(0);
    const bottom = own.z - THICKNESS * 0.5;
    for (let k = 0; k < 8; k++) {
      const a = (d.f32(k) / 8) * Math.PI * 2;
      const arm = turned(d.vec2f(std.cos(a), std.sin(a)) * size, own.angle);
      const p = own.at + arm;
      const skin = water.skin(p);
      const here = relief.at(p).x + water.marks(p).z;
      ground = std.max(ground, here);
      const over = std.saturate((here - bottom - 0.004) / 0.01);
      const out = std.normalize(arm + d.vec2f(1e-5, 0));
      push -= out * over;
      const deep = std.smoothstep(0.0008, 0.004, skin.w);
      const flow = water.flow(p);
      level += skin.x * deep;
      stream += flow * deep;
      turn += (arm.x * flow.y - arm.y * flow.x) * deep;
      wet += deep;
    }
    const centre = water.skin(own.at);
    const middle = std.smoothstep(0.0008, 0.004, centre.w) * 4;
    level += centre.x * middle;
    stream += water.flow(own.at) * middle;
    wet += middle;
    level /= std.max(wet, 1e-3);
    stream /= std.max(wet, 1e-3);
    const afloat = std.saturate(wet / 6);
    ground = std.max(ground, relief.at(own.at).x) + THICKNESS * 0.5;

    const lies = std.max(ground, level + (THICKNESS * 0.5 - DRAFT));
    // Even a film is enough for it to slide on
    const lifted = std.saturate((level + (THICKNESS * 0.5 - DRAFT) - ground) / 0.003 + 0.6);
    const free = std.max(lifted, 0.75) * afloat;

    const pin = std.step(1.5, own.held) * drive.$.pinned;
    const hold = std.max(std.min(own.held, 1) * drive.$.held, pin);
    // What pins a letter lets it bob and sway, but the stream can't take it
    // Only water and wet paper carry it to its goal, but for the last bit
    const near = std.step(std.distance(own.at, own.goal.xy), 0.6 - 0.54 * own.goal.z);
    const slides = own.goal.z * std.saturate(wet / 3 + water.marks(own.at).x * 0.7);
    const led =
      drive.$.pinned * std.step(hold, 0.5) * std.max(slides, near * std.step(0.01, own.goal.z));
    const goes = (1 - 0.9 * pin) * (1 - 0.8 * led);
    let velocity =
      own.velocity + (stream - own.velocity) * std.saturate(dt * (3 + 14 * free) * afloat * goes);
    // Aground it scrapes to a stop
    velocity *= std.exp(-dt * std.mix(16, 0.9, free));
    velocity += push * (dt * 2.6);
    velocity += sheet.uniform.$.lean * (-dt * 15 * free * goes);
    velocity += (own.home - own.at) * (hold * dt * 60);
    velocity *= std.exp(-hold * dt * 7);

    if (led > 0.05) {
      // Down between the controls first, then across
      const across = std.step(own.goal.y - 0.22, own.at.y);
      const aside = std.step(0.03, std.abs(own.goal.w - own.at.x)) * std.step(0.9, own.goal.z);
      const down = std.mix(own.goal.y, own.at.y + 0.06, aside * (1 - across));
      const way = d.vec2f(std.mix(own.goal.w, own.goal.x, across), down) - own.at;
      const far = std.max(std.length(way), 1e-4);
      velocity = std.mix(
        velocity,
        way * (std.min(far * 5, 0.4) / far),
        std.saturate(dt * 14 * led),
      );
    }

    let spin = own.spin * std.exp(-dt * std.mix(14, 1.6, free));
    spin += (turn / std.dot(size, size) - own.spin * 4) * dt * 1.4 * free;
    spin += -own.angle * hold * dt * 40;
    for (let j = d.u32(0); j < LETTERS; j++) {
      const other = Letter(before.$[j]!);
      if (j === i || other.glyph === 0) continue;
      const between = own.at - other.at;
      const mine =
        std.min(size.x, size.y) + (std.max(size.x, size.y) - std.min(size.x, size.y)) * 0.35;
      const reach = other.half * other.scale;
      const theirs = std.min(reach.x, reach.y) + std.abs(reach.x - reach.y) * 0.35;
      const gap = mine + theirs - std.length(between);
      if (gap > 0 && (hold < 0.5 || other.held < 0.5)) {
        velocity += std.normalize(between + d.vec2f(1e-5, 0)) * (gap * dt * 90);
      }
    }

    let at = own.at + velocity * dt;
    const room = drive.$.field.zw - size * 0.8;
    const inside = std.abs(own.at - drive.$.field.xy) - drive.$.field.zw;
    if (drive.$.shut > 0.5 && std.max(inside.x, inside.y) < 0) {
      at = drive.$.field.xy + std.clamp(at - drive.$.field.xy, room * -1, room);
    }
    // Over the page's edge it falls out of sight
    const off = std.any(std.lt(at, d.vec2f(0))) || std.any(std.gt(at, sheet.uniform.$.size));
    // It falls through the air, bobs in water and lands on the ground
    let lift = own.lift - dt * 0.9;
    if (own.z < lies) {
      lift += (lies - own.z) * dt * 420;
      lift *= std.exp(-dt * 14);
    }
    let z = own.z + lift * dt;
    if (z < ground) {
      z = ground;
      lift = std.max(lift, 0);
    }
    const lean = centre.yz * afloat;
    const tip = std.mix(own.tip, lean, std.saturate(dt * 9));
    const gone =
      std.any(std.lt(at, d.vec2f(-0.1))) || std.any(std.gt(at, sheet.uniform.$.size + 0.1));

    letters.$[i] = Letter({
      at,
      velocity,
      home: own.home,
      goal: own.goal,
      angle: own.angle + spin * dt,
      spin,
      z,
      lift,
      tip,
      em: own.em,
      half: own.half,
      glyph: std.select(own.glyph, 0, gone || own.scale <= 0.01),
      scale: std.saturate(own.scale + dt * std.select(9, -2.2, drive.$.shrink > 0 || off)),
      held: own.held,
      middle: own.middle,
      tint: own.tint,
    });
  });
  const floating = root.createComputePipeline({ compute: float });

  // Drawn from above into a texture the page's rays read: top, tint and distance to the edge
  const sky = root
    .createTexture({ size: [TEXELS, TEXELS], format: 'rgba16float' })
    .$usage('render', 'sampled');
  const seen = sky.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const drawn = letters.buffer.as('readonly');
  const glyphs = font.glyphs.as('readonly');
  const atlas = font.atlas.createView(d.texture2d(d.f32));
  const { width, distanceRange } = font.data.atlas;

  const corner = tgpu.vertexFn({
    in: { vertex: d.builtin.vertexIndex, instance: d.builtin.instanceIndex },
    out: { position: d.builtin.position, uv: d.vec2f, span: d.f32, top: d.f32, tint: d.f32 },
  })(({ vertex, instance }) => {
    'use gpu';
    const letter = Letter(drawn.$[instance]!);
    if (letter.glyph === 0) {
      return { position: d.vec4f(0, 0, 2, 1), uv: d.vec2f(), span: 0, top: 0, tint: 0 };
    }
    const glyph = glyphs.$[letter.glyph - 1]!;
    const side = d.vec2f(d.f32(vertex & 1), d.f32(vertex >>> 1));
    const em = letter.em * letter.scale;
    const plane = std.mix(glyph.plane.xy, glyph.plane.zw, side) - letter.middle;
    const arm = turned(d.vec2f(plane.x, -plane.y) * em, letter.angle);
    const p = letter.at + arm;
    const uv = sheet.uv(p);
    return {
      position: d.vec4f(uv.x * 2 - 1, 1 - uv.y * 2, 0.5, 1),
      uv: d.vec2f(std.mix(glyph.uv.x, glyph.uv.z, side.x), std.mix(glyph.uv.w, glyph.uv.y, side.y)),
      span:
        (em / sheet.uniform.$.texel) *
        ((glyph.plane.z - glyph.plane.x) / ((glyph.uv.z - glyph.uv.x) * width)) *
        distanceRange,
      top: letter.z + THICKNESS * 0.5 + std.dot(letter.tip, arm),
      tint: letter.tint,
    };
  });
  const face = tgpu.fragmentFn({
    in: { uv: d.vec2f, span: d.f32, top: d.f32, tint: d.f32 },
    out: d.vec4f,
  })(({ uv, span, top, tint }) => {
    'use gpu';
    const texel = std.textureSampleLevel(atlas.$, smooth.$, uv, 0);
    const median = std.max(std.min(texel.x, texel.y), std.min(std.max(texel.x, texel.y), texel.z));
    const deep = std.clamp((median - 0.5) * span, -REACH, REACH);
    // Around its ink a letter leaves its neighbours alone
    if (deep < -1.5) return d.vec4f(-1, 0, deep + REACH, 1);
    return d.vec4f(top, tint, deep + REACH, 1);
  });
  const widest: GPUBlendState = {
    color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' },
    alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' },
  };
  const drawing = root.createRenderPipeline({
    vertex: corner,
    fragment: face,
    primitive: { topology: 'triangle-strip' },
    targets: { format: 'rgba16float', blend: widest },
  });

  let next = 0;
  return {
    /** How much of the accent the letter over a page point has. */
    tintAt: (p: d.v2f) => {
      'use gpu';
      const found = std.textureSampleLevel(seen.$, smooth.$, sheet.uv(p), 0);
      return std.smoothstep(0.1, 0.4, found.y);
    },
    /** Top and bottom of the letter over a page point, both -1 where there is none. */
    topAt: (p: d.v2f) => {
      'use gpu';
      const found = std.textureSampleLevel(seen.$, smooth.$, sheet.uv(p), 0);
      const inside = found.z - REACH;
      if (inside <= 0) return d.vec2f(-1);
      const t = 1 - std.saturate(inside / 7);
      const top = found.x - 0.0045 * (1 - std.sqrt(1 - t * t));
      return d.vec2f(top, found.x - THICKNESS);
    },

    /** Drops a letter over a page point, or sets it down there at once. */
    add(letter: {
      glyph: number;
      at: readonly [number, number];
      em: number;
      half: readonly [number, number];
      middle: readonly [number, number];
      z: number;
      /** Pins it, or lets it float at once. Held until the others go by default. */
      held?: 'pinned' | 'free' | undefined;
      set?: boolean;
      /** One past the limit takes the counter's colour. */
      over: boolean;
      /** Where the water takes it once it is loose, how surely, and the x it goes down by. */
      goal?: readonly [number, number, number, number] | undefined;
    }) {
      const at = d.vec2f(...letter.at);
      letters.patch({
        [next]: {
          at,
          velocity: d.vec2f(),
          home: at,
          goal: d.vec4f(...(letter.goal ?? ([0, 0, 0, 0] as const))),
          angle: letter.set ? 0 : ((next * 7) % 5) * 0.05 - 0.1,
          spin: 0,
          z: letter.z,
          lift: 0,
          tip: d.vec2f(),
          em: letter.em,
          half: d.vec2f(...letter.half),
          glyph: letter.glyph + 1,
          scale: letter.set ? 1 : 0.35,
          held: letter.held === 'pinned' ? 2 : letter.held === 'free' ? 0 : 1,
          middle: d.vec2f(...letter.middle),
          tint: letter.over ? 1 : 0,
        },
      });
      next = (next + 1) % LETTERS;
    },
    /** Takes away the last letter dropped. */
    removeLast() {
      next = (next + LETTERS - 1) % LETTERS;
      letters.patch({ [next]: { glyph: 0 } });
    },
    clear() {
      letters.write(none);
      next = 0;
    },
    write(values: d.InferInput<typeof Drive>) {
      drive.write(values);
    },
    step(pass: TgpuComputePass) {
      pass.setPipeline(floating);
      pass.dispatchWorkgroups(1);
    },
    /** Draws them from above for the page's rays to read. */
    record(encoder: TgpuCommandEncoder) {
      const pass = encoder.beginRenderPass({
        colorAttachments: { view: sky, clearValue: [-1, 0, 0, 0] },
      });
      pass.setPipeline(drawing);
      pass.draw(4, LETTERS);
      pass.end();
    },
  };
}

export type Letters = ReturnType<typeof createLetters>;
