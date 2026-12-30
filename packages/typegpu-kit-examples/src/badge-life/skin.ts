import { memo, passes, pipelines, type Produces } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import {
  d,
  std,
  tgpu,
  type SampledFlag,
  type TgpuRoot,
  type TgpuReadonly,
  type TgpuTexture,
  type TgpuUniform,
} from 'typegpu';
import { APPS, BEAD, DOTS, type BoardGpu } from './board.ts';
import { hex, type Sharp } from './home.ts';
import type { Life } from './life.ts';
import { KINDS } from './species.ts';

type Picture = TgpuTexture & SampledFlag;

/** How firmly touching dots keep apart: they merge over about `ln 2 / FIRM` of a dot's height. */
const FIRM = 7.5;
/** The height that adds 1 to the field, so that a hundred dots on a badge stay within half floats. */
const LEVEL = 0.5;
/** How far past its radius a dot's dome is drawn, so that domes merge. */
const SPREAD = 1.36;
/** The width of a badge's rounded edge, and how far it rises above the dots. */
const BEVEL = BEAD * 2.1;
const PROUD = 1.4;
/** The widest dome whose shape the light follows, in half dots. */
const WIDEST = 4;
/** A dot's soft shadow: its radius in dots, and how far it falls right and down. */
const SHADOW = 3.4;
const CAST = d.vec2f(0.35, 1.15);

const RED = hex(KINDS[0].color);
const STALE = hex(0xc9d3d6);
/** What a badge casts on the dots round it, and how far. */
const DEEP = hex(0x4a0a12);
const HALO = 0.0062;
/** Towards the light: up, to the left and out of the screen. */
const LIGHT = std.normalize(d.vec3f(-0.42, -0.62, 0.72));

/** A badge on the board: its middle, half its size, and the angle it has twitched to. */
export const Badge = d.struct({ at: d.vec2f, half: d.vec2f, turn: d.f32 });

const ADD = {
  color: { srcFactor: 'one', dstFactor: 'one' },
  alpha: { srcFactor: 'one', dstFactor: 'one' },
} as const;

const Splat = d.struct({ position: d.vec4f, local: d.vec2f, color: d.vec3f, half: d.vec2f });
const STRIP = { topology: 'triangle-strip' } as const;

const Layers = tgpu.bindGroupLayout({
  home: { texture: d.texture2d(d.f32) },
  field: { texture: d.texture2d(d.f32) },
  shade: { texture: d.texture2d(d.f32) },
  smooth: { sampler: 'filtering' },
});

const cornerOf = (vertex: number) => {
  'use gpu';
  return d.vec2f(d.f32(vertex & 1), d.f32(vertex >>> 1)) * 2 - 1;
};

/** The skin's height at a texel: 0 at a dot's edge, 1 at its top. */
const heightAt = (at: d.v2i) => {
  'use gpu';
  const weight = std.textureLoad(Layers.$.field, at, 0).w;
  return std.max(std.log(std.max(weight, 1e-4)) / FIRM + LEVEL, -1);
};

/**
 * The dots and badges as one lacquered skin. Every dome adds `exp(FIRM * height)` to a field, so
 * the field's logarithm is their smooth union, which the light then falls on.
 */
export function createSkin(
  root: TgpuRoot,
  { board, toClip }: BoardGpu,
  options: {
    readonly life: Life;
    readonly badges: TgpuReadonly<d.WgslArray<typeof Badge>>;
    readonly sharp: TgpuUniform<typeof Sharp>;
    readonly home: Produces<Picture>;
    readonly field: Produces<Picture>;
    readonly shade: Produces<Picture>;
  },
) {
  const { life, sharp, home, field, shade } = options;
  const { dots, fates, will } = life;
  const { badges } = options;
  const colors = root.createReadonly(
    d.arrayOf(d.vec4f, KINDS.length),
    KINDS.map(({ color, size }) => d.vec4f(hex(color), size)),
  );

  /** A dot's colour, and its radius in `w`. */
  const lookOf = (i: number) => {
    'use gpu';
    const dot = dots.$[i];
    const kind = colors.$[fates.$[i].kind];
    let color = std.mix(RED, kind.xyz, std.smoothstep(0.25, 0.75, dot.tint));
    if (dot.state === 3) color = std.mix(STALE, color, dot.size * 0.5);
    return d.vec4f(color, BEAD * std.mix(1.08, kind.w, dot.tint) * dot.size);
  };

  const domes = passes.drawing({
    label: 'dot domes',
    Vertex: Splat,
    primitive: STRIP,
    blend: ADD,
    at: (vertex, i) => {
      'use gpu';
      const look = lookOf(i);
      const local = cornerOf(vertex) * SPREAD;
      const position = toClip(dots.$[i].position + local * look.w);
      return Splat({ position, local, color: look.xyz, half: d.vec2f() });
    },
    pixelOf: ({ local, color }) => {
      'use gpu';
      const height = 1 - std.dot(local, local);
      const weight = std.exp(FIRM * (height - LEVEL)) * std.step(-0.85, height);
      return d.vec4f(color * weight, weight);
    },
    draw: (pass) => pass.draw(4, DOTS),
  });

  const badgeSplat = (vertex: number, k: number, room: number, drop: d.v2f) => {
    'use gpu';
    const badge = badges.$[k];
    const reach = std.select(d.vec2f(), badge.half + room, badge.half.y > 1e-4);
    const local = cornerOf(vertex) * reach;
    const c = std.cos(badge.turn);
    const s = std.sin(badge.turn);
    const turned = d.vec2f(local.x * c - local.y * s, local.x * s + local.y * c);
    const position = toClip(badge.at + turned + drop);
    return Splat({ position, local, color: RED, half: badge.half });
  };

  const plates = passes.drawing({
    label: 'badges',
    Vertex: Splat,
    primitive: STRIP,
    blend: ADD,
    interpolate: { half: 'flat' },
    at: (vertex, k) => {
      'use gpu';
      return badgeSplat(vertex, k, BEVEL, d.vec2f());
    },
    pixelOf: ({ local, color, half }) => {
      'use gpu';
      const edge = sdRoundedBox2d(local, half, half.y);
      const bevel = std.min(BEVEL, half.y);
      const q = std.max(0, 1 + edge / bevel);
      const height = (1 - q * q) * PROUD;
      const weight = std.exp(FIRM * (height - LEVEL)) * std.step(-1, height);
      // A darker rim tells a badge from the red dots round it
      const rim = std.mix(0.52, 1, std.smoothstep(0.02, 0.62, height));
      return d.vec4f(color * rim * weight, weight);
    },
    draw: (pass) => pass.draw(4, APPS.length),
  });

  const shadows = passes.drawing({
    label: 'dot shadows',
    Vertex: Splat,
    primitive: STRIP,
    blend: ADD,
    at: (vertex, i) => {
      'use gpu';
      const look = lookOf(i);
      const local = cornerOf(vertex);
      const position = toClip(dots.$[i].position + (local * SHADOW + CAST) * look.w);
      return Splat({ position, local, color: look.xyz, half: d.vec2f() });
    },
    pixelOf: ({ local, color }) => {
      'use gpu';
      const fall = std.saturate(1 - std.dot(local, local));
      const weight = fall * fall * 0.34;
      return d.vec4f(color * weight, weight);
    },
    draw: (pass) => pass.draw(4, DOTS),
  });

  const plateShadows = passes.drawing({
    label: 'badge shadows',
    Vertex: Splat,
    primitive: STRIP,
    blend: ADD,
    interpolate: { half: 'flat' },
    at: (vertex, k) => {
      'use gpu';
      return badgeSplat(vertex, k, 0.014, CAST * BEAD * 1.1);
    },
    pixelOf: ({ local, color, half }) => {
      'use gpu';
      const weight = std.smoothstep(0.013, -0.006, sdRoundedBox2d(local, half, half.y)) * 0.9;
      return d.vec4f(color * weight, weight);
    },
    draw: (pass) => pass.draw(4, APPS.length),
  });

  const halos = passes.drawing({
    label: 'badge halos',
    Vertex: Splat,
    primitive: STRIP,
    blend: pipelines.blend.over,
    interpolate: { half: 'flat' },
    at: (vertex, k) => {
      'use gpu';
      return badgeSplat(vertex, k, HALO, d.vec2f());
    },
    pixelOf: ({ local, half }) => {
      'use gpu';
      const edge = sdRoundedBox2d(local, half, half.y);
      const alpha = 0.3 * std.smoothstep(HALO, 0, edge) * std.smoothstep(-0.001, 0.0003, edge);
      return d.vec4f(DEEP * alpha, alpha);
    },
    draw: (pass) => pass.draw(4, APPS.length),
  });

  const lacquer = passes.drawing({
    label: 'lacquer',
    ...passes.fullScreen,
    pixelOf: ({ uv }) => {
      'use gpu';
      const size = d.vec2f(std.textureDimensions(Layers.$.field));
      const at = d.vec2i(uv * size);
      const under = std.textureSampleLevel(Layers.$.home, Layers.$.smooth, uv, 0).xyz;
      const cast = std.textureSampleLevel(Layers.$.shade, Layers.$.smooth, uv, 0);
      const dark = 1 - std.exp(-cast.w);
      // Shadows keep the wallpaper's hue, and take some of the colour of what casts them
      const glow = cast.xyz / std.max(cast.w, 1e-3);
      let color = under * (1 - dark * d.vec3f(0.66, 0.58, 0.52)) + glow * under * dark * 0.16;

      // The wave that reads wipes the glass with light
      const point = (uv * 2 - 1) * board.$.half;
      const crest = std.length(point - will.$.wave) - will.$.radius;
      const sheen =
        std.exp(-std.abs(crest) * 60) + 0.5 * std.smoothstep(-0.2, 0, crest) * std.step(crest, 0);
      color += (d.vec3f(0.5) - color * 0.25) * sheen * will.$.reading * 0.75;

      const sample = std.textureLoad(Layers.$.field, at, 0);
      if (sample.w < 1e-3) return d.vec4f(color, 1);
      const height = heightAt(at);
      const slope =
        d.vec2f(
          heightAt(at + d.vec2i(1, 0)) - heightAt(at - d.vec2i(1, 0)),
          heightAt(at + d.vec2i(0, 1)) - heightAt(at - d.vec2i(0, 1)),
        ) * 0.5;
      const cover = std.saturate(0.5 + height / std.max(std.length(slope), 1e-3));
      if (cover <= 0) return d.vec4f(color, 1);

      const paint = sample.xyz / sample.w;
      // On a dome of any size the normal leans by the root of what is missing from its height.
      // Where domes press into each other, the slope alone tells them apart
      const steep = std.length(slope);
      const apart = steep * BEAD * sharp.$.pixels;
      const whole = std.min(std.sqrt(std.saturate(1 - height)), apart * WIDEST);
      const lean = std.max(whole, std.min(apart * 0.85, 0.92));
      const n = d.vec3f(
        (slope / std.max(steep, 1e-5)) * -lean,
        std.sqrt(std.max(1 - lean * lean, 0)),
      );
      const lit = std.max(std.dot(n, LIGHT), 0);
      const away = 1 - n.z;
      let skin = paint * (0.5 + 0.68 * lit);
      // Light gathers inside the lacquer on the side away from the lamp
      skin += paint * std.saturate(std.dot(n.xy, d.vec2f(0.5, 0.8))) * away * 0.55;
      // A window's reflection, crisp, and the wallpaper at grazing angles
      const mirror = n * 2 * n.z - d.vec3f(0, 0, 1);
      const pane = std.length((mirror.xy - d.vec2f(-0.4, -0.58)) / d.vec2f(0.36, 0.27));
      const window = std.smoothstep(1.1, 0.7, pane) * std.smoothstep(0.55, 0.7, n.z);
      skin += d.vec3f(1, 0.97, 0.94) * window * 0.72;
      skin = std.mix(skin, under, 0.22 * away * away);
      color = std.mix(color, skin, cover);
      return d.vec4f(color, 1);
    },
    draw(pass) {
      pass.setBindGroup(layersOf(home.output, field.output, shade.output));
      pass.draw(3);
    },
  });
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const layersOf = memo((a: Picture, b: Picture, c: Picture) =>
    root.createBindGroup(Layers, { home: a, field: b, shade: c, smooth }),
  );

  return { domes, plates, halos, shadows, plateShadows, lacquer };
}
