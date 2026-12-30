import { cameras, post, type targets } from '@typegpu/kit';
import { linearToSrgb } from '@typegpu/color';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Model } from './model.ts';

/** Refraction of the liquid against the air. */
const BEND = 1 / 1.24;

export const Print = d.struct({
  /** The two inks, linear, and the two that take over from them. */
  ink: d.vec3f,
  /** 1 while lightning swaps ink and paper. */
  flash: d.f32,
  paper: d.vec3f,
  /** Radians a pixel spans. */
  pixel: d.f32,
  nextInk: d.vec3f,
  nextPaper: d.vec3f,
});
type Picture = targets.Target<{ format: 'rgba8unorm'; sampled: true }>;

/** A soft window reflected in the glass, for a reflected direction. */
const windowIn = (direction: d.v3f) => {
  'use gpu';
  const towards = std.normalize(d.vec3f(-0.86, 0.72, 0.34));
  const right = std.normalize(std.cross(d.vec3f(0, 1, 0), towards));
  const up = std.cross(towards, right);
  const ahead = std.dot(direction, towards);
  const p = d.vec2f(std.dot(direction, right), std.dot(direction, up)) / std.max(ahead, 0.05);
  const pane = sdRoundedBox2d(std.abs(p) - d.vec2f(0.19, 0.24), d.vec2f(0.16, 0.21), 0.05);
  const lit = std.smoothstep(0.025, -0.025, pane) * std.smoothstep(-0.65, 0.5, p.y + p.x * 0.3);
  return std.select(d.f32(0), lit, ahead > 0.05);
};

/**
 * Prints the picture in its two inks and lays the glass over it, the one smooth thing in the
 * frame. The rays bend into the globe and read what is in it where they cross its middle.
 */
export function createGlass(
  root: TgpuRoot,
  options: {
    outside: Picture;
    inside: Picture;
    model: Model;
    format: GPUTextureFormat;
    view: cameras.CustomCamera;
    /** The view `inside` is drawn with. */
    close: cameras.CustomCamera;
  },
) {
  const { outside, inside, view, close } = options;
  const { stage, takenAt } = options.model;
  const print = root.createUniform(Print);
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** `value` of paper over ink, `fresh` of it in the new ones. */
  const inked = (value: number, fresh: number) => {
    'use gpu';
    const p = Print(print.$);
    const shown = std.mix(value, 1 - value, p.flash);
    return std.mix(std.mix(p.ink, p.paper, shown), std.mix(p.nextInk, p.nextPaper, shown), fresh);
  };

  const fragment = (uv: d.v2f) => {
    'use gpu';
    const p = Print(print.$);
    const centre = stage.$.centre;
    const ndc = d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2);
    const base = std.textureSampleLevel(outside.$, linear.$, uv, 0);
    let color = inked(base.x, base.z);

    const ray = cameras.rayOf(view.uniform.$, ndc);
    const toCentre = centre - ray.origin;
    const middle = std.dot(toCentre, ray.direction);
    const miss = ray.direction * middle - toCentre;
    const out = std.length(miss);
    const pixel = middle * p.pixel;
    const covered = std.saturate((1 - out) / pixel + 0.5) * (1 - base.y);
    if (covered > 0) {
      const half = std.sqrt(std.max(1 - out * out, 0));
      const normal = std.normalize(miss - ray.direction * half);
      const bent = std.refract(ray.direction, normal, BEND);
      const ahead = std.normalize(toCentre);
      const run = -std.dot(normal, ahead) / std.max(std.dot(bent, ahead), 0.05);
      const seen = centre + normal + bent * run;
      const clip = close.uniform.$.viewProjection * d.vec4f(seen, 1);
      const at = (clip.xy / clip.w) * d.vec2f(0.5, -0.5) + 0.5;
      const held = std.textureSampleLevel(inside.$, linear.$, at, 0);
      // The glass magnifies the dots, so their edges are drawn tight again
      let glass = inked(std.saturate((held.x - 0.5) * 1.7 + 0.5), held.z);

      const taken = takenAt(centre + normal);
      const ink = inked(d.f32(0), taken);
      const paper = inked(d.f32(1), taken);
      // Smooth light in the thickness of the glass, towards its edge
      const thick = std.smoothstep(0.9, 0.985, out);
      const above = std.saturate(normal.y * 0.5 + 0.5 - normal.x * 0.35);
      const wall = std.mix(std.mix(ink, paper, 0.72), std.mix(paper, d.vec3f(1), 0.6), above);
      glass = std.mix(glass, wall, thick * 0.82);
      const line = std.smoothstep(0.976, 0.992, out);
      glass = std.mix(glass, std.mix(ink, paper, 0.12 * above), line * 0.9);

      const mirrored = std.reflect(ray.direction, normal);
      const shine = windowIn(mirrored) * 0.92;
      // Light gathered at the far side, low on the right
      const low = std.saturate(std.dot(normal, std.normalize(d.vec3f(0.62, -0.5, 0.35))));
      const pool = std.smoothstep(0.86, 1, low) * std.smoothstep(0.98, 0.9, out) * 0.5;
      const sheen = std.pow(std.saturate(1 - out), 0.5) * std.saturate(normal.y + 0.1) * 0.08;
      // A knock runs round the glass as a ring of light
      const knock = stage.$.knock;
      const gone = std.acos(std.clamp(std.dot(normal, knock.xyz), -1, 1));
      const ring = std.exp(-(((gone - knock.w * 4.2) * 13) ** 2)) * std.exp(-knock.w * 3.2) * 0.65;
      const lit = std.saturate(shine + pool + sheen + ring);
      glass = std.mix(glass, d.vec3f(1), lit);
      color = std.mix(color, glass, covered);
    }
    return d.vec4f(linearToSrgb(std.saturate(color)), 1);
  };

  const pass = post.create(root, {
    source: outside,
    shared: [outside, inside],
    fragment,
    format: options.format,
    label: 'glass',
  });
  return { print, record: pass.record };
}
