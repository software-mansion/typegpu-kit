import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuUniform } from 'typegpu';
import type { Model } from './model.ts';
import { INNER, PART } from './parts.ts';

const SPOKES = 88;
const RINGS = 30;
/** A level under all of the ground, where there is nothing to draw. */
const DRY = -0.62;

const LevelPoint = d.struct({
  position: d.vec4f,
  /** Place on the surface in the globe, for its dots. */
  uv: d.vec2f,
  /** Slope along x and z, and height over the level. */
  shape: d.vec3f,
  world: d.vec3f,
  rim: d.f32,
});

/** The flood or the fog: a sheet from glass to glass that stays level as the globe leans. */
export function createLevel(model: Model, look: { readonly level: number }) {
  const { stage } = model;
  const parts: TgpuUniform<d.WgslArray<d.Mat4x4f>> = model.parts;

  /** Height over the level at a place in the globe. */
  const swell = (at: d.v2f) => {
    'use gpu';
    const t = stage.$.time;
    const water =
      std.sin(at.x * 9 + t * 2.1 + std.sin(at.y * 5 + t)) * 0.008 +
      std.sin(at.y * 13 - t * 2.7 + at.x * 4) * 0.006;
    // Rings that the dog leaves
    const off = std.length(at - stage.$.wake);
    const rings = std.sin(off * 62 - t * 11) * 0.011 * std.exp(-off * 6) * stage.$.swimming;
    const drift = d.vec2f(at.x + t * 0.05, at.y - t * 0.03);
    const banks =
      std.sin(drift.x * 6.5 + std.sin(drift.y * 5.1) * 1.4) * 0.03 +
      std.sin(drift.y * 9.2 + std.sin(drift.x * 7.7 + t * 0.2) * 1.2) * 0.022 +
      std.sin((drift.x + drift.y) * 15.5) * 0.008;
    const rough = 1 + stage.$.whirl * 3;
    return std.mix((water + rings) * rough, banks, stage.$.fog);
  };

  const heightAt = (at: d.v2f) => {
    'use gpu';
    return stage.$.level + swell(at) + std.dot(at, stage.$.slope);
  };

  return passes.drawing({
    label: 'level',
    Vertex: LevelPoint,
    draw: (pass) => {
      if (look.level > DRY) pass.draw(SPOKES * RINGS * 6);
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    at: (vertexIndex) => {
      'use gpu';
      const cell = std.intdiv(vertexIndex, d.u32(6));
      const corner = vertexIndex % 6;
      // 0 1 2, 2 1 3: the corners of a cell, by their two bits
      const id = std.select(corner, std.select(d.u32(3), 5 - corner, corner < 5), corner > 2);
      const spoke = (cell % SPOKES) + (id & 1);
      const ring = std.intdiv(cell, d.u32(SPOKES)) + (id >>> 1);
      const angle = (d.f32(spoke) / SPOKES) * Math.PI * 2;
      const share = d.f32(ring) / RINGS;
      const way = d.vec2f(std.cos(angle), std.sin(angle));

      // Out to where the sheet meets the glass
      let reach = std.sqrt(std.max(INNER * INNER - stage.$.level * stage.$.level, 0.01));
      for (let i = 0; i < 3; i++) {
        const h = std.clamp(heightAt(way * reach), -0.9, 0.9);
        reach = std.sqrt(std.max(INNER * INNER - h * h, 0.01));
      }
      const at = way * reach * share;
      const height = heightAt(at);
      const step = 0.012;
      const slope =
        d.vec2f(
          heightAt(at + d.vec2f(step, 0)) - height,
          heightAt(at + d.vec2f(0, step)) - height,
        ) / step;
      const world = parts.$[PART.town] * d.vec4f(at.x, height, at.y, 1);
      return LevelPoint({
        position: cameras.toClip(world.xyz),
        uv: at,
        shape: d.vec3f(slope, swell(at)),
        world: world.xyz,
        rim: share,
      });
    },
    pixelOf: (point) => {
      'use gpu';
      const facet = std.normalize(d.vec3f(-point.shape.x, 1, -point.shape.y));
      const normal = (parts.$[PART.town] * d.vec4f(facet, 0)).xyz;
      const lit = std.mix(0.45, 1, model.sunlit(point.world, normal, 1));
      const facing = std.dot(normal, stage.$.sun);
      const glint = std.smoothstep(0.88, 0.93, facing);
      // The dog drags a V of foam behind it
      const off = point.uv - stage.$.wake;
      const heading = stage.$.heading;
      const behind = -std.dot(off, heading);
      const side = std.abs(off.x * heading.y - off.y * heading.x);
      const arm = std.smoothstep(0.035, 0.012, std.abs(side - behind * 0.42 - 0.03));
      const foam = arm * std.smoothstep(0, 0.06, behind) * std.exp(-behind * 2.6);
      const water =
        (0.13 + (facing - 0.8) * 0.9 + 0.45 * std.exp(-std.length(off) * 5) * stage.$.swimming) *
          lit +
        glint * 0.6 +
        foam * 1.5 * stage.$.swimming;
      // Seen along its surface, fog is plain paper
      const graze = std.dot(normal, std.normalize(cameras.current.$.position - point.world));
      const thin = 0.74 + point.shape.z * 5 + (facing - 0.82) * 0.55;
      const fog = std.mix(
        thin,
        1,
        std.max(std.smoothstep(0.55, 0.9, point.rim), std.smoothstep(0.2, 0.07, graze)),
      );
      // A line of foam where it meets the glass
      const edge = std.smoothstep(0.965, 0.985, point.rim) * (1 - stage.$.fog);
      const bright = std.saturate(std.mix(water, fog, stage.$.fog) + edge);
      const ink = model.inkOf(point.uv, bright, bright < 0.5, point.world);
      return d.vec4f(ink.x, 0, ink.y, 1);
    },
  });
}
