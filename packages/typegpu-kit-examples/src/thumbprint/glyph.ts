// The lock screen's black glass and the glyph that glows on it: the print's lines round a padlock

import { d, std } from 'typegpu';
import type { DayLight } from './day.ts';
import { CORE, insideOval } from './grid.ts';
import type { LandSurface } from './surface.ts';

// Linear colours
const GLYPH = d.vec3f(0.62, 0.19, 0.03);
/** The middle of a line, where the glyph glows hottest. */
const HOT = d.vec3f(1.5, 0.72, 0.22);
const CHANNEL = d.vec3f(0.002, 0.24, 0.27);
const GLASS = d.vec3f(0.0045, 0.0075, 0.011);

export function createGlyph({ day, surface }: { day: DayLight; surface: LandSurface }) {
  const light = day.uniform;

  /** The screen's black glass, with the glyph's glow on it. */
  const glass = (p: d.v2f, view: d.v3f) => {
    'use gpu';
    const fresnel = 0.04 + 0.96 * (1 - std.saturate(-view.y)) ** 5;
    const seen = day.sky(d.vec3f(view.x, -view.y, view.z));
    const glint = std.max(0, std.dot(d.vec3f(view.x, -view.y, view.z), light.$.sun)) ** 60;
    const away = std.distance(p, light.$.touch);
    const ring = std.exp(-(((away - light.$.front * 0.8) / 0.22) ** 2)) * light.$.pulse;
    return (
      GLASS * (1 + std.exp(-std.dot(p, p) * 0.03) * 1.6) +
      seen * fresnel * light.$.relief * 0.2 +
      light.$.sunColor * (glint * light.$.relief * 0.02) +
      GLYPH * (ring * 0.05 + std.smoothstep(-1.8, 1.2, insideOval(p)) * 0.008 * light.$.glyph)
    );
  };

  /** A padlock in the glyph's core, whose shackle lifts and swings out as it opens. */
  const padlockAt = (p: d.v2f) => {
    'use gpu';
    const opened = light.$.opened;
    const to = p - CORE - d.vec2f(0, 0.1);
    const box = std.abs(to) - d.vec2f(0.23, 0.17);
    const body = std.length(std.max(box, d.vec2f())) + std.min(std.max(box.x, box.y), 0) - 0.045;
    // The hole for its key
    const key = std.min(
      std.length(to + d.vec2f(0, 0.025)) - 0.05,
      std.max(std.abs(to.x) - 0.022, std.abs(to.y - 0.04) - 0.06),
    );
    const up = to + d.vec2f(0, 0.24 + opened * 0.1);
    const arch = std.abs(std.length(d.vec2f(up.x, std.min(up.y, 0))) - 0.155) - 0.036;
    // Its right leg comes free
    const leg = std.select(d.f32(0.16), 0.16 - opened * 0.11, up.x > 0);
    const shackle = std.max(arch, up.y - leg);
    const shape = std.min(std.max(body, -key), shackle);
    const soft = std.fwidth(shape) + 0.004;
    return std.smoothstep(soft, -soft, shape);
  };

  /** The glyph on the glass: a line along each crest, and the water still in the valleys. */
  const glyphAt = (p: d.v2f) => {
    'use gpu';
    const its = light.$;
    const traces = surface.tracesAt(p);
    const here = surface.shapeAt(p);
    const inside = insideOval(p);
    const soft = std.fwidth(traces.x) * 1.2 + 0.05;
    const kept = std.smoothstep(0, 0.24, inside - 0.05);
    const line = std.smoothstep(0.42 - soft, 0.42 + soft, traces.x - (1 - kept) * 2);
    const run =
      std.smoothstep(-0.55 + soft, -0.75 - soft, traces.x) *
      std.max(its.filled, std.smoothstep(0, 0.03, here.y - here.x));
    const away = std.distance(p, its.touch);
    const wave = std.exp(-(((away - its.front * 0.8) / 0.4) ** 2)) * its.pulse;
    const core = std.smoothstep(0.5, 0.54, std.distance(p, CORE));
    return (
      HOT * (padlockAt(p) * its.filled ** 2 * (0.85 + wave * 2.2 + its.opened * 0.5)) +
      std.mix(GLYPH, HOT, std.smoothstep(0.5, 1, traces.x) * 0.8) *
        (line * core * its.glyph * (1 + wave * 3.2)) +
      CHANNEL * (run * core * kept * its.glyph * (0.6 + wave * 1.2))
    );
  };

  return { glass, glyphAt };
}
