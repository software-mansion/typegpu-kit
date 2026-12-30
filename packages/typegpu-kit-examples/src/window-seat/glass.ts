import { d, std } from 'typegpu';

// Two sheets of old acrylic: scratches that glint in rings round the sun, a bleed hole, frost

/** The hole's height under the window's middle, in metres. */
const HOLE = -0.245;

export interface GlassOptions {
  /** `'use gpu'`: the tiling noise the clouds are made of. */
  readonly sample: (p: d.v3f) => d.v4f;
}

/** What the pane adds in xyz, and the share of the view it lets by in w. */
export function createGlass({ sample }: GlassOptions) {
  return (
    pane: number,
    q: d.v2f,
    sunSpot: d.v2f,
    sun: d.v3f,
    sky: d.v3f,
    frost: number,
    out: number,
  ) => {
    'use gpu';
    const from = q - sunSpot;
    const away = std.length(from);
    const way = from / std.max(away, 1e-4);
    // Scratches run every way, but only those square to the light send it on, so they ring the sun
    const arcs = sample(d.vec3f(way * 0.9, away * 9)).w;
    const fine = sample(d.vec3f(way * 2.3, away * 17)).w;
    const patch = sample(d.vec3f(q * 1.3, 0.35)).x;
    const scratch = std.smoothstep(0.7, 0.92, arcs) * 0.7 + std.smoothstep(0.74, 0.95, fine) * 0.5;
    const near = 1 / (1 + away * away * 130);
    const veil = 1 / (1 + away * away * 34);
    let added = sun * (scratch * near * (0.2 + patch) * 0.13 + veil * 0.004);

    // Frost grows from the hole and up from the bottom edge, in a shape of its own on each pane
    const r = std.length((q - d.vec2f(0, HOLE)) * d.vec2f(1, 1.15));
    const feather =
      sample(d.vec3f(q * 3.1, pane * 0.17)).x * 0.75 + sample(d.vec3f(q * 9, pane * 0.31)).y * 0.4;
    const cold = std.max(frost, 0.001);
    const reach = 0.11 * cold;
    const grown = std.smoothstep(reach, reach * 0.12, r + (0.62 - feather) * 0.24 * cold);
    const rimmed =
      std.smoothstep(-0.09 * cold, 0, out + (feather - 0.72) * 0.11) *
      std.smoothstep(0.1, -0.28, q.y);
    const crystal = 0.35 + 1.1 * sample(d.vec3f(q * 23, 0.8)).y;
    const ice = std.saturate((grown * 0.55 + rimmed) * crystal) * std.saturate(frost * 3);
    const pale = std.min(std.dot(sky, d.vec3f(0.3, 0.5, 0.2)), 0.2);
    added += (d.vec3f(0.8, 0.9, 1) * pale * 0.85 + sun * (0.02 + 0.09 * near)) * (ice * 0.62);
    let kept = 1 - ice * 0.45;

    const hole = std.length(q - d.vec2f(0, HOLE));
    const dot = std.smoothstep(0.0034, 0.0018, hole);
    kept *= 1 - dot * 0.6;
    added *= 1 - dot * 0.6;
    return d.vec4f(added, kept);
  };
}
