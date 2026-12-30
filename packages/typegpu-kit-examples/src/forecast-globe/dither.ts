import { d, std, type TgpuRoot } from 'typegpu';

/** Dots along a side of the pattern's tile, and texels along it. */
const SIDE = 4;
const TEXELS = 64;
const DOTS = SIDE * SIDE;
/** The order dots join in, by Bayer's matrix: the first 4 are the same grid at twice the spacing. */
const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

/** The nearest way round from 0 to `v` on a tile of 1. */
const wrap = (v: number) => v - Math.round(v);

/**
 * Bakes the tile: layer `n` holds `n + 1` dots, and a texel holds the share of its layer that lies
 * farther from a dot than it does. Ink wherever that is above `1 - coverage` covers exactly
 * `coverage` of the surface, at any layer.
 */
function bakePattern() {
  const texels = new Uint8Array(TEXELS * TEXELS * DOTS);
  const dots = BAYER.map((_, order) => {
    const i = BAYER.indexOf(order);
    return { x: (i % SIDE) / SIDE, y: Math.floor(i / SIDE) / SIDE };
  });
  const nearest = new Float32Array(TEXELS * TEXELS).fill(9);
  for (const [layer, dot] of dots.entries()) {
    for (let i = 0; i < nearest.length; i++) {
      const x = wrap(((i % TEXELS) + 0.5) / TEXELS - dot.x);
      const y = wrap((Math.floor(i / TEXELS) + 0.5) / TEXELS - dot.y);
      nearest[i] = Math.min(nearest[i]!, x * x + y * y);
    }
    const sorted = new Float32Array(nearest);
    sorted.sort();
    // Texels as far from a dot as each other share the middle of their ranks
    const ranks = new Map<number, number>();
    for (let from = 0, to = 0; from < sorted.length; from = to) {
      while (to < sorted.length && sorted[to] === sorted[from]) to++;
      ranks.set(sorted[from]!, (from + to) / 2);
    }
    for (const [i, far] of nearest.entries()) {
      texels[layer * nearest.length + i] = Math.round((1 - ranks.get(far)! / sorted.length) * 255);
    }
  }
  return texels;
}

/** The pattern under a pixel: its height, and how stretched the pixel is on the surface. */
const Dots = d.struct({ height: d.f32, stretch: d.f32 });

/**
 * How much paper shows through `dots`, 0 or 1 but for a pixel of antialiasing, for a surface of
 * `brightness`. `dark` draws dots of paper on ink instead of ink on paper.
 */
export const paperOf = (
  dots: d.Infer<typeof Dots>,
  brightness: number,
  spacing: number,
  dark: boolean,
) => {
  'use gpu';
  const paper = std.saturate(brightness);
  /** The share the dots cover. */
  const cover = std.select(1 - paper, paper, dark);
  // How fast `height` changes over a pixel at the edge of a dot of this size
  const slope =
    (2 * std.sqrt(Math.PI * std.clamp(cover, 0.03, 0.8)) * std.pow(dots.stretch, 0.65)) / spacing;
  const crisp = std.saturate((dots.height - (1 - cover)) / slope + 0.5);
  // The smallest dots fade in, so a gradient has no edge where they start
  const some = crisp * std.saturate((cover - 0.008) / 0.03);
  const drawn = std.select(some, d.f32(1), cover > 0.988);
  return std.select(1 - drawn, drawn, dark);
};

/**
 * Surface-stable fractal dither, after Rune Skovbo Johansen's Dither3D. Dots live in a surface's
 * own coordinates, so they turn and slide with it. Their tile doubles or halves as the surface
 * recedes or nears, and between two sizes dots join one at a time, so they stay `spacing` apart
 * on the screen.
 */
export function createDither(root: TgpuRoot) {
  const texture = root
    .createTexture({ size: [TEXELS, TEXELS, DOTS], format: 'r8unorm', dimension: '3d' })
    .$usage('sampled');
  texture.write(bakePattern());
  const pattern = texture.createView(d.texture3d(d.f32));
  const smooth = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'repeat',
    addressModeV: 'repeat',
  });

  /**
   * The dots at `uv`. `dx` and `dy` are its change over a pixel of the final picture, and
   * `spacing` is in those pixels.
   */
  const dotsAt = (uv: d.v2f, dx: d.v2f, dy: d.v2f, spacing: number) => {
    'use gpu';
    // The pixel's footprint on the surface is an ellipse; these are its half-axes
    const sum = std.dot(dx, dx) + std.dot(dy, dy);
    const area = dx.x * dy.y - dx.y * dy.x;
    const spread = std.sqrt(std.max(sum * sum - 4 * area * area, 0));
    const long = std.sqrt(std.max((sum + spread) * 0.5, 1e-12));
    const short = std.sqrt(std.max((sum - spread) * 0.5, 1e-12));
    const stretch = std.min(long / short, 16);

    // Between the two axes, so a grazing surface's dots flatten without merging
    const wanted = std.log2(short * std.pow(stretch, 0.35) * spacing);
    const level = std.floor(wanted);
    const dots = DOTS * std.exp2(-2 * (wanted - level));
    const tile = std.exp2(level + 2);
    const height = std.textureSampleLevel(
      pattern.$,
      smooth.$,
      d.vec3f(uv / tile, (dots - 0.5) / DOTS),
      0,
    ).x;
    return Dots({ height, stretch });
  };

  return { dotsAt };
}

export type Dither = ReturnType<typeof createDither>;
