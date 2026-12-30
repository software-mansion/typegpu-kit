// Surface-stable fractal dithering, after Rune Skovbo Johansen's Dither3D: dots live in a surface's
// own coordinates, so they stick to it, and split in four as it nears, so they keep their size

import type { Scope } from '@typegpu/kit';
import { d, std } from 'typegpu';

/** Dots along each side of a cell, and in it. */
const SIDE = 4;
const DOTS = SIDE * SIDE;
/** Texels along each side of a cell. */
const TEXELS = 96;
/** Coverage at which dots stand exactly the chosen spacing apart. */
const MIDDLE = 0.5;
/** The faintest coverage that still spreads its dots farther apart, rather than shrinking them. */
const FAINTEST = 0.03;
/** How far the spacing leans from the stretched direction to the squeezed one, on slanted faces. */
const LEAN = 0.3;

const Look = d.struct({
  /** Pixels between dots at half coverage. */
  spacing: d.f32,
  /** 0 keeps every dot's size and adds dots with coverage, 1 keeps their number and grows them. */
  growth: d.f32,
  /** 1 sticks dots to surfaces, 0 to the screen. */
  glued: d.f32,
});

/** The order in which a cell's dots appear, so the first four alone form the same grid, doubled. */
function order(): [number, number][] {
  const quarters: [number, number][] = [
    [0, 0],
    [1, 1],
    [1, 0],
    [0, 1],
  ];
  return quarters.flatMap(([fineX, fineY]) =>
    quarters.map(([x, y]): [number, number] => [(x + fineX / 2) / 2, (y + fineY / 2) / 2]),
  );
}

/** How far apart two places in a cell are along one side, across its edges when that is nearer. */
const gap = (a: number, b: number) => {
  const apart = Math.abs(a - b);
  return Math.min(apart, 1 - apart);
};

/**
 * Bakes a layer per number of dots. A texel holds the share of its cell that lies farther from a
 * dot than itself, so cutting a layer at `1 - coverage` inks exactly that coverage.
 */
function bake() {
  const texels = new Uint8Array(TEXELS * TEXELS * DOTS);
  const dots = order();
  const nearest = new Float32Array(TEXELS * TEXELS).fill(Infinity);
  const ranked = new Uint32Array(TEXELS * TEXELS);
  dots.forEach(([x, y], layer) => {
    for (let i = 0; i < nearest.length; i++) {
      const dx = gap(((i % TEXELS) + 0.5) / TEXELS, x);
      const dy = gap((Math.floor(i / TEXELS) + 0.5) / TEXELS, y);
      nearest[i] = Math.min(nearest[i]!, dx * dx + dy * dy);
      ranked[i] = i;
    }
    ranked.sort((a, b) => nearest[a]! - nearest[b]!);
    const first = layer * nearest.length;
    ranked.forEach((texel, rank) => {
      texels[first + texel] = Math.round(255 * (1 - rank / (ranked.length - 1)));
    });
  });
  return texels;
}

export type Dither = ReturnType<typeof createDither>;

/** The dots, and the `look` that sizes them. */
export function createDither(root: Scope) {
  const look = root.createUniform(Look);
  const pattern = root
    .createTexture({ size: [TEXELS, TEXELS, DOTS], format: 'r8unorm', dimension: '3d' })
    .$usage('sampled');
  pattern.write(bake());
  const cells = pattern.createView(d.texture3d(d.f32));
  const wrap = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'repeat',
    addressModeV: 'repeat',
    addressModeW: 'clamp-to-edge',
  });

  /**
   * Returns how much of a pixel dots cover, 0 or 1 but for their smooth edges, where they cover
   * `wanted` of the surface around it. `uv` holds world units along the surface, `across` and
   * `down` its change a pixel, and `pixel` the place on screen.
   */
  const dots = (wanted: number, uv: d.v2f, across: d.v2f, down: d.v2f, pixel: d.v2f) => {
    'use gpu';
    // Holes between crowded dots are specks no pixel can hold, so ink closes over them
    const closed = wanted + (1 - wanted) * std.smoothstep(0.6, 0.86, wanted);
    if (closed <= 0.004) {
      return d.f32(0);
    }
    if (closed >= 0.996) {
      return d.f32(1);
    }
    const stuck = look.$.glued > 0.5;
    const at = std.select(pixel, uv, stuck);
    const dx = std.select(d.vec2f(1, 0), across, stuck);
    const dy = std.select(d.vec2f(0, 1), down, stuck);

    // The singular values of the uv's Jacobian: its change a pixel where the surface squeezes and
    // where it stretches
    const sum = std.dot(dx, dx) + std.dot(dy, dy);
    const area = dx.x * dy.y - dx.y * dy.x;
    const spread = std.sqrt(std.max(0, sum * sum - 4 * area * area));
    const squeezed = std.sqrt((sum + spread) * 0.5) + 1e-7;
    const stretched = std.sqrt(std.max(0, sum - spread) * 0.5) + 1e-7;

    // Seen nearly edge on, dots would run into hairlines, so tones part into blank and solid
    const grazing = std.smoothstep(5, 11, squeezed / stretched);
    const coverage = std.mix(closed, std.smoothstep(0.3, 0.7, closed), grazing);

    const share = std.clamp(coverage, FAINTEST, 1);
    const apart = look.$.spacing * std.pow(MIDDLE / share, 0.5 - 0.5 * look.$.growth);
    const spacing = apart * stretched * std.pow(squeezed / stretched, LEAN);
    // A cell's side doubles with distance, and holds 4 to 16 dots in between
    const side = std.exp2(std.floor(std.log2(SIDE * spacing)));
    const count = std.clamp((side * side) / (spacing * spacing), 1, DOTS);
    const depth = std.textureSampleLevel(
      cells.$,
      wrap.$,
      d.vec3f(at / side, (count - 0.5) / DOTS),
      0,
    ).x;

    // How much the pattern's rank changes over one pixel at a dot's edge
    const edge = 2 * std.sqrt(Math.PI * share * count) * (std.sqrt(squeezed * stretched) / side);
    const middle = std.mix(0.5, coverage, std.saturate(edge - 0.4));
    return std.saturate((depth - (1 - coverage)) / std.max(edge, 0.004) + middle);
  };

  return { look, dots };
}
