// The water as the eye takes it: levels without the grid's own ripples, edges that surface tension
// rounds, and the textures that rays and letters read

import {
  d,
  std,
  type TgpuCommandEncoder,
  type TgpuComputePass,
  type TgpuMutable,
  type TgpuRoot,
} from 'typegpu';
import { CELLS, GRID, kernel, type SheetState } from './sheet.ts';

/** Depth under which a cell counts as dry, in units. */
export const FILM = 0.0006;
/** Share of a spot's surroundings that is wet where water ends. */
const EDGE = 0.36;

type Heights = TgpuMutable<d.WgslArray<d.F32>>;
type Pairs = TgpuMutable<d.WgslArray<d.Vec2f>>;

/** The four fluxes of a cell: out to the right and down, and in from the left and above. */
export const fluxesOf = (sheet: SheetState, from: Pairs) => (cell: d.v2i) => {
  'use gpu';
  const i = sheet.index(cell);
  const own = from.$[i]!;
  const left = std.select(d.f32(0), from.$[std.max(i - 1, 0)]!.x, cell.x > 0);
  const above = std.select(
    d.f32(0),
    from.$[std.max(i - sheet.uniform.$.cells.x, 0)]!.y,
    cell.y > 0,
  );
  return d.vec4f(own, left, above);
};

export function createSurface(
  root: TgpuRoot,
  state: {
    sheet: SheetState;
    bed: Heights;
    depth: Heights;
    flux: Pairs;
    mark: Pairs;
    ridge: Heights;
  },
) {
  const { sheet, bed, depth, flux, mark, ridge } = state;
  const { outside, middleOf, leanAt, run } = sheet;
  const cells = () => root.createMutable(d.arrayOf(d.f32, CELLS));
  /** How far the surface sags under its level near an edge it clings to. */
  const sag = [cells(), cells()] as const;

  const texture = () =>
    root.createTexture({ size: [GRID, GRID], format: 'rgba16float' }).$usage('storage', 'sampled');
  /** Surface height, its slope along x and y, and the depth. */
  const skin = texture();
  /** Velocity. */
  const flow = texture();
  /** How wet the page is, the line water left, and the finger's ridge. */
  const marks = texture();
  const skinView = skin.createView(d.texture2d(d.f32));
  const flowView = flow.createView(d.texture2d(d.f32));
  const marksView = marks.createView(d.texture2d(d.f32));

  const sheetU = sheet.uniform;
  const at = sheet.index;
  const settled = fluxesOf(sheet, flux);

  /** Whether a cell was wet when the last frame ended. */
  const wasWet = (cell: d.v2i) => {
    'use gpu';
    const near = std.clamp(cell, d.vec2i(0), sheetU.$.cells - 1);
    return std.step(FILM, std.textureLoad(skinView.$, near, 0).w);
  };

  /**
   * The rounded edge that surface tension gives water: a screened Poisson solve for how far it
   * sags, held at dry edges, a few steps a frame.
   */
  const sagging = (from: 0 | 1) =>
    kernel(({ gid }) => {
      'use gpu';
      if (outside(gid)) return;
      const cell = d.vec2i(gid.xy);
      const i = at(cell);
      const deep = depth.$[i];
      if (deep <= FILM) {
        sag[(1 - from) as 0 | 1].$[i] = 0;
        return;
      }
      const level = bed.$[i] + deep;
      const own = sag[from].$[i];
      const top = sheetU.$.cells - 1;
      const reach = 1.6 + std.min(deep, 0.05) * 190;
      const stiff = 1 / (reach * reach);
      let sum = d.f32(0);
      for (let k = 0; k < 4; k++) {
        const way = std.select(d.vec2i(0, k * 2 - 5), d.vec2i(k * 2 - 1, 0), k < 2);
        const j = at(std.clamp(cell + way, d.vec2i(0), top));
        if (depth.$[j]! > FILM) {
          sum += sag[from].$[j]!;
        } else if (bed.$[j]! < level) {
          sum += level - bed.$[j]!;
        } else {
          // Water climbs a little up a wall
          sum += own - 0.0006;
        }
      }
      sag[(1 - from) as 0 | 1].$[i] = std.clamp(sum / (4 + stiff * 4), -0.002, deep * 0.98);
    });

  const surface = root.createMutable(d.arrayOf(d.f32, CELLS));

  /** Surface height without the lean, reaching under the ground next to the water. */
  const level = kernel(({ gid }) => {
    'use gpu';
    if (outside(gid)) return;
    const cell = d.vec2i(gid.xy);
    const i = at(cell);
    const top = sheetU.$.cells - 1;
    const lean = leanAt(middleOf(cell));
    // Over the page's edge the water curls down out of sight
    if (std.any(std.lt(cell, d.vec2i(2))) || std.any(std.gt(cell, top - 2))) {
      surface.$[i] = -0.03;
      return;
    }
    const ground = bed.$[i];
    // What stood on the rim rides on the lid's walls until they go, out of sight
    const wall = lean + 0.06;
    const wet = depth.$[i] > FILM && ground < wall;
    const own = std.select(ground, ground + depth.$[i] - sag[0].$[i], wet);
    // The finest ripples are the grid's own, so near levels are averaged, and an edge follows how
    // much of what lies around it is wet, which hides the cells' corners
    let total = d.f32(0);
    let weight = d.f32(0);
    let cover = d.f32(0);
    let all = d.f32(0);
    let lowest = ground;
    const near = 0.004 + depth.$[i] * 0.4;
    for (let y = -2; y <= 2; y++) {
      for (let x = -2; x <= 2; x++) {
        const j = at(cell + d.vec2i(x, y));
        const counts = std.exp(-d.f32(x * x + y * y) * 0.28);
        all += counts;
        lowest = std.min(lowest, bed.$[j]!);
        if (depth.$[j]! > FILM && bed.$[j]! < wall) {
          cover += counts;
          const other = bed.$[j]! + depth.$[j]! - sag[0].$[j]!;
          if (wet && std.abs(other - own) > near) continue;
          total += other * counts;
          weight += counts;
        } else if (bed.$[j]! > own + 0.001) {
          cover += counts;
        }
      }
    }
    if (weight <= 0) {
      surface.$[i] = std.select(lowest - 0.002 - lean, -0.03, lowest > wall);
      return;
    }
    const mean = total / weight;
    // Against a wall the level goes on into it
    if (!wet && mean < ground) {
      surface.$[i] = mean - lean;
      return;
    }
    const part = cover / all;
    surface.$[i] = std.min(mean, ground + ((part - EDGE) * 0.012) / (1.001 - part)) - lean;
  });

  const skinStore = skin.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const flowStore = flow.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const marksStore = marks.createView(d.textureStorage2d('rgba16float', 'write-only'));

  const show = kernel(({ gid }) => {
    'use gpu';
    if (outside(gid)) return;
    const cell = d.vec2i(gid.xy);
    const i = at(cell);
    const top = sheetU.$.cells - 1;
    const right = at(d.vec2i(std.min(cell.x + 1, top.x), cell.y));
    const left = at(d.vec2i(std.max(cell.x - 1, 0), cell.y));
    const down = at(d.vec2i(cell.x, std.min(cell.y + 1, top.y)));
    const up = at(d.vec2i(cell.x, std.max(cell.y - 1, 0)));
    const across = surface.$[right]! - surface.$[left]!;
    const along = surface.$[down]! - surface.$[up]!;
    let slope = d.vec2f(across, along) / (2 * sheetU.$.cell);
    if (depth.$[i] > FILM) {
      // Thin water is taut, so its slope is taken from further around
      const wide = sheetU.$.cells - 1;
      const east = at(d.vec2i(std.min(cell.x + 3, wide.x), cell.y));
      const west = at(d.vec2i(std.max(cell.x - 3, 0), cell.y));
      const south = at(d.vec2i(cell.x, std.min(cell.y + 3, wide.y)));
      const north = at(d.vec2i(cell.x, std.max(cell.y - 3, 0)));
      const far = d.vec2f(
        surface.$[east]! - surface.$[west]!,
        surface.$[south]! - surface.$[north]!,
      );
      const thin = 1 - std.smoothstep(0.006, 0.02, depth.$[i]);
      slope = std.mix(slope, far / (6 * sheetU.$.cell), thin * 0.8);
    }
    std.textureStore(skinStore.$, cell, d.vec4f(surface.$[i], slope, depth.$[i]));

    const q = settled(cell);
    const speed = ((q.xy + q.zw) * 0.5) / std.max(depth.$[i], 0.0015);
    std.textureStore(flowStore.$, cell, d.vec4f(speed, 0, 0));
    std.textureStore(marksStore.$, cell, d.vec4f(mark.$[i], ridge.$[i], 1));
  });

  const sagsTo1 = root.createComputePipeline({ compute: sagging(0) });
  const sagsTo0 = root.createComputePipeline({ compute: sagging(1) });
  const levelling = root.createComputePipeline({ compute: level });
  const showing = root.createComputePipeline({ compute: show });

  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  return {
    wasWet,
    /** Surface height, its slope along x and y, and the depth, in units. */
    skin: (p: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(skinView.$, smooth.$, sheet.uv(p), 0);
    },
    /** Velocity in units a second. */
    flow: (p: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(flowView.$, smooth.$, sheet.uv(p), 0).xy;
    },
    /** How wet the page is, the line water left, and the finger's ridge in units. */
    marks: (p: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(marksView.$, smooth.$, sheet.uv(p), 0).xyz;
    },
    /** Rounds the surface and writes what the page's rays and the letters read. */
    prepare(pass: TgpuComputePass) {
      for (let i = 0; i < 4; i++) {
        run(pass, sagsTo1);
        run(pass, sagsTo0);
      }
      run(pass, levelling);
      run(pass, showing);
    },
    clear(encoder: TgpuCommandEncoder) {
      for (const buffer of sag) buffer.buffer.clear(encoder);
    },
  };
}
