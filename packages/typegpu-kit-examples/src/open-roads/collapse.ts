// Wave function collapse over the 18 road states in a single u32 bitmask per cell. Each pass
// narrows every cell from its 4 neighbours' road bits, then local entropy minima collapse.
// Contradictions clear a patch around them and retry

import { counters, pipelines } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { CELLS, STEPS, type Grid } from './grid.ts';
import { STEEP, WET, type Ground } from './land.ts';
import { CHOICE, CHOSEN, PINNED, RENEW, ROADS, WILD, type Plan } from './plan.ts';
import {
  ALL_DRY,
  DRY_COUNT,
  MAY_RIVER,
  RIVER_COUNT,
  riverMask,
  SIDES,
  stateOf,
  variantOf,
  VARIANTS,
} from './rules.ts';
import { TILES, type Traits } from './tiles.ts';

export const Cell = d.struct({
  options: d.u32,
  entropy: d.f32,
  still: d.u32,
  passes: d.u32,
  trouble: d.u32,
  clearing: d.u32,
});

const Wave = tgpu.bindGroupLayout({
  before: { storage: d.arrayOf(Cell) },
  after: { storage: d.arrayOf(Cell), access: 'mutable' },
});

export const DECIDED = 1e9;
export const UNKNOWN = 2e9;

const DRY = VARIANTS.slice(0, DRY_COUNT);
const maskOf = (fn: (v: (typeof DRY)[number]) => boolean) =>
  DRY.reduce((m, v, i) => (fn(v) ? m | (1 << i) : m), 0);

/** For each side, the bitmask of road states (0..17) that have a road on that side. */
const HAS_ROAD = tgpu.const(
  d.arrayOf(d.u32, SIDES),
  Array.from({ length: SIDES }, (_, s) => maskOf(({ roads }) => ((roads >>> s) & 1) !== 0)),
);
/** For each 4-bit road mask (0..15), the bitmask of matching road states (0..17). */
const ROADS_OF = tgpu.const(
  d.arrayOf(d.u32, 16),
  Array.from({ length: 16 }, (_, mask) => maskOf(({ roads }) => roads === mask)),
);
const TRAITS = tgpu.const(
  d.arrayOf(d.vec3f, DRY_COUNT),
  DRY.map(({ tile }) => {
    const { weight, town = 0, steep = 0 }: Traits = TILES[tile];
    return d.vec3f(weight, town, steep);
  }),
);

export type Collapse = ReturnType<typeof createCollapse>;

export function createCollapse(root: TgpuRoot, grid: Grid, ground: Ground, plan: Plan) {
  const cellsOf = (name: string) =>
    root.createBuffer(d.arrayOf(Cell, CELLS)).$usage('storage').$name(name);
  const cellsBuffer = cellsOf('wave cells');
  const narrowedBuffer = cellsOf('wave cells narrowed');
  const seed = root.createUniform(d.f32);
  const counts = counters.create(root, ['open'], { per: 'frame', hz: 1000 });

  const { inside, indexOf, cellAt, kernel } = grid;
  const { sites } = ground;
  const planned = plan.as('mutable');
  const cells = cellsBuffer.as('readonly');

  /** All road states that do not send a road off the edge of the map. */
  const everyAt = (at: d.v2i) => {
    'use gpu';
    let opt = d.u32(ALL_DRY);
    const edge = d.i32(grid.now.$.size) - 1;
    if (at.y === 0) opt = opt & ~HAS_ROAD.$[0];
    if (at.x === edge) opt = opt & ~HAS_ROAD.$[1];
    if (at.y === edge) opt = opt & ~HAS_ROAD.$[2];
    if (at.x === 0) opt = opt & ~HAS_ROAD.$[3];
    return opt;
  };

  const narrow = kernel('narrow', (i) => {
    'use gpu';
    const at = cellAt(i);
    const cell = Cell(Wave.$.before[i]);
    let opt = d.u32(cell.options);
    for (let s = d.u32(0); s < SIDES; s++) {
      const p = at + STEPS.$[s];
      if (!inside(p)) continue;
      const nb = Wave.$.before[indexOf(p)].options;
      const opp = HAS_ROAD.$[s ^ 2];
      if ((nb & opp) === 0) opt = opt & ~HAS_ROAD.$[s];
      if ((nb & (ALL_DRY ^ opp)) === 0) opt = opt & (HAS_ROAD.$[s] | MAY_RIVER);
    }
    cell.passes++;
    cell.still++;
    const changed = opt !== cell.options;
    if (changed || cell.entropy === UNKNOWN) {
      const n =
        std.countOneBits(opt & ALL_DRY) +
        std.select(d.u32(0), RIVER_COUNT, (opt & MAY_RIVER) !== 0);
      let entropy = d.f32(DECIDED);
      if (n > 1) {
        randf.seed4(d.vec4f(d.vec2f(at), seed.$, d.f32(cell.passes)));
        const order = perlin2d.sample(d.vec2f(at) * 0.08 + seed.$ * 3.31 + 40.7);
        entropy = std.log(d.f32(n)) + randf.sample() * 0.4 + order * 2.2;
      }
      cell.options = opt;
      cell.entropy = entropy;
      if (changed) cell.still = 0;
    }
    Wave.$.after[i] = Cell(cell);
  });

  const settled = narrowedBuffer.as('readonly');
  const decided = cellsBuffer.as('mutable');
  const decide = kernel('decide', (i) => {
    'use gpu';
    const at = cellAt(i);
    const cell = Cell(settled.$[i]);
    const asked = d.u32(planned.$[i]);
    const askRenew = (asked & RENEW) !== 0;
    const renewed = cell.passes === 1 || askRenew;
    planned.$[i] = asked & ~d.u32(RENEW);

    let clearing = cell.clearing;
    const open = (cell.options & ALL_DRY) !== 0;
    let calm = cell.still > 0 && open;
    let least = true;
    for (let s = d.u32(0); s < SIDES; s++) {
      const p = at + STEPS.$[s];
      if (!inside(p)) continue;
      const j = indexOf(p);
      const o = settled.$[j];
      if (o.still === 0 || (o.options & ALL_DRY) === 0) calm = false;
      clearing = std.max(clearing, o.clearing);
      if (o.entropy < cell.entropy || (o.entropy === cell.entropy && j < i)) least = false;
    }
    if (clearing > 0) clearing--;

    randf.seed4(d.vec4f(d.vec2f(at), seed.$ + 0.5, d.f32(cell.passes)));
    const bad = !open && !renewed;
    if (bad) {
      const tail = std.min(0.25 + d.f32(cell.trouble) * 0.01, 0.5);
      clearing = std.max(clearing, d.u32(std.min(1 + std.pow(randf.sampleExclusive(), -tail), 24)));
    }
    if (askRenew) clearing = std.max(clearing, 2);
    if (cell.entropy !== DECIDED || bad) counts.add.open(1);
    // Count only contradiction ripples (askRenew starts at 2 -> neighbour sees 1), not clean edits
    if (bad || (clearing > 1 && clearing > cell.clearing && !askRenew)) cell.trouble++;
    if (renewed) cell.trouble = 0;
    cell.clearing = clearing;

    if (renewed || bad || clearing > 0) {
      const site = sites.$[i];
      const choice = (asked & d.u32(CHOSEN)) >>> CHOICE;
      const keeps = choice !== 0 && cell.trouble < 24;
      if (choice !== 0 && !keeps) planned.$[i] = planned.$[i] & ~d.u32(CHOSEN);
      const roads = ROADS_OF.$[asked & ROADS];
      let opt = everyAt(at) & riverMask(site.rivers);
      if ((asked & PINNED) !== 0 && (keeps || cell.trouble < 4)) opt = opt & roads;
      else if ((site.kind & d.u32(WET | STEEP)) !== 0) opt = opt & 1;
      if (keeps) {
        const st = stateOf(choice - 1);
        if (((roads >>> st) & 1) !== 0) opt = d.u32(1) << st;
      }
      cell.options = opt;
      cell.entropy = UNKNOWN;
      cell.still = 0;
    } else if (calm && least && cell.entropy < DECIDED) {
      const s = sites.$[i];
      const raw = d.vec3f(
        1,
        std.mix(-4.5, 0.72, s.town) + s.centre * 0.45,
        std.saturate(s.steep * 2),
      );
      const wish = std.select(raw, d.vec3f(0.45, 0.25, raw.z * 0.45), (asked & WILD) !== 0);
      const climate = wish / (1 + d.f32(cell.trouble));
      let best = d.f32(-1e9);
      let drawn = d.u32(0);
      for (let v = d.u32(0); v < DRY_COUNT; v++) {
        if (((cell.options >>> v) & 1) === 0) continue;
        const key = std.dot(TRAITS.$[v], climate) - std.log(-std.log(randf.sampleExclusive()));
        if (key > best) {
          best = key;
          drawn = v;
        }
      }
      cell.options = d.u32(1) << drawn;
      cell.entropy = DECIDED;
      cell.still = 0;
    }
    decided.$[i] = Cell(cell);
  });

  const own = root.createBindGroup(Wave, { before: cellsBuffer, after: narrowedBuffer });

  return {
    cells,
    buffer: cellsBuffer,
    seed,
    counts,
    everyAt,
    heldBy: (i: number) => {
      'use gpu';
      const dry = cells.$[i].options & ALL_DRY;
      const st = std.select(d.u32(0), std.firstTrailingBit(dry), dry !== 0);
      return variantOf(st, sites.$[i].rivers);
    },

    initAsync: () => pipelines.compile([narrow, decide]),

    step(pass: TgpuComputePass, passes: number) {
      pass.setBindGroup(Wave, own);
      for (let i = 0; i < passes; i++) {
        narrow.run(pass);
        decide.run(pass);
      }
    },

    another(name: string) {
      const before = cellsOf(name);
      const after = cellsOf(`${name} narrowed`);
      const group = root.createBindGroup(Wave, { before, after });
      root.unwrap(group);
      return {
        cells: before,
        narrowed: after,
        narrow(pass: TgpuComputePass) {
          pass.setBindGroup(Wave, group);
          narrow.run(pass);
        },
        destroy() {
          for (const made of [before, after]) made.destroy();
        },
      };
    },

    reset: () => cellsBuffer.clear(),

    destroy() {
      for (const made of [cellsBuffer, narrowedBuffer, counts]) made.destroy();
    },
  };
}
