// Wave function collapse over the 18 road states in a single u32 bitmask per cell. Each pass
// narrows every cell from its 4 neighbours' road bits, then local entropy minima collapse.
// Contradictions clear a patch around them and retry

import { pipelines, readback } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { CELLS, STEPS, type Grid } from './grid.ts';
import { STEEP, WET, type Ground } from './land.ts';
import { CHOICE, CHOSEN, PINNED, RENEW, ROADS, WILD, type Plan } from './plan.ts';
import {
  ALL_DRY,
  DRY_COUNT,
  HAS_ROAD,
  narrowEdge,
  riverMask,
  ROADS_OF,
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

export const DECIDED = 1e9;
export const UNKNOWN = 2e9;

const BRIDGE = d.vec3f(TILES['grass-river-bridge'].weight, TILES['grass-river-bridge'].town, 0);

const TRAITS = tgpu.const(
  d.arrayOf(d.vec3f, DRY_COUNT),
  VARIANTS.slice(0, DRY_COUNT).map(({ tile }) => {
    const { weight, town = 0, steep = 0 }: Traits = TILES[tile];
    return d.vec3f(weight, town, steep);
  }),
);

const traitOf = (v: number, rivers: number) => {
  'use gpu';
  return std.select(TRAITS.$[v], std.select(BRIDGE, d.vec3f(0), v === 0), rivers !== 0);
};

export type Collapse = ReturnType<typeof createCollapse>;

export function createCollapse(root: TgpuRoot, grid: Grid, ground: Ground, plan: Plan) {
  const cellsBuffer = root.createBuffer(d.arrayOf(Cell, CELLS)).$usage('storage').$name('wave');
  const narrowedBuffer = root
    .createBuffer(d.arrayOf(Cell, CELLS))
    .$usage('storage')
    .$name('wave narrowed');
  const seed = root.createUniform(d.f32);
  const counts = readback.counters(root, ['open'], { per: 'frame', hz: 1000 });

  const { inside, indexOf, cellAt, kernel } = grid;
  const { sites } = ground;
  const planned = plan.as('mutable');
  const cells = cellsBuffer.as('readonly');
  const narrowed = narrowedBuffer.as('mutable');
  const settled = narrowedBuffer.as('readonly');
  const decided = cellsBuffer.as('mutable');

  const everyAt = (at: d.v2i) => {
    'use gpu';
    let opt = d.u32(ALL_DRY);
    for (let s = d.u32(0); s < SIDES; s++) {
      if (!inside(at + STEPS.$[s])) opt = opt & ~HAS_ROAD.$[s];
    }
    return opt;
  };

  const climateOf = (i: number, asked: number, trouble: number) => {
    'use gpu';
    const s = sites.$[i];
    const raw = d.vec3f(1, std.mix(-4.5, 0.6, s.town) + s.centre * 0.45, std.saturate(s.steep * 2));
    const wish = std.select(raw, d.vec3f(0.45, 0.25, raw.z * 0.45), (asked & WILD) !== 0);
    return wish / (1 + d.f32(trouble));
  };

  const narrow = kernel('narrow', (i) => {
    'use gpu';
    const at = cellAt(i);
    const cell = Cell(cells.$[i]);
    let opt = d.u32(cell.options);
    for (let s = d.u32(0); s < SIDES; s++) {
      const p = at + STEPS.$[s];
      if (inside(p)) opt = narrowEdge(opt, cells.$[indexOf(p)].options, s);
    }
    cell.passes++;
    cell.still++;
    const changed = opt !== cell.options;
    if (changed || cell.entropy === UNKNOWN) {
      let entropy = d.f32(DECIDED);
      if (std.countOneBits(opt) > 1) {
        const climate = climateOf(i, planned.$[i], cell.trouble);
        const rivers = sites.$[i].rivers;
        let total = d.f32(0);
        let spread = d.f32(0);
        let left = d.u32(opt);
        while (left !== 0) {
          const v = std.firstTrailingBit(left);
          left = left & (left - 1);
          const log = std.dot(traitOf(v, rivers), climate);
          const w = std.exp(log);
          total += w;
          spread += w * log;
        }
        randf.seed4(d.vec4f(d.vec2f(at), seed.$, d.f32(cell.passes)));
        const order = perlin2d.sample(d.vec2f(at) * 0.08 + seed.$ * 3.31 + 40.7);
        entropy = std.log(total) - spread / total + randf.sample() * 0.4 + order * 2.2;
      }
      cell.options = opt;
      cell.entropy = entropy;
      if (changed) cell.still = 0;
    }
    narrowed.$[i] = Cell(cell);
  });

  const decide = kernel('decide', (i) => {
    'use gpu';
    const at = cellAt(i);
    const cell = Cell(settled.$[i]);
    const asked = d.u32(planned.$[i]);
    const askRenew = (asked & RENEW) !== 0;
    const renewed = cell.passes === 1 || askRenew;
    planned.$[i] = asked & ~d.u32(RENEW);

    let clearing = d.u32(0);
    const open = cell.options !== 0;
    let calm = true;
    let least = true;
    for (let y = d.i32(-1); y <= 1; y++) {
      for (let x = d.i32(-1); x <= 1; x++) {
        const p = at + d.vec2i(x, y);
        if (!inside(p)) continue;
        const j = indexOf(p);
        const o = settled.$[j];
        if (o.still === 0 || o.options === 0) calm = false;
        clearing = std.max(clearing, o.clearing);
        if (j !== i && (o.entropy < cell.entropy || (o.entropy === cell.entropy && j < i)))
          least = false;
      }
    }
    if (clearing > 0) clearing--;

    randf.seed4(d.vec4f(d.vec2f(at), seed.$ + 0.5, d.f32(cell.passes)));
    const bad = !open && !renewed;
    if (bad) {
      clearing = std.max(clearing, d.u32(std.min(1 + std.pow(randf.sampleExclusive(), -0.35), 24)));
    }
    if (askRenew) clearing = std.max(clearing, 2);
    if (cell.entropy !== DECIDED || bad) counts.add.open(1);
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
      const climate = climateOf(i, asked, cell.trouble);
      const rivers = sites.$[i].rivers;
      let best = d.f32(-1e9);
      let drawn = d.u32(0);
      let left = d.u32(cell.options);
      while (left !== 0) {
        const v = std.firstTrailingBit(left);
        left = left & (left - 1);
        const key =
          std.dot(traitOf(v, rivers), climate) - std.log(-std.log(randf.sampleExclusive()));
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

  return {
    cells,
    buffer: cellsBuffer,
    seed,
    counts,
    everyAt,
    heldBy: (i: number) => {
      'use gpu';
      const opt = cells.$[i].options;
      return variantOf(
        std.select(d.u32(0), std.firstTrailingBit(opt), opt !== 0),
        sites.$[i].rivers,
      );
    },
    initAsync: () => pipelines.compile([narrow, decide]),
    step(pass: TgpuComputePass, passes: number) {
      for (let i = 0; i < passes; i++) {
        narrow.run(pass);
        decide.run(pass);
      }
    },
    reset: () => cellsBuffer.clear(),
    destroy() {
      for (const made of [cellsBuffer, narrowedBuffer, counts]) made.destroy();
    },
  };
}
