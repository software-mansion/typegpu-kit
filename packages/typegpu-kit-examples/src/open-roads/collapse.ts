// The wave function collapse, solved for every cell at once, out of sight. Each pass narrows every
// cell to what its neighbours leave open, then local entropy minima pick a variant. Contradictions
// clear a patch around them and retry

import { counters, pipelines } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { CELLS, STEPS, type Grid } from './grid.ts';
import { STEEP, WET, type Ground } from './land.ts';
import { both, countIn, has, only, optionOf, Options } from './options.ts';
import { CHOICE, CHOSEN, PINNED, RENEW, ROADS, WILD, type Plan } from './plan.ts';
import { SIDES, VARIANTS, type Variant } from './rules.ts';
import { TILES, type Traits } from './tiles.ts';

const SOCKETS = 3;
const socketOn = ({ roads, rivers }: Variant, side: number) =>
  ((roads >>> side) & 1) + 2 * ((rivers >>> side) & 1);

export const Cell = d.struct({
  options: Options,
  open: d.u32,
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

const Tables = d.struct({
  having: d.arrayOf(Options, SIDES * SOCKETS),
  fits: d.arrayOf(Options, SIDES * 8),
  traits: d.arrayOf(d.vec3f, VARIANTS.length),
  every: Options,
  plain: Options,
  closed: d.arrayOf(Options, SIDES),
  roads: d.arrayOf(Options, 16),
  rivers: d.arrayOf(Options, 16),
});

const setOf = (holds: (variant: Variant) => boolean) => {
  const words: [number, number] = [0, 0];
  VARIANTS.forEach((variant, i) => {
    if (holds(variant)) words[i >>> 5] |= 1 << (i & 31);
  });
  return d.vec2u(...words);
};
const byMask = (key: 'roads' | 'rivers') =>
  Array.from({ length: 16 }, (_, mask) => setOf((variant) => variant[key] === mask));
const having = Array.from({ length: SIDES * SOCKETS }, (_, i) =>
  setOf((variant) => socketOn(variant, Math.floor(i / SOCKETS)) === i % SOCKETS),
);
const TABLES: d.InferInput<typeof Tables> = {
  having,
  fits: Array.from({ length: SIDES * 8 }, (_, i) => {
    const side = i >>> 3;
    const mask = i & 7;
    let x = 0;
    let y = 0;
    for (let s = 0; s < SOCKETS; s++) {
      if ((mask >>> s) & 1) {
        x |= having[side * SOCKETS + s].x;
        y |= having[side * SOCKETS + s].y;
      }
    }
    return d.vec2u(x, y);
  }),
  traits: VARIANTS.map(({ tile }) => {
    const { weight, town = 0, steep = 0 }: Traits = TILES[tile];
    return d.vec3f(weight, town, steep);
  }),
  every: setOf(() => true),
  plain: setOf(({ roads }) => roads === 0),
  closed: Array.from({ length: SIDES }, (_, side) =>
    setOf(({ roads }) => (roads & (1 << side)) === 0),
  ),
  roads: byMask('roads'),
  rivers: byMask('rivers'),
};

export type Collapse = ReturnType<typeof createCollapse>;

export function createCollapse(root: TgpuRoot, grid: Grid, ground: Ground, plan: Plan) {
  const cellsOf = (name: string) =>
    root.createBuffer(d.arrayOf(Cell, CELLS)).$usage('storage').$name(name);
  const cellsBuffer = cellsOf('wave cells');
  const narrowedBuffer = cellsOf('wave cells narrowed');
  const tables = root.createReadonly(Tables, TABLES);
  root.unwrap(tables.buffer);
  const seed = root.createUniform(d.f32);
  const counts = counters.create(root, ['open'], { per: 'frame', hz: 1000 });

  const { inside, indexOf, cellAt, kernel } = grid;
  const { sites } = ground;
  const planned = plan.as('mutable');
  const cells = cellsBuffer.as('readonly');

  const holding = (cell: d.Infer<typeof Cell>, options: d.v2u, entropy: number) => {
    'use gpu';
    let open = d.u32(0);
    for (let at = d.u32(0); at < SIDES * SOCKETS; at++) {
      const m = both(options, tables.$.having[at]);
      if ((m.x | m.y) !== 0) open = open | (d.u32(1) << at);
    }
    const next = Cell(cell);
    next.options = d.vec2u(options);
    next.open = open;
    next.entropy = d.f32(entropy);
    return next;
  };

  const everyAt = (at: d.v2i) => {
    'use gpu';
    let options = d.vec2u(tables.$.every);
    for (const s of tgpu.unroll(std.range(4))) {
      if (!inside(at + STEPS.$[s])) options = both(options, tables.$.closed[s]);
    }
    return options;
  };

  const narrow = kernel('narrow', (i) => {
    'use gpu';
    const at = cellAt(i);
    let cell = Cell(Wave.$.before[i]);
    let options = d.vec2u(cell.options);
    for (const s of tgpu.unroll(std.range(4))) {
      const p = at + STEPS.$[s];
      if (inside(p)) {
        const mask = (Wave.$.before[indexOf(p)].open >>> d.u32((s ^ 2) * SOCKETS)) & 7;
        options = both(options, tables.$.fits[d.u32(s * 8) + mask]);
      }
    }
    cell.passes++;
    cell.still++;
    const changed = !std.allEq(options, cell.options);
    if (changed || cell.entropy === UNKNOWN) {
      const n = countIn(options);
      let entropy = d.f32(DECIDED);
      if (n > 1) {
        randf.seed4(d.vec4f(d.vec2f(at), seed.$, d.f32(cell.passes)));
        const order = perlin2d.sample(d.vec2f(at) * 0.08 + seed.$ * 3.31 + 40.7);
        entropy = std.log(d.f32(n)) + randf.sample() * 0.4 + order * 2.2;
      }
      cell = holding(cell, options, entropy);
      if (changed) cell.still = 0;
    }
    Wave.$.after[i] = Cell(cell);
  });

  const settled = narrowedBuffer.as('readonly');
  const decided = cellsBuffer.as('mutable');
  const decide = kernel('decide', (i) => {
    'use gpu';
    const at = cellAt(i);
    let cell = Cell(settled.$[i]);
    const asked = d.u32(planned.$[i]);
    const askRenew = (asked & RENEW) !== 0;
    const renewed = cell.passes === 1 || askRenew;
    planned.$[i] = asked & ~d.u32(RENEW);

    let clearing = cell.clearing;
    let calm = cell.still > 0 && cell.open !== 0;
    let least = true;
    for (const s of tgpu.unroll(std.range(4))) {
      const p = at + STEPS.$[s];
      if (inside(p)) {
        const j = indexOf(p);
        const o = settled.$[j];
        if (o.still === 0 || o.open === 0) calm = false;
        clearing = std.max(clearing, o.clearing);
        if (o.entropy < cell.entropy || (o.entropy === cell.entropy && j < i)) least = false;
      }
    }
    if (clearing > 0) clearing--;

    randf.seed4(d.vec4f(d.vec2f(at), seed.$ + 0.5, d.f32(cell.passes)));
    const bad = cell.open === 0 && !renewed;
    if (bad) {
      const tail = std.min(0.25 + d.f32(cell.trouble) * 0.01, 0.5);
      clearing = std.max(clearing, d.u32(std.min(1 + std.pow(randf.sampleExclusive(), -tail), 24)));
    }
    if (askRenew) clearing = std.max(clearing, 2);
    if (cell.entropy !== DECIDED || bad) counts.add.open(1);
    if ((bad || clearing > 0) && clearing > cell.clearing && !askRenew) cell.trouble++;
    if (renewed) cell.trouble = 0;
    cell.clearing = clearing;

    if (renewed || bad || clearing > 0) {
      const site = sites.$[i];
      const choice = (asked & d.u32(CHOSEN)) >>> CHOICE;
      const keeps = choice !== 0 && cell.trouble < 24;
      if (choice !== 0 && !keeps) planned.$[i] = planned.$[i] & ~d.u32(CHOSEN);
      const roads = d.vec2u(tables.$.roads[asked & ROADS]);
      let options = everyAt(at);
      if (cell.trouble < 40) options = both(options, tables.$.rivers[site.rivers]);
      if ((asked & PINNED) !== 0 && (keeps || cell.trouble < 4)) options = both(options, roads);
      else if ((site.kind & d.u32(WET | STEEP)) !== 0) options = both(options, tables.$.plain);
      if (keeps && has(roads, choice - 1)) options = only(choice - 1);
      cell = holding(cell, options, UNKNOWN);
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
      for (let v = d.u32(0); v < VARIANTS.length; v++) {
        if (!has(cell.options, v)) continue;
        const key =
          std.dot(tables.$.traits[v], climate) - std.log(-std.log(randf.sampleExclusive()));
        if (key > best) {
          best = key;
          drawn = v;
        }
      }
      cell = holding(cell, only(drawn), DECIDED);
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
    tables,
    everyAt,
    holding,
    heldBy: (i: number) => {
      'use gpu';
      return optionOf(cells.$[i].options, d.u32(0));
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
      for (const made of [cellsBuffer, narrowedBuffer, tables.buffer, counts]) made.destroy();
    },
  };
}
