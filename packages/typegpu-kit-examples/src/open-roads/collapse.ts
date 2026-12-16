// The wave function collapse, solved for every cell at once, out of sight. A cell starts able to
// hold any variant. Each pass narrows it to what its neighbours leave open, then the most certain
// cell of each settled neighbourhood picks one. A cell left with nothing clears a patch around it,
// which solves again. The land says where towns and rivers are: a cell that a river or a planned
// road crosses can only hold what they cross the same way

import { counters, pipelines } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { CELLS, opposite, STEPS, type Grid } from './grid.ts';
import { CHOICE, CHOSEN, PINNED, RENEW, Site, STEEP, WET, WILD, type Ground } from './land.ts';
import {
  both,
  countIn,
  either,
  firstOf,
  has,
  MAX_VARIANTS,
  only,
  Options,
  without,
} from './options.ts';
import { MAX_SOCKETS, SIDES, type Rules, type Variant } from './rules.ts';
import { TILES, type TileName, type Traits } from './tiles.ts';

export const Cell = d.struct({
  /** The variants the cell can still hold. */
  options: Options,
  /** The sockets those leave open, `MAX_SOCKETS` bits a side. None is a cell with no option left. */
  open: d.u32,
  /** How undecided the cell is, or `DECIDED` or `UNKNOWN`. The least in its neighbourhood picks. */
  entropy: d.f32,
  /** Passes since its options last changed. */
  still: d.u32,
  /** Passes it has seen, which make its random numbers new each pass. */
  passes: d.u32,
  /** How often contradictions have cleared it since it last rested. */
  trouble: d.u32,
  /** How many cells farther a contradiction that cleared it still reaches, or 0. */
  clearing: d.u32,
});

/** A wave's cells before a narrowing and after it. */
const Wave = tgpu.bindGroupLayout({
  before: { storage: d.arrayOf(Cell) },
  after: { storage: d.arrayOf(Cell), access: 'mutable' },
});

/** Entropies above any a cell with options left has. */
export const DECIDED = 1e9;
export const UNKNOWN = 2e9;

const Region = d.struct({
  seed: d.f32,
  /** Counts frames, so the counts read back tell which frame they are from. */
  tick: d.u32,
});

const Tables = d.struct({
  /** The variants that fit against each socket, on each side. */
  fitting: d.arrayOf(Options, SIDES * MAX_SOCKETS),
  /** The variants that have each socket, on each side. */
  having: d.arrayOf(Options, SIDES * MAX_SOCKETS),
  /** What each variant's log weight takes from each field of the climate. */
  traits: d.arrayOf(d.vec3f, MAX_VARIANTS),
  every: Options,
  /** The variants without a road, and those without one towards each side. */
  plain: Options,
  closed: d.arrayOf(Options, SIDES),
  /** The variants with a road on exactly the sides of each mask, a bit per side, and a river. */
  roads: d.arrayOf(Options, 16),
  rivers: d.arrayOf(Options, 16),
});

/** The sides of each variant that the same thing crosses as crosses `through`, a bit each. */
function sidesOf(rules: Rules, through: TileName) {
  const of = (tile: string) =>
    new Set(rules.variants.filter((v) => v.tile === tile).flatMap(({ sockets }) => sockets));
  const ground = of('terrain-grass');
  const crossing = new Set([...of(through)].filter((socket) => !ground.has(socket)));
  return rules.variants.map(({ sockets }) =>
    sockets.reduce((mask, socket, side) => mask | (crossing.has(socket) ? 1 << side : 0), 0),
  );
}
export const roadsOf = (rules: Rules) => sidesOf(rules, 'grass-road');
export const riversOf = (rules: Rules) => sidesOf(rules, 'grass-river');

/**
 * How far a contradiction clears, in cells: one, plus a random draw above 0 and up to 1 to the
 * power of minus this. Most clear just their neighbours. A gap whose surroundings leave it no
 * solution needs the rare far one, or it would clear itself forever and never them. Were far ones
 * common everywhere, each would leave more contradictions than it clears, so the power grows from
 * `least` only with a cell's own troubles, by `grows` each.
 */
const TAIL = { least: 0.25, grows: 0.01, most: 0.5 };
const FARTHEST = 24;
/** Passes without a change after which a cell's troubles are forgotten. */
const RESTED = 90;
/** Share of random order in who picks first, which spreads picks over even ground. */
const JITTER = 0.4;

/** Contradictions after which a cell lets its planned road go, and its river. */
const DETOUR = 4;
const DROUGHT = 40;
/** Contradictions after which it lets go of a tile you chose. */
const STUBBORN = 24;
/** What is left of the weights where a heap came down by chance, and how much of a town it is. */
const CHANCE = { weight: 0.45, town: 0.25 };
/**
 * How much less each contradiction makes a cell care for its climate and weights. Ground that the
 * climate asks too much of ends up taking whatever fits.
 */
const YIELDING = 1;
/**
 * The order the ground is decided in, as noise added to the entropy: how strong, and in noise cells
 * per map cell. Broad patches go first and grow into each other, so fewer seams meet and fail.
 */
const ORDER = { strength: 2.2, scale: 0.08 };

function tablesOf(rules: Rules): d.InferInput<typeof Tables> {
  const setOf = (holds: (variant: Variant, i: number) => boolean) => {
    const words: [number, number] = [0, 0];
    rules.variants.forEach((variant, i) => {
      if (holds(variant, i)) words[i >>> 5] |= 1 << (i & 31);
    });
    return d.vec2u(...words);
  };
  const bySocket = (key: 'sockets' | 'accepts') =>
    Array.from({ length: SIDES * MAX_SOCKETS }, (_, i) =>
      setOf((variant) => variant[key][Math.floor(i / MAX_SOCKETS)] === i % MAX_SOCKETS),
    );
  const byMask = (masks: readonly number[]) =>
    Array.from({ length: 16 }, (_, mask) => setOf((_variant, i) => masks[i] === mask));

  const roads = roadsOf(rules);
  return {
    fitting: bySocket('accepts'),
    having: bySocket('sockets'),
    traits: Array.from({ length: MAX_VARIANTS }, (_, i) => {
      const variant = rules.variants[i];
      if (!variant) return d.vec3f();
      const { weight, town = 0, steep = 0 }: Traits = TILES[variant.tile];
      return d.vec3f(weight, town, steep);
    }),
    every: setOf(() => true),
    plain: setOf((_, i) => roads[i] === 0),
    closed: Array.from({ length: SIDES }, (_, side) =>
      setOf((_variant, i) => (roads[i] & (1 << side)) === 0),
    ),
    roads: byMask(roads),
    rivers: byMask(riversOf(rules)),
  };
}

export type Collapse = ReturnType<typeof createCollapse>;

export function createCollapse(root: TgpuRoot, grid: Grid, rules: Rules, ground: Ground) {
  const cellsOf = (name: string) =>
    root.createBuffer(d.arrayOf(Cell, CELLS)).$usage('storage').$name(name);
  const cellsBuffer = cellsOf('wave cells');
  const narrowedBuffer = cellsOf('wave cells narrowed');
  const tables = root.createReadonly(Tables, tablesOf(rules));
  // Made here rather than by the first frame that plans a map
  root.unwrap(tables.buffer);
  const region = root.createUniform(Region);
  // Summed over a frame's passes
  const counts = counters.create(root, ['open', 'tick'], { per: 'frame', hz: 1000 });

  const { inside, indexOf, cellAt, kernel } = grid;
  const { sites } = ground;
  const planned = ground.plan.as('mutable');
  const cells = cellsBuffer.as('readonly');

  /** What a cell's surroundings ask for, less of it the more often it has been cleared. */
  const wishOf = (i: number, trouble: number) => {
    'use gpu';
    const site = Site(sites.$[i]);
    // Streets keep to the towns, and leave the country between them to the links
    const town = std.mix(-4.5, 0.6, site.town) + site.centre * 0.45;
    let wish = d.vec3f(1, town, std.saturate(site.steep * 2));
    if ((planned.$[i] & WILD) !== 0)
      wish = d.vec3f(CHANCE.weight, CHANCE.town, wish.z * CHANCE.weight);
    return wish / (1 + d.f32(trouble) * YIELDING);
  };

  const logWeight = (variant: number, climate: d.v3f) => {
    'use gpu';
    return std.dot(tables.$.traits[variant], climate);
  };

  /** The Shannon entropy of the options left, or `DECIDED` with one. */
  const entropyOf = (options: d.v2u, climate: d.v3f) => {
    'use gpu';
    const count = countIn(options);
    if (count <= 1) return d.f32(DECIDED);
    let left = d.vec2u(options);
    let total = d.f32(0);
    let spread = d.f32(0);
    for (let k = d.u32(0); k < count; k++) {
      const variant = firstOf(left);
      left = without(left, variant);
      const log = logWeight(variant, climate);
      const weight = std.exp(log);
      total += weight;
      spread += weight * log;
    }
    return std.log(total) - spread / total;
  };

  /** One of the options left, drawn by weight. */
  const drawFrom = (options: d.v2u, climate: d.v3f) => {
    'use gpu';
    const count = countIn(options);
    let left = d.vec2u(options);
    let best = d.f32(-1e9);
    let drawn = d.u32(0);
    for (let k = d.u32(0); k < count; k++) {
      const variant = firstOf(left);
      left = without(left, variant);
      // The largest of Gumbel-distributed keys falls on each option as often as its weight says
      const key = logWeight(variant, climate) - std.log(-std.log(randf.sampleExclusive()));
      if (key > best) {
        best = key;
        drawn = variant;
      }
    }
    return drawn;
  };

  /** A cell that has these options left, with an entropy of `UNKNOWN` for the next pass to find. */
  const holding = (cell: d.Infer<typeof Cell>, options: d.v2u, entropy: number) => {
    'use gpu';
    const next = Cell(cell);
    next.options = d.vec2u(options);
    next.entropy = d.f32(entropy);
    next.open = 0;
    for (let side = d.u32(0); side < SIDES; side++) {
      for (let socket = d.u32(0); socket < rules.sockets; socket++) {
        const at = side * MAX_SOCKETS + socket;
        const open = countIn(both(options, tables.$.having[at])) > 0;
        if (open) next.open = next.open | (d.u32(1) << at);
      }
    }
    return next;
  };

  /** Every variant a cell can hold where it stands, before anything around it is known. */
  const everyAt = (at: d.v2i) => {
    'use gpu';
    let options = d.vec2u(tables.$.every);
    for (let side = d.u32(0); side < SIDES; side++) {
      if (!inside(at + STEPS.$[side])) options = both(options, tables.$.closed[side]);
    }
    return options;
  };

  const narrow = kernel('narrow', (i) => {
    'use gpu';
    const at = cellAt(i);
    let cell = Cell(Wave.$.before[i]);
    let options = d.vec2u(cell.options);
    for (let side = d.u32(0); side < SIDES; side++) {
      const beside = at + STEPS.$[side];
      if (!inside(beside)) continue;
      const open = Wave.$.before[indexOf(beside)].open >>> (opposite(side) * MAX_SOCKETS);
      let fits = d.vec2u();
      for (let socket = d.u32(0); socket < rules.sockets; socket++) {
        if ((open & (d.u32(1) << socket)) === 0) continue;
        fits = either(fits, tables.$.fitting[side * MAX_SOCKETS + socket]);
      }
      options = both(options, fits);
    }

    cell.passes++;
    cell.still++;
    const changed = !std.allEq(options, cell.options);
    if (changed || cell.entropy === UNKNOWN) {
      cell = holding(cell, options, entropyOf(options, wishOf(i, cell.trouble)));
      const order = perlin2d.sample(d.vec2f(at) * ORDER.scale + region.$.seed * 3.31 + 40.7);
      randf.seed4(d.vec4f(d.vec2f(at), region.$.seed, d.f32(cell.passes)));
      if (cell.entropy < DECIDED) cell.entropy += randf.sample() * JITTER + order * ORDER.strength;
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
    if (i === 0) counts.add.tick(region.$.tick);
    const renewed = cell.passes === 1 || (asked & RENEW) !== 0;
    planned.$[i] = asked & ~d.u32(RENEW);

    // A contradiction clears outwards a cell a pass
    let clearing = d.u32(0);
    let calm = true;
    let least = true;
    for (let y = -1; y <= 1; y++) {
      for (let x = -1; x <= 1; x++) {
        const beside = at + d.vec2i(x, y);
        if (!inside(beside)) continue;
        const j = indexOf(beside);
        if (settled.$[j].still === 0 || settled.$[j].open === 0) calm = false;
        clearing = std.max(clearing, settled.$[j].clearing);
        const other = settled.$[j].entropy;
        if (j !== i && (other < cell.entropy || (other === cell.entropy && j < i))) least = false;
      }
    }
    if (clearing > 0) clearing--;

    randf.seed4(d.vec4f(d.vec2f(at), region.$.seed + 0.5, d.f32(cell.passes)));
    const contradicted = cell.open === 0 && !renewed;
    if (contradicted) {
      const tail = std.min(TAIL.least + d.f32(cell.trouble) * TAIL.grows, TAIL.most);
      const reach = 1 + std.pow(randf.sampleExclusive(), -tail);
      clearing = std.max(clearing, d.u32(std.min(reach, FARTHEST)));
    }

    if (cell.entropy !== DECIDED || contradicted) counts.add.open(1);

    const cleared = contradicted || clearing > 0;
    if (cleared && clearing > cell.clearing) {
      cell.trouble = std.select(cell.trouble, 0, cell.still > RESTED) + 1;
    }
    if (renewed) cell.trouble = 0;
    cell.clearing = clearing;
    if (renewed || cleared) {
      const site = Site(sites.$[i]);
      const choice = (asked & d.u32(CHOSEN)) >>> CHOICE;
      const keeps = choice !== 0 && cell.trouble < STUBBORN;
      if (choice !== 0 && !keeps) planned.$[i] = planned.$[i] & ~d.u32(CHOSEN);
      const pinned = (asked & PINNED) !== 0 && (keeps || cell.trouble < DETOUR);
      const roads = d.vec2u(tables.$.roads[asked & 15]);
      let options = everyAt(at);
      if (cell.trouble < DROUGHT) options = both(options, tables.$.rivers[site.rivers]);
      if (pinned) options = both(options, roads);
      else if ((site.kind & d.u32(WET | STEEP)) !== 0) options = both(options, tables.$.plain);
      // A link may have added a side to it, which then goes first
      if (keeps && has(roads, choice - 1)) options = only(choice - 1);
      cell = holding(cell, options, UNKNOWN);
      cell.still = 0;
    } else if (calm && least && cell.entropy < DECIDED) {
      randf.seed4(d.vec4f(d.vec2f(at), region.$.seed + 0.25, d.f32(cell.passes)));
      const drawn = drawFrom(cell.options, wishOf(i, cell.trouble));
      cell = holding(cell, only(drawn), DECIDED);
      cell.still = 0;
    }
    decided.$[i] = Cell(cell);
  });

  const own = root.createBindGroup(Wave, { before: cellsBuffer, after: narrowedBuffer });

  return {
    cells,
    buffer: cellsBuffer,
    region,
    counts,
    tables,
    everyAt,
    holding,
    /** The first variant a cell holds, which is its only one once it is decided. */
    heldBy: (i: number) => {
      'use gpu';
      return firstOf(cells.$[i].options);
    },

    initAsync: () => pipelines.compile([narrow, decide]),

    /** Narrows every cell, then lets the most certain ones pick, `passes` times. */
    step(pass: TgpuComputePass, passes: number) {
      pass.setBindGroup(Wave, own);
      for (let i = 0; i < passes; i++) {
        narrow.run(pass);
        decide.run(pass);
      }
    },

    /** Another wave by the same rules, which this one only narrows. */
    another(name: string) {
      const before = cellsOf(name);
      const after = cellsOf(`${name} narrowed`);
      const group = root.createBindGroup(Wave, { before, after });
      // Made here rather than by the first frame that narrows it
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

    /** Empties every cell, for a map of another size. The next pass makes them all new. */
    reset: () => cellsBuffer.clear(),

    destroy() {
      for (const made of [cellsBuffer, narrowedBuffer, tables.buffer, counts]) made.destroy();
    },
  };
}
