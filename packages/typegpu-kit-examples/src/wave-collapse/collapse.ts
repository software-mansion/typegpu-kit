// The wave function collapse, solved for every cell at once. A cell starts able to hold any
// variant. Each pass narrows it to what its neighbours leave open, then the most certain cell of
// each settled neighbourhood picks one. A cell left with nothing clears a patch around it, which
// solves again

import { counters, pipelines } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { MAX_SOCKETS, MAX_VARIANTS, SIDES, traitsOf, type Rules } from './rules.ts';

/** Cells across the largest map. */
export const LARGEST = 256;
const WORKGROUP = 64;

/** A bit per variant. */
const WORDS = MAX_VARIANTS / 32;
const Options = d.arrayOf(d.u32, WORDS);

export const Cell = d.struct({
  /** The variants the cell can still hold. */
  options: Options,
  /** The sockets those leave open on each side, a bit each. None is a cell with no option left. */
  open: d.vec4u,
  /** How undecided the cell is, or `DECIDED` or `UNKNOWN`. The least in its neighbourhood picks. */
  entropy: d.f32,
  /** Passes since its options last changed. */
  still: d.u32,
  /** Passes it has seen, which make its random numbers new each pass. */
  passes: d.u32,
  /** When it was decided, or cleared, in seconds. */
  since: d.f32,
  /** The variant it held before it was cleared, plus one, or 0. */
  was: d.u32,
  /** How often contradictions have cleared it since it last rested. */
  trouble: d.u32,
  /** How many cells farther a contradiction that cleared it still reaches, or 0. */
  clearing: d.u32,
});

/** Entropies above any a cell with options left has. */
export const DECIDED = 1e9;
const UNKNOWN = 2e9;

const Region = d.struct({
  size: d.u32,
  seed: d.f32,
  now: d.f32,
  /** How far from `origin` cells may pick, in cells. */
  reach: d.f32,
  origin: d.vec2f,
  /** A stroke that clears the cells within `strokeRadius` of the line between two points. */
  strokeFrom: d.vec2f,
  strokeTo: d.vec2f,
  strokeRadius: d.f32,
  /** How strongly the climate draws in roads, water and hills. */
  town: d.f32,
  wet: d.f32,
  hills: d.f32,
});

const Tables = d.struct({
  /** The variants that fit against each socket, on each side. */
  fitting: d.arrayOf(Options, SIDES * MAX_SOCKETS),
  /** The variants that have each socket, on each side. */
  having: d.arrayOf(Options, SIDES * MAX_SOCKETS),
  /** What each variant's log weight takes from each field of the climate. */
  traits: d.arrayOf(d.vec4f, MAX_VARIANTS),
  every: Options,
  /** What the map's rim holds, so it ends in open water. */
  rim: Options,
});

/** Cells ahead of the wave that are kept clear, so the old map has no say in the new one. */
const MOAT = 5;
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

/** Noise cells per map cell of the town, the water and the hills, and where each samples. */
const CLIMATE = {
  scale: d.vec3f(0.045, 0.04, 0.032),
  gain: d.vec3f(1.7, 2.2, 2.4),
  apart: d.vec3f(17.3, 71.9, 133.7),
};
/**
 * How much less each contradiction makes a cell care for its climate and weights. Ground that the
 * climate asks too much of ends up taking whatever fits.
 */
const YIELDING = 1;
/** How strongly a variant keeps to the height the climate asks for. */
const KEEPING = 5;

const STEPS = tgpu.const(d.arrayOf(d.vec2i, SIDES), [
  d.vec2i(0, -1),
  d.vec2i(1, 0),
  d.vec2i(0, 1),
  d.vec2i(-1, 0),
]);

/** The variants `chosen` holds, as bits. */
function optionsOf(rules: Rules, chosen: (variant: Rules['variants'][number]) => boolean) {
  const words = new Uint32Array(WORDS);
  rules.variants.forEach((variant, i) => {
    if (chosen(variant)) words[i >>> 5] |= 1 << (i & 31);
  });
  return Array.from(words);
}

function tablesOf(rules: Rules): d.InferInput<typeof Tables> {
  const bySocket = (key: 'sockets' | 'accepts') =>
    Array.from({ length: SIDES * MAX_SOCKETS }, (_, i) => {
      const side = Math.floor(i / MAX_SOCKETS);
      return optionsOf(rules, (variant) => variant[key][side] === i % MAX_SOCKETS);
    });

  return {
    fitting: bySocket('accepts'),
    having: bySocket('sockets'),
    // `KEEPING * (height - wanted)²`, with the part all variants share left out
    traits: Array.from({ length: MAX_VARIANTS }, (_, i) => {
      const variant = rules.variants[i];
      if (!variant) return d.vec4f();
      const { weight, town = 0, wet = 0 } = traitsOf(variant);
      const { height } = variant;
      return d.vec4f(weight - KEEPING * height ** 2, town, wet, 2 * KEEPING * height);
    }),
    every: optionsOf(rules, () => true),
    rim: optionsOf(rules, ({ tile }) => tile === 'water'),
  };
}

export type Collapse = ReturnType<typeof createCollapse>;

export function createCollapse(root: TgpuRoot, rules: Rules) {
  const count = LARGEST * LARGEST;
  const cellsBuffer = root
    .createBuffer(d.arrayOf(Cell, count))
    .$usage('storage')
    .$name('wave cells');
  const narrowedBuffer = root
    .createBuffer(d.arrayOf(Cell, count))
    .$usage('storage')
    .$name('wave cells narrowed');
  const tables = root.createReadonly(Tables, tablesOf(rules));
  const map = root.createUniform(Region);
  // Summed over a frame's passes
  const counts = counters.create(root, ['open', 'repairs'], { per: 'frame', hz: 60 });

  const cells = cellsBuffer.as('readonly');

  const inside = (at: d.v2i) => {
    'use gpu';
    const size = d.i32(map.$.size);
    return at.x >= 0 && at.y >= 0 && at.x < size && at.y < size;
  };

  const indexOf = (at: d.v2i) => {
    'use gpu';
    return d.u32(at.y) * map.$.size + d.u32(at.x);
  };

  const cellAt = (i: number) => {
    'use gpu';
    return d.vec2i(d.i32(i % map.$.size), d.i32(std.intdiv(i, map.$.size)));
  };

  /**
   * 1, then how much town, water and height a cell's surroundings ask for. The noise seeds `randf`
   * for itself, so seed it after this.
   */
  const climateAt = (at: d.v2i) => {
    'use gpu';
    const p = d.vec2f(at);
    const apart = CLIMATE.apart + map.$.seed * 7.13;
    const noise = d.vec3f(
      perlin2d.sample(p * CLIMATE.scale.x + apart.x),
      perlin2d.sample(p * CLIMATE.scale.y + apart.y),
      perlin2d.sample(p * CLIMATE.scale.z + apart.z),
    );
    const wants = noise * CLIMATE.gain;
    // Water lies low, and hills stay dry
    const rise = std.saturate(wants.z * 0.8 + 0.35) * 2 * map.$.hills;
    // Flat between one slope and the next
    const height = std.floor(rise) + std.smoothstep(0.35, 0.65, std.fract(rise));
    return d.vec4f(1, wants.x + map.$.town, wants.y - 0.6 - height * 0.5 + map.$.wet, height);
  };

  /** What a cell asks for, less of it the more often it has been cleared. */
  const wishOf = (at: d.v2i, trouble: number) => {
    'use gpu';
    return climateAt(at) / (1 + d.f32(trouble) * YIELDING);
  };

  const logWeight = (variant: number, climate: d.v4f) => {
    'use gpu';
    return std.dot(tables.$.traits[variant], climate);
  };

  /** The Shannon entropy of the options left, or `DECIDED` with one. */
  const entropyOf = (options: d.Infer<typeof Options>, climate: d.v4f) => {
    'use gpu';
    let total = d.f32(0);
    let spread = d.f32(0);
    let left = d.u32(0);
    for (let word = d.u32(0); word < WORDS; word++) {
      let bits = options[word];
      while (bits !== 0) {
        const variant = word * 32 + std.firstTrailingBit(bits);
        bits = bits & (bits - 1);
        const log = logWeight(variant, climate);
        const weight = std.exp(log);
        total += weight;
        spread += weight * log;
        left++;
      }
    }
    if (left <= 1) return d.f32(DECIDED);
    return std.log(total) - spread / total;
  };

  /** One of the options left, drawn by weight. */
  const drawFrom = (options: d.Infer<typeof Options>, climate: d.v4f) => {
    'use gpu';
    let best = d.f32(-1e9);
    let drawn = d.u32(0);
    for (let word = d.u32(0); word < WORDS; word++) {
      let bits = options[word];
      while (bits !== 0) {
        const variant = word * 32 + std.firstTrailingBit(bits);
        bits = bits & (bits - 1);
        // The largest of Gumbel-distributed keys falls on each option as often as its weight says
        const key = logWeight(variant, climate) - std.log(-std.log(randf.sampleExclusive()));
        if (key > best) {
          best = key;
          drawn = variant;
        }
      }
    }
    return drawn;
  };

  const socketsOf = (options: d.Infer<typeof Options>) => {
    'use gpu';
    const open = d.vec4u();
    for (let side = d.u32(0); side < SIDES; side++) {
      let found = d.u32(0);
      for (let socket = d.u32(0); socket < rules.sockets; socket++) {
        const row = side * MAX_SOCKETS + socket;
        let shared = d.u32(0);
        for (let word = d.u32(0); word < WORDS; word++) {
          shared = shared | (options[word] & tables.$.having[row][word]);
        }
        if (shared !== 0) found = found | (d.u32(1) << socket);
      }
      open[side] = found;
    }
    return open;
  };

  const narrowed = narrowedBuffer.as('mutable');
  const narrow = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const i = gid.x;
    if (i >= map.$.size * map.$.size) return;

    const at = cellAt(i);
    const cell = Cell(cells.$[i]);
    let changed = false;
    for (let side = d.u32(0); side < SIDES; side++) {
      const beside = at + STEPS.$[side];
      if (!inside(beside)) continue;
      const open = cells.$[indexOf(beside)].open[(side + 2) & 3];
      for (let word = d.u32(0); word < WORDS; word++) {
        let fits = d.u32(0);
        let sockets = open;
        while (sockets !== 0) {
          fits = fits | tables.$.fitting[side * MAX_SOCKETS + std.firstTrailingBit(sockets)][word];
          sockets = sockets & (sockets - 1);
        }
        const before = cell.options[word];
        cell.options[word] = before & fits;
        changed = changed || cell.options[word] !== before;
      }
    }

    cell.passes++;
    cell.still++;
    if (changed || cell.entropy === UNKNOWN) {
      const decided = cell.entropy === DECIDED;
      cell.open = socketsOf(cell.options);
      cell.entropy = entropyOf(cell.options, wishOf(at, cell.trouble));
      randf.seed4(d.vec4f(d.vec2f(at), map.$.seed, d.f32(cell.passes)));
      if (cell.entropy < DECIDED) cell.entropy += randf.sample() * JITTER;
      else if (!decided) cell.since = map.$.now;
      if (changed) cell.still = 0;
    }
    narrowed.$[i] = Cell(cell);
  });

  const settled = narrowedBuffer.as('readonly');
  const decided = cellsBuffer.as('mutable');
  const decide = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const i = gid.x;
    if (i >= map.$.size * map.$.size) return;

    const at = cellAt(i);
    const here = d.vec2f(at);
    const cell = Cell(settled.$[i]);
    const distance = std.distance(here, map.$.origin);

    const along = map.$.strokeTo - map.$.strokeFrom;
    const share = std.saturate(
      std.dot(here - map.$.strokeFrom, along) / std.max(std.dot(along, along), 1e-6),
    );
    const stroked = std.distance(here, map.$.strokeFrom + along * share) < map.$.strokeRadius;
    const renewed =
      stroked || cell.passes === 1 || (distance >= map.$.reach && distance < map.$.reach + MOAT);

    // A contradiction clears outwards a cell a pass
    let clearing = d.u32(0);
    let calm = true;
    let least = true;
    for (let y = -1; y <= 1; y++) {
      for (let x = -1; x <= 1; x++) {
        const beside = at + d.vec2i(x, y);
        if (!inside(beside)) continue;
        const j = indexOf(beside);
        if (settled.$[j].still === 0 || settled.$[j].open.x === 0) calm = false;
        clearing = std.max(clearing, settled.$[j].clearing);
        const other = settled.$[j].entropy;
        if (j !== i && (other < cell.entropy || (other === cell.entropy && j < i))) least = false;
      }
    }
    if (clearing > 0) clearing--;

    randf.seed4(d.vec4f(here, map.$.seed + 0.5, d.f32(cell.passes)));
    const contradicted = cell.open.x === 0 && !renewed;
    if (contradicted) {
      counts.add.repairs(1);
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
      if (cell.entropy === DECIDED && cell.open.x !== 0) {
        for (let word = d.u32(0); word < WORDS; word++) {
          const bits = cell.options[word];
          if (bits !== 0) cell.was = word * 32 + std.firstTrailingBit(bits) + 1;
        }
        cell.since = map.$.now;
      }
      const edge = d.i32(map.$.size) - 1;
      const rim = at.x === 0 || at.y === 0 || at.x === edge || at.y === edge;
      for (let word = d.u32(0); word < WORDS; word++) {
        cell.options[word] = std.select(tables.$.every[word], tables.$.rim[word], rim);
      }
      cell.open = socketsOf(cell.options);
      cell.entropy = UNKNOWN;
      cell.still = 0;
    } else if (calm && least && cell.entropy < DECIDED && distance < map.$.reach) {
      const wish = wishOf(at, cell.trouble);
      randf.seed4(d.vec4f(here, map.$.seed + 0.25, d.f32(cell.passes)));
      const drawn = drawFrom(cell.options, wish);
      cell.options = Options();
      cell.options[drawn >>> 5] = d.u32(1) << (drawn & 31);
      cell.open = socketsOf(cell.options);
      cell.entropy = DECIDED;
      cell.still = 0;
      cell.since = map.$.now;
    }
    decided.$[i] = Cell(cell);
  });

  const narrowing = root.createComputePipeline({ compute: narrow }).$name('narrow');
  const deciding = root.createComputePipeline({ compute: decide }).$name('decide');

  return {
    cells,
    buffer: cellsBuffer,
    map,
    climateAt,
    cellAt,
    counts,

    initAsync: () => pipelines.compile([narrowing, deciding]),

    /** Narrows every cell, then lets the most certain ones pick, `passes` times. */
    step(pass: TgpuComputePass, size: number, passes: number) {
      const groups = Math.ceil((size * size) / WORKGROUP);
      for (let i = 0; i < passes; i++) {
        pass.setPipeline(narrowing);
        pass.dispatchWorkgroups(groups);
        pass.setPipeline(deciding);
        pass.dispatchWorkgroups(groups);
      }
    },

    /** Empties every cell, for a map of another size. The next pass makes them all new. */
    reset: () => cellsBuffer.clear(),

    destroy() {
      for (const made of [cellsBuffer, narrowedBuffer, tables.buffer, counts]) made.destroy();
    },
  };
}
