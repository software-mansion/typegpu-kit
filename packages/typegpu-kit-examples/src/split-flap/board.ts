import { bindings, readback, type Frame, type SizeSource, type Target } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import {
  FIELD,
  FIELDS,
  FLIGHTS,
  PINNED,
  SCENES,
  typeset,
  type Grid,
  type Place,
} from './flights.ts';
import { BLANKS, FLAPS, PITCH, type Reel } from './reel.ts';

/** The most modules a board has. */
export const MOST = 3600;
/** Regions of a module that its ink and the scene are compared in, and their texels in the scene. */
const REGIONS = d.vec2u(3, 4);
const TEXELS = 2;
/** Texels of the scene a module covers. */
export const TILE = d.vec2u(REGIONS.x * TEXELS, REGIONS.y * TEXELS);
/** Waves under way at once, the oldest replaced first. */
const WAVES = 4;
/** Milliseconds a field of the timetable stays hidden after a scene last covered it. */
const HIDDEN = 400;
/** Radians a draught lifts a card before it tips over the hinge. */
const TIPPING = 0.95;

/** One module: its reel's place, the flap that falls and what the module is showing. */
export const Module = d.struct({
  /** The flap on show, or the one falling away. */
  flap: d.u32,
  /** The flap it turns to. */
  goal: d.u32,
  /** How far the flap has fallen, from 0 to 1. */
  fall: d.f32,
  /** Seconds since a flap last landed. */
  rest: d.f32,
  /** Flaps that still fall whatever they show, from a wave or a draught. */
  stir: d.f32,
  /** Radians a draught holds the upper card off its stack. */
  lift: d.f32,
  /** The scene it takes part in, or `FLIGHTS`. */
  show: d.u32,
});

const Wave = d.struct({
  /** Where it starts, in world units on the board. */
  origin: d.align(16, d.vec2f),
  /** How far its front has come, now and last frame. */
  front: d.f32,
  before: d.f32,
  /** Seconds since it started. */
  age: d.f32,
  show: d.u32,
});

const Board = d.struct({
  size: d.vec2u,
  dt: d.f32,
  /** Milliseconds the board has run for. */
  now: d.u32,
  seed: d.f32,
  /** Flaps a second a reel turns. */
  pace: d.f32,
  /** How much the match sharpens contrast in a module and at its borders. */
  contrast: d.f32,
  /** The pointer's draught: its middle, how wide it blows and its strength, 0 in still air. */
  breath: d.vec2f,
  breadth: d.f32,
  breathing: d.f32,
  waves: d.arrayOf(Wave, WAVES),
});

/** Ink or light per region: a column of four for each of the three across. */
const Regions = d.arrayOf(d.vec4f, REGIONS.x);
const Shape = d.struct({ ink: Regions, dense: d.f32 });

/** A wave that has not started. */
const still = () => ({ origin: d.vec2f(), front: -1, before: -1, age: 0, show: 0 });

/** The board a view fits: about as many modules whatever its shape. */
export function gridFor({ width, height }: SizeSource, modules: number): Grid {
  const aspect = Math.min(Math.max((width / height) * 1.26, 0.52), 2.02);
  const rows = Math.round(Math.sqrt((modules * PITCH.x) / aspect));
  return { rows, columns: Math.min(Math.round(modules / rows), Math.floor(MOST / rows)) };
}

export type SplitFlaps = ReturnType<typeof createBoard>;

/**
 * The board's modules, stepped on the GPU. Each reads what it should show, a character of the
 * timetable or the flap whose ink best has the shape of the scene behind it, and turns its reel to
 * it one flap at a time, forwards, as the real ones do.
 */
export function createBoard(
  root: TgpuRoot,
  reel: Reel,
  /** The scene: how bright, how amber and how solid it is, `TILE` texels a module. */
  scene: Target<{ format: 'rgba8unorm'; sampled: true }>,
) {
  const buffer = root.createBuffer(d.arrayOf(Module, MOST)).$usage('storage');
  const modules = buffer.as('mutable');
  const words = root.createReadonly(d.arrayOf(d.u32, MOST));
  const shapes = root.createMutable(d.arrayOf(Shape, FLAPS));
  /** When a scene last covered each field of the timetable, by the board's `now`. */
  const covered = root.createBuffer(d.arrayOf(d.atomic(d.u32), FIELDS)).$usage('storage');
  const covering = covered.as('mutable');
  const board = root.createUniform(Board);
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const heard = readback.counters(root, ['falls', 'across'], { hz: 60 });

  /** The light each module sends into the hall, for the floor. */
  const [wide, high] = [128, 96];
  const glowing = root
    .createTexture({ size: [wide, high], format: 'rgba16float' })
    .$usage('storage', 'sampled');
  const glowWrite = glowing.createView(d.textureStorage2d('rgba16float', 'write-only'));

  const middleOf = (index: number) => {
    'use gpu';
    const size = board.$.size;
    const at = d.vec2f(d.f32(index % size.x), d.f32(std.intdiv(index, size.x)));
    return (at + 0.5 - d.vec2f(size) / 2) * d.vec2f(PITCH.x, -PITCH.y);
  };

  const FINE = 6;
  /** Measures the ink of a flap in the regions the scene is compared in. */
  const measure = tgpu.computeFn({
    workgroupSize: [8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= FLAPS) return;
    const all = Regions();
    let sum = d.f32(0);
    for (let y = d.u32(0); y < REGIONS.y; y++) {
      for (let x = d.u32(0); x < REGIONS.x; x++) {
        let ink = d.f32(0);
        for (let j = d.u32(0); j < FINE; j++) {
          for (let i = d.u32(0); i < FINE; i++) {
            const inside = (d.vec2f(d.f32(i), d.f32(j)) + 0.5) / FINE;
            const at = (d.vec2f(d.f32(x), d.f32(y)) + inside) / d.vec2f(REGIONS) - 0.5;
            ink += reel.coverage(gid.x, at * d.vec2f(PITCH.x, -PITCH.y) * 0.86, 0.03);
          }
        }
        ink /= FINE * FINE;
        all[x][y] = ink;
        sum += ink;
      }
    }
    shapes.$[gid.x] = Shape({ ink: all, dense: sum / (REGIONS.x * REGIONS.y) });
  });

  /** The brightest a region of any flap gets, which stands for a scene's full light. */
  const FULL = 0.62;

  /** The scene's light in a region, counted across the module's borders. */
  const regionAt = (corner: d.v2i, region: d.v2i) => {
    'use gpu';
    const at = (d.vec2f(corner + region * TEXELS) + TEXELS / 2) / d.vec2f(board.$.size * TILE);
    return std.textureSampleLevel(scene.$, sampler.$, at, 0);
  };

  /** The next blank flap round the reel from `flap`, or that flap when it is blank. */
  const nextBlank = (flap: number) => {
    'use gpu';
    for (let ahead = d.u32(0); ahead < FLAPS; ahead++) {
      const candidate = (flap + ahead) % FLAPS;
      if (reel.inkOf(candidate) === 0) return candidate;
    }
    return flap;
  };

  /**
   * The flap whose ink has the shape of the scene in the module. It compares regions, not the
   * average: contrast is first raised within the module and against what lies past its borders, so
   * an edge picks a character that runs along it. Flaps further round the reel cost more. Notes
   * which `field` of the timetable the scene covers, but for the amber that falls over them.
   */
  const matched = (index: number, from: number, field: number) => {
    'use gpu';
    const size = board.$.size;
    const corner = d.vec2i(d.vec2u(index % size.x, std.intdiv(index, size.x)) * TILE);
    const light = Regions();
    let most = d.f32(0);
    let amber = d.f32(0);
    let total = d.f32(0.001);
    let solid = d.f32(0);
    for (let y = d.i32(0); y < d.i32(REGIONS.y); y++) {
      for (let x = d.i32(0); x < d.i32(REGIONS.x); x++) {
        const texel = regionAt(corner, d.vec2i(x, y));
        // Ink covers less than half a card, so mid tones are lifted for it
        const here = std.sqrt(texel.x);
        light[x][y] = here;
        most = std.max(most, here);
        total += here;
        amber += here * texel.y;
        solid = std.max(solid, texel.z);
      }
    }
    if (solid < 0.02) return d.i32(-1);
    const tinted = amber / total > 0.5;
    if (!tinted) std.atomicStore(covering.$[field], board.$.now);
    if (most < 0.14) return d.i32(nextBlank(from));
    for (let y = d.i32(0); y < d.i32(REGIONS.y); y++) {
      for (let x = d.i32(0); x < d.i32(REGIONS.x); x++) {
        // Past the nearest border: sideways from an inner row, and up or down from its middle
        const inner = y === 1 || y === 2;
        const rise = std.select(d.i32(-1), d.i32(1), y > 1);
        let outward = d.vec2i(x - 1, rise);
        if (inner) outward = d.vec2i(x - 1, 0);
        if (inner && x === 1) outward = d.vec2i(0, rise * 2);
        const beyond = regionAt(corner, d.vec2i(x, y) + outward).x;
        const peak = std.max(std.max(most, std.sqrt(beyond)), 0.001);
        const here = light[x][y];
        light[x][y] = std.pow(here / peak, board.$.contrast) * peak * FULL;
      }
    }
    const wanted = std.select(d.u32(1), d.u32(2), tinted);

    let best = from;
    let least = d.f32(1e9);
    for (let ahead = d.u32(0); ahead < FLAPS; ahead++) {
      const flap = (from + ahead) % FLAPS;
      let off = d.f32(0);
      for (const x of tgpu.unroll([0, 1, 2])) {
        const apart = shapes.$[flap].ink[x] - light[x];
        off += std.dot(apart, apart);
      }
      const ink = reel.inkOf(flap);
      const wrong = std.select(d.f32(0), d.f32(1.5), ink !== 0 && ink !== wanted);
      // Standing still is free, so a module turns only for a picture worth the clatter
      const turning = std.select(d.f32(0), 0.045 + 0.0045 * d.f32(ahead), ahead > 0);
      const cost = off + wrong + turning;
      if (cost < least) {
        least = cost;
        best = flap;
      }
    }
    return d.i32(best);
  };

  const turn = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const size = board.$.size;
    const index = gid.x;
    if (index >= size.x * size.y) return;
    const m = Module(modules.$[index]);
    const middle = middleOf(index);
    const dt = board.$.dt;
    randf.seed2(d.vec2f(d.f32(index), 0.37));
    const quirk = randf.sample();
    randf.seed2(d.vec2f(d.f32(index), board.$.seed));

    let swept = false;
    let show = m.show;
    let youngest = d.f32(1e9);
    for (let w = d.u32(0); w < WAVES; w++) {
      const wave = Wave(board.$.waves[w]);
      const away = std.distance(middle, wave.origin) + quirk * 2.4;
      // Where waves cross, the last one sent has its way
      if (away <= wave.front && wave.age < youngest) {
        youngest = wave.age;
        swept = away > wave.before;
        if (swept) show = wave.show;
      }
    }

    // The draught presses on cards near the pointer, in gusts, until they tip over
    const near = (middle - board.$.breath) / board.$.breadth;
    const gust = board.$.breathing * std.exp(-std.dot(near, near));
    m.lift += (gust * (0.85 + 0.3 * quirk) - m.lift) * std.saturate(dt * 14);
    if (m.lift > TIPPING && m.stir < 1) {
      m.stir = 1;
    }

    // What to show: the scene where it is, the timetable everywhere else
    if (swept) {
      m.show = show;
      // The scene it now takes part in is drawn behind it from the next frame. The wave rattles
      // what is written until then, and turns some of the rest
      m.rest = 0;
      if (reel.inkOf(m.goal) === 0 && randf.sample() < 0.6) m.stir = std.max(m.stir, 1);
    } else {
      const cell = words.$[index];
      // A card on its way lands whatever is chosen, so the choice starts from the one it uncovers
      let from = m.flap;
      if (m.fall > 0) from = (m.flap + 1) % FLAPS;
      m.goal = cell & 0xff;
      let match = d.i32(-1);
      if (m.show !== FLIGHTS && cell < PINNED) {
        const field = (cell >>> FIELD) & 0xff;
        match = matched(index, from, field);
        if (field > 0) {
          // A field shows whole or not at all
          const hidden = board.$.now - std.atomicLoad(covering.$[field]) < HIDDEN;
          if (hidden && match < 0) match = d.i32(nextBlank(from));
        }
      }
      if (match >= 0) {
        m.goal = d.u32(match);
      } else {
        // Any of the reel's blanks will do where nothing is written
        if (reel.inkOf(m.goal) === 0) m.goal = nextBlank(from);
      }
    }

    m.rest += dt;
    const left = (m.goal + FLAPS - m.flap) % FLAPS;
    if (left > 0 || m.stir >= 1 || m.fall > 0) {
      if (m.fall === 0) m.fall = std.saturate(m.lift / Math.PI);
      const hurry = 1 + 1.5 * std.saturate((d.f32(left) - 3) / 14);
      m.fall += dt * board.$.pace * hurry * (0.85 + 0.3 * quirk);
      if (m.fall >= 1) {
        let falls = std.floor(m.fall);
        // A long frame never carries a reel past what it turns to
        if (m.stir < 1) falls = std.min(falls, d.f32(std.max(left, 1)));
        m.flap = (m.flap + d.u32(falls)) % FLAPS;
        m.fall = std.fract(m.fall);
        m.stir = std.max(m.stir - falls, 0);
        m.rest = 0;
        heard.add.falls(d.u32(falls));
        heard.add.across(d.u32(falls) * std.intdiv((index % size.x) * 100, size.x));
        if (m.flap === m.goal && m.stir < 1) m.fall = 0;
      }
    }
    modules.$[index] = Module(m);

    const ink = std.max(reel.inkOf(m.flap), reel.inkOf(m.goal));
    const tone = std.select(d.vec3f(0.95, 0.8, 0.56), d.vec3f(1.5, 0.63, 0.06), ink === 2);
    std.textureStore(
      glowWrite.$,
      d.vec2u(index % size.x, std.intdiv(index, size.x)),
      d.vec4f(tone * shapes.$[m.flap].dense, 1),
    );
  });

  const measurePipeline = root.createComputePipeline({ compute: measure });
  const seen = bindings.share(root, [scene]);
  const turnPipeline = root.pipe(seen.inject()).createComputePipeline({ compute: turn });

  const waves = Array.from({ length: WAVES }, still);
  let next = 0;
  let grid: Grid = { columns: 1, rows: 1 };
  let places: readonly Place[] = [];
  let measured = false;
  const breath = { at: d.vec2f(), breadth: 1, strength: 0 };
  const departed = new Set<number>();

  let leaving: number = FLIGHTS;
  // Ahead of the stamp of a field no scene has covered
  let now = HIDDEN / 1000;
  const print = (called: number, found = false) => {
    leaving = called;
    const set = typeset(grid, { departed, leaving, found });
    places = set.places;
    const cells = new Uint32Array(MOST);
    cells.set(set.cells);
    words.write(cells);
    return cells;
  };

  return {
    /** The modules, for the drawing. */
    modules: buffer.as('readonly'),
    glow: glowing.createView(d.texture2d(d.f32)),
    glowSize: [wide, high] as const,
    heard,
    breath,

    get grid() {
      return grid;
    },
    /** Where each flight is on the board. */
    get places() {
      return places;
    },

    /** Lays the board out anew, its flights already on show. */
    lay(size: Grid) {
      grid = size;
      departed.clear();
      const cells = print(FLIGHTS);
      buffer.write(
        Array.from(cells, (cell, i) => ({
          // Reels rest on any of their blanks, so that they do not turn in step
          flap: BLANKS.includes(cell & 0xff)
            ? BLANKS[Math.floor(((i * 0.618) % 1) * BLANKS.length)]!
            : cell & 0xff,
          goal: cell & 0xff,
          fall: 0,
          rest: 9,
          stir: 0,
          lift: 0,
          show: FLIGHTS,
        })),
      );
      for (const wave of waves) Object.assign(wave, still());
    },

    /** Sends a wave of falling flaps out from a point, leaving `show` behind it. */
    send(x: number, y: number, show: number) {
      waves[next] = { origin: d.vec2f(x, y), front: 0, before: 0, age: 0, show };
      next = (next + 1) % WAVES;
    },

    /** Prints that the face has found its flight. */
    find() {
      print(leaving, true);
    },

    /** Calls the flight of a scene and prints that it has left. `FLIGHTS` ends the call. */
    depart(show: number) {
      // Those that left are back once all of them have
      if (show !== FLIGHTS && departed.size === SCENES) departed.clear();
      if (show !== FLIGHTS) departed.add(show);
      print(show);
    },

    record(
      frame: Frame,
      { pace, contrast }: { readonly pace: number; readonly contrast: number },
      /** How fast time passes on the board, and whether anyone hears it. */
      { tempo, listening }: { readonly tempo: number; readonly listening: boolean },
    ) {
      const dt = frame.dt * tempo;
      now += dt;
      const across = Math.hypot(grid.columns * PITCH.x, grid.rows) + 4;
      for (const wave of waves) {
        if (wave.front < 0) continue;
        const age = (wave.age += dt);
        wave.before = wave.front;
        wave.front = 5 * age + 12 * age * age;
        if (wave.before > across) Object.assign(wave, still());
      }
      board.write({
        size: d.vec2u(grid.columns, grid.rows),
        dt,
        now: Math.round(now * 1000),
        seed: (frame.time * 0.618) % 1,
        pace,
        contrast,
        breath: breath.at,
        breadth: breath.breadth,
        breathing: breath.strength,
        waves,
      });
      const pass = frame.encoder.beginComputePass();
      if (!measured) measurePipeline.with(pass).dispatchWorkgroups(Math.ceil(FLAPS / 8));
      measured = true;
      seen.bind(pass);
      turnPipeline.with(pass).dispatchWorkgroups(Math.ceil((grid.columns * grid.rows) / 64));
      pass.end();
      if (listening) heard.capture(frame);
    },
  };
}
