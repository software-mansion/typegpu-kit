// What the map looks like: a kernel lays a tile for every cell and plants on open ground, and the
// GPU lists them by model, so each model is one indirect draw however the map turns out

import { cameras, liveLists, meshPool, passes, pipelines, type CameraBase } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Model } from '../models.ts';
import { DECIDED, LARGEST, type Collapse } from './collapse.ts';
import { litBy } from './palette.ts';
import { MAX_VARIANTS, STEP, swatchOf, type Rules } from './rules.ts';
import { MODELS, PLANTS, type ModelName } from './tiles.ts';

const WORKGROUP = 64;
const CELLS = LARGEST * LARGEST;
/** A bit per variant. */
const WORDS = MAX_VARIANTS / 32;
const PLANTS_PER_CELL = 2;
const ROWS = CELLS * (1 + PLANTS_PER_CELL);
const TILE_MODELS = MODELS.length - PLANTS.length;
/** The model of a row that draws nothing. */
const NOTHING = MODELS.length;

/** Seconds a tile takes to land, and to sink once it is cleared. */
const POP = 0.45;
const SINK = 0.3;
/** Seconds after its tile that a plant starts to grow, at least, and how much longer some wait. */
const SPROUT = { after: 0.25, spread: 0.6, takes: 0.5 };
/** Seconds after the last change until nothing here moves. */
export const SETTLES = SPROUT.after + SPROUT.spread + SPROUT.takes;
/** Candidates a second that an undecided cell flickers through. */
const FLICKER = 14;
/** The widest a candidate shows, in tiles, when its cell is all but decided. */
const CANDIDATE = 0.72;

/** Woods in noise cells per map cell, and how far a plant stands from its cell's centre. */
const WOODS = { scale: 0.11, stray: 0.34 };

const Piece = d.struct({
  position: d.vec3f,
  model: d.u32,
  yaw: d.f32,
  across: d.f32,
  up: d.f32,
  /** 1 for a candidate, 0 for a tile that is laid. */
  ghost: d.f32,
});

const Corner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  swatch: d.u32,
  ghost: d.f32,
});
const Seen = d.struct({ color: d.vec4f });

/** Rises past 1 and settles there, from 0 to 1. */
const overshoot = (t: number) => {
  'use gpu';
  const u = t - 1;
  return 1 + u * u * (2.6 * u + 1.6);
};

const turned = (v: d.v3f, yaw: number) => {
  'use gpu';
  const c = std.cos(yaw);
  const s = std.sin(yaw);
  return d.vec3f(v.x * c - v.z * s, v.y, v.x * s + v.z * c);
};

export interface PiecesOptions {
  readonly models: Readonly<Record<ModelName, Pick<Model, 'meshes'>>>;
  readonly rules: Rules;
  readonly wave: Collapse;
  readonly camera: CameraBase;
}

export function createPieces(root: TgpuRoot, { models, rules, wave, camera }: PiecesOptions) {
  const meshes = MODELS.map((name) => models[name].meshes[0]);
  // Each vertex knows its model, so a draw finds its group without `firstInstance`
  const pool = meshPool.create(root, {
    ...meshPool.roomFor(meshes),
    extra: { model: d.u32, swatch: d.u32 },
  });
  const drawnAs = meshes.map((mesh, model) => {
    const vertices = mesh.positions.length / 3;
    return pool.add({
      images: [],
      meshes: [
        {
          ...mesh,
          extra: {
            model: new Uint32Array(vertices).fill(model),
            swatch: Uint32Array.from({ length: vertices }, (_, i) => swatchOf(mesh.uvs[i * 2])),
          },
        },
      ],
    }).meshes[0];
  });

  /** Each variant's model, quarter turns and level. */
  const looks = root.createReadonly(
    d.arrayOf(d.vec3u, MAX_VARIANTS),
    Array.from({ length: MAX_VARIANTS }, (_, i) => {
      const variant = rules.variants[i];
      return variant
        ? d.vec3u(MODELS.indexOf(variant.tile), variant.turn, variant.level)
        : d.vec3u();
    }),
  );
  const GRASS = MODELS.indexOf('terrain-grass');
  const WATER = MODELS.indexOf('water');

  const rowsBuffer = root
    .createBuffer(d.arrayOf(Piece, ROWS))
    .$usage('storage')
    .$name('wave pieces');
  const rows = rowsBuffer.as('readonly');
  const writing = rowsBuffer.as('mutable');
  const { map, cells } = wave;

  /** The `nth` option a cell holds, counting round. */
  const optionOf = (i: number, nth: number, count: number) => {
    'use gpu';
    let left = d.u32(nth % count);
    for (let word = d.u32(0); word < WORDS; word++) {
      let bits = cells.$[i].options[word];
      const here = d.u32(std.countOneBits(bits));
      if (left >= here) {
        left -= here;
        continue;
      }
      while (left > 0) {
        bits = bits & (bits - 1);
        left--;
      }
      return word * 32 + std.firstTrailingBit(bits);
    }
    return d.u32(0);
  };

  const placed = (variant: number, at: d.v2f, across: number, up: number, ghost: number) => {
    'use gpu';
    const look = looks.$[variant];
    return Piece({
      position: d.vec3f(at.x, d.f32(look.z) * STEP, at.y),
      model: look.x,
      yaw: d.f32(look.y) * (Math.PI / 2),
      across,
      up,
      ghost,
    });
  };

  const nothing = () => {
    'use gpu';
    const row = Piece();
    row.model = NOTHING;
    return row;
  };

  const show = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const i = gid.x;
    if (i >= CELLS) return;

    let tile = nothing();
    let open = false;
    let age = d.f32(0);
    let base = d.vec3f();
    if (i < map.$.size * map.$.size) {
      const cell = wave.cellAt(i);
      const at = d.vec2f(cell) + 0.5 - d.f32(map.$.size) / 2;
      const was = cells.$[i].was;
      age = map.$.now - cells.$[i].since;

      let count = d.u32(0);
      for (let word = d.u32(0); word < WORDS; word++) {
        count += std.countOneBits(cells.$[i].options[word]);
      }
      if (count > 0 && cells.$[i].entropy === DECIDED) {
        const t = std.saturate(age / POP);
        const size = std.select(overshoot(t), 1, t >= 1);
        tile = placed(optionOf(i, 0, 1), at, std.mix(0.4, 1, size), std.max(size, 0.02), d.f32(0));
        open = tile.model === GRASS;
        base = d.vec3f(tile.position);
      } else if (was > 0 && age < SINK) {
        const left = 1 - age / SINK;
        tile = placed(was - 1, at, left, left * left, d.f32(0));
      } else if (count > 0) {
        // The fewer options are left, the larger they show
        randf.seed3(d.vec3f(d.vec2f(cell), map.$.seed));
        const tick = d.u32(map.$.now * FLICKER + randf.sample() * 64);
        const certain = 1 - std.log2(d.f32(count)) / std.log2(d.f32(rules.variants.length));
        const size = std.smoothstep(0.02, 1, certain) * CANDIDATE;
        if (size > 0.03) {
          tile = placed(optionOf(i, tick * 37, count), at, size, size, d.f32(1));
        }
      }
    }
    writing.$[i] = Piece(tile);

    for (let k = d.u32(0); k < PLANTS_PER_CELL; k++) {
      let plant = nothing();
      if (open) {
        const cell = d.vec2f(wave.cellAt(i));
        const climate = wave.climateAt(d.vec2i(cell));
        const woods = perlin2d.sample(cell * WOODS.scale + map.$.seed * 3.7) * 1.6;
        randf.seed4(d.vec4f(cell, map.$.seed, d.f32(k)));
        const wooded = std.saturate(woods - climate.y * 0.5 + 0.25);
        const grown = (age - SPROUT.after - randf.sample() * SPROUT.spread) / SPROUT.takes;
        const chance = randf.sample();
        if (chance < std.max(wooded, 0.08) && grown > 0) {
          const size = std.select(overshoot(std.saturate(grown)), 1, grown >= 1);
          const kind = randf.sample();
          // Pines stand on the hills, and between the woods lie tufts and the odd rock
          const high = std.saturate(climate.w * 0.5) > randf.sample();
          let model = std.select(d.u32(0), d.u32(1), kind > 0.6);
          if (high) model += 2;
          if (chance > wooded * 0.8) model = std.select(d.u32(4), d.u32(5), kind > 0.85);
          const stray = (d.vec2f(randf.sample(), randf.sample()) * 2 - 1) * WOODS.stray;
          const scale = std.mix(0.65, 1.05, randf.sample()) * size;
          plant = Piece({
            position: base + d.vec3f(stray.x, 0.18, stray.y),
            model: model + TILE_MODELS,
            yaw: randf.sample() * Math.PI * 2,
            across: scale,
            up: scale,
            ghost: 0,
          });
        }
      }
      writing.$[CELLS + i * PLANTS_PER_CELL + k] = Piece(plant);
    }
  });
  const showing = root.createComputePipeline({ compute: show }).$name('lay pieces');

  const seen = tgpu
    .fn(
      [d.vec3f],
      d.bool,
    )((position) => {
      'use gpu';
      return cameras.sees(cameras.current.$, position + d.vec3f(0, 0.4, 0), 1.1);
    })
    .$name('seen')
    .pipe(camera.inject());
  /** Whether a row may cast a shadow on others. Flat ground and water can't. */
  const casts = (model: number) => {
    'use gpu';
    return model !== GRASS && model !== WATER;
  };

  /** One kind of row: those from `first` on, whose models are from `model` on. */
  const kindOf = (first: number, capacity: number, model: number, count: number) => {
    const draws = drawnAs
      .slice(model, model + count)
      .map(({ indexCount, firstIndex, baseVertex }) => ({
        indexCount,
        firstIndex,
        baseVertex,
      }));
    const group = (i: number) => {
      'use gpu';
      return rows.$[first + i].model - model;
    };
    const span = () => (size * size * capacity) / CELLS;
    const shown = liveLists.create(root, {
      capacity,
      draws,
      span,
      group,
      alive: (i) => {
        'use gpu';
        const row = rows.$[first + i];
        return row.model < NOTHING && seen(row.position);
      },
      label: 'shown',
    });
    const casting = liveLists.create(root, {
      capacity,
      draws,
      span,
      group,
      alive: (i) => {
        'use gpu';
        const row = rows.$[first + i];
        return row.model < NOTHING && casts(row.model);
      },
      label: 'casting',
    });

    const drawingOf = (
      lists: liveLists.LiveLists,
      label: string,
    ): passes.Drawing<typeof Corner, d.Infer<typeof Seen>> => ({
      label,
      Vertex: Corner,
      at: (vertexIndex, instanceIndex) => {
        'use gpu';
        const slot = lists.slot(pool.extra.model(vertexIndex) - model, instanceIndex);
        const row = rows.$[first + slot];
        const vertex = meshPool.vertexAt(vertexIndex);
        const scale = d.vec3f(row.across, row.up, row.across);
        const world = turned(vertex.position * scale, row.yaw) + row.position;
        return Corner({
          position: cameras.toClip(world),
          world,
          normal: turned(vertex.normal, row.yaw),
          swatch: pool.extra.swatch(vertexIndex),
          ghost: row.ghost,
        });
      },
      pixelOf: (corner) => {
        'use gpu';
        const light = litBy(corner.world, corner.normal, corner.swatch, corner.ghost);
        return Seen({ color: d.vec4f(light, 1) });
      },
      color: passes.shaded,
      primitive: { cullMode: 'back' },
      inject: () => pool.inject(),
      indices: pool.indices,
      draw(pass) {
        for (let g = 0; g < count; g++) lists.draw(pass, g);
      },
    });

    return {
      shown,
      casting,
      drawing: drawingOf(shown, 'pieces'),
      caster: drawingOf(casting, 'pieces cast'),
    };
  };

  let size = 0;
  const kinds = [
    kindOf(0, CELLS, 0, TILE_MODELS),
    kindOf(CELLS, CELLS * PLANTS_PER_CELL, TILE_MODELS, PLANTS.length),
  ];
  const lists = kinds.flatMap(({ shown, casting }) => [shown, casting]);

  return {
    drawings: kinds.map(({ drawing }) => drawing),
    casters: kinds.map(({ caster }) => caster),

    initAsync: () => pipelines.compile([showing, ...lists]),

    /** Lays the pieces of a map `across` cells wide, and lists those that cast shadows. */
    lay(pass: TgpuComputePass, across: number) {
      size = across;
      pass.setPipeline(showing);
      pass.dispatchWorkgroups(Math.ceil((size * size) / WORKGROUP));
      for (const { casting } of kinds) casting.compact(pass);
    },

    /** Lists the pieces the camera sees. */
    cull(pass: TgpuComputePass) {
      for (const { shown } of kinds) shown.compact(pass);
    },

    destroy() {
      for (const made of [rowsBuffer, looks.buffer, pool, ...lists]) made.destroy();
    },
  };
}
