import {
  d,
  std,
  tgpu,
  type IndirectFlag,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuComputePass,
  type TgpuReadonly,
  type TgpuRoot,
  type WithBinding,
} from 'typegpu';
import { layer } from '../passes.ts';
import * as pipelines from '../pipelines.ts';
import * as workgroup from '../workgroup.ts';
import { MOST, partsOf, type MeshPool } from './meshPool.ts';

const WORKGROUP = 256;
/** Words in a `drawIndexedIndirect` record. */
export const RECORD = 5;
/** The bits of an instance index below its part, which hold a listing entry. */
export const ENTRY_BITS = 24;
export const ENTRY_MASK = d.u32(0xffffff);

export interface CullingOptions {
  readonly pool: MeshPool;
  /** Sets the maximum number of rows. */
  readonly capacity: number;
  /** Gives the number of layers, with a visible list and draws for each. */
  readonly layers: number;
  /** Gives the number of levels of detail to tell apart. */
  readonly levels: number;
  /** Holds the number of rows, then their slots, model by model. */
  readonly listed: TgpuReadonly<d.WgslArray<d.U32>>;
  /** Returns the model a slot's row shows. */
  readonly modelOf: (slot: number) => number;
  /** Returns whether the camera injected into the configuration sees a row at a level. */
  readonly seen: (slot: number, level: number) => boolean;
  /** Reports whether a layer draws this frame, so `record` culls only those. */
  readonly active: (layer: number) => boolean;
}

/** Lists the visible rows per layer and level, with one indirect draw per part and layer. */
export interface Culling {
  /** Holds the visible slots, model by model, `capacity` of them per layer and level. */
  readonly culled: TgpuBuffer<d.WgslArray<d.U32>> & StorageFlag;
  /** Holds a `drawIndexedIndirect` record per part for each layer. */
  readonly draws: TgpuBuffer<d.WgslArray<d.U32>> & IndirectFlag & StorageFlag;
  /** Culls the first `rows` entries of the listing for every active layer. */
  record(pass: TgpuComputePass, rows: number): void;
  initAsync(compile?: pipelines.Compile): Promise<void>;
  destroy(): void;
}

/**
 * Creates two kernels that cull rows against the camera in `cfg`. The first marks visible rows and
 * counts them by block and model. The second places each after the visible rows before it, so the
 * draw order stays the listing's. Both cull every active layer and level in one dispatch, along y.
 */
export function createCulling(root: TgpuRoot, cfg: WithBinding, options: CullingOptions): Culling {
  const { pool, capacity, layers, levels, listed, modelOf, seen, active } = options;
  const blocks = Math.ceil(capacity / WORKGROUP);
  const lists = layers * levels;

  // Share one binding to leave storage slots for a kind's hooks
  const scratchBuffer = root
    .createBuffer(
      d
        .struct({
          marks: d.arrayOf(d.u32, capacity * lists),
          sums: d.arrayOf(d.u32, blocks * lists),
          counts: d.arrayOf(d.atomic(d.u32), MOST * lists),
          /** Lists the active layers. */
          order: d.arrayOf(d.u32, layers),
        })
        .$name('Scratch'),
    )
    .$usage('storage')
    .$name('culling');
  const culledBuffer = root
    .createBuffer(d.arrayOf(d.u32, capacity * lists))
    .$usage('storage')
    .$name('visible');
  const drawBuffer = root
    .createBuffer(d.arrayOf(d.u32, MOST * RECORD * layers))
    .$usage('storage', 'indirect')
    .$name('draws');

  const scratch = scratchBuffer.as('mutable');
  const culled = culledBuffer.as('mutable');
  const draws = drawBuffer.as('mutable');
  const orderAt = d.memoryLayoutOf(scratchBuffer.dataType, (each) => each.order).offset;
  const order = new Uint32Array(layers);
  const written = new Uint32Array(layers).fill(0xffffffff);

  const seenInBlock = tgpu.workgroupVar(d.atomic(d.u32));
  const seenOfModel = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const before = tgpu.workgroupVar(d.atomic(d.u32));
  const prefix = workgroup.scan(workgroup.sum(d.u32), WORKGROUP);
  const culledLayer = tgpu.privateVar(d.u32);
  const layerOf = tgpu
    .fn(
      [],
      d.u32,
    )(() => culledLayer.$)
    .$name('culled layer');

  const builtins = {
    gid: d.builtin.globalInvocationId,
    lid: d.builtin.localInvocationIndex,
    wid: d.builtin.workgroupId,
  };

  const mark = tgpu.computeFn({ workgroupSize: [WORKGROUP], in: builtins })(({ gid, lid, wid }) => {
    'use gpu';
    const at = scratch.$.order[std.intdiv(gid.y, levels)];
    const level = gid.y % levels;
    const list = at * levels + level;
    culledLayer.$ = at;
    const t = gid.x;
    if (t < listed.$[0]) {
      const slot = listed.$[t + 1];
      const model = d.u32(modelOf(slot));
      let visible = d.u32(0);
      if (seen(slot, level)) {
        visible = 1;
        std.atomicAdd(seenInBlock.$, 1);
        std.atomicAdd(seenOfModel.$[model], 1);
      }
      scratch.$.marks[list * capacity + t] = visible;
    }
    std.workgroupBarrier();

    if (lid === 0) scratch.$.sums[list * blocks + wid.x] = std.atomicLoad(seenInBlock.$);
    const here = std.atomicLoad(seenOfModel.$[lid]);
    if (here > 0) std.atomicAdd(scratch.$.counts[list * MOST + lid], here);
  });

  const place = tgpu.computeFn({ workgroupSize: [WORKGROUP], in: builtins })(({
    gid,
    lid,
    wid,
  }) => {
    'use gpu';
    const at = scratch.$.order[std.intdiv(gid.y, levels)];
    const level = gid.y % levels;
    const list = at * levels + level;
    let earlier = d.u32(0);
    for (let block = lid; block < wid.x; block += WORKGROUP) {
      earlier += scratch.$.sums[list * blocks + block];
    }
    std.atomicAdd(before.$, earlier);

    const t = gid.x;
    const listedHere = t < listed.$[0];
    let visible = d.u32(0);
    if (listedHere) visible = scratch.$.marks[list * capacity + t];
    const ahead = prefix(visible, lid);
    if (!listedHere) return;

    const slot = listed.$[t + 1];
    const to = list * capacity + std.atomicLoad(before.$) + ahead;
    if (visible === 1) culled.$[to] = slot;

    // The first row of each model writes the draws of its parts and resets its count
    const model = d.u32(modelOf(slot));
    if (t > 0 && d.u32(modelOf(listed.$[t])) === model) return;
    const count = std.atomicExchange(scratch.$.counts[list * MOST + model], 0);
    const parts = partsOf(model, level);
    for (let part = parts.x; part < parts.x + parts.y; part++) {
      const record = (at * MOST + part) * RECORD;
      draws.$[record + 1] = count;
      draws.$[record + 4] = (part << ENTRY_BITS) | to;
    }
  });

  // Each invocation reads the layer it culls for, not the layer of a pass
  const culling = cfg.with(layer, layerOf);
  const marking = culling.createComputePipeline({ compute: mark }).$name('mark');
  const placing = culling.createComputePipeline({ compute: place }).$name('place');
  const { queue } = root.device;

  /** How many parts have their mesh's ranges in the draws. */
  let drawable = 0;
  const writeRanges = () => {
    const { length } = pool.parts;
    if (length === drawable) return;
    const words = new Uint32Array(length * RECORD);
    for (const { index, mesh } of pool.parts) {
      words.set([mesh.indexCount, 0, mesh.firstIndex, mesh.baseVertex, 0], index * RECORD);
    }
    for (let k = 0; k < layers; k++) {
      queue.writeBuffer(root.unwrap(drawBuffer), k * MOST * RECORD * 4, words);
    }
    drawable = length;
  };

  return {
    culled: culledBuffer,
    draws: drawBuffer,

    record(pass, rows) {
      if (rows === 0) return;
      writeRanges();
      let count = 0;
      let same = true;
      for (let k = 0; k < layers; k++) {
        if (!active(k)) continue;
        same &&= written[count] === k;
        written[count] = k;
        order[count++] = k;
      }
      if (count === 0) return;
      if (!same) queue.writeBuffer(root.unwrap(scratchBuffer), orderAt, order, 0, count);
      const groups = Math.ceil(rows / WORKGROUP);
      pass.setPipeline(marking);
      pass.dispatchWorkgroups(groups, count * levels);
      pass.setPipeline(placing);
      pass.dispatchWorkgroups(groups, count * levels);
    },

    initAsync: (compile = pipelines.compile) => compile([marking, placing]),

    destroy() {
      scratchBuffer.destroy();
      culledBuffer.destroy();
      drawBuffer.destroy();
    },
  };
}
