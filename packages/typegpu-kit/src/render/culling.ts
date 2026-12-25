import {
  d,
  std,
  tgpu,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuComputePass,
  type TgpuReadonly,
  type TgpuRoot,
  type WithBinding,
} from 'typegpu';
import * as pipelines from '../pipelines.ts';

const WORKGROUP = 256;
/** Words that hold one bit per row of a block. */
const WORDS = WORKGROUP / 32;

export interface CullingOptions {
  /** Sets the maximum number of rows. */
  readonly capacity: number;
  /** Gives the number of groups rows are listed by, such as models, 256 at most. */
  readonly groups: number;
  /** Gives the number of lists to make of the rows, such as one per layer of a shadow. */
  readonly lists: number;
  /** Holds the number of rows, then their slots, group by group. */
  readonly listed: TgpuReadonly<d.WgslArray<d.U32>>;
  /** Returns the group of the row at `slot`. @gpu */
  readonly groupOf: (slot: number) => number;
  /** Returns whether a list takes the row at `slot`. @gpu */
  readonly seen: (slot: number, list: number) => boolean;
  /**
   * Receives where a list's rows of a group start in `visible` and how many there are, to write a
   * draw from. It runs once a frame for each group with rows, visible or not.
   * @gpu
   */
  readonly found: (list: number, group: number, first: number, count: number) => void;
  /** Reports whether a list is read this frame, so `record` makes only those. @cpu */
  readonly active: (list: number) => boolean;
}

/** Lists the rows each list sees, in the order they were listed. */
export interface Culling {
  /** Holds the visible slots, group by group, from `list * capacity` on. */
  readonly visible: TgpuBuffer<d.WgslArray<d.U32>> & StorageFlag;
  /** Makes every active list from the first `rows` entries of the listing. */
  record(pass: TgpuComputePass, rows: number): void;
  initAsync(compile?: pipelines.Compile): Promise<void>;
  destroy(): void;
}

/**
 * Creates two kernels that keep the rows `seen` accepts, whatever draws them. The first marks and
 * counts them by block and group. The second places each after the ones before it, so the order
 * stays the listing's. Both make every active list in one dispatch, along y.
 */
export function createCulling(root: TgpuRoot, cfg: WithBinding, options: CullingOptions): Culling {
  const { capacity, groups, lists, listed, groupOf, seen, found, active } = options;
  const blocks = Math.ceil(capacity / WORKGROUP);

  // Share one binding to leave storage slots for a kind's hooks
  const scratchBuffer = root
    .createBuffer(
      d
        .struct({
          marks: d.arrayOf(d.u32, blocks * WORDS * lists),
          sums: d.arrayOf(d.u32, blocks * lists),
          counts: d.arrayOf(d.atomic(d.u32), groups * lists),
          /** Lists the active lists. */
          order: d.arrayOf(d.u32, lists),
        })
        .$name('Scratch'),
    )
    .$usage('storage')
    .$name('culling');
  const visibleBuffer = root
    .createBuffer(d.arrayOf(d.u32, capacity * lists))
    .$usage('storage')
    .$name('visible');

  const scratch = scratchBuffer.as('mutable');
  const visible = visibleBuffer.as('mutable');
  const orderAt = d.memoryLayoutOf(scratchBuffer.dataType, (each) => each.order).offset;
  const order = new Uint32Array(lists);
  const written = new Uint32Array(lists).fill(0xffffffff);

  const seenInBlock = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), WORDS));
  const seenOfGroup = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), groups));
  const before = tgpu.workgroupVar(d.atomic(d.u32));

  const builtins = {
    gid: d.builtin.globalInvocationId,
    lid: d.builtin.localInvocationIndex,
    wid: d.builtin.workgroupId,
  };

  const mark = tgpu.computeFn({ workgroupSize: [WORKGROUP], in: builtins })(({ gid, lid, wid }) => {
    'use gpu';
    const list = scratch.$.order[gid.y];
    const t = gid.x;
    if (t < listed.$[0]) {
      const slot = listed.$[t + 1];
      if (seen(slot, list)) {
        std.atomicOr(seenInBlock.$[lid >>> 5], d.u32(1) << (lid & 31));
        std.atomicAdd(seenOfGroup.$[d.u32(groupOf(slot))], 1);
      }
    }
    std.workgroupBarrier();

    const block = list * blocks + wid.x;
    if (lid === 0) {
      let sum = d.u32(0);
      for (const word of tgpu.unroll(std.range(WORDS))) {
        const marks = std.atomicLoad(seenInBlock.$[word]);
        scratch.$.marks[block * WORDS + word] = marks;
        sum += std.countOneBits(marks);
      }
      scratch.$.sums[block] = sum;
    }
    if (lid >= groups) return;
    const here = std.atomicLoad(seenOfGroup.$[lid]);
    if (here > 0) std.atomicAdd(scratch.$.counts[list * groups + lid], here);
  });

  const place = tgpu.computeFn({ workgroupSize: [WORKGROUP], in: builtins })(({
    gid,
    lid,
    wid,
  }) => {
    'use gpu';
    const list = scratch.$.order[gid.y];
    let earlier = d.u32(0);
    for (let block = lid; block < wid.x; block += WORKGROUP) {
      earlier += scratch.$.sums[list * blocks + block];
    }
    std.atomicAdd(before.$, earlier);
    std.workgroupBarrier();

    const t = gid.x;
    if (t >= listed.$[0]) return;
    const words = (list * blocks + wid.x) * WORDS;
    const own = scratch.$.marks[words + (lid >>> 5)] >>> (lid & 31);
    let ahead = std.countOneBits(scratch.$.marks[words + (lid >>> 5)]) - std.countOneBits(own);
    for (let word = d.u32(0); word < lid >>> 5; word++) {
      ahead += std.countOneBits(scratch.$.marks[words + word]);
    }

    const slot = listed.$[t + 1];
    const to = list * capacity + std.atomicLoad(before.$) + ahead;
    if ((own & 1) === 1) visible.$[to] = slot;

    // The first row of each group reports it and resets its count
    const group = d.u32(groupOf(slot));
    if (t > 0 && d.u32(groupOf(listed.$[t])) === group) return;
    found(list, group, to, std.atomicExchange(scratch.$.counts[list * groups + group], 0));
  });

  const marking = cfg.createComputePipeline({ compute: mark }).$name('mark');
  const placing = cfg.createComputePipeline({ compute: place }).$name('place');
  const { queue } = root.device;

  return {
    visible: visibleBuffer,

    record(pass, rows) {
      if (rows === 0) return;
      let count = 0;
      let same = true;
      for (let k = 0; k < lists; k++) {
        if (!active(k)) continue;
        same &&= written[count] === k;
        written[count] = k;
        order[count++] = k;
      }
      if (count === 0) return;
      if (!same) queue.writeBuffer(root.unwrap(scratchBuffer), orderAt, order, 0, count);
      const across = Math.ceil(rows / WORKGROUP);
      pass.setPipeline(marking);
      pass.dispatchWorkgroups(across, count);
      pass.setPipeline(placing);
      pass.dispatchWorkgroups(across, count);
    },

    initAsync: (compile = pipelines.compile) => compile([marking, placing]),

    destroy() {
      scratchBuffer.destroy();
      visibleBuffer.destroy();
    },
  };
}
