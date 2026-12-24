import { tgpu, d, std } from 'typegpu';
import { dispatchIn, flatWorkgroupIndex } from '../dispatch.ts';
import {
  histLayout,
  KEYS_PER_THREAD,
  makeReads,
  RADIX_SIZE,
  type RadixSchemas,
  shiftLayout,
  TILE_SIZE,
  TILE_THREADS,
  wgHist,
} from './schemas.ts';

interface CountOptions {
  elementCount: number;
  numTiles: number;
  subgroups?: boolean;
  skip?: number | undefined;
  count?: (() => number) | undefined;
}

const sharedEnd = tgpu.workgroupVar(d.u32);

export function makeCountKernel(
  schemas: RadixSchemas,
  { elementCount, numTiles, subgroups = true, skip, count: total }: CountOptions,
) {
  const { ioLayout, digitFn } = schemas;
  const { needsBoundsCheck, stops, limit, keeps } = makeReads(elementCount, numTiles, skip, total);
  const skips = skip !== undefined;
  const lastIndex = elementCount - 1;

  return tgpu.computeFn({
    workgroupSize: [TILE_THREADS],
    in: { ...dispatchIn, lane: d.builtin.subgroupInvocationId },
  })(({ lid, wid, numWorkgroups, lane }) => {
    const localIdx = lid.x;
    const tileId = flatWorkgroupIndex(wid, numWorkgroups);
    if (tileId >= numTiles) {
      return;
    }

    const tileBase = tileId * TILE_SIZE;
    const shift = shiftLayout.$.shift;
    const end = limit(shift);

    let reads = true;
    if (stops) {
      if (localIdx === 0) {
        sharedEnd.$ = end;
      }
      reads = tileBase < std.workgroupUniformLoad(sharedEnd.$);
    }
    if (reads) {
      for (const k of tgpu.unroll(std.range(KEYS_PER_THREAD))) {
        const globalIdx = tileBase + k * TILE_THREADS + localIdx;
        const loadIdx = needsBoundsCheck ? std.min(globalIdx, lastIndex) : globalIdx;
        const key = ioLayout.$.src[loadIdx] as number;
        const digit = digitFn(key, shift);
        const inBounds = (needsBoundsCheck ? globalIdx < end : true) && keeps(key);

        let count = std.select(d.u32(0), 1, inBounds);
        if (subgroups && std.extensionEnabled('subgroups')) {
          // Digits of high key bytes are often all equal, one atomic then replaces contended ones
          const allEqual = std.subgroupAll(digit === std.subgroupBroadcastFirst(digit));
          const merged = std.select(d.u32(0), std.subgroupAdd(count), lane === 0);
          count = std.select(count, merged, allEqual);
        }
        if (count > 0) {
          std.atomicAdd(wgHist.$[digit] as d.atomicU32, count);
        }
      }
    }
    std.workgroupBarrier();

    histLayout.$.hist[localIdx * numTiles + tileId] = std.atomicLoad(
      wgHist.$[localIdx] as d.atomicU32,
    );
    if (skips) {
      if (shift === 0 && tileId === 0 && localIdx === 0) {
        histLayout.$.hist[numTiles * RADIX_SIZE] = 0;
      }
    }
  });
}
