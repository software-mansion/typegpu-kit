import { tgpu, d, std } from 'typegpu';

export const RADIX_BITS = 8;
export const RADIX_SIZE = 1 << RADIX_BITS;
export const TILE_THREADS = RADIX_SIZE;
export const KEYS_PER_THREAD = 8;
export const TILE_SIZE = TILE_THREADS * KEYS_PER_THREAD;

export type RadixKeyType = d.U32 | d.I32 | d.F32;
export type SortDirection = 'ascending' | 'descending';

export const histLayout = tgpu.bindGroupLayout({
  hist: { storage: d.arrayOf(d.u32), access: 'mutable' },
});

export const shiftLayout = tgpu.bindGroupLayout({
  shift: { uniform: d.u32 },
});

export const wgHist = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), RADIX_SIZE));

export function makeDigitFn(key: (v: number) => number) {
  return function digit(v: number, shift: number): number {
    'use gpu';
    return (key(v) >>> shift) & (RADIX_SIZE - 1);
  };
}

export function makeRadixSchemas(
  keyType: RadixKeyType,
  key: (v: number) => number,
  valueType?: d.AnyWgslData,
  order = false,
) {
  const ioLayout = tgpu.bindGroupLayout({
    src: { storage: d.arrayOf(keyType), access: 'readonly' },
    dst: { storage: d.arrayOf(keyType), access: 'mutable' },
  });

  const hasPayload = valueType !== undefined;
  const payloadType = valueType ?? d.u32;

  const valuesLayout = tgpu.bindGroupLayout({
    srcVals: { storage: d.arrayOf(payloadType), access: 'readonly' },
    dstVals: { storage: d.arrayOf(payloadType), access: 'mutable' },
  });

  function writeOutput(key: number, srcIdx: number, dstIdx: number) {
    'use gpu';
    if (order) {
      // The first pass has used the low byte, so the index fits above the next one
      ioLayout.$.dst[dstIdx] = std.select(
        (srcIdx << 8) | ((key >>> 8) & 255),
        key >>> 8,
        shiftLayout.$.shift !== 0,
      );
      return;
    }
    ioLayout.$.dst[dstIdx] = key;
    if (hasPayload) {
      valuesLayout.$.dstVals[dstIdx] = std.copy(valuesLayout.$.srcVals[srcIdx]);
    }
  }

  return {
    keyType,
    ioLayout,
    valuesLayout,
    writeOutput,
    digitFn: order
      ? (v: number, _shift: number) => {
          'use gpu';
          return v & 255;
        }
      : makeDigitFn(key),
  };
}

export type RadixSchemas = ReturnType<typeof makeRadixSchemas>;

/**
 * Decides which elements a pass reads. With `skip`, the first pass leaves that key out, and the
 * number of the others lands after the tiles' counts, where the scan sums them. Later passes stop
 * there.
 */
export function makeReads(
  elementCount: number,
  numTiles: number,
  skip: number | undefined,
  count: (() => number) | undefined,
) {
  const counts = count !== undefined;
  const skips = skip !== undefined;
  const skipped = skip ?? 0;
  const keptIndex = numTiles * RADIX_SIZE;

  function limit(shift: number): number {
    'use gpu';
    let end = counts ? std.min(count!(), elementCount) : d.u32(elementCount);
    if (skips) {
      if (shift > 0) {
        end = histLayout.$.hist[keptIndex] as number;
      }
    }
    return end;
  }

  function keeps(key: number): boolean {
    'use gpu';
    // Later passes hold only kept elements, and an index packed by `order` can equal the skipped key
    return skips ? shiftLayout.$.shift !== 0 || key !== skipped : true;
  }

  // Where the end comes from storage, a kernel makes its exit uniform before a barrier
  const stops = skips || counts;
  return { needsBoundsCheck: stops || elementCount % TILE_SIZE !== 0, stops, limit, keeps };
}
