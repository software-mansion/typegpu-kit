import { d, type TgpuRoot } from 'typegpu';
import { identityOf, onSettle, type Frame, type Outcome } from './frames.ts';

interface StagingOptions {
  /** Sets each staging buffer's size in bytes, a multiple of 4. */
  readonly size: number;
  readonly slots: number;
  /** Records what fills the first `size` bytes of a staging buffer. */
  readonly record: (encoder: GPUCommandEncoder, staged: GPUBuffer, size: number) => void;
  /** Receives slot `i`'s bytes, valid only until it returns and the slot is free again. */
  readonly read: (i: number, mapped: ArrayBuffer) => void;
  /** Receives a mapping rejection or an error from `read` for slot `i`, unless destroyed. */
  readonly failed: (i: number, error: unknown) => void;
  /** Reports a slot whose copy was never submitted. Default none. */
  readonly dropped?: (i: number) => void;
}

/** Copies into staging buffers in turn, and maps each once its encoder submits. */
export function staging(root: TgpuRoot, options: StagingOptions) {
  const { size, slots, record, read, failed, dropped } = options;
  const mapping = Symbol('mapping');
  const sizes = new Float64Array(slots);
  const owners: (object | typeof mapping | undefined)[] = Array.from(
    { length: slots },
    () => undefined,
  );
  const taken = new WeakSet<object>();
  let destroyed = false;

  // MAP_READ permits only COPY_DST alongside it. Allocate all buffers at setup so steady frames
  // create nothing
  const buffers = Array.from({ length: slots }, () =>
    root.unwrap(root.createBuffer(d.arrayOf(d.u32, size / 4)).$addFlags(GPUBufferUsage.MAP_READ)),
  );

  const settles = buffers.map((buffer, i) => {
    const unmap = () => {
      if (destroyed) return;
      try {
        read(i, buffer.getMappedRange(0, sizes[i]));
      } catch (error) {
        failed(i, error);
      } finally {
        if (!destroyed) buffer.unmap();
        owners[i] = undefined;
      }
    };

    const reject = (error: unknown) => {
      if (destroyed) return; // destroying a buffer rejects its pending map
      owners[i] = undefined;
      failed(i, error);
    };

    return (outcome: Outcome) => {
      if (destroyed || !owners[i]) return;
      if (outcome === 'submitted') {
        owners[i] = mapping;
        buffer.mapAsync(GPUMapMode.READ, 0, sizes[i]).then(unmap, reject);
      } else {
        owners[i] = undefined;
        dropped?.(i);
      }
    };
  });

  return {
    /** Returns a free slot at most once per tick, including all its views. */
    take(frame: Frame) {
      const owner = identityOf(frame);
      if (destroyed || taken.has(owner)) return -1;
      taken.add(owner);
      return owners.indexOf(undefined);
    },

    /** Fills slot `i` with `bytes` bytes and reads it after the submit. */
    copy(frame: Frame, i: number, bytes = size) {
      record(root.unwrap(frame.encoder), buffers[i], bytes);
      sizes[i] = bytes;
      owners[i] = identityOf(frame);
      onSettle(frame, settles[i]);
    },

    destroy() {
      destroyed = true;
      for (const buffer of buffers) buffer.destroy();
    },
  };
}
