import { instrument, type InstrumentOptions } from './instrument.ts';
import { type LiveResource, track } from './metadata.ts';
import { createRecorder } from './recorder.ts';
import type { ObservationSink } from './sink.ts';

export interface Observation extends Disposable {
  /**
   * Lists the buffers and textures created since the first tool on this runtime started watching,
   * without those destroyed or collected.
   */
  liveResources(): LiveResource[];
  /** Stops reporting, and removes the patches unless another tool still uses them. */
  [Symbol.dispose](): void;
}

/**
 * Observes every WebGPU device of the runtime, sharing one set of patches with the GPU debug panel,
 * the census and other observations. Call it before requesting a device, so it sees everything the
 * device creates. Without WebGPU, it reports nothing.
 *
 * @param sink the events to receive. Frames are recorded only when it has `frame`
 * @returns an observation you dispose of to stop, in any order with the other tools
 */
export function observe(sink: ObservationSink, options: InstrumentOptions = {}): Observation {
  if (typeof GPUCommandEncoder === 'undefined') {
    return { liveResources: () => [], [Symbol.dispose]() {} };
  }

  const tracking = track(sink, options);
  const instrumentation = instrument(options);
  const recorder = createRecorder();
  let disposed = false;

  // Disposal rejects the pending capture, which ends the reports
  const report = (): Promise<void> =>
    recorder.capture().then(
      (capture) => {
        if (disposed) return undefined;
        sink.frame?.(capture);
        return report();
      },
      () => undefined,
    );
  if (sink.frame) {
    instrumentation.start(recorder);
    void report();
  }

  return {
    liveResources: tracking.liveResources,
    [Symbol.dispose]() {
      if (disposed) return;
      disposed = true;
      recorder.stop();
      instrumentation[Symbol.dispose]();
      tracking[Symbol.dispose]();
    },
  };
}
