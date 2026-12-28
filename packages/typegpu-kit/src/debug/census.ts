/**
 * Counts pipelines, their bindings per stage, and late compiles.
 *
 * @module
 */

import type { TgpuRoot } from 'typegpu';
import { overflowing } from '../bindingCounts.ts';
import type { Binding, BindingsOptions, Overflow } from '../pipelines.ts';
import { track } from './metadata.ts';

export interface CensusEntry {
  readonly label: string;
  readonly kind: 'render' | 'compute';
  /** Reports whether an asynchronous call created the pipeline, as warm-up does. */
  readonly async: boolean;
  /**
   * Reports whether the pipeline was created synchronously after `warm()`, during a frame instead
   * of warm-up.
   */
  readonly late: boolean;
  readonly wgslBytes: number;
  /** Counts the bind groups in the pipeline's layout, including TypeGPU's automatic group. */
  readonly groups: number;
  /**
   * Lists every entry of the pipeline's bind group layouts with the stages its visibility names,
   * as `pipelines.bindingsOf` does.
   */
  readonly bindings: readonly Binding[];
  /** Lists each stage and kind over its limit. Empty when the pipeline fits. */
  readonly over: readonly Overflow[];
}

export interface Options {
  /**
   * Sets the limits to compare with, such as `root.device.limits`. Default the minimums WebGPU
   * guarantees: 4 bind groups, 8 storage buffers, 12 uniform buffers, 16 textures, 16 samplers and
   * 4 storage textures per stage.
   */
  readonly limits?: BindingsOptions['limits'] & { readonly maxBindGroups?: number };
}

export interface Census extends Disposable {
  /** Lists every pipeline created so far, in creation order. */
  readonly pipelines: readonly CensusEntry[];
  /** Counts the shader modules created so far. */
  readonly modules: number;
  /** Sums the WGSL length of every shader module created so far, in characters. */
  readonly wgslBytes: number;
  /** Lists pipelines created synchronously after `warm()`. */
  readonly late: readonly CensusEntry[];
  /** Lists pipelines with a stage over its limits, or more bind groups than allowed. */
  readonly overBudget: readonly CensusEntry[];
  /** Marks warm-up complete. Later synchronous compilations count as `late`. */
  warm(): void;
  /** Stops counting, and restores the device's methods unless another tool watches them. */
  destroy(): void;
}

/**
 * Watches the device's creation methods to count shader modules, pipelines and the bindings in each
 * pipeline's layout, until destroyed. It shares its patches with the GPU debug panel. Create it right after the root, before anything compiles, so
 * it sees every layout.
 *
 * @returns counts that grow as pipelines compile, until you destroy it
 */
export function create(root: TgpuRoot, options: Options = {}): Census {
  const { limits = {} } = options;
  const maxBindGroups = limits.maxBindGroups ?? 4;
  const pipelines: CensusEntry[] = [];
  let modules = 0;
  let wgslBytes = 0;
  let warmed = false;

  const tracking = track(
    {
      module({ wgsl }) {
        modules += 1;
        wgslBytes += wgsl.length;
      },
      pipeline({ label, kind, async, status, wgsl, groups = 0, bindings = [] }) {
        // Each pipeline once, as its creation starts
        if (status !== (async ? 'pending' : 'created')) return;
        pipelines.push({
          label,
          kind,
          async,
          late: warmed && !async,
          wgslBytes: wgsl.reduce((sum, code) => sum + code.length, 0),
          groups,
          bindings,
          over: overflowing(bindings, limits),
        });
      },
    },
    {},
    root.device,
  );
  const destroy = () => tracking[Symbol.dispose]();

  return {
    pipelines,

    get modules() {
      return modules;
    },

    get wgslBytes() {
      return wgslBytes;
    },

    get late() {
      return pipelines.filter((entry) => entry.late);
    },

    get overBudget() {
      return pipelines.filter((entry) => entry.over.length > 0 || entry.groups > maxBindGroups);
    },

    warm() {
      warmed = true;
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
}
