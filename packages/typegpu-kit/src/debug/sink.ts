import type { Binding } from '../pipelines.ts';
import type { GpuResource } from './metadata.ts';
import type { FrameCapture } from './recorder.ts';

/** Reports a shader module. Ids are unique across devices, modules, pipelines and resources. */
export interface ModuleEvent {
  readonly id: number;
  readonly device: GPUDevice;
  readonly label: string;
  readonly wgsl: string;
  readonly module: GPUShaderModule;
}

export interface PipelineStage {
  readonly stage: 'compute' | 'vertex' | 'fragment';
  /** Names the stage's `ModuleEvent`. Null for a module created before observation. */
  readonly moduleId: number | null;
  readonly entryPoint?: string;
}

/**
 * Reports a pipeline as its creation proceeds. An asynchronous one is `'pending'`, then
 * `'created'` or `'failed'`, under one id. A synchronous one is `'created'` at once, and `'failed'`
 * after it only while `traceErrors` is on.
 */
export interface PipelineEvent {
  readonly id: number;
  readonly device: GPUDevice;
  readonly kind: 'compute' | 'render';
  readonly label: string;
  readonly async: boolean;
  readonly status: 'pending' | 'created' | 'failed';
  readonly error?: string;
  /** Lists each module once. Null for a module created before observation. */
  readonly moduleIds: readonly (number | null)[];
  /** Gives the WGSL of each known module, in the order of `moduleIds`. */
  readonly wgsl: readonly string[];
  readonly stages: readonly PipelineStage[];
  /** Counts the bind groups in its layout. Unset for `'auto'` and unknown layouts. */
  readonly groups?: number;
  /** Lists the entries of its bind group layouts. Unset for `'auto'` and unknown layouts. */
  readonly bindings?: readonly Binding[];
}

/** Reports a buffer or texture, and each canvas once, at its first frame. */
export interface ResourceEvent {
  readonly id: number;
  readonly kind: GpuResource['kind'];
  readonly label: string;
  readonly action: 'created' | 'destroyed';
  readonly size?: number;
  readonly width?: number;
  readonly height?: number;
  readonly format?: GPUTextureFormat;
  readonly sampleCount?: number;
  readonly usage?: number;
}

export interface DeviceErrorEvent {
  readonly message: string;
  /** Tells a `'validation'` error traced to its call from an `'uncaptured'` one. */
  readonly kind: 'validation' | 'out-of-memory' | 'internal' | 'uncaptured';
  /** Names the WebGPU method that failed. */
  readonly operation?: string;
  /** Gives the stack frame that called it, outside the kit's debug code and TypeGPU. */
  readonly callsite?: string;
  /** Names the pass a `finish` or `submit` error blames, while frames are recorded. */
  readonly pass?: string;
  readonly pipeline?: string;
  readonly wgsl?: string;
}

/** Receives what devices create and the errors they report. */
export interface DeviceSink {
  module?(event: ModuleEvent): void;
  pipeline?(event: PipelineEvent): void;
  resource?(event: ResourceEvent): void;
  error?(event: DeviceErrorEvent): void;
}

/** Receives what observed devices create, run and report. Give it only the events you read. */
export interface ObservationSink extends DeviceSink {
  /**
   * Receives captured frames. Each capture starts once the last one's timestamps are back, so
   * frames between them pass unreported. Captures split compute passes per dispatch.
   */
  frame?(capture: FrameCapture): void;
}
