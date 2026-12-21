import {
  type GpuResourceUse,
  meaningfulLabel,
  pipelineOf,
  usesOf,
  usesOfAttachments,
  usesOfBindGroup,
} from './metadata.ts';
import type { Patch } from './patch.ts';

export interface BufferCopy {
  /** Names the source buffer by its label. */
  from: string;
  /** Names the destination buffer by its label. */
  to: string;
  sourceOffset: number;
  destinationOffset: number;
  bytes: number;
}

export interface GpuCommand {
  kind: 'compute' | 'render' | 'copy' | 'upload';
  name: string;
  label: string | undefined;
  /** Names the compute pass a split dispatch came from, by its label. */
  group: string | undefined;
  /** Lists the debug groups open around it, outermost first, on its encoder and its pass. */
  groups: readonly string[];
  /** Lists those of a split dispatch's `groups` open on its encoder, around the whole pass. */
  encoderGroups?: readonly string[];
  /**
   * Identifies the pass it records, shared by the dispatches of one split compute pass.
   * Undefined for copies and uploads.
   */
  pass: number | undefined;
  /**
   * Indicates one dispatch split from a compute pass, timed in its own pass. A captured pass the
   * instrumentation cannot time is split in the record alone.
   */
  split: boolean;
  pipelines: string[];
  /** Identifies each pipeline it runs, each once, as `PipelineEvent.id` does. */
  pipelineIds: number[];
  /** Numbers the pipeline of each dispatch in turn, as in `'1 2 2 '`, since names can repeat. */
  sequence?: string;
  /** Gives the WGSL of the shader modules its pipelines use, each once. */
  wgsl: string[];
  /**
   * Identifies the shader modules its pipelines use, each once, as `ModuleEvent.id` does. Null
   * stands for modules created before the patches.
   */
  moduleIds: (number | null)[];
  calls: number;
  /** Lists what its attachments, draws and dispatches use, each resource and access once. */
  uses: GpuResourceUse[];
  /** Gives the workgroup counts of a captured dispatch. Unset when it records several. */
  workgroups?: [x: number, y: number, z: number];
  /** Gives where a captured indirect dispatch reads its counts. Unset when it records several. */
  indirect?: { buffer: string; offset: number };
  /** Gives the range a captured `copyBufferToBuffer` copies. */
  copy?: BufferCopy;
  start?: bigint;
  end?: bigint;
  /**
   * Indicates whether timestamps were written, dropped because all query sets awaited readback,
   * or left to the pass's own `timestampWrites`, which leave it untimed. It is unset on devices
   * without timestamp queries.
   */
  timestamps?: 'written' | 'dropped' | 'own';
}

/** These hooks receive instrumented WebGPU events. The recorder implements them. */
export interface InstrumentHooks {
  /** Reports whether the current frame is being captured. */
  capturing(): boolean;
  /** Asked as each compute pass begins, so a recorder can split only some frames. */
  splitComputePasses(): boolean;
  /** Notes a requested device and whether it has `timestamp-query`. */
  deviceRequested(timestampQuery: boolean): void;
  /** Starts a frame at `timestamp`, in milliseconds. */
  frameStarted(timestamp: number): void;
  /** Adds `ms` of CPU time under `name` to the current frame. */
  callbackTimed(name: string, ms: number): void;
  /** Reports submitted commands before their timestamps arrive. */
  submitted(commands: GpuCommand[]): void;
  /**
   * Reports submitted commands after filling their `start` and `end` times, or without them when
   * reading the timestamps failed.
   */
  timed(commands: GpuCommand[]): void;
}

export type PassEncoder = GPUComputePassEncoder | GPURenderPassEncoder;

/** Where an encoder records its commands. */
export interface Recording {
  /** Reports whether its frame is captured, which records what commands use. */
  capturing(): boolean;
  readonly commands: GpuCommand[];
  /** Debug groups open on the encoder, outermost first. */
  readonly groups: string[];
}

interface PassState {
  readonly recording: Recording;
  entry: GpuCommand;
  /** Whether each dispatch gets a command of its own, though they share the pass. */
  readonly divided: boolean;
  /** Debug groups open on the pass, outermost first. */
  readonly groups: string[];
  pipeline: GPUComputePipeline | GPURenderPipeline | undefined;
  /** The pipeline `entry` last listed. */
  listed: GPUComputePipeline | GPURenderPipeline | undefined;
  bindGroups: (GPUBindGroup | null | undefined)[];
  vertexBuffers: (GPUBuffer | null | undefined)[];
  indexBuffer: GPUBuffer | undefined;
  /** Whether a binding changed since `entry` last listed them. */
  rebound: boolean;
}

interface BundleRecord {
  calls: number;
  pipelines: string[];
  pipelineIds: number[];
  wgsl: string[];
  moduleIds: (number | null)[];
  uses: GpuResourceUse[];
}

interface BundleEncoderState {
  pipeline: GPURenderPipeline | undefined;
  bindGroups: (GPUBindGroup | null | undefined)[];
  vertexBuffers: (GPUBuffer | null | undefined)[];
  indexBuffer: GPUBuffer | undefined;
  rebound: boolean;
  record: BundleRecord;
}

const passes = new WeakMap<PassEncoder, PassState>();
const bundleEncoders = new WeakMap<GPURenderBundleEncoder, BundleEncoderState>();
const renderBundles = new WeakMap<GPURenderBundle, BundleRecord>();

/** Numbers passes so the dispatches split from one pass share its number. */
let passCount = 0;
export const nextPass = () => ++passCount;

export function command(
  kind: GpuCommand['kind'],
  name: string,
  label?: string,
  group?: string,
): GpuCommand {
  return {
    kind,
    name,
    label: meaningfulLabel(label),
    group: meaningfulLabel(group),
    groups: [],
    pass: undefined,
    split: false,
    pipelines: [],
    pipelineIds: [],
    wgsl: [],
    moduleIds: [],
    calls: 0,
    uses: [],
  };
}

export function renderCommand(recording: Recording, descriptor: GPURenderPassDescriptor) {
  const entry = command('render', 'render pass', descriptor.label);
  entry.groups = recording.groups.slice();
  entry.pass = nextPass();
  if (recording.capturing()) addUses(entry, usesOfAttachments(descriptor));
  return entry;
}

export function splitCommand(
  label: string | undefined,
  pass: number,
  encoderGroups: readonly string[],
  groups: readonly string[] = [],
): GpuCommand {
  return {
    ...command('compute', 'compute pass', undefined, label),
    groups: [...encoderGroups, ...groups],
    encoderGroups,
    pass,
    split: true,
  };
}

export const uploadCommand = (name: string, target: GPUBuffer | GPUTexture): GpuCommand => ({
  ...command('upload', name),
  uses: usesOf(target, 'write'),
});

/** Records a begun pass as `entry`, or `divided` into a command per dispatch. */
export function trackPass<P extends PassEncoder>(
  recording: Recording,
  entry: GpuCommand,
  pass: P,
  divided = false,
): P {
  recording.commands.push(entry);
  passes.set(pass, {
    recording,
    entry,
    divided,
    groups: [],
    pipeline: undefined,
    listed: undefined,
    bindGroups: [],
    vertexBuffers: [],
    indexBuffer: undefined,
    rebound: false,
  });
  return pass;
}

function addOnce<T>(list: T[], items: readonly T[]) {
  for (const item of items) if (!list.includes(item)) list.push(item);
}

function addUses(entry: { uses: GpuResourceUse[] }, uses: readonly GpuResourceUse[]) {
  for (const use of uses) {
    const known = entry.uses.some(
      ({ resource, access }) => resource === use.resource && access === use.access,
    );
    if (!known) entry.uses.push(use);
  }
}

function divide(state: PassState) {
  const { recording, entry, groups } = state;
  if (entry.calls > 0) {
    const { group, pass, timestamps } = entry;
    state.entry = splitCommand(group, pass!, recording.groups.slice());
    if (timestamps) state.entry.timestamps = timestamps;
    state.listed = undefined;
    state.rebound = true;
    recording.commands.push(state.entry);
  }
  state.entry.groups = [...recording.groups, ...groups];
}

/**
 * Counts a draw or dispatch, with the pipeline and bindings the pass holds as it runs.
 *
 * @returns its command while the frame is captured
 */
function called(pass: PassEncoder, indirect?: GPUBuffer): GpuCommand | undefined {
  const state = passes.get(pass);
  if (!state) return undefined;
  if (state.divided) divide(state);

  const { recording, entry, pipeline } = state;
  const capturing = recording.capturing();
  entry.calls++;
  if (pipeline) {
    const { id, name, moduleIds, wgsl } = pipelineOf(pipeline);
    if (entry.kind === 'compute') entry.sequence = `${entry.sequence ?? ''}${id} `;
    if (pipeline !== state.listed) {
      state.listed = pipeline;
      addOnce(entry.pipelines, [name]);
      addOnce(entry.pipelineIds, [id]);
      // Only a capture shows the WGSL
      if (capturing) {
        addOnce(entry.wgsl, wgsl);
        addOnce(entry.moduleIds, moduleIds);
      }
    }
  }
  if (!capturing) return undefined;

  if (state.rebound) {
    state.rebound = false;
    for (const group of state.bindGroups) addUses(entry, usesOfBindGroup(group));
    for (const buffer of state.vertexBuffers) addUses(entry, usesOf(buffer, 'read'));
    addUses(entry, usesOf(state.indexBuffer, 'read'));
  }
  addUses(entry, usesOf(indirect, 'read'));
  return entry;
}

function rebind(pass: PassEncoder, change: (state: PassState) => void) {
  const state = passes.get(pass);
  if (!state?.recording.capturing()) return;
  change(state);
  state.rebound = true;
}

function describeDispatch(
  entry: GpuCommand | undefined,
  dispatch: Pick<GpuCommand, 'workgroups' | 'indirect'>,
) {
  if (!entry) return;
  delete entry.workgroups;
  delete entry.indirect;
  if (entry.calls === 1) Object.assign(entry, dispatch);
}

function patchBindings(patch: Patch, target: PassEncoder) {
  patch(target, 'setPipeline', (self, [pipeline], next) => {
    const state = passes.get(self);
    if (state) state.pipeline = pipeline;
    return next(pipeline as never);
  });

  patch(target, 'setBindGroup', (self, args, next) => {
    rebind(self, ({ bindGroups }) => {
      bindGroups[args[0]] = args[1];
    });
    return next(...args);
  });
}

/** Records the calls of compute passes, on their prototype or one pass. */
export function patchComputePass(patch: Patch, target: GPUComputePassEncoder) {
  patchBindings(patch, target);

  patch(target, 'pushDebugGroup', (self, [group], next) => {
    passes.get(self)?.groups.push(group);
    return next(group);
  });

  patch(target, 'popDebugGroup', (self, args, next) => {
    passes.get(self)?.groups.pop();
    return next(...args);
  });

  patch(target, 'dispatchWorkgroups', (self, args, next) => {
    const [x, y = 1, z = 1] = args;
    describeDispatch(called(self), { workgroups: [x, y, z] });
    return next(...args);
  });

  patch(target, 'dispatchWorkgroupsIndirect', (self, args, next) => {
    const entry = called(self, args[0]);
    if (entry) {
      const [{ resource }] = usesOf(args[0], 'read');
      describeDispatch(entry, { indirect: { buffer: resource.label, offset: args[1] } });
    }
    return next(...args);
  });
}

/** Records the calls of render passes, on their prototype or one pass. */
export function patchRenderPass(patch: Patch, target: GPURenderPassEncoder) {
  patchBindings(patch, target);

  patch(target, 'setVertexBuffer', (self, args, next) => {
    rebind(self, ({ vertexBuffers }) => {
      vertexBuffers[args[0]] = args[1];
    });
    return next(...args);
  });

  patch(target, 'setIndexBuffer', (self, args, next) => {
    rebind(self, (state) => {
      state.indexBuffer = args[0];
    });
    return next(...args);
  });

  patch(target, 'draw', (self, args, next) => {
    called(self);
    return next(...args);
  });

  patch(target, 'drawIndexed', (self, args, next) => {
    called(self);
    return next(...args);
  });

  patch(target, 'drawIndirect', (self, args, next) => {
    called(self, args[0]);
    return next(...args);
  });

  patch(target, 'drawIndexedIndirect', (self, args, next) => {
    called(self, args[0]);
    return next(...args);
  });

  patch(target, 'executeBundles', (self, [bundles], next) => {
    const list = Array.isArray(bundles) ? bundles : [...bundles];
    // Bundles bring their own state and leave the pass without any
    const state = passes.get(self);
    if (state) {
      state.pipeline = undefined;
      state.listed = undefined;
      Object.assign(state, { bindGroups: [], vertexBuffers: [], indexBuffer: undefined });
      const { recording, entry } = state;
      const capturing = recording.capturing();
      let trackedCalls = 0;
      for (const bundle of list) {
        const record = renderBundles.get(bundle);
        if (!record) continue;
        trackedCalls += record.calls;
        addOnce(entry.pipelines, record.pipelines);
        addOnce(entry.pipelineIds, record.pipelineIds);
        if (capturing) {
          addOnce(entry.wgsl, record.wgsl);
          addOnce(entry.moduleIds, record.moduleIds);
          addUses(entry, record.uses);
        }
      }
      entry.calls += trackedCalls || (list.length > 0 ? 1 : 0);
    }
    return next(list);
  });
}

/** Tracks draws and resources encoded into a render bundle until `finish()`. */
export function trackRenderBundleEncoder<E extends GPURenderBundleEncoder>(encoder: E): E {
  bundleEncoders.set(encoder, {
    pipeline: undefined,
    bindGroups: [],
    vertexBuffers: [],
    indexBuffer: undefined,
    rebound: false,
    record: { calls: 0, pipelines: [], pipelineIds: [], wgsl: [], moduleIds: [], uses: [] },
  });
  return encoder;
}

function recordBundleDraw(encoder: GPURenderBundleEncoder, indirect?: GPUBuffer) {
  const state = bundleEncoders.get(encoder);
  if (!state) return;
  const { record, pipeline } = state;
  record.calls++;
  if (pipeline) {
    const { id, name, moduleIds, wgsl } = pipelineOf(pipeline);
    addOnce(record.pipelines, [name]);
    addOnce(record.pipelineIds, [id]);
    addOnce(record.wgsl, wgsl);
    addOnce(record.moduleIds, moduleIds);
  }
  if (state.rebound) {
    state.rebound = false;
    for (const group of state.bindGroups) addUses(record, usesOfBindGroup(group));
    for (const buffer of state.vertexBuffers) addUses(record, usesOf(buffer, 'read'));
    addUses(record, usesOf(state.indexBuffer, 'read'));
  }
  addUses(record, usesOf(indirect, 'read'));
}

/** Records pipelines, bindings and draws encoded into render bundles. */
export function patchRenderBundleEncoder(patch: Patch, target: GPURenderBundleEncoder) {
  patch(target, 'setPipeline', (self, [pipeline], next) => {
    const state = bundleEncoders.get(self);
    if (state) state.pipeline = pipeline;
    return next(pipeline);
  });

  patch(target, 'setBindGroup', (self, args, next) => {
    const state = bundleEncoders.get(self);
    if (state) {
      state.bindGroups[args[0]] = args[1];
      state.rebound = true;
    }
    return next(...args);
  });

  patch(target, 'setVertexBuffer', (self, args, next) => {
    const state = bundleEncoders.get(self);
    if (state) {
      state.vertexBuffers[args[0]] = args[1];
      state.rebound = true;
    }
    return next(...args);
  });

  patch(target, 'setIndexBuffer', (self, args, next) => {
    const state = bundleEncoders.get(self);
    if (state) {
      state.indexBuffer = args[0];
      state.rebound = true;
    }
    return next(...args);
  });

  patch(target, 'draw', (self, args, next) => {
    recordBundleDraw(self);
    return next(...args);
  });

  patch(target, 'drawIndexed', (self, args, next) => {
    recordBundleDraw(self);
    return next(...args);
  });

  patch(target, 'drawIndirect', (self, args, next) => {
    recordBundleDraw(self, args[0]);
    return next(...args);
  });

  patch(target, 'drawIndexedIndirect', (self, args, next) => {
    recordBundleDraw(self, args[0]);
    return next(...args);
  });

  patch(target, 'finish', (self, args, next) => {
    const bundle = next(...args);
    const state = bundleEncoders.get(self);
    if (state) renderBundles.set(bundle, state.record);
    return bundle;
  });
}

const copy = (name: string, ...uses: GpuResourceUse[][]): GpuCommand => ({
  ...command('copy', name),
  uses: uses.flat(),
});

function bufferCopy(args: Parameters<GPUCommandEncoder['copyBufferToBuffer']>): GpuCommand {
  // The overload without offsets has the destination second
  const [source, sourceOffset, destination, destinationOffset, size] = (
    typeof args[1] === 'number' ? args : [args[0], 0, args[1], 0, args[2]]
  ) as [GPUBuffer, number, GPUBuffer, number, number?];
  const uses = [...usesOf(source, 'read'), ...usesOf(destination, 'write')];
  const [from, to] = uses.map(({ resource }) => resource.label);
  const bytes = size ?? source.size - sourceOffset;
  return {
    ...command('copy', 'copyBufferToBuffer'),
    uses,
    copy: { from, to, sourceOffset, destinationOffset, bytes },
  };
}

/** Records the copies and debug groups of encoders, on their prototype or one encoder. */
export function patchEncoder(
  patch: Patch,
  target: GPUCommandEncoder,
  recordingOf: (encoder: GPUCommandEncoder) => Recording | undefined,
) {
  const copied = (encoder: GPUCommandEncoder, describe: () => GpuCommand) => {
    const recording = recordingOf(encoder);
    if (recording?.capturing()) recording.commands.push(describe());
  };

  patch(target, 'pushDebugGroup', (self, [group], next) => {
    recordingOf(self)?.groups.push(group);
    return next(group);
  });

  patch(target, 'popDebugGroup', (self, args, next) => {
    recordingOf(self)?.groups.pop();
    return next(...args);
  });

  patch(target, 'copyBufferToBuffer', (self, args, next) => {
    copied(self, () => bufferCopy(args));
    return next(...args);
  });

  patch(target, 'copyBufferToTexture', (self, args, next) => {
    copied(self, () =>
      copy('copyBufferToTexture', usesOf(args[0].buffer, 'read'), usesOf(args[1].texture, 'write')),
    );
    return next(...args);
  });

  patch(target, 'copyTextureToBuffer', (self, args, next) => {
    copied(self, () =>
      copy('copyTextureToBuffer', usesOf(args[0].texture, 'read'), usesOf(args[1].buffer, 'write')),
    );
    return next(...args);
  });

  patch(target, 'copyTextureToTexture', (self, args, next) => {
    copied(self, () =>
      copy(
        'copyTextureToTexture',
        usesOf(args[0].texture, 'read'),
        usesOf(args[1].texture, 'write'),
      ),
    );
    return next(...args);
  });

  patch(target, 'clearBuffer', (self, args, next) => {
    copied(self, () => copy('clearBuffer', usesOf(args[0], 'write')));
    return next(...args);
  });
}

/** Reports the uploads of queues, on their prototype or one queue. */
export function patchUploads(
  patch: Patch,
  target: GPUQueue,
  uploaded: (name: string, target: GPUBuffer | GPUTexture) => void,
) {
  patch(target, 'writeBuffer', (_self, args, next) => {
    uploaded('writeBuffer', args[0]);
    return next(...args);
  });

  patch(target, 'writeTexture', (_self, args, next) => {
    uploaded('writeTexture', args[0].texture);
    return next(...args);
  });

  patch(target, 'copyExternalImageToTexture', (_self, args, next) => {
    uploaded('copyExternalImageToTexture', args[1].texture);
    return next(...args);
  });
}
