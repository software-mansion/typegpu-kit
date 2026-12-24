import { declaredNames, stagesIn } from '../bindingCounts.ts';
import type { Binding, BindingKind } from '../pipelines.ts';
import { patches } from './patch.ts';
import type {
  DeviceErrorEvent,
  DeviceSink,
  PipelineEvent,
  PipelineStage,
  ResourceEvent,
} from './sink.ts';

export type Access = 'read' | 'write' | 'readwrite' | 'unknown';

export interface GpuResource {
  id: number;
  kind: 'buffer' | 'texture' | 'canvas';
  label: string;
}

export interface GpuResourceUse {
  resource: GpuResource;
  access: Access;
}

/** A created buffer or texture that is neither destroyed nor collected. */
export interface LiveResource extends Omit<ResourceEvent, 'action' | 'kind'> {
  readonly kind: 'buffer' | 'texture';
  readonly device: GPUDevice;
  readonly handle: GPUBuffer | GPUTexture;
}

export interface TrackOptions {
  /**
   * Adds `COPY_SRC` to the buffers and single-sampled textures created from now on, so a tool can
   * read them. Leaves out mappable-for-reading buffers and transient textures, which cannot have
   * it. Default false.
   */
  readonly injectCopySrc?: boolean;
  /**
   * Reports validation errors of creation calls, `finish` and `submit` with the call that caused
   * them. While on, sinks receive these errors in place of the page's own error scopes and
   * `uncapturederror` listeners. Default false.
   */
  readonly traceErrors?: boolean;
}

export interface Tracking extends Disposable {
  liveResources(): LiveResource[];
}

type Pipeline = GPUComputePipeline | GPURenderPipeline;
type PipelineDescriptor = GPUComputePipelineDescriptor | GPURenderPipelineDescriptor;
type Handle = GPUBuffer | GPUTexture;
type ErrorContext = Pick<DeviceErrorEvent, 'pass' | 'pipeline' | 'wgsl'>;

interface PipelineInfo {
  readonly id: number;
  /** Its label or entry point, or its label alone if created before the patches. */
  readonly name: string;
  readonly moduleIds: readonly (number | null)[];
  readonly wgsl: readonly string[];
}

interface Subscriber {
  readonly sink: DeviceSink;
  readonly options: TrackOptions;
  readonly device: GPUDevice | undefined;
}

interface Tracker {
  readonly subscribers: Subscriber[];
  liveResources(): LiveResource[];
  restore(): void;
}

const storageTextureAccess = {
  'write-only': 'write',
  'read-only': 'read',
  'read-write': 'readwrite',
} as const satisfies Record<GPUStorageTextureAccess, Access>;

const resources = new WeakMap<Handle, GpuResource>();
const canvases = new WeakMap<GPUCanvasContext, GpuResource>();
const viewTextures = new WeakMap<GPUTextureView, GPUTexture>();
const groupLayouts = new WeakMap<GPUBindGroupLayout, readonly GPUBindGroupLayoutEntry[]>();
const pipelineLayouts = new WeakMap<
  GPUPipelineLayout,
  readonly (GPUBindGroupLayout | null | undefined)[]
>();
const boundBy = new WeakMap<GPUBindGroup, { target: GPUBindingResource; access: Access }[]>();
const modules = new WeakMap<GPUShaderModule, { readonly id: number; readonly wgsl: string }>();
const pipelines = new WeakMap<Pipeline, PipelineInfo>();
let nextId = 0;

/** One tracker per patched target: `GPUDevice.prototype`, or a test double's own device. */
const trackers = new WeakMap<GPUDevice, Tracker>();
const listening = new WeakSet<GPUDevice>();
let untracked = 0;

const ignore = () => undefined;

/**
 * Runs `fn` without recording the encoders and objects it creates or the uploads it makes, so a
 * panel drawing with WebGPU on the profiled runtime stays out of its own measurements.
 */
export function withoutTracking<T>(fn: () => T): T {
  untracked++;
  try {
    return fn();
  } finally {
    untracked--;
  }
}

export const isTracking = () => untracked === 0;

export function meaningfulLabel(label: string | undefined): string | undefined {
  return label && label !== '<unnamed>' ? label : undefined;
}

const concerns = (subscriber: Subscriber, device: GPUDevice | undefined) =>
  !subscriber.device || !device || subscriber.device === device;

// A double's subscribers stay on its own tracker, so they are collected with it
function subscribersOf(device: GPUDevice | undefined): readonly Subscriber[] {
  const own = device && trackers.get(device);
  if (own) return own.subscribers;
  return typeof GPUDevice === 'undefined'
    ? []
    : (trackers.get(GPUDevice.prototype)?.subscribers ?? []);
}

const wants = (option: keyof TrackOptions, device?: GPUDevice) =>
  subscribersOf(device).some((each) => each.options[option] && concerns(each, device));

/** Reports whether a subscriber traces the errors of `device`, or of any device. */
export const tracesErrors = (device?: GPUDevice) => wants('traceErrors', device);

function sinksOf(kind: keyof DeviceSink, device: GPUDevice | undefined): DeviceSink[] {
  return subscribersOf(device)
    .filter((each) => each.sink[kind] && concerns(each, device))
    .map(({ sink }) => sink);
}

const errorKinds: Partial<Record<string, DeviceErrorEvent['kind']>> = {
  GPUOutOfMemoryError: 'out-of-memory',
  GPUInternalError: 'internal',
};

/** Reports the device's uncaptured errors. The listener stays, silent without subscribers. */
export function listenForErrors(device: GPUDevice) {
  if (listening.has(device) || sinksOf('error', device).length === 0) return;
  listening.add(device);
  device.addEventListener('uncapturederror', (event) => {
    const { error } = event as GPUUncapturedErrorEvent;
    const kind = errorKinds[error.constructor.name] ?? 'uncaptured';
    for (const sink of sinksOf('error', device)) sink.error?.({ message: error.message, kind });
  });
}

const debugFrame = /[\\/](?:typegpu-)?kit[\\/](?:src|dist)[\\/]debug[\\/]/;
const libraryFrame = /[\\/]node_modules[\\/].*typegpu/;

/** The first stack frame outside the kit's debug code, and outside TypeGPU where there is one. */
function findCallsite(): string | undefined {
  // V8 keeps ten frames by default, which TypeGPU's resolution alone can fill
  const limited = Error as ErrorConstructor & { stackTraceLimit?: number | undefined };
  const limit = limited.stackTraceLimit;
  limited.stackTraceLimit = 64;
  const { stack = '' } = new Error();
  limited.stackTraceLimit = limit;

  const frames = stack
    .split('\n')
    .filter((line) => /:\d+\)?$/.test(line) && !debugFrame.test(line))
    .map((line) => line.trim().replace(/^at /, ''));
  return frames.find((line) => !libraryFrame.test(line)) ?? frames[0];
}

function reportError(
  device: GPUDevice,
  operation: string,
  callsite: string | undefined,
  message: string,
  context: ErrorContext = {},
) {
  const event = { message, kind: 'validation', operation, ...(callsite && { callsite }) } as const;
  for (const sink of sinksOf('error', device)) sink.error?.({ ...event, ...context });
}

/**
 * Runs a WebGPU call in an error scope of its own while errors are traced. `failed` receives the
 * message of its error and returns what else to report.
 */
export function traced<T>(
  device: GPUDevice,
  operation: string,
  run: () => T,
  failed?: (message: string) => ErrorContext,
): T {
  if (!tracesErrors(device)) return run();

  const callsite = findCallsite();
  device.pushErrorScope('validation');
  try {
    return run();
  } finally {
    // A lost device rejects its open scopes
    device.popErrorScope().then((error) => {
      if (!error) return;
      reportError(device, operation, callsite, error.message, failed?.(error.message));
    }, ignore);
  }
}

/** The resource behind a buffer, texture or view. Undefined for samplers and unknown views. */
function resourceOf(target: GPUBindingResource): GpuResource | undefined {
  const handle = viewTextures.get(target as GPUTextureView) ?? (target as Handle);
  let resource = resources.get(handle);
  if (!resource) {
    // Test doubles have no classes, and their objects are all seen
    if (typeof GPUBuffer === 'undefined') return undefined;
    const buffer = handle instanceof GPUBuffer;
    if (!buffer && !(handle instanceof GPUTexture)) return undefined;
    resource = newResource(buffer ? 'buffer' : 'texture');
    resources.set(handle, resource);
  }
  // Pages can set a label after creation
  resource.label = meaningfulLabel(handle.label) ?? resource.label;
  return resource;
}

function newResource(kind: GpuResource['kind'], label?: string): GpuResource {
  const id = nextId++;
  const fallback = kind === 'canvas' ? kind : `${kind} ${id}`;
  return { id, kind, label: meaningfulLabel(label) ?? fallback };
}

export function usesOf(
  target: GPUBindingResource | null | undefined,
  access: Access,
): GpuResourceUse[] {
  const resource = target && resourceOf(target);
  return resource ? [{ resource, access }] : [];
}

export function usesOfBindGroup(group: GPUBindGroup | null | undefined): GpuResourceUse[] {
  const bound = (group && boundBy.get(group)) ?? [];
  return bound.flatMap(({ target, access }) => usesOf(target, access));
}

export function usesOfAttachments(descriptor: GPURenderPassDescriptor): GpuResourceUse[] {
  const depth = descriptor.depthStencilAttachment;
  const depthReadOnly = depth?.depthReadOnly && (depth.stencilReadOnly ?? true);

  return [
    ...[...descriptor.colorAttachments].flatMap((attachment) =>
      attachment
        ? [...usesOf(attachment.view, 'write'), ...usesOf(attachment.resolveTarget, 'write')]
        : [],
    ),
    ...usesOf(depth?.view, depthReadOnly ? 'read' : 'write'),
  ];
}

/** A pipeline's identity and name, without modules if created before the patches. */
export function pipelineOf(pipeline: Pipeline): PipelineInfo {
  let info = pipelines.get(pipeline);
  if (!info) {
    const name = meaningfulLabel(pipeline.label) ?? 'pipeline';
    info = { id: nextId++, name, moduleIds: [], wgsl: [] };
    pipelines.set(pipeline, info);
  }
  return info;
}

function accessOf(entry: GPUBindGroupLayoutEntry | undefined): Access {
  if (!entry) return 'unknown';
  if (entry.buffer) return entry.buffer.type === 'storage' ? 'readwrite' : 'read';
  if (entry.storageTexture)
    return storageTextureAccess[entry.storageTexture.access ?? 'write-only'];
  return 'read';
}

function bindingKind(entry: GPUBindGroupLayoutEntry): BindingKind | undefined {
  if (entry.buffer) return (entry.buffer.type ?? 'uniform') === 'uniform' ? 'uniform' : 'storage';
  if (entry.storageTexture) return 'storageTexture';
  if (entry.texture) return 'texture';
  if (entry.sampler) return 'sampler';
  if (entry.externalTexture) return 'externalTexture';
  return undefined;
}

function describeLayout(
  descriptor: PipelineDescriptor,
  wgsl: readonly string[],
): Pick<PipelineEvent, 'groups' | 'bindings'> {
  const layouts = descriptor.layout === 'auto' ? undefined : pipelineLayouts.get(descriptor.layout);
  if (!layouts) return {};

  const declared = new Map<string, string>();
  for (const code of wgsl) declaredNames(code, declared);
  const bindings: Binding[] = [];
  for (const [group, layout] of layouts.entries()) {
    for (const entry of (layout && groupLayouts.get(layout)) ?? []) {
      const kind = bindingKind(entry);
      if (!kind) continue;
      bindings.push({
        group,
        binding: entry.binding,
        name: declared.get(`${group}:${entry.binding}`) ?? `${layout!.label}.${entry.binding}`,
        kind,
        stages: stagesIn(entry.visibility),
      });
    }
  }
  return { groups: layouts.length, bindings };
}

function describeStages(descriptor: PipelineDescriptor): PipelineStage[] {
  const stages =
    'vertex' in descriptor
      ? ([
          ['vertex', descriptor.vertex],
          ['fragment', descriptor.fragment],
        ] as const)
      : ([['compute', descriptor.compute]] as const);

  return stages.flatMap(([stage, programmed]) => {
    if (!programmed) return [];
    const module = modules.get(programmed.module);
    const entryPoint =
      programmed.entryPoint ??
      module?.wgsl.match(new RegExp(`@${stage}\\b[^{]*?\\bfn\\s+(\\w+)`))?.[1];
    return [{ stage, moduleId: module?.id ?? null, ...(entryPoint && { entryPoint }) }];
  });
}

function describePipeline(descriptor: PipelineDescriptor) {
  const used = new Set(
    'vertex' in descriptor
      ? [descriptor.vertex.module, descriptor.fragment?.module]
      : [descriptor.compute.module],
  );
  used.delete(undefined);
  const known = [...used].map((module) => modules.get(module!));
  const stages = describeStages(descriptor);
  const name = meaningfulLabel(descriptor.label) ?? stages.at(-1)?.entryPoint ?? 'pipeline';
  const info: PipelineInfo = {
    id: nextId++,
    name,
    moduleIds: known.map((module) => module?.id ?? null),
    wgsl: known.flatMap((module) => module?.wgsl ?? []),
  };
  return { info, stages };
}

function reportPipeline(
  device: GPUDevice,
  async: boolean,
  descriptor: PipelineDescriptor,
  { info, stages }: ReturnType<typeof describePipeline>,
) {
  if (untracked > 0 || sinksOf('pipeline', device).length === 0) return ignore;

  const event = {
    id: info.id,
    device,
    kind: 'vertex' in descriptor ? 'render' : 'compute',
    label: descriptor.label ?? '<unnamed>',
    async,
    moduleIds: info.moduleIds,
    wgsl: info.wgsl,
    stages,
    ...describeLayout(descriptor, info.wgsl),
  } as const;
  return (status: PipelineEvent['status'], error?: string) => {
    const reported = { ...event, status, ...(error !== undefined && { error }) };
    for (const sink of sinksOf('pipeline', device)) sink.pipeline?.(reported);
  };
}

function createPipeline<P extends Pipeline>(
  device: GPUDevice,
  operation: string,
  descriptor: PipelineDescriptor,
  create: () => P,
): P {
  const described = describePipeline(descriptor);
  const { name, wgsl } = described.info;
  const report = reportPipeline(device, false, descriptor, described);
  const pipeline = traced(device, operation, create, (message) => {
    report('failed', message);
    return { pipeline: name, wgsl: wgsl.join('\n') };
  });
  pipelines.set(pipeline, described.info);
  report('created');
  return pipeline;
}

function createPipelineAsync<P extends Pipeline>(
  device: GPUDevice,
  operation: string,
  descriptor: PipelineDescriptor,
  create: () => Promise<P>,
): Promise<P> {
  const described = describePipeline(descriptor);
  const { name, wgsl } = described.info;
  const report = reportPipeline(device, true, descriptor, described);
  const tracing = tracesErrors(device);
  const callsite = tracing ? findCallsite() : undefined;
  report('pending');
  return create().then(
    (pipeline) => {
      pipelines.set(pipeline, described.info);
      report('created');
      return pipeline;
    },
    (error: GPUPipelineError) => {
      report('failed', error.message);
      if (tracing) {
        const context = { pipeline: name, wgsl: wgsl.join('\n') };
        reportError(device, operation, callsite, error.message, context);
      }
      throw error;
    },
  );
}

function withCopySrc<D extends GPUBufferDescriptor | GPUTextureDescriptor>(
  device: GPUDevice,
  descriptor: D,
): D {
  if (!wants('injectCopySrc', device)) return descriptor;

  if ('format' in descriptor) {
    const transient = 'TRANSIENT_ATTACHMENT' in GPUTextureUsage;
    if ((descriptor.sampleCount ?? 1) > 1) return descriptor;
    if (transient && descriptor.usage & GPUTextureUsage.TRANSIENT_ATTACHMENT) return descriptor;
    return { ...descriptor, usage: descriptor.usage | GPUTextureUsage.COPY_SRC };
  }
  if (descriptor.usage & GPUBufferUsage.MAP_READ) return descriptor;
  return { ...descriptor, usage: descriptor.usage | GPUBufferUsage.COPY_SRC };
}

/** Patches creation on `target`, the class's prototype or a test double's device. */
function installTracker(target: GPUDevice): Tracker {
  const { patch, restore } = patches();
  const isClass = typeof GPUDevice !== 'undefined' && target === GPUDevice.prototype;

  type Live = {
    readonly ref: WeakRef<Handle>;
    readonly device: GPUDevice;
    readonly details: Omit<ResourceEvent, keyof GpuResource | 'action'>;
  };
  const live = new Map<GpuResource, Live>();
  let sweepAt = 1024;

  const reportResource = (
    device: GPUDevice | undefined,
    resource: GpuResource,
    action: ResourceEvent['action'],
    details: Live['details'],
  ) => {
    const event = { ...resource, action, ...details };
    for (const sink of sinksOf('resource', device)) sink.resource?.(event);
  };

  function liveResources(): LiveResource[] {
    const found: LiveResource[] = [];
    for (const [resource, { ref, device, details }] of live) {
      const handle = ref.deref();
      if (handle) {
        const { id, label } = resourceOf(handle)!;
        const kind = resource.kind as LiveResource['kind'];
        found.push({ id, kind, label, ...details, device, handle });
      } else live.delete(resource);
    }
    return found;
  }

  function created(
    device: GPUDevice,
    handle: Handle,
    kind: LiveResource['kind'],
    label: string | undefined,
    details: Live['details'],
  ) {
    if (untracked > 0) return;
    const resource = newResource(kind, label);
    resources.set(handle, resource);
    live.set(resource, { ref: new WeakRef(handle), device, details });
    // Collected handles leave without notice, so drop them as the map grows
    if (live.size > sweepAt) sweepAt = Math.max(1024, liveResources().length * 2);
    reportResource(device, resource, 'created', details);
  }

  function destroyed(resource: GpuResource | undefined) {
    const entry = resource && live.get(resource);
    if (!entry) return;
    live.delete(resource);
    reportResource(entry.device, resource, 'destroyed', entry.details);
  }

  const trackDestroy = (handle: Handle) => {
    patch(handle as GPUBuffer, 'destroy', (self, args, next) => {
      destroyed(resources.get(self));
      return next(...args);
    });
  };

  const trackTexture = (texture: GPUTexture) => {
    trackDestroy(texture);
    patch(texture, 'createView', (self, args, next) => {
      const view = next(...args);
      viewTextures.set(view, self);
      return view;
    });
  };

  if (isClass) {
    trackDestroy(GPUBuffer.prototype);
    trackTexture(GPUTexture.prototype);
  }

  // React Native worker runtimes may lack the class
  if (isClass && typeof GPUCanvasContext !== 'undefined') {
    patch(GPUCanvasContext.prototype, 'getCurrentTexture', (self, args, next) => {
      const texture = next(...args);
      let resource = canvases.get(self);
      if (!resource) {
        resource = newResource('canvas', texture.label);
        canvases.set(self, resource);
        const { width, height, format, usage } = texture;
        const { device } = self.getConfiguration?.() ?? {};
        reportResource(device, resource, 'created', { width, height, format, usage });
      }
      resources.set(texture, resource);
      return texture;
    });
  }

  patch(target, 'destroy', (self, args, next) => {
    for (const [resource, { device }] of live) if (device === self) destroyed(resource);
    return next(...args);
  });

  patch(target, 'createBuffer', (self, [descriptor], next) => {
    listenForErrors(self);
    const used = withCopySrc(self, descriptor);
    const buffer = traced(self, 'createBuffer', () => next(used));
    if (!isClass) trackDestroy(buffer);
    created(self, buffer, 'buffer', used.label, { size: used.size, usage: used.usage });
    return buffer;
  });

  patch(target, 'createTexture', (self, [descriptor], next) => {
    listenForErrors(self);
    const used = withCopySrc(self, descriptor);
    const texture = traced(self, 'createTexture', () => next(used));
    if (!isClass) trackTexture(texture);
    const { width, height, format, sampleCount } = texture;
    const { usage } = used;
    created(self, texture, 'texture', used.label, { width, height, format, sampleCount, usage });
    return texture;
  });

  patch(target, 'createShaderModule', (self, [descriptor], next) => {
    listenForErrors(self);
    const { code: wgsl, label = '<unnamed>' } = descriptor;
    const module = traced(
      self,
      'createShaderModule',
      () => next(descriptor),
      () => ({ wgsl }),
    );
    const id = nextId++;
    modules.set(module, { id, wgsl });
    if (untracked === 0) {
      for (const sink of sinksOf('module', self)) {
        sink.module?.({ id, device: self, label, wgsl, module });
      }
    }
    return module;
  });

  patch(target, 'createComputePipeline', (self, [descriptor], next) =>
    createPipeline(self, 'createComputePipeline', descriptor, () => next(descriptor)),
  );
  patch(target, 'createRenderPipeline', (self, [descriptor], next) =>
    createPipeline(self, 'createRenderPipeline', descriptor, () => next(descriptor)),
  );
  patch(target, 'createComputePipelineAsync', (self, [descriptor], next) =>
    createPipelineAsync(self, 'createComputePipelineAsync', descriptor, () => next(descriptor)),
  );
  patch(target, 'createRenderPipelineAsync', (self, [descriptor], next) =>
    createPipelineAsync(self, 'createRenderPipelineAsync', descriptor, () => next(descriptor)),
  );

  // Read one-shot iterables once, and hand the device the arrays read
  patch(target, 'createBindGroupLayout', (self, [descriptor], next) => {
    const entries = [...descriptor.entries];
    const layout = traced(self, 'createBindGroupLayout', () => next({ ...descriptor, entries }));
    groupLayouts.set(layout, entries);
    return layout;
  });

  patch(target, 'createPipelineLayout', (self, [descriptor], next) => {
    const bindGroupLayouts = [...descriptor.bindGroupLayouts];
    const layout = traced(self, 'createPipelineLayout', () =>
      next({ ...descriptor, bindGroupLayouts }),
    );
    pipelineLayouts.set(layout, bindGroupLayouts);
    return layout;
  });

  patch(target, 'createBindGroup', (self, [descriptor], next) => {
    const entries = [...descriptor.entries];
    const group = traced(self, 'createBindGroup', () => next({ ...descriptor, entries }));
    const layout = groupLayouts.get(descriptor.layout);
    boundBy.set(
      group,
      entries.map(({ binding, resource }) => ({
        target: 'buffer' in resource ? resource.buffer : resource,
        access: accessOf(layout?.find((entry) => entry.binding === binding)),
      })),
    );
    return group;
  });

  return { subscribers: [], liveResources, restore };
}

/**
 * Reports what devices create to `sink`, patching each target once for all its subscribers. The
 * patches leave with the last one, in any order. With a `device`, reports that device alone, which
 * can be a test double.
 */
export function track(sink: DeviceSink, options: TrackOptions = {}, device?: GPUDevice): Tracking {
  const hasClass = typeof GPUDevice !== 'undefined';
  const target =
    device && !(hasClass && device instanceof GPUDevice) ? device : GPUDevice.prototype;
  const tracker = trackers.get(target) ?? installTracker(target);
  trackers.set(target, tracker);
  const subscriber: Subscriber = { sink, options, device };
  const { subscribers } = tracker;
  subscribers.push(subscriber);
  if (device) listenForErrors(device);

  let disposed = false;
  return {
    liveResources: tracker.liveResources,
    [Symbol.dispose]() {
      if (disposed) return;
      disposed = true;
      subscribers.splice(subscribers.indexOf(subscriber), 1);
      if (subscribers.length > 0) return;
      trackers.delete(target);
      tracker.restore();
    },
  };
}
