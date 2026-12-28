import { tgpu, type TgpuRoot } from 'typegpu';
import { create, globals } from 'webgpu';
import { withoutTracking } from '../debug/metadata.ts';

// Retain each Dawn instance because dawn.node frees it when its JS object is collected
const instances = new Map<string, GPU>();
const instanceOf = (dawn: readonly string[]) => {
  const key = dawn.join('\n');
  let gpu = instances.get(key);
  if (!gpu) instances.set(key, (gpu = create([...dawn])));
  return gpu;
};

/** The flags of each live root, whose latest `navigator.gpu` answers with. */
const users: (readonly string[])[] = [];
let restoreGlobals: (() => void) | undefined;

/**
 * Installs Dawn's WebGPU globals, before any device is requested.
 *
 * @returns a release that restores the globals once nothing uses them
 */
function useDawnGlobals(dawn: readonly string[]): () => void {
  const user = [...dawn];
  users.push(user);
  const release = () => {
    users.splice(users.indexOf(user), 1);
    if (users.length > 0) return;
    restoreGlobals?.();
    restoreGlobals = undefined;
  };
  if (restoreGlobals) return release;

  const navigator = globalThis.navigator;
  const gpu = Object.getOwnPropertyDescriptor(navigator, 'gpu');
  const descriptors = Object.keys(globals).map((name) => ({
    name,
    descriptor: Object.getOwnPropertyDescriptor(globalThis, name),
  }));
  restoreGlobals = () => {
    for (const { name, descriptor } of descriptors) {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor);
      else Reflect.deleteProperty(globalThis, name);
    }
    if (gpu) Object.defineProperty(navigator, 'gpu', gpu);
    else Reflect.deleteProperty(navigator, 'gpu');
  };
  Object.assign(globalThis, globals);
  // TypeGPU reads WGSL language features such as immediates from navigator.gpu
  Object.defineProperty(navigator, 'gpu', {
    get: () => instanceOf(users.at(-1)!),
    configurable: true,
  });
  return release;
}

export interface DawnRootOptions {
  /** Requires device features. Throws if the adapter lacks any. Default none. */
  readonly features?: readonly GPUFeatureName[];
  /**
   * Enables features when the adapter supports them. Check availability in `device.features`.
   * Default none.
   */
  readonly optionalFeatures?: readonly GPUFeatureName[];
  /**
   * Sets required device limits, as in `requestDevice.requiredLimits`. Default the adapter
   * defaults.
   */
  readonly limits?: Record<string, GPUSize64>;
  /**
   * Passes flags to `webgpu.create`, such as `'backend=null'` to validate without a GPU. Each
   * set of flags uses a separate Dawn instance. Default none.
   */
  readonly dawn?: readonly string[];
}

export interface DawnRoot extends Disposable {
  /** Provides a TypeGPU root on the device. Its own `destroy` leaves the device alive. */
  readonly root: TgpuRoot;
  /** Settles the device and returns its uncaptured WebGPU errors so far, then clears them. */
  takeErrors(): Promise<string[]>;
  /** Destroys the device, and restores the globals once no other Dawn root needs them. */
  destroy(): void;
}

/**
 * Waits for the submitted work by mapping a buffer copied after it. Unlike a pending
 * `onSubmittedWorkDone`, a pending map keeps a Node process on dawn.node from exiting.
 *
 * @returns a promise that rejects if the device is lost
 */
export async function settleDevice(device: GPUDevice): Promise<void> {
  const { COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
  const staging = withoutTracking(() => {
    const source = device.createBuffer({ size: 4, usage: COPY_SRC });
    const copied = device.createBuffer({ size: 4, usage: COPY_DST | MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, copied, 0, 4);
    device.queue.submit([encoder.finish()]);
    source.destroy();
    return copied;
  });
  try {
    await staging.mapAsync(GPUMapMode.READ);
  } finally {
    staging.destroy();
  }
}

/**
 * Creates a root on a dawn.node device, outside any test runner. WebGPU globals stay installed
 * until the last root is destroyed. To observe the device, call `observe` from
 * `@typegpu/kit/debug/recording` right after, before the root creates anything, and ask for
 * `'timestamp-query'` in `optionalFeatures` for times.
 *
 * @returns the root and its errors, which you destroy when done
 */
export async function createDawnRoot(options: DawnRootOptions = {}): Promise<DawnRoot> {
  const { features = [], optionalFeatures = [], limits, dawn = [] } = options;
  const release = useDawnGlobals(dawn);
  let device: GPUDevice;
  try {
    const adapter = await instanceOf(dawn).requestAdapter();
    if (!adapter) throw new Error('No WebGPU adapter.');

    const missing = features.filter((feature) => !adapter.features.has(feature));
    if (missing.length > 0) {
      throw new Error(
        `The adapter lacks ${missing.join(', ')}. Ask for it in optionalFeatures to run without it.`,
      );
    }

    device = await adapter.requestDevice({
      requiredFeatures: [
        ...features,
        ...optionalFeatures.filter((feature) => adapter.features.has(feature)),
      ],
      ...(limits && { requiredLimits: limits }),
    });
  } catch (error) {
    release();
    throw error;
  }

  const errors: string[] = [];
  let lost = false;
  device.addEventListener('uncapturederror', (event) => {
    errors.push((event as GPUUncapturedErrorEvent).error.message);
  });
  void device.lost.then(({ reason, message }) => {
    lost = true;
    // Destroying the device resolves `lost` with 'destroyed', which is expected
    if (reason !== 'destroyed') errors.push(`device lost: ${reason}: ${message}`);
  });

  let destroyed = false;
  const destroy = () => {
    if (destroyed) return;
    destroyed = true;
    device.destroy();
    release();
  };

  return {
    root: tgpu.initFromDevice({ device }),
    async takeErrors() {
      if (!lost) await settleDevice(device);
      return errors.splice(0);
    },
    destroy,
    [Symbol.dispose]: destroy,
  };
}
