import { frames, scope, type Frame, type images, type Scope, type Surface } from '@typegpu/kit';
import { offscreenSurface } from '@typegpu/kit/testing';
import { gpuRoot, type GpuRoot } from '@typegpu/kit/testing/dawn';
import { mulberry32 } from 'math/random';
import sharp from 'sharp';
import type { TgpuRoot } from 'typegpu';

/** Decodes a model's images as a browser does. */
export const decode: images.Decode = async ({ bytes }) => {
  const { data, info } = await sharp(bytes).toColourspace('srgb').ensureAlpha().raw().toBuffer({
    resolveWithObject: true,
  });
  return { width: info.width, height: info.height, pixels: data };
};

async function readPixels(root: TgpuRoot, texture: GPUTexture) {
  const { device } = root;
  const { width, height } = texture;
  const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
  const buffer = device.createBuffer({
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [width, height]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const mapped = new Uint8Array(buffer.getMappedRange());
    const pixels = Buffer.alloc(width * height * 4);
    for (let y = 0; y < height; y++) {
      pixels.set(mapped.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4);
    }
    buffer.unmap();
    return pixels;
  } finally {
    buffer.destroy();
  }
}

export interface Render {
  readonly root: GpuRoot;
  /** Steps the scene at 60 frames per second until `seconds` into it. */
  readonly until: (seconds: number) => Promise<void>;
  /** Draws `count` more frames, each waiting for the GPU, and returns their times in milliseconds. */
  readonly time: (count: number) => Promise<number[]>;
  /** Reads the surface as RGBA bytes. */
  readonly pixels: () => Promise<Buffer>;
}

interface Drawn {
  readonly ready?: PromiseLike<unknown> | undefined;
  frame(frame: Frame): void;
  destroy?(): void;
}

export type Make = (root: Scope, surface: Surface) => Promise<Drawn>;

/**
 * Renders the scene `create` makes on dawn.node, the same on every run: each frame waits for the
 * GPU, so what the scene reads back reaches it in the same frame. `features` are required.
 */
export async function render(
  create: Make,
  size: { width: number; height: number },
  use: (render: Render) => Promise<void>,
  features: readonly GPUFeatureName[] = [],
) {
  const root = await gpuRoot({
    features,
    optionalFeatures: ['indirect-first-instance', 'float32-filterable'],
  });
  const surface = offscreenSurface(root, { ...size, format: 'rgba8unorm' });
  // A seeded `Math.random` changes a render only when its example changes
  const unseeded = Math.random;
  const seed = mulberry32.create(1);
  Math.random = () => mulberry32.sample(seed);
  const its = scope(root);
  try {
    const scene = await create(its, surface);
    const loop = frames.create(root, (frame) => scene.frame(frame));
    try {
      const state = { drawing: scene.ready === undefined };
      const ready = scene.ready?.then(() => (state.drawing = true));
      while (!state.drawing) {
        loop.run(0);
        await Promise.race([ready, new Promise((resolve) => setTimeout(resolve, 10))]);
      }

      let frame = 0;
      await use({
        root,
        until: async (seconds) => {
          for (; frame <= Math.round(seconds * 60); frame++) {
            loop.run(frame / 60);
            await root.device.queue.onSubmittedWorkDone();
            await new Promise((resolve) => setTimeout(resolve, 0));
          }
        },
        time: async (count) => {
          await root.device.queue.onSubmittedWorkDone();
          const times: number[] = [];
          for (let i = 0; i < count; i++, frame++) {
            const start = performance.now();
            loop.run(frame / 60);
            await root.device.queue.onSubmittedWorkDone();
            times.push(performance.now() - start);
          }
          return times;
        },
        pixels: () => readPixels(root, surface.texture),
      });
    } finally {
      loop.destroy();
      scene.destroy?.();
    }
  } finally {
    Math.random = unseeded;
    its.destroy();
    surface.destroy();
    root.destroy();
  }
}
