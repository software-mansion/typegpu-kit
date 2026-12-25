// A colour grade with a vignette in the final pass, and a screenshot: the frame's pixels, for a PNG.
import {
  cameras,
  finish,
  instances,
  lighting,
  meshPool,
  passes,
  pipelines,
  targets,
  tone,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';

const Grade = d.struct({ amount: d.f32 });

/** Rows of RGBA bytes from the top left, as `ImageData` takes them. */
export interface Shot {
  readonly width: number;
  readonly height: number;
  readonly pixels: Uint8ClampedArray<ArrayBuffer>;
}

export async function createScene(root: TgpuRoot, surface: Surface) {
  const view = cameras.orbit(root, { size: surface, target: [0, 0, 0], distance: 2.5, pitch: 0.4 });
  const light = lighting.create(root);
  const pool = meshPool.create(root, { capacity: 1 });
  const things = instances.create(root, pool, { capacity: 1 });
  things.add(pool.add(meshes.torus()), { color: [0.8, 0.25, 0.2] });

  const screen = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: 'rgba16float', sampled: true },
  });
  const scene = passes
    .create(root, { color: screen.color, resolve: screen.hdr, depth: screen.depth, camera: view })
    .beneath(light.inject());
  const drawn = scene.add(things.renderer());

  const settings = root.createUniform(Grade, { amount: 1 });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    settings: { vignette: 0.5, exposure: 1.1 },
    /** Display-range colour in and out; `uv` is 0 to 1 from the top left. */
    grade: (color, _uv) => {
      'use gpu';
      const shadows = 1 - std.saturate(tone.luminance(color) * 3);
      return std.mix(color, color * d.vec3f(0.8, 0.95, 1.2), shadows * settings.$.amount);
    },
  });
  await pipelines.compile([scene, final]);

  let shot: ((shot: Shot) => void) | undefined;

  /** Draws the frame once more, into a texture the CPU may read. */
  function capture(frame: Frame, done: (shot: Shot) => void) {
    const { width, height } = surface;
    const texture = root.device.createTexture({
      size: [width, height],
      format: surface.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const bytesPerRow = Math.ceil((width * 4) / 256) * 256; // WebGPU's row alignment
    const buffer = root.device.createBuffer({
      size: bytesPerRow * height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    final.record(frame, texture.createView());
    const encoder = root.unwrap(frame.encoder);
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [width, height]);
    frame.afterSubmit(async () => {
      await buffer.mapAsync(GPUMapMode.READ);
      const bytes = new Uint8Array(buffer.getMappedRange());
      const pixels = new Uint8ClampedArray(width * height * 4);
      const [r, b] = surface.format.startsWith('bgra') ? [2, 0] : [0, 2];
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const from = y * bytesPerRow + x * 4;
          const to = (y * width + x) * 4;
          pixels[to] = bytes[from + r];
          pixels[to + 1] = bytes[from + 1];
          pixels[to + 2] = bytes[from + b];
          pixels[to + 3] = 255;
        }
      }
      buffer.destroy();
      texture.destroy();
      done({ width, height, pixels });
    });
  }

  return {
    view,
    grade: settings,
    /**
     * Resolves with the next frame's pixels. For a PNG in a browser, `putImageData` a
     * `new ImageData(pixels, width, height)` on an `OffscreenCanvas` and call its `convertToBlob()`.
     */
    screenshot: () => new Promise<Shot>((resolve) => (shot = resolve)),
    frame(frame: Frame) {
      view.update(frame.dt);
      screen.fit();
      things.flush();
      scene.record(frame, drawn);
      final.record(frame, surface.view(frame));
      if (shot) capture(frame, shot);
      shot = undefined;
    },
    destroy() {
      for (const made of [scene, things, pool, light, screen]) made.destroy();
    },
  };
}
