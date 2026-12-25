import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { frames, scope, type Frames, type Scope, type Surface, type images } from '@typegpu/kit';
import * as gltf from '@typegpu/kit/gltf';
import {
  offscreenSurface,
  recordingRoot,
  type OffscreenSurface,
  type RecordingRoot,
} from '@typegpu/kit/testing';
import { createDecoderModule } from 'draco3d';
import { describe, expect, it } from 'vitest';
import type { ExampleScene, Loading, Read } from '../../src/contract.ts';
import { begin, filesOf, readingsOf, shapeOf } from '../../src/hosts.ts';
import { exampleOf } from '../../src/index.ts';
import type { Choice, Knob, Range, Value } from '../../src/settings.ts';
import type { Camera, Ui } from '../../src/ui.ts';

const packageRoot = fileURLToPath(new URL('../../', import.meta.url));
const require = createRequire(import.meta.url);

const OFFLINE_LOD_META = JSON.stringify({
  lodLevels: 1,
  filenames: ['0_0/meta.json'],
  tree: {
    bound: { min: [-6, -6, -3], max: [18, 6, 15] },
    lods: { 0: { file: 0, offset: 0, count: 1 } },
  },
});

const OFFLINE_UNIT_META = JSON.stringify({
  version: 3,
  count: 1,
  means: { mins: [-1, -1, -1], maxs: [1, 1, 1], files: ['means_l.webp', 'means_u.webp'] },
  scales: { codebook: Array.from({ length: 256 }, () => -3), files: ['scales.webp'] },
  quats: { files: ['quats.webp'] },
  sh0: { codebook: Array.from({ length: 256 }, () => 0), files: ['sh0.webp'] },
});

/** Reads a file the package ships from disk, or a local `/splats/...` asset from docs `public/`. */
export const readFromDisk: Read = async (path) => {
  const file = path.startsWith('/')
    ? `${packageRoot}../../apps/typegpu-kit-docs/public${path}`
    : `${packageRoot}src/${path}`;
  try {
    const bytes = await readFile(file);
    return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  } catch (error) {
    if (
      path.startsWith('/splats/') &&
      error instanceof Error &&
      'code' in error &&
      error.code === 'ENOENT'
    ) {
      // Allow headless CI unit tests to run streamed examples end-to-end without downloading 200 MB of captures
      if (path.endsWith('/lod-meta.json')) {
        const bytes = new TextEncoder().encode(OFFLINE_LOD_META);
        return bytes.buffer.slice(
          bytes.byteOffset,
          bytes.byteOffset + bytes.byteLength,
        ) as ArrayBuffer;
      }
      if (path.endsWith('/meta.json')) {
        const bytes = new TextEncoder().encode(OFFLINE_UNIT_META);
        return bytes.buffer.slice(
          bytes.byteOffset,
          bytes.byteOffset + bytes.byteLength,
        ) as ArrayBuffer;
      }
      if (path.endsWith('.webp')) {
        return new ArrayBuffer(1);
      }
      throw new Error(
        `Missing local splat asset ${path}. Run \`pnpm fetch:splats\` to download it.`,
        { cause: error },
      );
    }
    throw error;
  }
};

/** Reads a font the kit ships from its package. */
export const fontFromDisk: Loading['font'] = async (name) => {
  const [json, atlas] = await Promise.all([
    readFile(require.resolve(`@typegpu/kit/fonts/${name}.json`), 'utf8'),
    readFile(require.resolve(`@typegpu/kit/fonts/${name}.rgba`)),
  ]);
  return {
    json: JSON.parse(json) as unknown,
    atlas: atlas.buffer.slice(atlas.byteOffset, atlas.byteOffset + atlas.byteLength) as ArrayBuffer,
  };
};

/** Neither Node nor dawn.node can decode an image, so each is a white pixel instead. */
export const white: images.Decode = async () => ({
  width: 1,
  height: 1,
  pixels: new Uint8Array([255, 255, 255, 255]),
});

let decoder: Promise<gltf.Draco> | undefined;

/** Decodes Draco meshes with `draco3d`'s WebAssembly decoder, made on first use. */
export const dracoFromDisk = () =>
  (decoder ??= createDecoderModule().then((module) => gltf.draco(module)));

/** Loads an example's files from disk, with images as white pixels. */
export const fromDisk: Loading = {
  read: readFromDisk,
  font: fontFromDisk,
  decode: white,
  draco: dracoFromDisk,
};

/** Lets readbacks started in a frame map. */
export const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

/** A loop's frames run one at a time, as a page's display runs them. */
export interface Driven {
  /** Runs a frame `gap` seconds after the last, the driver's by default; the first runs at 0. */
  next(gap?: number): void;
  /** Runs `count` frames `gap` apart, letting readbacks map after each. */
  run(count: number, gap?: number): Promise<void>;
  /** Runs frames until the scene is ready, as behind a page's cover, failing after 100. */
  warmUp(): Promise<void>;
}

/**
 * Drives `loop` a frame at a time, `gap` seconds apart from 0. It watches `ready` from now, so a
 * scene ready before its first frame runs none to warm up, and a scene that fails to get ready
 * throws its error from the next frame.
 */
export function driven(loop: Frames, ready: PromiseLike<unknown> | undefined, gap = 0.04): Driven {
  const state: { ready: boolean; failure?: { error: unknown } } = { ready: ready === undefined };
  ready?.then(
    () => (state.ready = true),
    (error: unknown) => (state.failure = { error }),
  );

  let seconds: number | undefined;
  const next = (step = gap) => {
    if (state.failure) throw state.failure.error;
    seconds = seconds === undefined ? 0 : seconds + step;
    loop.run(seconds);
  };

  const run = async (count: number, step?: number) => {
    for (let i = 0; i < count; i++) {
      next(step);
      await settle();
    }
  };

  const warmUp = async () => {
    for (let i = 0; i < 100 && !state.ready; i++) await run(1);
    expect(state.ready, 'ready after 100 frames').toBe(true);
  };

  return { next, run, warmUp };
}

/** An example's scene on `recordingRoot()`, and its frames. */
export interface Built<S> extends RecordingRoot, Driven {
  /** The scope the scene made its resources from. */
  readonly root: Scope;
  readonly surface: OffscreenSurface;
  readonly scene: S;
  readonly loop: Frames;
  /** Stops the loop, then ends the scene and its scope as a host does. */
  end(): void;
}

type CreateScene<O, S> = (root: Scope, surface: Surface, options: O) => S | Promise<S>;

/** What a test sets beside what the example's page does. */
export interface Setup<O = object> {
  /** Scene options, such as fewer trees. */
  readonly options?: Partial<O>;
  /** Seconds between the frames `next`, `run` and `warmUp` run. Default 0.04. */
  readonly gap?: number;
}

/**
 * A uniform or storage buffer that holds one `vec3` outside a struct. TypeGPU's own `sizeUniform`
 * compiles, since only an entry point reads it.
 */
const LONE_VEC3 = /var<(?:uniform|storage)[^>]*> (?!sizeUniform\b)\w+: vec3[^;]*;/g;

/**
 * Returns a function that builds an example's scene as its page does, on `recordingRoot()` and a
 * 64 × 36 surface, with its files and features. It takes options over the setup's.
 */
export function building<O, S extends ExampleScene>(
  key: string,
  createScene: CreateScene<O, S>,
  setup: Setup<O> = {},
) {
  const features = exampleOf(key).features as GPUFeatureName[] | undefined;
  let files: Promise<object> | undefined;

  return async (options: Partial<O> = {}): Promise<Built<S>> => {
    files ??= filesOf(key, fromDisk);
    const recording = recordingRoot(features ? { features } : {});
    const { root } = recording;
    const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });

    const its = scope(root);
    const scene = await begin(
      await createScene(its, surface, { ...(await files), ...setup.options, ...options } as O),
    );
    const loop = frames.create(root, scene.frame);
    const end = () => {
      loop.destroy();
      scene.destroy?.();
      its.destroy();
    };
    return {
      ...recording,
      root: its,
      surface,
      scene,
      loop,
      end,
      ...driven(loop, scene.ready, setup.gap),
    };
  };
}

/**
 * Describes what every example keeps: a steady frame creates nothing and submits once, ending
 * the scene frees every texture and buffer it made, a resize replaces the textures
 * without new pipelines, and each value has a knob, in range, that writes. A snapshot counts the
 * pipelines it compiles.
 */
export function describeExample(key: string, setup?: Setup) {
  const example = exampleOf(key);
  const build = building(
    key,
    async (root, surface, options: object) =>
      (await example.scene()).createScene(root, surface, options),
    setup,
  );

  describe(key, () => {
    it('compiles while loading, creates nothing and submits once in a steady frame, and frees what it made', async () => {
      const { log, end, run, warmUp } = await build();
      const { blocking } = log;
      await warmUp();
      await run(6);
      expect(log.blocking - blocking, 'pipelines a frame waited for').toBe(0);

      const counts = log.counts();
      const { submissions } = log;
      await run(4);
      expect(log.counts()).toEqual(counts);
      expect(log.submissions - submissions, 'submits in four frames').toBe(4);
      expect(log.pipelines).toMatchSnapshot('pipelines');
      const lone = log.shaders.flatMap((code) => code.match(LONE_VEC3) ?? []);
      expect(lone, 'buffers of a bare vec3, which Safari 27.2 fails to compile').toEqual([]);

      end();
      expect(log.alive({ uniforms: false }), 'textures and buffers left after destroy').toEqual([
        '[Texture "offscreen surface"]',
      ]);
    });

    it('replaces its textures once on each resize, with no new pipelines', async () => {
      const { log, surface, run, warmUp } = await build();
      await warmUp();
      await run(2);
      const { pipelines } = log;
      const alive = log.alive().length;

      /** Resizes the surface and counts the textures the next frames create. */
      const resize = async (width: number, height: number) => {
        const { textures } = log;
        surface.setSize({ width, height });
        await run(2);
        const counts = log.counts();
        await run(2);
        expect(log.counts(), `frames after the resize to ${width} × ${height}`).toEqual(counts);
        return log.textures - textures;
      };

      const first = await resize(96, 54);
      expect(await resize(128, 72), 'textures the second resize creates').toBe(first);
      expect(log.pipelines - pipelines, 'pipelines a resize creates').toBe(0);
      expect(log.alive(), 'textures and buffers alive').toHaveLength(alive);
    });

    it('gives each value a knob in its range, and writes it moved to the end', async () => {
      const { scene, run, warmUp } = await build();
      await warmUp();
      if (!scene.settings) return;
      const settings = scene.settings;
      const { values, knobs } = settings;
      const hidden = Object.keys(values).filter((name) => !(name in knobs));
      expect(hidden, 'values without a knob').toEqual([]);

      for (const [name, shown] of Object.entries(knobs)) {
        const value = values[name];
        const knob = shown as Knob;
        expect(value, name).toBeDefined();

        let moved: Value = !value;
        if ('options' in knob) {
          const { options } = knob as Choice<Value>;
          expect(options, name).toContain(value);
          moved = options.at(-1)!;
        } else if (typeof value === 'number') {
          const { min, max } = knob as Range;
          expect(value, name).toBeGreaterThanOrEqual(min);
          expect(value, name).toBeLessThanOrEqual(max);
          moved = max;
        }
        if (knob.disabled) continue;

        values[name] = moved;
        await settings.write?.(name);
        await run(1);
      }

      await settings.write?.();
      await run(1);
    });

    it('gives hosts copyable data and binds every element its UI declares', async () => {
      const { root, surface, scene, loop, next, run, warmUp } = await build();
      await warmUp();
      const shape = shapeOf(scene);
      expect(structuredClone(shape)).toEqual(shape);
      const readings = readingsOf({ scene, root, surface, loop, ready: true }, example.ui);
      expect(structuredClone(readings)).toEqual(readings);

      await checkUi(example.ui ?? {}, scene.ui ?? {}, () => next());
      await run(1);
    });
  });
}

/**
 * Checks that `bound` has a handler of the right kind for every element `ui` declares, that each
 * button has keys or a pad, and that pressing each button, picking a 2 × 2 image and attaching a
 * camera leave the next frame running.
 */
async function checkUi(ui: Ui, bound: Readonly<Record<string, unknown>>, next: () => void) {
  const pixels = new Uint8Array(16).fill(255);
  for (const [name, element] of Object.entries(ui)) {
    const handler = bound[name];
    expect(handler, `the ${name} binding`).toBeDefined();

    if (element.kind === 'text') {
      expect(typeof (handler as () => unknown)(), name).toBe('string');
    } else if (element.kind === 'image') {
      (handler as (picture: object) => void)({ width: 2, height: 2, pixels });
      next();
      await settle();
    } else if (element.kind === 'file') {
      const sample = new Uint8Array(32);
      const view = new DataView(sample.buffer);
      view.setFloat32(12, 0.05, true);
      view.setFloat32(16, 0.05, true);
      view.setFloat32(20, 0.05, true);
      sample[24] = 180;
      sample[25] = 200;
      sample[26] = 140;
      sample[27] = 240;
      sample[28] = 255;
      sample[29] = 128;
      sample[30] = 128;
      sample[31] = 128;
      await (handler as (picked: { name: string; bytes: Uint8Array }) => void | Promise<void>)({
        name: 'sample.splat',
        bytes: sample,
      });
      next();
      await settle();
    } else if (element.kind === 'camera') {
      const camera = handler as Camera;
      const frame = {
        texture: {} as GPUExternalTexture,
        width: 4,
        height: 3,
        rotation: 90 as const,
        serial: 1,
      };
      camera.attach({ latest: () => frame });
      next();
      next();
      expect(camera.frames, `${name} receives a camera frame`).toBe(1);
      camera.attach(undefined);
      next();
    } else {
      const padded = new Set([...(element.pads.left ?? []), ...(element.pads.right ?? [])].flat());
      const handlers = handler as Readonly<Record<string, { press(): void; release?(): void }>>;
      for (const [key, button] of Object.entries(element.buttons)) {
        expect(
          button.keys?.length || padded.has(key),
          `${name}.${key} has keys or a pad`,
        ).toBeTruthy();
        handlers[key].press();
        next();
        if (button.held) handlers[key].release!();
        next();
        await settle();
      }
    }
  }
}
