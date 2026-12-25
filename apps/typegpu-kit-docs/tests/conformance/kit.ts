import {
  cameras,
  frames,
  passes,
  lists,
  bindings,
  mipmaps,
  picker,
  profiler,
  readback,
  scope,
  sorter,
  table,
  targets,
  history,
  images,
} from '@typegpu/kit';
import * as video from '@typegpu/kit/video';
import * as grid from '@typegpu/kit/grid';
import { d } from 'typegpu';
import type { Fixture, Fixtures } from './harness.ts';

const size = { width: 64, height: 36 };
const Block = table.define('Block', { host: { pos: d.vec3f } });
const Item = d.struct({ position: d.vec3f });
const origin = () => {
  'use gpu';
  return d.vec3f();
};

/** Picks each frame, and reads back in the frames that picked or `hz` times a second. */
const picking = (rate: Pick<picker.Options, 'hz'> = {}): Fixture => ({
  setup: (root) => {
    const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });
    return {
      create: () => {
        const hits = picker.create(
          root,
          { capacity: 64 },
          { camera: view, size, position: origin, ...rate },
        );
        return {
          frame: (frame) => {
            const pass = frame.encoder.beginComputePass();
            hits.pick(pass, 10, 10);
            pass.end();
            hits.result.capture(frame);
          },
          destroy: () => hits.destroy(),
        };
      },
    };
  },
});

export const kit: Fixtures = {
  'kit/bindings': {
    setup: (root) => {
      const layout = bindings.layout({ count: { uniform: d.u32 } });
      const count = root.createUniform(d.u32, 1);
      root.unwrap(count.buffer);
      return {
        create: () => {
          const shared = bindings.share(root, [layout.bind({ count })]);
          return { frame: () => void root.unwrap(shared.group()) };
        },
      };
    },
  },

  'kit/scope': {
    setup: (root) => ({
      create: (others) => {
        const its = scope(root);
        const values = its.createBuffer(d.f32).$usage('storage');
        others(() => its.unwrap(values));
        return { frame: () => void its.unwrap(values), destroy: () => its.destroy() };
      },
    }),
  },

  'kit/cameras': {
    setup: (root) => ({
      create: () => {
        const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });
        return { frame: (frame) => view.update(frame.dt) };
      },
    }),
  },

  'kit/lists': {
    setup: (root) => {
      const blocks = table.create(root, Block, { capacity: 64 });
      blocks.add(); // a live row, so compact has slots to test
      return {
        create: () => {
          const live = lists.create(root, blocks.live(), { draws: [{ vertexCount: 6 }] });
          return {
            frame: ({ encoder }) => {
              const pass = encoder.beginComputePass();
              live.compact(pass);
              pass.end();
            },
            destroy: () => live.destroy(),
          };
        },
      };
    },
  },

  'kit/readback.counters': {
    setup: (root) => ({
      create: () => {
        const counts = readback.counters(root, ['hit', 'miss']);
        return {
          frame: (frame) => {
            counts.capture(frame);
            counts.take();
          },
          destroy: () => counts.destroy(),
        };
      },
    }),
  },

  'kit/frames': {
    setup: (root) => ({
      create: () => {
        const loop = frames.create(root, (frame) => {
          frame.encoder.beginComputePass().end();
        });
        return { frame: (frame) => loop.run(frame.time), destroy: () => loop.destroy() };
      },
    }),
  },

  'kit/grid': {
    setup: (root) => ({
      create: () => {
        const cells = grid.create(
          root,
          { capacity: 64 },
          {
            low: d.vec3f(-1),
            size: d.vec3f(2),
            sight: 1,
            item: Item,
            position: origin,
            itemOf: () => {
              'use gpu';
              return Item();
            },
          },
        );
        return {
          frame: ({ encoder }) => {
            const pass = encoder.beginComputePass();
            cells.sort(pass);
            pass.end();
          },
          destroy: () => cells.destroy(),
        };
      },
    }),
  },

  'kit/sorter': {
    setup: (root) => {
      const keys = root.createBuffer(d.arrayOf(d.u32, 64)).$usage('storage');
      const values = root.createBuffer(d.arrayOf(d.u32, 64)).$usage('storage');
      // TypeGPU makes a buffer on first use, which would count as the sorter's
      root.unwrap(keys);
      root.unwrap(values);
      return {
        create: () => {
          const order = sorter.create(root, keys, { values, keyBits: 8 });
          return {
            frame: ({ encoder }) => {
              const pass = encoder.beginComputePass();
              order.sort(pass);
              pass.end();
            },
            destroy: () => order.destroy(),
          };
        },
      };
    },
  },

  'kit/images.baker': {
    setup: (root) => {
      const texture = root
        .createTexture({ size: [16, 16], format: 'rgba16float' })
        .$usage('sampled', 'storage');
      root.unwrap(texture);
      return {
        create: () => {
          const baking = images.baker(root, texture, {
            texel: (uv) => {
              'use gpu';
              return d.vec4f(uv, 0, 1);
            },
          });
          return { frame: ({ encoder }) => baking.record(encoder), destroy: () => {} };
        },
      };
    },
  },

  'kit/passes': {
    setup: (root, surface) => ({
      create: () => {
        const canvas = passes.create(root, { color: surface });
        const triangle = passes.drawing({
          ...passes.fullScreen,
          pixelOf: () => {
            'use gpu';
            return d.vec4f(1);
          },
          draw: (pass) => pass.draw(3),
        });
        canvas.add(triangle);
        return {
          frame: (frame) => {
            const pass = canvas.begin(frame);
            canvas.draw(pass, triangle);
            pass.end();
          },
          destroy: () => canvas.destroy(),
        };
      },
    }),
  },

  'kit/mipmaps': {
    setup: (root) => {
      const texture = root
        .createTexture({ size: [16, 16], format: 'rgba16float', mipLevelCount: 5 })
        .$usage('sampled', 'storage');
      // TypeGPU makes a texture on first use, which would count as the mipmaps'
      root.unwrap(texture);
      return {
        create: () => {
          const smaller = mipmaps.create(root, { output: texture }, { combine: mipmaps.mean });
          return { frame: ({ encoder }) => smaller.record(encoder), destroy: () => {} };
        },
      };
    },
  },

  'kit/picker': picking(),
  'kit/picker.hz': picking({ hz: 30 }),

  'kit/profiler': {
    features: ['timestamp-query'],
    setup: (root) => ({
      create: () => {
        const timer = profiler.create(root);
        const scene = timer.timer('scene');
        return {
          frame: (frame) => {
            const pass = frame.encoder.beginComputePass({ timestampWrites: scene.writes(frame) });
            pass.end();
            timer.capture(frame);
          },
          destroy: () => timer.destroy(),
        };
      },
    }),
  },

  'kit/readback': {
    setup: (root) => {
      const source = root.createBuffer(d.u32).$usage('storage');
      return {
        create: () => {
          const probe = readback.create(root, source);
          return { frame: (frame) => probe.capture(frame), destroy: () => probe.destroy() };
        },
      };
    },
  },

  'kit/images': {
    setup: (root) => ({
      create: () => {
        // Mips would add TypeGPU's blit pipeline, which it keeps for the device
        const image = { width: 4, height: 4, pixels: new Uint8Array(64) };
        const texture = images.create(root, image, { mips: false });
        images.sampler(root);
        return { frame: () => {}, destroy: () => texture.destroy() };
      },
    }),
  },

  'kit/video': {
    setup: (root) => ({
      create: () => {
        const feed = video.create(root, { size: [16, 9] });
        const frame = { texture: {} as GPUExternalTexture, width: 32, height: 24 };
        // A camera with a new frame every frame
        let serial = 0;
        feed.attach({ latest: () => ({ ...frame, serial: ++serial }) });
        return { frame: (each) => feed.update(each), destroy: () => feed.destroy() };
      },
    }),
  },

  'kit/table': {
    setup: (root) => ({
      create: () => {
        const blocks = table.create(root, Block, { capacity: 64 });
        const id = blocks.add({ pos: d.vec3f(1) });
        return {
          frame: () => {
            blocks.write(id, { pos: d.vec3f(2) });
            blocks.flush();
          },
          destroy: () => blocks.destroy(),
        };
      },
    }),
  },

  'kit/history': {
    setup: (root, surface) => ({
      create: () => {
        const picture = history.texture(root, surface, { format: 'rgba16float' });
        return { frame: (frame) => void picture.turn(frame), destroy: () => picture.destroy() };
      },
    }),
  },

  'kit/targets': {
    setup: (root, surface) => ({
      create: () => {
        const screen = targets.create(root, surface, {
          hdr: { format: 'rgba16float' },
          depth: { format: 'depth24plus' },
        });
        return {
          frame: () => void [screen.hdr.output, screen.depth.output],
          destroy: () => screen.destroy(),
        };
      },
    }),
  },
};
