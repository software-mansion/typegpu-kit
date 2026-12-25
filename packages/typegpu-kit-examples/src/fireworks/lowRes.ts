import {
  passes,
  pipelines,
  targets,
  type cameras,
  type Frame,
  type SizeSource,
} from '@typegpu/kit';
import { std, type TgpuRoot } from 'typegpu';

/**
 * Draws translucent matter such as smoke at reduced resolution to lower fragment cost. Renders
 * foreground depth first to hide occluded matter, then composites the picture over the scene.
 */
export function createLowRes(
  root: TgpuRoot,
  view: cameras.View,
  options: { size: SizeSource; scale: number },
) {
  const { size, scale } = options;
  const low = targets.create(root, size, {
    picture: { format: 'rgba16float', sampled: true, scale },
    depth: { format: 'depth24plus', scale },
  });
  const occluders = passes.create(root, { camera: view, depth: low.depth, label: 'smoke depth' });
  const matter = passes.create(root, {
    camera: view,
    color: low.picture,
    depth: low.depth,
    depthReadOnly: true,
    label: 'smoke',
  });

  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const over = passes.drawing({
    ...passes.fullScreen,
    label: 'smoke over',
    pixelOf: (corner) => {
      'use gpu';
      return std.textureSampleLevel(low.picture.$, smooth.$, corner.uv, 0);
    },
    blend: pipelines.blend.over,
    depthStencil: { depthWriteEnabled: false, depthCompare: 'always' },
  });

  return {
    picture: low.picture,
    /** Add foreground occluders. Draws only their depth. */
    occluders,
    /** Add matter with premultiplied blending. */
    matter,
    /** Add this composite drawing at the matter's position in scene draw order. */
    over,
    /** Draws low-resolution matter over the foreground depth. */
    record(frame: Frame) {
      occluders.record(frame);
      matter.record(frame);
    },
    initAsync: () => pipelines.compile([occluders, matter]),
    destroy() {
      low.destroy();
    },
  };
}
