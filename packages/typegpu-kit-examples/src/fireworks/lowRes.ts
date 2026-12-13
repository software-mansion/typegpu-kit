import {
  passes,
  pipelines,
  targets,
  type cameras,
  type Frame,
  type SizeSource,
} from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';

const Seen = d.struct({ color: d.vec4f });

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
  const cleared = { clear: [low.picture] };
  const occluders = passes.create(root, { camera: view, depth: low.depth, label: 'smoke depth' });
  const matter = passes.create(root, {
    camera: view,
    color: low.picture,
    depth: low.depth,
    label: 'smoke',
  });

  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const over: passes.Drawing<typeof passes.ScreenVertex, d.Infer<typeof Seen>> = {
    ...passes.fullScreen,
    label: 'smoke over',
    pixelOf: (corner) => {
      'use gpu';
      return Seen({ color: std.textureSampleLevel(low.picture.$, smooth.$, corner.uv, 0) });
    },
    color: passes.shaded,
    blend: pipelines.blend.over,
    depthStencil: { depthWriteEnabled: false, depthCompare: 'always' },
    draw(pass) {
      pass.draw(3);
    },
  };

  return {
    picture: low.picture,
    /** Add foreground occluders. Draws only their depth. */
    occluders,
    /** Add matter with premultiplied blending. */
    matter,
    /** Add this composite drawing at the matter's position in scene draw order. */
    over,
    /** Draws low-resolution matter over the foreground depth. */
    record(frame: Frame, foreground: readonly passes.Drawn[], drawn: passes.Drawn) {
      low.fit();
      occluders.record(frame, foreground);
      matter.record(frame, drawn, cleared);
    },
    initAsync: () => pipelines.compile([occluders, matter]),
    destroy() {
      low.destroy();
    },
  };
}
