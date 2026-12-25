import * as bindings from './bindings.ts';
import type { SizeSource } from './targets.ts';
import type {
  TgpuCommandEncoder,
  TgpuRenderPassDescriptor,
  TgpuRenderPipeline,
  TgpuRoot,
  TgpuTexture,
  WithBinding,
} from 'typegpu';

/** Follows the size of the texture that a handle holds now. */
export const sizeOf = (handle: { readonly output: Pick<TgpuTexture, 'props'> }): SizeSource => ({
  get width() {
    return handle.output.props.size[0];
  },
  get height() {
    return handle.output.props.size[1] ?? 1;
  },
});

/** Creates a pass that draws every pixel of a region with a fragment that reads `parts`. */
export function fullscreen(
  root: TgpuRoot,
  parts: readonly bindings.Shareable[],
  create: (cfg: WithBinding) => TgpuRenderPipeline,
) {
  const shared = bindings.share(root, parts);
  const pipeline = create(root.pipe(shared.inject()));
  return {
    pipeline,
    record(encoder: TgpuCommandEncoder, into: TgpuRenderPassDescriptor, region: SizeSource) {
      const pass = encoder.beginRenderPass(into);
      pass.setViewport(0, 0, region.width, region.height, 0, 1);
      pass.setPipeline(pipeline);
      shared.bind(pass);
      pass.draw(3);
      pass.end();
    },
  };
}
