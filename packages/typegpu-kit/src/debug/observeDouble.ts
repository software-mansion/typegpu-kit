import {
  type GpuCommand,
  nextPass,
  patchComputePass,
  patchEncoder,
  patchRenderPass,
  patchUploads,
  type Recording,
  renderCommand,
  splitCommand,
  trackPass,
  uploadCommand,
} from './commands.ts';
import { track } from './metadata.ts';
import { patches } from './patch.ts';
import { captureOf } from './recorder.ts';
import type { ObservationSink } from './sink.ts';

/**
 * Reports a test double's objects and submits to `sink` as `observe` does a real device's, patching
 * the double's own objects, since it has no WebGPU classes. Each submit is a frame.
 */
export function observeDouble(device: GPUDevice, sink: ObservationSink) {
  track(sink, {}, device);

  const { patch } = patches();
  const recorded = new WeakMap<GPUCommandBuffer, GpuCommand[]>();
  let uploads: GpuCommand[] = [];
  let frame = 0;

  patchUploads(patch, device.queue, (name, target) => {
    uploads.push(uploadCommand(name, target));
  });

  patch(device, 'createCommandEncoder', (_device, args, next) => {
    const encoder = next(...args);
    const recording: Recording = { capturing: () => true, commands: [], groups: [] };
    // Patches of its own, collected with the encoder
    const { patch: patchOwn } = patches();
    patchEncoder(patchOwn, encoder, () => recording);

    patchOwn(encoder, 'beginComputePass', (_encoder, [descriptor = {}], begin) => {
      const pass = begin(descriptor);
      patchComputePass(patchOwn, pass);
      const entry = splitCommand(descriptor.label, nextPass(), recording.groups.slice());
      return trackPass(recording, entry, pass, true);
    });

    patchOwn(encoder, 'beginRenderPass', (_encoder, [descriptor], begin) => {
      const pass = begin(descriptor);
      patchRenderPass(patchOwn, pass);
      return trackPass(recording, renderCommand(recording, descriptor), pass);
    });

    patchOwn(encoder, 'finish', (_encoder, finishArgs, finish) => {
      const buffer = finish(...finishArgs);
      recorded.set(buffer, recording.commands);
      return buffer;
    });
    return encoder;
  });

  patch(device.queue, 'submit', (_queue, [buffers], next) => {
    const list = [...buffers];
    const submitted = next(list);
    const commands = [...uploads, ...list.flatMap((buffer) => recorded.get(buffer) ?? [])];
    uploads = [];
    sink.frame?.(captureOf(++frame, commands, 'none'));
    return submitted;
  });
}
