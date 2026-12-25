import type { TgpuRoot } from 'typegpu';
import {
  ao,
  bloom,
  cameras,
  dof,
  finish,
  particles,
  passes,
  post,
  taa,
  targets,
} from '../../src/index.ts';

declare const root: TgpuRoot;
const size = { width: 16, height: 16 };
const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 4 });
const screen = targets.create(root, size, {
  hdr: { format: 'rgba16float', sampled: true },
  plain: { format: 'rgba16float' },
  depth: { format: 'depth24plus', sampled: true },
  rawDepth: { format: 'depth24plus' },
  other: { format: 'rgba16float', sampled: true },
});

// Unsampled targets and thunks produce a single named diagnostic across post, AO and particles
export const bloomUnsampled = bloom.create(root, { source: screen.plain });
export const finishThunk = finish.create(root, {
  format: 'rgba8unorm',
  source: () => screen.hdr.output,
});
export const finishUnsampledGlow = finish.create(root, {
  format: 'rgba8unorm',
  source: screen.hdr,
  glow: screen.plain,
});
export const exposureThunk = finish.exposure(root, { source: () => screen.hdr.output });
export const taaUnsampledDepth = taa.create(root, {
  source: screen.hdr,
  depth: screen.rawDepth,
});
export const dofUnsampledDepth = dof.create(root, {
  source: screen.hdr,
  camera: view,
  depth: screen.rawDepth,
});
export const aoUnsampledDepth = ao.create(root, { camera: view, depth: screen.rawDepth });
export const particlesThunk = particles.create(root, {
  capacity: 16,
  step: 1 / 60,
  soft: { depth: () => screen.depth.output },
});
export const postUnsampled = post.create(root, {
  source: screen.plain,
  format: 'rgba16float',
  fragment: post.sample,
});

// Clear lists only accept writable attachments belonging to the pass
const pass = passes.create(root, { color: screen.hdr, depthTest: screen.depth });
export const validPass: passes.Description = pass;
export function clearForeign(encoder: ReturnType<TgpuRoot['createCommandEncoder']>) {
  pass.begin(encoder, { clear: [screen.other] });
  pass.begin(encoder, { clear: [screen.depth] });
}
