// Screen effects of your own: motion blur, outlines, sharpening, chromatic aberration and film grain.
import {
  bloom,
  cameras,
  finish,
  instances,
  lighting,
  meshPool,
  passes,
  pipelines,
  post,
  targets,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { quat } from 'wgpu-matrix';

/** The share of a frame the shutter stays open, and the samples along each pixel's path. */
const SHUTTER = 0.5;
const TAPS = 12;
const Lens = d.struct({ sharpen: d.f32, fringe: d.f32, grain: d.f32, seconds: d.f32 });

export async function createScene(root: TgpuRoot, surface: Surface) {
  const view = cameras.orbit(root, { size: surface, target: [0, 0, 0], distance: 7, pitch: 0.3 });
  const light = lighting.create(root);
  const pool = meshPool.create(root);
  // `history` keeps each row's last place, which its motion comes from
  const things = instances.create(root, pool, { capacity: 4, history: true });
  things.add(pool.add(meshes.plane({ width: 12, depth: 12 })), {
    position: [0, -1.6, 0],
    color: [0.12, 0.14, 0.18],
  });
  const blade = pool.add(meshes.box({ width: 4, height: 0.3, depth: 0.12 }));
  const blades = [0, 1].map(() => things.add(blade, { color: [0.9, 0.25, 0.12] }));
  things.add(pool.add(meshes.sphere({ radius: 0.35 })), { emission: [5, 3.5, 1.5] });

  const screen = targets.create(root, surface, {
    hdr: targets.HDR,
    motion: { format: 'rg16float', sampled: true },
    depth: targets.DEPTH,
  });
  const scene = passes
    .create(root, { color: screen.hdr, motion: screen.motion, depth: screen.depth, camera: view })
    .pipe(light.inject());
  scene.add(things.renderer());

  /**
   * Averages the picture along the way each pixel moved, from a random start to hide the steps.
   * It blurs up to a moving silhouette and not past it, where the pixels stand still.
   */
  const smeared = (uv: d.v2f) => {
    'use gpu';
    const at = d.vec2i(uv / post.texel());
    const moved = std.textureLoad(screen.motion.$, at, 0).xy;
    if (!passes.moved(moved)) return post.sample(uv);
    randf.seed2(uv);
    const start = randf.sample() - TAPS / 2;
    let sum = d.vec4f();
    for (let i = 0; i < TAPS; i++) {
      sum += post.sample(uv + moved * (SHUTTER * ((d.f32(i) + start) / TAPS)));
    }
    return sum / TAPS;
  };

  const distanceAt = (uv: d.v2f) => {
    'use gpu';
    const last = d.vec2i(std.textureDimensions(screen.depth.$)) - 1;
    const at = std.clamp(d.vec2i(uv / post.texel()), d.vec2i(), last);
    return cameras.distanceOf(cameras.current.$, std.textureLoad(screen.depth.$, at, 0));
  };

  /** Darkens a pixel nearer than one beside it, in proportion to the gap. */
  const outlined = (uv: d.v2f) => {
    'use gpu';
    const here = distanceAt(uv);
    let beyond = d.f32(0);
    for (const way of tgpu.unroll([d.vec2f(1, 0), d.vec2f(-1, 0), d.vec2f(0, 1), d.vec2f(0, -1)])) {
      beyond = std.max(beyond, distanceAt(uv + way * post.texel() * 2));
    }
    return smeared(uv) * (1 - std.smoothstep(0.05, 0.1, beyond / here - 1));
  };
  // Effects that work pixel by pixel share a pass. `drawn` is a picture that bloom and `finish` read
  const drawn = post.picture(root, {
    source: screen.hdr,
    shared: [screen.motion, screen.depth],
    fragment: tgpu.fn(outlined).pipe(view.inject()),
  });
  const glow = bloom.create(root, { source: drawn });

  const lens = root.createUniform(Lens, { sharpen: 0.4, fringe: 0.004, grain: 0.06, seconds: 0 });
  /** Sharpens, splits red from blue towards the corners and adds grain, on display colour. */
  const filmed = (color: d.v3f, uv: d.v2f) => {
    'use gpu';
    const step = post.texel();
    const beside = finish.picture(uv + step) + finish.picture(uv - step);
    const across = d.vec2f(step.x, -step.y);
    const around = beside + finish.picture(uv + across) + finish.picture(uv - across);
    const shift = (uv - 0.5) * lens.$.fringe;
    const split = d.vec3f(finish.picture(uv + shift).x, color.y, finish.picture(uv - shift).z);
    randf.seed3(d.vec3f(uv, std.fract(lens.$.seconds)));
    const grain = 1 + (randf.sample() - 0.5) * lens.$.grain;
    return std.max((split + (color - around / 4) * lens.$.sharpen) * grain, d.vec3f());
  };
  const final = finish.create(root, {
    format: surface.format,
    source: drawn,
    glow,
    grade: filmed,
    settings: { vignette: 0.35 },
  });
  await pipelines.compile([light, scene, drawn, glow, final]);

  const turned = quat.identity();
  return {
    view,
    lens,
    frame(frame: Frame) {
      blades.forEach((row, i) => {
        quat.fromEuler(0, 0, frame.time * 9 + (i * Math.PI) / 2, 'xyz', turned);
        things.fields.rotation.set(row, turned[0], turned[1], turned[2], turned[3]);
      });
      lens.patch({ seconds: frame.time });
      view.update(frame.dt);
      things.flush(frame);
      scene.record(frame);
      drawn.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
    destroy() {
      for (const made of [scene, drawn, glow, things, pool, light, screen]) made.destroy();
    },
  };
}
