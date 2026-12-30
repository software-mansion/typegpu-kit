// Your tile, when you allow the camera: its frames through the same matcher as everyone else. They
// go from the camera to the GPU and nowhere else.

import { passes, tone, type passes as Passes, type Scope } from '@typegpu/kit';
import * as video from '@typegpu/kit/video';
import { d, std, type TgpuUniform } from 'typegpu';
import type { Camera } from '../ui.ts';
import type { Pose } from './clay.ts';
import { cornersOf, Seen } from './stage.ts';

const SIZE = [480, 360] as const;
/** Seconds without a frame before the stand-in comes back. */
const GONE = 1;

export function createWebcam(
  root: Scope,
  options: {
    readonly who: number;
    readonly poses: TgpuUniform<d.WgslArray<typeof Pose>>;
    readonly ink: d.v3f;
  },
) {
  const { who, poses, ink } = options;
  const feed = video.create(root, { size: SIZE });
  const reading = feed.texture.createView(d.texture2d(d.f32));
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  let seen = 0;
  let quiet = Infinity;

  const lightAt = (uv: d.v2f) => {
    'use gpu';
    return tone.luminance(std.textureSampleLevel(reading.$, sampler.$, uv, 0).rgb);
  };

  const drawing = passes.drawing({
    label: 'webcam',
    ...cornersOf(poses, who),
    pixelOf: ({ at }) => {
      'use gpu';
      const stage = poses.$[who].stage;
      // Cells are narrower than high, so the stage's texels are too
      const aspect = ((stage.z / stage.w) * SIZE[1]) / SIZE[0];
      const crop = d.vec2f(std.min(aspect, 1), std.min(1 / aspect, 1));
      const uv = at * d.vec2f(0.5, -0.5) * crop + 0.5;
      const here = lightAt(uv);
      let round = d.f32(0);
      for (let i = d.u32(0); i < 8; i++) {
        const turn = (d.f32(i) * Math.PI) / 4;
        round += lightAt(uv + d.vec2f(std.cos(turn), std.sin(turn)) * 0.07) / 8;
      }
      // Its own surroundings set how bright a point counts, so a dim room still has a face in it
      const light = std.saturate(here + (here - round) * 1.4);
      return Seen({
        color: d.vec4f(ink, 0),
        form: d.vec4f(std.smoothstep(0.95, 0.1, light), light * 0.15, 0, 1),
      });
    },
    draw: (pass) => {
      if (quiet < GONE) pass.draw(4);
    },
  });

  const camera: Camera = {
    attach: (source) => feed.attach(source),
    get frames() {
      return feed.frames;
    },
  };

  return {
    drawing: drawing as Passes.Fillable<
      { position: d.v4f; at: d.v2f; who: number },
      d.Infer<typeof Seen>
    >,
    camera,
    get live() {
      return quiet < GONE;
    },
    /** Takes the camera's newest frame, before the stage is drawn. */
    update(frame: Parameters<typeof feed.update>[0]) {
      feed.update(frame);
      quiet = feed.frames === seen ? quiet + frame.dt : 0;
      seen = feed.frames;
    },
  };
}
