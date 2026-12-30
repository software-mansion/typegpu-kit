// Your tile, when you allow the camera: its frames through the same matcher as everyone else. They
// go from the camera to the GPU and nowhere else.

import { passes, tone, type passes as Passes, type Scope } from '@typegpu/kit';
import * as video from '@typegpu/kit/video';
import { d, std, type TgpuUniform } from 'typegpu';
import type { Camera } from '../ui.ts';
import type { Pose } from './clay.ts';
import { cornersOf, NARROW, Seen, type Sampler } from './stage.ts';

const SIZE = [480, 360] as const;
/** Seconds without a frame before the stand-in comes back. */
const GONE = 1;

export function createWebcam(
  root: Scope,
  options: {
    readonly who: number;
    readonly poses: TgpuUniform<d.WgslArray<typeof Pose>>;
    readonly sampler: Sampler;
  },
) {
  const { who, poses, sampler } = options;
  const feed = video.create(root, { size: SIZE });
  const reading = feed.texture.createView(d.texture2d(d.f32));
  let seen = 0;
  let quiet = Infinity;

  const colorAt = (uv: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(reading.$, sampler.$, uv, 0).rgb;
  };

  const drawing = passes.drawing({
    label: 'webcam',
    ...cornersOf(poses, who),
    pixelOf: ({ at }) => {
      'use gpu';
      const stage = poses.$[who].stage;
      const aspect = ((stage.z / stage.w) * NARROW * SIZE[1]) / SIZE[0];
      const crop = d.vec2f(std.min(aspect, 1), std.min(1 / aspect, 1));
      const uv = at * d.vec2f(0.5, -0.5) * crop + 0.5;
      const color = colorAt(uv);
      const here = tone.luminance(color);
      let round = d.f32(0);
      for (let i = d.u32(0); i < 8; i++) {
        const turn = (d.f32(i) * Math.PI) / 4;
        const beside = uv + d.vec2f(std.cos(turn), std.sin(turn)) * 0.05;
        round += tone.luminance(colorAt(beside)) / 8;
      }
      // Its own surroundings set how bright a point counts, so a dim room still has a face in it
      const light = std.saturate(here + (here - round) * 2.2);
      // The room falls away from whoever sits in the middle of it
      const focus = std.smoothstep(
        0.96,
        0.34,
        std.length((at + d.vec2f(0, 0.12)) * d.vec2f(0.95, 0.72)),
      );
      const most = std.max(color.r, std.max(color.g, color.b));
      const detail = std.smoothstep(0.03, 0.09, std.abs(here - round));
      return Seen({
        color: d.vec4f(color / std.max(most, 0.05), detail * 0.5),
        form: d.vec4f(std.smoothstep(0.06, 0.85, light) * focus, light * 0.12, 0, 1),
      });
    },
    draw: (pass) => {
      if (quiet < GONE) pass.draw(4);
    },
  });

  const camera: Camera = {
    attach(source) {
      feed.attach(source);
      if (!source) quiet = Infinity;
    },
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
