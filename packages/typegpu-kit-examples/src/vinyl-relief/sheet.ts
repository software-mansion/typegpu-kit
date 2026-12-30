// The paper around the record: the desk it lies on with the album's title, and the sky

import { cameras, passes, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { INK, LABEL, LIGHT, PAPER, RED, THICKNESS, type createStage } from './stage.ts';

const TITLE = ['HILLS', 'YOU CAN', 'HEAR'];
/** Reach of the desk, far enough to meet the sky. */
const DESK = 60;
const LEADING = 0.86;

export function createSheet(root: TgpuRoot, stage: ReturnType<typeof createStage>, font: Font) {
  const Desk = d.struct({ position: d.vec4f, flat: d.vec2f });
  const desk = passes.drawing({
    label: 'desk',
    Vertex: Desk,
    at: (vertexIndex) => {
      'use gpu';
      const corner = d.vec2f(d.f32((d.u32(0x32) >>> vertexIndex) & 1), d.f32((d.u32(0x2c) >>> vertexIndex) & 1));
      const flat = (corner * 2 - 1) * DESK;
      return Desk({ position: cameras.toClip(d.vec3f(flat.x, -THICKNESS, flat.y)), flat });
    },
    pixelOf: ({ flat }) => {
      'use gpu';
      // The record's shadow, softer the farther it falls
      const fall = (-LIGHT.xz / LIGHT.y) * THICKNESS * 1.6;
      const near = 1 - std.smoothstep(-0.03, 0.09, std.length(flat - fall) - 1);
      const shade = stage.dots(flat, std.dpdx(flat), std.dpdy(flat), near * 0.7, 0.9);
      return d.vec4f(std.mix(PAPER, INK, shade), 1);
    },
    draw: (pass) => pass.draw(6),
  });

  const sky = passes.drawing({
    ...passes.fullScreen,
    label: 'sky',
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const corner = passes.fullScreen.at(vertexIndex, instanceIndex);
      corner.position.z = cameras.farDepth();
      return corner;
    },
    depthStencil: { depthCompare: 'less-equal', depthWriteEnabled: false },
    only: 'color',
    pixelOf: (corner) => {
      'use gpu';
      const eye = cameras.current.$;
      const ray = cameras.rayOf(eye, corner.uv * d.vec2f(2, -2) + d.vec2f(-1, 1)).direction;
      const around = d.vec2f(std.atan2(ray.x, -ray.z), std.asin(ray.y));
      const sun = std.normalize(d.vec3f(0, LABEL * 0.35, 0) - eye.position);
      const away = std.acos(std.clamp(std.dot(ray, sun), -1, 1));
      const glow = std.saturate(1 - away / 1.05) ** 2.2 * 0.62;
      const night = std.smoothstep(0.16, 0.75, ray.y) * 0.34;
      const dx = std.dpdx(around);
      const dy = std.dpdy(around);
      const red = std.mix(PAPER, RED, stage.dots(around, dx, dy, glow, 1));
      return d.vec4f(std.mix(red, INK, stage.dots(around, dx, dy, night, 1)), 1);
    },
  });

  const title = text.create(root, font, {
    capacity: 4,
    length: 44,
    place: text.ground,
    shade: (fragment) => {
      'use gpu';
      const fill = std.saturate(fragment.distance + std.min(fragment.reach * 0.32, 2.4));
      return d.vec4f(fragment.color.xyz * fill, fill);
    },
  });

  return {
    drawings: [desk, sky, title.drawing],

    /** Sets the title at `left` and `top` on the desk, its first capital's corner. */
    set(left: number, top: number, em: number) {
      const y = -THICKNESS + 0.001;
      TITLE.forEach((line, i) => {
        title.write(i, line, { em, align: 'left', baseline: 'cap', tracking: -0.035 });
        title.labels.patch({
          [i]: { position: [left, y, top + i * em * LEADING], color: [INK.x, INK.y, INK.z, 1] },
        });
      });
      const small = em * 0.115;
      title.write(3, 'Drag the record. Every hill is a note.', { em: small, align: 'left', baseline: 'cap', tracking: 0.01 });
      title.labels.patch({
        3: {
          position: [left + em * 0.04, y, top + (TITLE.length * LEADING + 0.02) * em],
          color: [RED.x, RED.y, RED.z, 1],
        },
      });
    },
    /** Width of the title's longest line, in em. */
    width: 4.05,
  };
}
