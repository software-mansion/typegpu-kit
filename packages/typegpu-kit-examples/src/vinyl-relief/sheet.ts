// The paper around the record: the desk it lies on with the album's title, and the sky

import { cameras, passes, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { INK, LABEL, LIGHT, PAPER, RED, THICKNESS, type Stage } from './stage.ts';

const TITLE = ['HILLS', 'YOU CAN', 'HEAR'];
/** Reach of the record's shadow on the desk. Beyond it paper is the sky. */
const DESK = 1.35;
const LEADING = 0.86;
const SMALL = ['Every hill is a note.', 'Tap the label to play, drag to scratch.'];

export function createSheet(root: TgpuRoot, stage: Stage, font: Font) {
  const Desk = d.struct({ position: d.vec4f, flat: d.vec2f });
  const desk = passes.drawing({
    label: 'desk',
    Vertex: Desk,
    at: (vertexIndex) => {
      'use gpu';
      const corner = d.vec2f(
        d.f32((d.u32(0x32) >>> vertexIndex) & 1),
        d.f32((d.u32(0x2c) >>> vertexIndex) & 1),
      );
      const flat = (corner * 2 - 1) * DESK;
      return Desk({ position: cameras.toClip(d.vec3f(flat.x, -THICKNESS, flat.y)), flat });
    },
    pixelOf: ({ flat }) => {
      'use gpu';
      // The record's shadow, softer the farther it falls
      const fall = (-LIGHT.xz / LIGHT.y) * THICKNESS * 1.6;
      const near = 1 - std.smoothstep(-0.03, 0.09, std.length(flat - fall) - 1);
      // A line of paper keeps the record's edge clean
      const clear = std.step(1.018, std.length(flat));
      const shade = stage.dots(flat, std.dpdx(flat), std.dpdy(flat), near * 0.7, 0.9) * clear;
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
      const country = stage.now.$.country;
      const ray = cameras.rayOf(eye, corner.uv * d.vec2f(2, -2) + d.vec2f(-1, 1)).direction;
      // Around the horizon and up, at 45 degrees as a printer's screen is
      const turn = std.atan2(ray.x, -ray.z);
      const up = std.asin(ray.y);
      const around = d.vec2f(turn + up, up - turn) * Math.SQRT1_2;
      const sun = std.normalize(d.vec3f(0, LABEL * 0.35, 0) - eye.position);
      const away = std.acos(std.clamp(std.dot(ray, sun), -1, 1));
      // From above the paper is bare
      const high = std.smoothstep(-0.24, -0.06, ray.y) * country;
      const glow = std.saturate(1 - away / 1.05) ** 2.2 * 0.62 * (1 + 0.3 * stage.beaten()) * high;
      const night = std.smoothstep(0.16, 0.75, ray.y) * 0.34 * high;
      const dx = std.dpdx(around);
      const dy = std.dpdy(around);
      const red = std.mix(PAPER, RED, stage.dots(around, dx, dy, glow, 1));
      return d.vec4f(std.mix(red, INK, stage.dots(around, dx, dy, night, 1)), 1);
    },
  });

  const title = text.create(root, font, {
    capacity: 5,
    length: 44,
    place: text.ground,
    shade: stage.printed,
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
      const small = em * 0.225;
      SMALL.forEach((line, i) => {
        const at = TITLE.length + i;
        title.write(at, line, { em: small, align: 'left', baseline: 'cap', tracking: 0 });
        title.labels.patch({
          [at]: {
            position: [
              left + em * 0.03,
              y,
              top + (TITLE.length * LEADING + 0.05) * em + i * small * 1.3,
            ],
            color: [RED.x, RED.y, RED.z, 1],
          },
        });
      });
    },
  };
}
