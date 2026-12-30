// What holds the washing up: the lines, their pulleys, the pegs, and two enamel signs to tap

import {
  cameras,
  lines,
  materials,
  shading,
  text,
  type Font,
  type Inject,
  type meshPool,
} from '@typegpu/kit';
import { d, tgpu, type TgpuRoot } from 'typegpu';
import { hexToLinearRgb } from './colours.ts';
import type { Layout } from './layout.ts';
import { sculpt } from './sculpt.ts';
import { NODES, ROPES } from './ropes.ts';
import { PIECES } from './pieces.ts';
import type { Street } from './street.ts';
import type { Washing } from './washing.ts';

const CORD = hexToLinearRgb('#efe6d2');
const WOOD = hexToLinearRgb('#e0ac66');
const STEEL = hexToLinearRgb('#8c93a0');
/** Pegs flying off at once, at most. */
const SPARE = 24;
/** Height of the return line above the one the washing hangs on. */
const RETURN = 0.19;

export interface Sign {
  readonly words: string;
  /** -1 on the left wall, 1 on the right. */
  readonly side: number;
  readonly width: number;
  readonly height: number;
}

/** A clothes peg, two sprung legs that grip below their middle. */
function pegField(x: number, y: number, z: number): number {
  const lean = Math.abs(z) - 0.0105 - Math.abs(y + 0.012) * 0.16;
  const leg = Math.max(Math.abs(x) - 0.0105, Math.abs(y) - 0.062, Math.abs(lean) - 0.0065);
  const spring = Math.max(Math.hypot(y - 0.004, z) - 0.013, Math.abs(x) - 0.014);
  return Math.min(leg, spring);
}

const cord = (fragment: lines.Fragment) => {
  'use gpu';
  const point = shading.pointAt(fragment.position, fragment.normal);
  const lit = shading.shade(materials.matte(fragment.color.xyz), point);
  // Light runs round a thin cord from behind
  const rim = fragment.across * fragment.across;
  return d.vec4f(lit + d.vec3f(1, 0.72, 0.4) * (rim * 0.55), 1) * fragment.coverage;
};

export function createFittings(
  root: TgpuRoot,
  options: {
    pool: meshPool.MeshPool;
    street: Street;
    washing: Washing;
    font: Font;
    signs: readonly Sign[];
    light: Inject;
  },
) {
  const { pool, street, washing, font, signs, light } = options;
  const { set, rod, box } = street;
  const peg = pool.add({
    meshes: [
      sculpt(
        pegField,
        { low: [-0.02, -0.07, -0.032], high: [0.02, 0.07, 0.032] },
        0.0034,
        (_x, y, z) =>
          Math.hypot(y - 0.004, z) < 0.0145
            ? [STEEL.x, STEEL.y, STEEL.z]
            : [WOOD.x, WOOD.y, WOOD.z],
      ),
    ],
    images: [],
  });
  const count = PIECES.reduce((sum, piece) => sum + piece.pegs.length, 0);
  const pegs = Array.from({ length: count + SPARE }, () => set.add(peg, { scale: [0, 0, 0] }));

  const cords = lines.create(root, {
    capacity: ROPES * 2 + signs.length * 2,
    length: NODES,
    shade: tgpu.fn(cord).pipe(light),
  });
  const run = new Float32Array(NODES * 3);

  const wheels = Array.from({ length: ROPES * 2 }, () =>
    set.add(rod, { scale: [0, 0, 0], color: [STEEL.x, STEEL.y, STEEL.z], roughness: 0.4 }),
  );

  // Enamel plates, hung out from the walls to face down the street
  const lettering = text.create(root, font, {
    capacity: signs.length,
    length: 20,
    place: (position, offset) => {
      'use gpu';
      return cameras.toClip(position + d.vec3f(offset, 0));
    },
  });
  const BLUE = hexToLinearRgb('#1b4fa3');
  const WHITE = hexToLinearRgb('#fbf8f0');
  let hushed = false;
  const write = (i: number, words: string) => {
    const rows = words.split('\n').length;
    lettering.write(i, words, { em: rows > 1 ? 0.118 : 0.15, tracking: 0.03, leading: 1.1 });
  };
  const hung = signs.map((sign, i) => {
    const { width, height } = sign;
    const plate = (grow: number, color: d.v3f) =>
      set.add(box, {
        scale: [width + grow, height + grow, 0.02],
        color: [color.x, color.y, color.z],
        roughness: 0.3,
        emission: [color.x * 0.32, color.y * 0.32, color.z * 0.32],
      });
    const bar = set.add(rod, {
      rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2],
      scale: [0.025, width + 0.6, 0.025],
      color: [0.02, 0.022, 0.026],
    });
    write(i, sign.words);
    const hooks = [-1, 1].map((end) => ({
      end,
      id: set.add(rod, { scale: [0.012, 0.09, 0.012], color: [0.02, 0.022, 0.026] }),
    }));
    return { sign, hooks, rim: plate(0.05, WHITE), face: plate(0.02, BLUE), bar };
  });

  return {
    cords: cords.drawing,
    lettering: lettering.drawing,
    /** Turns the left-hand sign to what a tap on it would do next. */
    shush(quiet: boolean) {
      if (quiet === hushed) return;
      hushed = quiet;
      write(0, quiet ? 'PLEASE\nDISTURB' : signs[0]!.words);
    },
    /** Hangs the signs `x` metres either side of the middle of the street. */
    hangSigns({ x, y, z }: Layout['signs']) {
      lettering.labels.patch(
        Object.fromEntries(
          hung.map(({ sign, hooks, rim, face, bar }, i) => {
            const at = sign.side * x;
            set.write(rim, { position: [at, y, z] });
            set.write(face, { position: [at, y, z + 0.004] });
            set.write(bar, { position: [at + sign.side * 0.25, y + sign.height / 2 + 0.09, z] });
            for (const { end, id } of hooks) {
              const across = at + end * sign.width * 0.4;
              set.write(id, { position: [across, y + sign.height / 2 + 0.055, z] });
            }
            return [i, { position: d.vec3f(at, y, z + 0.022), color: d.vec4f(WHITE, 1) }];
          }),
        ),
      );
    },
    write() {
      const { ropes, layout } = washing;
      for (let i = 0; i < ROPES; i++) {
        const line = ropes.lines[i];
        for (const [k, side] of [-1, 1].entries()) {
          const at = line
            ? ([side * (layout.walls - 0.06), line.y + RETURN / 2, line.z] as const)
            : ([0, 0, 0] as const);
          const size = line ? RETURN : 0;
          set.write(wheels[i * 2 + k]!, {
            position: [...at],
            rotation: [Math.SQRT1_2, 0, 0, Math.SQRT1_2],
            scale: [size, line ? 0.035 : 0, size],
          });
        }
        if (!line) {
          cords.write(i * 2, []);
          cords.write(i * 2 + 1, []);
          continue;
        }
        const reach = layout.walls - 0.06;
        for (let n = 0; n < NODES; n++) {
          const x = -reach + (n / (NODES - 1)) * reach * 2;
          const at = ropes.at(i, x);
          run[n * 3] = at.x;
          run[n * 3 + 1] = at.y;
          run[n * 3 + 2] = at.z;
        }
        cords.write(i * 2, run, { width: 0.017, color: [CORD.x, CORD.y, CORD.z, 1] });
        for (let n = 0; n < NODES; n++) {
          const across = (n / (NODES - 1)) * 2 - 1;
          run[n * 3 + 1] = line.y + RETURN - (1 - across * across) * 0.07;
          run[n * 3 + 2] = line.z;
        }
        cords.write(i * 2 + 1, run, { width: 0.013, color: [CORD.x, CORD.y, CORD.z, 1] });
      }

      for (const [i, state] of washing.pegs.entries()) {
        const { x, y, z } = state.position;
        const shown = state.holds > 0 ? 1 : 0;
        const lean = Math.sin(i * 2.4) * 0.09;
        set.write(pegs[i]!, {
          position: [x, y + 0.028, z],
          rotation: [0, 0, Math.sin(lean), Math.cos(lean)],
          scale: [shown, shown, shown],
        });
      }
      for (let i = 0; i < SPARE; i++) {
        const loose = washing.loose[i];
        const id = pegs[count + i]!;
        if (!loose) {
          set.write(id, { scale: [0, 0, 0] });
          continue;
        }
        const half = loose.turn / 2;
        set.write(id, {
          position: [loose.at.x, loose.at.y, loose.at.z],
          rotation: [Math.sin(half) * 0.6, 0, Math.sin(half) * 0.8, Math.cos(half)],
          scale: [1, 1, 1],
        });
      }
    },
  };
}
