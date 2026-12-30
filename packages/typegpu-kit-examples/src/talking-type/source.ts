import { passes, targets } from '@typegpu/kit';
import { d, std, type TgpuReadonly, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { bentAt, creature, type Stance } from './creatures.ts';
import { CELL, COLUMNS, ROWS } from './grid.ts';

/** Texels across and down a cell. */
const TEXELS = { across: 6, down: 8 };
export const SIZE = { width: COLUMNS * TEXELS.across, height: ROWS * TEXELS.down };
const MARCHED = 44;
/** Half the depth marched, in world units. */
const DEEP = 2.6;
const HIT = 0.006;
const EDGE = 0.012;
/** Where the light comes from. */
const LIGHT = std.normalize(d.vec3f(-0.5, 0.72, 0.52));

/**
 * The creature, marched and lit into a small picture that only the matching reads: how dark the ink
 * is in `x`, the place in the palette in `y`, and what the body covers in `w`.
 */
export function createSource(
  root: TgpuRoot,
  stance: TgpuUniform<typeof Stance>,
  scale: TgpuReadonly<d.F32>,
) {
  const screen = targets.create(root, SIZE, { picture: { format: 'rgba8unorm', sampled: true } });

  const field = (p: d.v3f) => {
    'use gpu';
    return creature(p, stance.$).x;
  };
  const normalAt = (p: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * EDGE;
    return std.normalize(
      e.xyy * field(p + e.xyy) +
        e.yyx * field(p + e.yyx) +
        e.yxy * field(p + e.yxy) +
        e.xxx * field(p + e.xxx),
    );
  };

  const pass = passes.create(root, { color: screen.picture, label: 'talking type source' });
  pass.add(
    passes.drawing({
      ...passes.fullScreen,
      label: 'creature',
      pixelOf: ({ uv }) => {
        'use gpu';
        const across = (uv.x - 0.5) * COLUMNS * CELL.x;
        const up = (0.5 - uv.y) * ROWS * CELL.y;
        const at = bentAt(d.vec2f(across, up) / scale.$, stance.$);
        let far = d.f32(0);
        let hit = false;
        for (let i = d.u32(0); i < MARCHED; i++) {
          const near = field(d.vec3f(at, DEEP - far));
          if (near < HIT) {
            hit = true;
            break;
          }
          far += near;
          if (far > DEEP * 2) break;
        }
        if (!hit) return d.vec4f();

        const p = d.vec3f(at, DEEP - far);
        const normal = normalAt(p);
        const found = creature(p, stance.$);
        const wrapped = std.dot(normal, LIGHT) * 0.5 + 0.5;
        const shade = 1 - wrapped * wrapped * 1.05;
        const rim = (1 - std.saturate(normal.z)) ** 3;
        const ink = std.saturate(shade * 0.85 + rim * 0.45 + found.z * 0.55);
        return d.vec4f(ink, std.saturate(found.y), 0, 1);
      },
    }),
  );

  return { picture: screen.picture, record: pass.record };
}
