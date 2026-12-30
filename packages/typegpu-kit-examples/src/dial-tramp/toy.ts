// The case that never moves: the slab with a well per key, the rings, the display's housing and cord

import { instances, meshPool, shading, type Scope } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std } from 'typegpu';
import { quat } from 'wgpu-matrix';
import { sizeOf } from './display.ts';
import { HEIGHT, KEYS, RING, TALL, WIDE, type Layout } from './layout.ts';
import { PAINT } from './palette.ts';
import { round, sweep, type Step } from './solids.ts';
import type { State } from './state.ts';

/** The slab's corner radius, and the radius of its rounded edges. */
const CORNER = 1.5;
const BEVEL = 0.34;
/** Speaker holes over the call key of the wide case. */
const HOLES = { gap: 0.36, radius: 0.1 };

const tubeOf = (radius: number) => RING.tube * Math.sqrt(radius);

/** A key's ring: a fat glossy tube on a wall that flares into the deck. */
function ring(radius: number): meshPool.ModelData {
  const middle = RING.middle * radius;
  const tube = tubeOf(radius);
  const foot = HEIGHT.deck;
  const profile: Step[] = [
    ...round(middle + tube + 0.03, foot + 0.03, 0.03, 270, 180, 4),
    ...round(middle, 0, tube, -20, 200, 18),
    [middle - tube * 0.8, foot],
  ];
  return sweep(profile);
}

/** The dark well under a key's fabric. */
const well = (radius: number) =>
  sweep([
    [RING.middle * radius - tubeOf(radius) * 0.4, -0.02],
    [RING.middle * radius - tubeOf(radius) * 0.4, HEIGHT.floor],
    [0.001, HEIGHT.floor],
  ]);

const slab = (w: number, deep: number, corner: number, bevel: number, low: number, high: number) =>
  sweep(
    [
      [corner - bevel, low],
      ...round(corner - bevel, low + bevel, bevel, -90, 0),
      ...round(corner - bevel, high - bevel, bevel, 0, 90),
    ],
    { w: w - corner * 2, d: deep - corner * 2, cap: true },
  );

export function createToy(root: Scope, state: State) {
  const { places } = state;
  const pool = meshPool.create(root);
  /** Leaves out the slab's top where a key's well opens. */
  const pierced: meshPool.Surface = {
    show: (point, _where, base) => {
      'use gpu';
      let coverage = d.f32(1);
      if (point.position.y > HEIGHT.floor) {
        for (let key = 0; key < KEYS; key++) {
          const at = places.$[key].at;
          if (std.distance(at.xz, point.position.xz) < at.w * RING.middle) {
            coverage = 0;
          }
        }
      }
      return shading.Shaded({ point, material: base, coverage });
    },
  };

  const parts = new Map(
    [WIDE, TALL].map((layout) => {
      const { deck } = layout;
      const housing = sizeOf(layout);
      const big = layout.keys.at(-1)!.radius;
      return [
        layout.name,
        {
          deck: pool.add(slab(deck.w, deck.d, CORNER, BEVEL, HEIGHT.table, HEIGHT.deck), {
            surface: pierced,
          }),
          housing: pool.add(slab(housing.w + 0.75, housing.h + 0.75, 0.7, 0.22, -0.8, 0)),
          rings: [pool.add(ring(1)), pool.add(ring(big))],
          wells: [pool.add(well(1)), pool.add(well(big))],
        },
      ] as const;
    }),
  );
  const hole = pool.add(
    meshes.cylinder({ radius: HOLES.radius, height: 0.02, radialSegments: 24 }),
  );
  const things = instances.create(root, pool, { capacity: 96 });

  return {
    renderer: things.renderer(),
    arrange(layout: Layout) {
      things.clear();
      const { deck, display, keys } = layout;
      const { deck: body, housing, rings, wells } = parts.get(layout.name)!;
      const plastic = { color: PAINT.deck, roughness: 0.22 };
      things.add(body, { position: [deck.x, 0, deck.z], ...plastic });
      // The housing is a slab stood on its edge, leaning back
      things.add(housing, {
        position: [display.x, display.y, display.z],
        rotation: quat.fromAxisAngle([1, 0, 0], Math.PI / 2 - display.lean),
        ...plastic,
      });
      keys.forEach(({ x, z, radius }) => {
        const large = radius === 1 ? 0 : 1;
        things.add(rings[large]!, { position: [x, 0, z], color: PAINT.ring, roughness: 0.2 });
        things.add(wells[large]!, { position: [x, 0, z], color: PAINT.well, roughness: 0.8 });
      });
      if (layout.name === 'wide') {
        const call = keys.at(-1)!;
        for (let row = -2; row <= 2; row++) {
          for (let column = -5; column <= 5; column++) {
            const x = (column + (row % 2 === 0 ? 0 : 0.5)) * HOLES.gap;
            if (Math.abs(x) > 1.9) continue;
            things.add(hole, {
              position: [call.x + x, HEIGHT.deck, -2.75 + row * HOLES.gap * 0.86],
              color: PAINT.well,
              roughness: 0.9,
            });
          }
        }
      }
    },
  };
}
