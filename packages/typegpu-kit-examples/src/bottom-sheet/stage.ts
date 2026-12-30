// The phone, its app and the little house, as painted toys

import { images, instances, meshPool, shading } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Cloth } from './cloth.ts';
import { HOUSE, PAINT, PHONE, WALL, type Stage } from './layout.ts';
import { box, slab } from './shapes.ts';
import { COUNT, PAGE, type createPage } from './stitches.ts';

/** How a toy is painted: plainly at 0, or as the wall, the phone or the guest count. */
const BACKDROP = 1;
const SCREEN = 2;
const LABEL = 3;

/** Half the phone's height, which runs far below the picture. */
const TALL = 14;
const TURNED = [0, Math.SQRT1_2, 0, Math.SQRT1_2] as const;

const Mood = d.struct({ size: d.f32, light: d.f32 });

export interface StageOptions {
  readonly cloth: Cloth;
  readonly page: ReturnType<typeof createPage>;
  /** The page's height in units. */
  readonly tallest: number;
}

export function createStage(root: TgpuRoot, { cloth, page, tallest }: StageOptions) {
  const smooth = images.sampler(root, { wrap: 'clamp-to-edge' });
  const pool = meshPool.create(root);
  /** The guest count's size, whose words swell with it, and the page's light under the sheet. */
  const mood = root.createUniform(Mood, { size: 1, light: 1 });

  /** The page's words at a place on the phone, white in x and the guest count in y. */
  const wordsAt = (p: d.v3f) => {
    'use gpu';
    const uv = d.vec2f((p.x + PAGE.half) / (PAGE.half * 2), (cloth.place.$.top - p.y) / tallest);
    return std.textureSampleLevel(page.ink.$, smooth.$, uv, 0).xy;
  };

  const Toy = instances.define('Toy', {
    host: { skin: d.f32 },
    material: (pixel, base) => {
      'use gpu';
      const p = pixel.point.position;
      const look = shading.Material(base);
      const skin = pixel.instance.skin;
      const count = d.vec3f(COUNT.x, cloth.place.$.top - COUNT.below, 0);
      const written = std.select(p, count + (p - count) / mood.$.size, skin === LABEL);
      const words = wordsAt(written) * std.step(0.5, pixel.point.normal.z);
      const middle = d.vec2f(0, cloth.place.$.top - TALL);
      const half = d.vec2f(PHONE.half, TALL) - PHONE.border;
      const edge = sdRoundedBox2d(p.xy - middle, half, PHONE.corner - PHONE.border);
      const inside =
        std.saturate(0.5 - edge / std.max(std.fwidth(edge), 1e-4)) *
        std.step(0.5, pixel.point.normal.z);
      if (skin === BACKDROP) {
        const glow = std.exp(-std.dot(p.xy - d.vec2f(-1, 6), p.xy - d.vec2f(-1, 6)) * 0.012);
        look.color = base.color * std.mix(d.vec3f(0.86, 0.72, 0.72), d.vec3f(1.06), glow);
      }
      if (skin === SCREEN) {
        const down = std.saturate((cloth.place.$.top - p.y) / 9);
        const screen =
          PAINT.screen * std.mix(d.vec3f(1.08, 1.05, 1.02), d.vec3f(0.9, 0.86, 1), down);
        look.color = std.mix(base.color, std.mix(screen, PAINT.cream, words.x), inside);
        look.roughness = std.mix(base.roughness, 0.8, inside);
      }
      if (skin === LABEL) look.color = std.mix(base.color, PAINT.ink, words.y);
      // The page dims behind a sheet that rises, as apps do it, but not the phone nor the wall
      const dims = std.select(
        std.select(d.f32(1), inside, skin === SCREEN),
        d.f32(0),
        skin === BACKDROP,
      );
      look.color *= std.mix(1, mood.$.light, dims);
      return look;
    },
  });

  const toys = instances.create(root, pool, { kind: Toy, capacity: 32 });
  const ball = pool.add(meshes.sphere({ radius: 1, segments: 48, rings: 24 }));
  const plane = pool.add(slab(box(40, 40), { depth: 0.2, radius: 0.1, soft: 0.05 }));
  const phone = pool.add(
    slab(box(PHONE.half, TALL), { depth: PHONE.thick, radius: PHONE.corner, soft: 0.16 }),
  );
  const [wallX, wallZ, wallH] = HOUSE.walls;
  const [roofX, roofZ, roofY] = HOUSE.roof;
  const walls = pool.add(
    slab(box(wallX, wallH / 2), { depth: wallZ * 2, radius: 0.1, soft: 0.06 }),
  );
  const roof = pool.add(
    slab(
      [
        [-roofZ, 0],
        [roofZ, 0],
        [0, HOUSE.rise],
      ],
      { depth: roofX * 2, radius: 0.09, soft: 0.05 },
    ),
  );
  const { chimney } = HOUSE;
  const stack = pool.add(
    slab(box(chimney.half, 0.55), { depth: chimney.half * 2, radius: 0.05, soft: 0.04 }),
  );
  const pane = pool.add(slab(box(0.17, 0.2), { depth: 0.08, radius: 0.06, soft: 0.02 }));
  const door = pool.add(slab(box(0.2, 0.36), { depth: 0.1, radius: 0.18, soft: 0.03 }));
  const label = pool.add(
    slab(box(COUNT.half[0], COUNT.half[1]), { depth: 0.34, radius: 0.35, soft: 0.09 }),
  );
  const moon = pool.add(slab(box(1.75, 1.75), { depth: 0.22, radius: 1.749, soft: 0.06 }));
  const cloud = pool.add(slab(box(0.62, 0.17), { depth: 0.24, radius: 0.169, soft: 0.08 }));

  toys.add(plane, { position: [0, 6, WALL - 0.1], color: PAINT.wall, skin: BACKDROP });
  const body = toys.add(phone, { color: PAINT.shell, roughness: 0.32, skin: SCREEN });

  /** Toys that keep their place from the house's ground, and from the phone's top edge. */
  const grounded: { id: ReturnType<typeof toys.add>; at: readonly number[] }[] = [];
  const hung: { id: ReturnType<typeof toys.add>; at: readonly number[] }[] = [];
  type Values = NonNullable<Parameters<typeof toys.add>[1]>;
  const ground = (model: typeof ball, at: readonly number[], values: Values) => {
    grounded.push({
      id: toys.add(model, values),
      at: [HOUSE.x + at[0], at[1], HOUSE.z + at[2]],
    });
  };
  const hang = (model: typeof ball, at: readonly number[], values: Values) => {
    const id = toys.add(model, values);
    hung.push({ id, at });
    return id;
  };

  ground(ball, [0, -0.3, 0], { scale: [1.7, 0.42, 1], color: PAINT.grass });
  ground(walls, [0, wallH / 2, 0], { color: PAINT.cream });
  ground(roof, [0, roofY, 0], { rotation: [...TURNED], color: PAINT.coral });
  ground(stack, [chimney.x, chimney.top - 0.55, chimney.z], { color: PAINT.cream });
  ground(door, [0, 0.38, wallZ], { color: PAINT.pine });
  for (const side of [-1, 1]) {
    ground(pane, [side * HOUSE.pane.x, HOUSE.pane.y, wallZ], {
      color: PAINT.butter,
      emission: [0.5, 0.3, 0.06],
    });
  }
  ground(moon, [0, 1.35, -HOUSE.z + 0.05], { color: PAINT.butter });
  ground(cloud, [-1.35, 2.35, -HOUSE.z + 0.3], { color: PAINT.cream });
  ground(cloud, [1.1, 0.75, -HOUSE.z + 0.3], { color: PAINT.cream });

  const count = hang(label, [COUNT.x, COUNT.below, 0.17], { color: PAINT.butter, skin: LABEL });

  return {
    renderer: toys.renderer(),

    /** Puts everything where a picture's proportions want it. */
    fit(stage: Stage) {
      cloth.place.write({ ground: stage.ground, top: stage.top });
      toys.write(body, { position: [0, stage.top - TALL, -PHONE.thick / 2] });
      for (const { id, at } of grounded) {
        toys.write(id, { position: [at[0], stage.ground + at[1], at[2]] });
      }
      for (const { id, at } of hung) {
        toys.write(id, { position: [at[0], stage.top - at[1], at[2]] });
      }
    },
    /** Swells the guest count `by` a share of its size, and dims the page `down`, from 0 to 1. */
    write(by: number, down: number) {
      const size = 1 + by;
      mood.write({ size, light: 1 - 0.45 * down });
      toys.write(count, { scale: [size, size, size] });
    },
  };
}
