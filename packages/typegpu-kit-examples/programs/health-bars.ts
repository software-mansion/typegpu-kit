// Game HUD: health bars over units, one size on the screen, and a score badge that keeps its corner.
import { sdDisk, sdRoundedBox2d } from '@typegpu/sdf';
import {
  cameras,
  instances,
  lighting,
  meshPool,
  passes,
  pipelines,
  quads,
  targets,
  text,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';

export interface Options {
  /** `text.read(json, atlas)` of the kit's font, or `text.bake(…)` of one the page has. */
  readonly font: text.Baked;
}

const COUNT = 60;
/** The sizes of a bar and of the badge, in points. */
const BAR = d.vec2f(44, 8);
const BADGE = d.vec2f(124, 40);

const Unit = instances.define('Unit', { host: { health: d.f32 } });

/** The badge, which its number lies on. */
const badgeOf = () => {
  'use gpu';
  return quads.moved(quads.anchored(d.vec2f(1, 0), BADGE), d.vec2f(-14, -14));
};

export async function createScene(root: TgpuRoot, surface: Surface, options: Options) {
  const view = cameras.orbit(root, { size: surface, target: [0, 0, 0], distance: 13, pitch: 0.5 });
  const light = lighting.create(root, { shadow: { extent: 26 } });
  const pool = meshPool.create(root);
  const ground = instances.create(root, pool, { capacity: 1 });
  ground.add(pool.add(meshes.plane({ width: 40, depth: 40 })), { color: [0.3, 0.36, 0.26] });
  const units = instances.create(root, pool, { kind: Unit, capacity: COUNT });
  const body = pool.add(meshes.capsule({ radius: 0.24, height: 0.45 }));
  const ids = Array.from({ length: COUNT }, (_, i) => {
    const [out, angle] = [1 + Math.sqrt(i) * 0.95, i * 2.4];
    const position = [Math.cos(angle) * out, 0.46, Math.sin(angle) * out] as const;
    return units.add(body, { position, color: i % 3 ? [0.2, 0.36, 0.75] : [0.75, 0.28, 0.16] });
  });
  const { position, health } = units.gpu;

  const bars = passes.drawing({
    label: 'health bars',
    ...quads.each(units.live(), (row) => {
      'use gpu';
      const head = position(row) + d.vec3f(0, 0.55, 0);
      return quads.fringed(quads.moved(quads.pinned(head, BAR), d.vec2f(0, 8)));
    }),
    blend: pipelines.blend.over,
    pixelOf: ({ local, size, row }) => {
      'use gpu';
      const edge = sdRoundedBox2d(local, size / 2, BAR.y / 2);
      const left = health(row);
      const filled = d.f32(quads.uvOf(local, size).x < left) * quads.fill(edge + 1.5);
      const fill = std.mix(d.vec3f(0.95, 0.25, 0.2), d.vec3f(0.4, 0.85, 0.4), left);
      const color = std.mix(d.vec3f(0.05, 0.06, 0.08), fill, filled);
      return d.vec4f(color, 1) * quads.fill(edge);
    },
  });

  const badge = passes.drawing({
    label: 'badge',
    ...quads.each({ capacity: 1 }, () => {
      'use gpu';
      return quads.fringed(badgeOf());
    }),
    blend: pipelines.blend.over,
    pixelOf: ({ local, size }) => {
      'use gpu';
      const plate = d.vec4f(0.05, 0.06, 0.08, 0.85);
      // A coin, 24 points wide, at the left
      const coin = sdDisk(local + d.vec2f(size.x / 2 - 20, 0), 12);
      const gold = d.vec3f(1, 0.75, 0.2) * (1 - 0.3 * quads.stroke(coin + 3, 2));
      const color = std.mix(plate, d.vec4f(gold, 1), quads.fill(coin));
      return color * quads.fill(sdRoundedBox2d(local, size / 2, 20));
    },
  });
  const font = text.font(root, options.font);
  const score = text.create(root, font, {
    capacity: 1,
    length: 8,
    place: (_position, offset) => {
      'use gpu';
      return quads.toClip(badgeOf(), offset + d.vec2f(BADGE.x / 2 - 16, 0));
    },
  });
  score.write(0, '12,480', { em: 20, align: 'right', baseline: 'middle' });

  const screen = targets.create(root, surface, {
    color: { format: surface.format, samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
  });
  const scene = passes
    .create(root, {
      color: screen.color,
      resolve: surface,
      depth: screen.depth,
      camera: view,
      clearColor: [0.42, 0.5, 0.58, 1],
    })
    .pipe(light.inject());
  const solids = units.renderer();
  scene.add(ground.renderer(), solids, bars, badge, score.drawing);
  light.shadow.add(solids);
  await pipelines.compile([light, scene]);

  return {
    view,
    frame(frame: Frame) {
      ids.forEach((id, i) => {
        units.fields.health.set(id, 0.5 + 0.5 * Math.sin(frame.time * 0.5 + i));
      });
      view.update(frame.dt);
      light.shadow.record(frame);
      scene.record(frame);
    },
    destroy() {
      for (const made of [scene, screen, score, font, units, ground, pool, light]) made.destroy();
    },
  };
}
