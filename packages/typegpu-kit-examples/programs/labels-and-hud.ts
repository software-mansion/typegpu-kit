// Text: a HUD score in the corner of the screen, and a name tag (billboard) above each thing.
import {
  cameras,
  instances,
  lighting,
  meshPool,
  passes,
  pipelines,
  targets,
  text,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';

export interface Options {
  /** `text.read(json, atlas)` of `@typegpu/kit/fonts/inter.json` and `inter.rgba`, or of your own. */
  readonly font: text.Baked;
}

const NAMES = ['Ada', 'Grace', 'Katherine'];

/** Your own shader over the glyphs: a black outline, so names read over anything. */
const outlined = (fragment: text.Fragment) => {
  'use gpu';
  const width = std.min(2, fragment.reach - 0.5);
  const fill = std.saturate(fragment.distance + 0.5);
  const alpha = std.saturate(fragment.round + width + 0.5) * fragment.color.w;
  return d.vec4f(fragment.color.xyz * fill * alpha, alpha);
};

export async function createScene(root: TgpuRoot, surface: Surface, options: Options) {
  const view = cameras.orbit(root, { size: surface, target: [0, 0.6, 0], distance: 8, pitch: 0.4 });
  const light = lighting.create(root);
  const pool = meshPool.create(root, { capacity: 1 });
  const ball = pool.add(meshes.sphere());
  const things = instances.create(root, pool, { capacity: NAMES.length });
  const font = text.font(root, options.font);

  // In the world, turned to the camera, 0.35 units tall
  const tags = text.create(root, font, { capacity: NAMES.length, length: 16, shade: outlined });
  NAMES.forEach((name, i) => {
    const x = (i - 1) * 2.2;
    things.add(ball, { position: [x, 0.5, 0], color: [0.8, 0.45, 0.2] });
    tags.write(i, name, { em: 0.35, baseline: 'bottom' });
    tags.labels.patch({ [i]: { position: [x, 1.3, 0], color: [1, 1, 1, 1] } });
  });

  // On the screen, in pixels from the top left, 22 points tall
  const hud = text.create(root, font, { capacity: 1, length: 24, place: text.screen });
  hud.labels.patch({ 0: { position: [24, 24, 0], color: [1, 0.85, 0.3, 1] } });

  const screen = targets.create(root, surface, {
    color: { format: surface.format, samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
  });
  const scene = passes
    .create(root, { color: screen.color, resolve: surface, depth: screen.depth, camera: view })
    .beneath(light.inject());
  // Text blends over what is drawn, so it comes last
  const drawn = [scene.add(things.renderer()), scene.add(tags.drawing), scene.add(hud.drawing)];
  await pipelines.compile([scene]);

  let shown = -1;
  let score = 0;

  return {
    view,
    setScore(value: number) {
      score = value;
    },
    frame(frame: Frame) {
      if (score !== shown) {
        hud.write(0, `Score ${score}`, { em: 22, align: 'left', baseline: 'top' });
        shown = score;
      }
      view.update(frame.dt);
      screen.fit();
      things.flush();
      scene.record(frame, drawn);
    },
    destroy() {
      for (const made of [scene, tags, hud, font, things, pool, light, screen]) made.destroy();
    },
  };
}
