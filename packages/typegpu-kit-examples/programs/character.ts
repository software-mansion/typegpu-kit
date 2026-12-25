// A skinned glTF character that crossfades between skeletal animation clips, such as idle and walk.
import {
  cameras,
  instances,
  lighting,
  meshPool,
  passes,
  pipelines,
  targets,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import * as gltf from '@typegpu/kit/gltf';
import * as poses from '@typegpu/kit/poses';
import { d, type TgpuRoot } from 'typegpu';

export interface Options {
  /** A rigged `.glb`, from `await gltf.load(url)`. */
  readonly model: gltf.ModelData;
  /** The file with the clips, when they come apart from the model. Default the model. */
  readonly moves?: gltf.ModelData;
  /** The names of two clips in it. */
  readonly idle: string;
  readonly walk: string;
  /** Decodes the model's images. Default the browser's decoder. */
  readonly decode?: meshPool.Options['decode'];
}

/** Each figure draws in the pose its row names. */
const Figure = instances.define('Figure', {
  host: { pose: d.u32 },
  pose: (figure) => {
    'use gpu';
    return figure.pose;
  },
});

export async function createScene(root: TgpuRoot, surface: Surface, options: Options) {
  const { model, moves = model } = options;
  const view = cameras.orbit(root, { size: surface, target: [0, 1, 0], distance: 5, pitch: 0.3 });
  const light = lighting.create(root, { shadow: { extent: 12 } });

  const figures = poses.create(
    root,
    model.skin!,
    { idle: poses.clip(moves, options.idle), walk: poses.clip(moves, options.walk) },
    { capacity: 4 },
  );

  const ground = meshes.plane({ width: 12, depth: 12 });
  const pool = meshPool.create(root, {
    ...meshPool.roomFor([model, ground]),
    ...(options.decode && { decode: options.decode }),
  });
  const body = pool.add(model);
  const people = instances.create(root, pool, { kind: Figure, capacity: 16 });
  const floor = instances.create(root, pool, { capacity: 1 });
  floor.add(pool.add(ground), { color: [0.4, 0.42, 0.45] });
  const pose = figures.add('idle', 0);
  people.add(body, { pose });

  const screen = targets.create(root, surface, {
    color: { format: surface.format, samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
  });
  const scene = passes
    .create(root, { color: screen.color, resolve: surface, depth: screen.depth, camera: view })
    .beneath(light.inject());
  // The renderer reads the joints
  const renderers = [people.renderer().pipe(figures.inject()), floor.renderer()];
  const drawn = renderers.map((each) => scene.add(each));
  const cast = renderers.map((each) => light.shadow.add(each));
  await Promise.all([body.ready, pipelines.compile([figures, light, scene])]);

  let walking = false;
  let turned = false;

  return {
    view,
    walk(on: boolean) {
      turned = on !== walking;
      walking = on;
    },
    frame(frame: Frame) {
      // Both clips blend for 0.25 s
      if (turned) figures.play(pose, walking ? 'walk' : 'idle', frame.time, { fade: 0.25 });
      turned = false;

      view.update(frame.dt);
      screen.fit();
      people.flush();
      floor.flush();
      const compute = frame.encoder.beginComputePass();
      figures.animate(compute, frame.time);
      compute.end();
      light.shadow.record(frame, cast);
      scene.record(frame, drawn);
    },
    destroy() {
      for (const made of [scene, light, figures, people, floor, pool, screen]) made.destroy();
    },
  };
}
