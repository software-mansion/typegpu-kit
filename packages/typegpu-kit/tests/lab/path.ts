/** The path from a glTF file to a crowd of lit, animated, shadowed characters, old and new. */
import * as cameras from '../../src/cameras.ts';
import * as passes from '../../src/passes.ts';
import * as pipelines from '../../src/pipelines.ts';
import * as targets from '../../src/targets.ts';
import type { Frame } from '../../src/frames.ts';
import type { Surface } from '../../src/index.ts';
import * as gltf from '@typegpu/kit/gltf';
import * as instances from '../../src/render/instances.ts';
import * as lighting from '../../src/render/lighting.ts';
import * as meshPool from '../../src/render/meshPool.ts';
import * as poses from '../../src/render/poses.ts';
import * as oldInstances from './old/instances.ts';
import * as oldPool from './old/meshPool.ts';
import { d, type TgpuRoot } from 'typegpu';

const spread = (i: number) => [(i % 32) * 2, 0, Math.floor(i / 32) * -2] as const;

export async function before(root: TgpuRoot, surface: Surface, file: ArrayBuffer) {
  const view = cameras.orbit(root, { size: surface, target: [0, 1, 0], distance: 12 });
  const screen = targets.create(root, surface, { depth: targets.DEPTH });
  const light = lighting.create(root, { shadow: { extent: 40 } });
  const scene = passes
    .create(root, { color: surface, depth: screen.depth, camera: view })
    .beneath(light.inject());

  const data = gltf.read(file);
  const walk = poses.clip(data, 'Walking');
  const figures = poses.create(root, data.skin!, { walk }, { capacity: 1024 });
  const pool = oldPool.create(root, oldPool.roomFor([data]));
  const knight = pool.add(data);
  const Knight = oldInstances.define('Knight', {
    host: { pose: d.u32 },
    pose: (row) => {
      'use gpu';
      return row.pose;
    },
  });
  const capacity = 1024 * knight.meshes.length;
  const crowd = oldInstances.create(root, pool, { kind: Knight, capacity });
  for (let i = 0; i < 1024; i++) {
    crowd.add(knight, { position: spread(i), pose: figures.add('walk', i * 0.1) });
  }
  const renderer = crowd.renderer({ cull: true }).pipe(figures.inject());
  const shown = scene.add(renderer);
  const cast = light.shadow.add(renderer);
  await Promise.all([knight.ready, pipelines.compile([light, scene, figures])]);

  return {
    frame(frame: Frame) {
      view.update(frame.dt);
      screen.fit();
      crowd.flush();
      const pass = frame.encoder.beginComputePass();
      figures.animate(pass, frame.time);
      renderer.cull(pass);
      pass.end();
      light.shadow.record(frame, cast);
      scene.record(frame, shown);
    },
    destroy() {
      for (const made of [screen, light, figures, pool, crowd]) made.destroy();
    },
  };
}

export async function after(root: TgpuRoot, surface: Surface, file: ArrayBuffer) {
  const view = cameras.orbit(root, { size: surface, target: [0, 1, 0], distance: 12 });
  const screen = targets.create(root, surface, { depth: targets.DEPTH });
  const light = lighting.create(root, { shadow: { extent: 40 } });
  const scene = passes
    .create(root, { color: surface, depth: screen.depth, camera: view })
    .beneath(light.inject());

  const data = gltf.read(file);
  const walk = poses.clip(data, 'Walking');
  const figures = poses.create(root, data.skin!, { walk }, { capacity: 1024 });
  const pool = meshPool.create(root);
  const knight = pool.add(data);
  const crowd = instances.create(root, pool, { kind: instances.Posed, capacity: 1024 });
  for (let i = 0; i < 1024; i++) {
    crowd.add(knight, { position: spread(i), pose: figures.add('walk', i * 0.1) });
  }
  const renderer = crowd.renderer({ cull: true }).pipe(figures.inject());
  const shown = scene.add(renderer);
  const cast = light.shadow.add(renderer);
  await Promise.all([knight.ready, pipelines.compile([light, scene, figures])]);

  return {
    frame(frame: Frame) {
      view.update(frame.dt);
      screen.fit();
      const pass = frame.encoder.beginComputePass();
      figures.animate(pass, frame.time);
      pass.end();
      light.shadow.record(frame, cast);
      scene.record(frame, shown);
    },
    destroy() {
      for (const made of [screen, light, figures, pool, crowd]) made.destroy();
    },
  };
}
