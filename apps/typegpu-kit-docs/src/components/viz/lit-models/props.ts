import { instances, meshPool } from '@typegpu/kit';
import type { TgpuRoot } from 'typegpu';

/** A piece of the scene: a model by name, and its row's values. */
export interface Placement {
  readonly model: string;
  /** Its position, rotation, scale and any material field, such as `emission`. */
  readonly values: instances.Values;
}

/** One pool of every model and shape, and one set of instances placing them. */
export function createProps(
  root: TgpuRoot,
  models: Readonly<Record<string, meshPool.ModelData | meshPool.Shape>>,
  placements: readonly Placement[],
) {
  const pool = meshPool.create(root);
  const added = new Map(Object.entries(models).map(([name, item]) => [name, pool.add(item)]));
  const props = instances.create(root, pool, { capacity: placements.length });
  for (const { model, values } of placements) props.add(added.get(model)!, values);

  return {
    renderer: props.renderer(),
    /** Settles once every model's textures are on the GPU. */
    ready: Promise.all([...added.values()].map((model) => model.ready)),
    destroy() {
      props.destroy();
      pool.destroy();
    },
  };
}
