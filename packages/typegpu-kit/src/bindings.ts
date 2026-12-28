/**
 * Combines resources from several modules in one bind group. Each part supplies its own shader
 * accessors. A pipeline reads them through the shared layout you pipe into it.
 *
 * @module
 * @injects definition each part's accessors, filled from the shared layout
 * @binds 0 storage: each entry adds one binding of the kind its layout declares
 * @allocates on change: one bind group for each new combination of resources
 * @owns a shared layout and its cached bind groups
 * @records Sets the group on a render or compute pass with `bind(pass)`.
 */

import {
  d,
  tgpu,
  type LayoutEntryToInput,
  type TgpuBindGroup,
  type TgpuBindGroupLayout,
  type TgpuLayoutEntry,
  type TgpuRoot,
  type TgpuComputePass,
  type TgpuRenderCommands,
} from 'typegpu';
import type { Inject, Produces } from './inject.ts';

export type Entries = Record<string, TgpuLayoutEntry>;

/** Takes each resource directly or through a handle that supplies its current value. */
export type Inputs<E extends Entries> = {
  readonly [K in keyof E]: LayoutEntryToInput<E[K]> | Produces<LayoutEntryToInput<E[K]>>;
};

/** Provides shader access to the entries of a layout. */
export type Values<E extends Entries> = TgpuBindGroupLayout<E>['$'];

/** Describes the entries and resources a module contributes to a shared layout. */
export interface Part<E extends Entries = Entries> {
  readonly entries: E;
  readonly resources: Inputs<E>;
  /** Fills the module's accessors from its entries in the shared layout. */
  inject(values: Values<E>): Inject;
}

// oxlint-disable-next-line typescript/no-explicit-any -- each part has its own entry types
export type AnyPart = Part<any>;
export type Shareable = AnyPart | { readonly part: AnyPart; readonly inject?: () => Inject };

/** Holds the shader accessors for one call to `bind`. */
export interface Bound<E extends Entries> extends Part<E> {
  readonly $: Values<E>;
}

// oxlint-disable-next-line typescript/no-explicit-any -- an accessor of whichever schema the entry has
type AnyAccessor = any;

function accessorOf(entry: TgpuLayoutEntry, message: string): AnyAccessor {
  const empty = (): never => {
    throw new Error(message);
  };

  if ('uniform' in entry) return tgpu.accessor(entry.uniform as d.AnyData, empty);

  if ('storage' in entry) {
    const schema = entry.storage as d.AnyData;
    return entry.access === 'mutable'
      ? tgpu.mutableAccessor(schema, empty)
      : tgpu.accessor(schema, empty);
  }

  if ('texture' in entry) return tgpu.accessor(entry.texture, empty);
  if ('storageTexture' in entry) return tgpu.accessor(entry.storageTexture, empty);
  if ('externalTexture' in entry) return tgpu.accessor(entry.externalTexture, empty);
  if ('sampler' in entry) {
    const schema = entry.sampler === 'comparison' ? d.comparisonSampler() : d.sampler();
    return tgpu.accessor(schema, empty);
  }

  throw new Error(
    'Bindings take uniforms, storage, textures, storage textures, external textures and samplers.',
  );
}

/**
 * Declares entries once. Each call to `bind` gives you a part with its own shader reads at
 * `part.$`. Pass a message to name the module when a shader reads it without a shared fill.
 *
 * @param entries the named bindings and their types
 * @returns a layout whose `bind` pairs resources with shader accessors
 */
export function layout<const E extends Entries>(entries: E) {
  const names = Object.keys(entries) as (keyof E & string)[];
  return {
    bind<const R extends Inputs<E>>(resources: R, message?: string): Bound<E> {
      const $ = {} as Values<E>;
      const accessors = names.map((name) => {
        const accessor = accessorOf(
          entries[name],
          message ??
            `binding '${name}' is read but not shared. Pipe the shared layout into the pipeline, such as \`root.pipe(shared.inject())\`.`,
        ).$name(name);
        Object.defineProperty($, name, { get: () => accessor.$ });
        return accessor;
      });
      return {
        entries,
        resources,
        $,
        inject: (values) => (cfg) =>
          names.reduce((next, name, i) => next.with(accessors[i], () => values[name]), cfg),
      };
    },
  };
}

/** Combines the fills and resources for one layout. */
export interface Shared {
  readonly layout: TgpuBindGroupLayout;
  inject(): Inject;
  /** Returns the group of the resources the parts hold now, made once for each combination. */
  group(): TgpuBindGroup;
  /** Sets the current group on a pass. */
  bind(pass: TgpuRenderCommands | TgpuComputePass): void;
}

interface Cache {
  readonly next: WeakMap<object, Cache>;
  group?: TgpuBindGroup;
}

/**
 * Combines parts in order. A part can appear in several layouts; pass each part once per share.
 * Pipe `shared.inject()` into the pipeline and call `shared.bind(pass)` before drawing or dispatching.
 *
 * @param parts the resources to bind together, in binding order
 * @returns a shared layout with the fills and bind group for its parts
 */
export function share(root: TgpuRoot, parts: readonly Shareable[]): Shared {
  const entries: Entries = {};
  const places: { readonly key: string; readonly name: string; readonly part: AnyPart }[] = [];
  const fills = parts.flatMap((item, i) => {
    const part = 'part' in item ? item.part : item;
    const values = {} as Values<Entries>;
    for (const name of Object.keys(part.entries)) {
      const key = `part${i}_${name}`;
      entries[key] = part.entries[name];
      places.push({ key, name, part });
      Object.defineProperty(values, name, { get: () => shared.$[key] });
    }
    const own = 'part' in item && item.inject?.();
    return own ? [part.inject(values), own] : [part.inject(values)];
  });
  const shared = tgpu.bindGroupLayout(entries).$name('shared');
  const inject: Inject = (cfg) => fills.reduce((next, fill) => next.pipe(fill), cfg);

  const resourceAt = ({ part, name }: (typeof places)[number]): object => {
    const input = part.resources[name];
    return 'output' in input ? input.output : input;
  };
  const cache: Cache = { next: new WeakMap() };
  const group = () => {
    let node = cache;
    for (const place of places) {
      const resource = resourceAt(place);
      let child = node.next.get(resource);
      if (!child) node.next.set(resource, (child = { next: new WeakMap() }));
      node = child;
    }
    node.group ??= root.createBindGroup(
      shared,
      Object.fromEntries(places.map((place) => [place.key, resourceAt(place)])) as Record<
        string,
        LayoutEntryToInput<TgpuLayoutEntry>
      >,
    );
    return node.group;
  };

  return {
    layout: shared,
    inject: () => inject,
    group,
    bind: (pass) => pass.setBindGroup(shared, group()),
  };
}
