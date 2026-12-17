import { bindings } from '@typegpu/kit';
import { census } from '@typegpu/kit/debug';
import { recordingRoot } from '@typegpu/kit/testing';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';

export const OWNERS = ['shadow', 'fog', 'palette', 'tint'] as const;
export type Owner = (typeof OWNERS)[number];

/** The owners each `bindings.share` takes. An owner in none keeps fixed bindings. */
export type Shares = readonly (readonly Owner[])[];

/** A layout for each owner, which is one bind group more than a pipeline has. */
export const OPENING: Shares = OWNERS.map((owner) => [owner]);

/**
 * `shares` with `owner` moved into the group that holds `beside`: the pipeline's own group makes
 * it fixed, an empty group gives it a share of its own, and any other joins that group's share.
 */
export function move(shares: Shares, owner: Owner, beside: readonly (Owner | 'output')[]): Shares {
  const rest = shares.map((owners) => owners.filter((each) => each !== owner));
  if (beside.includes('output')) return rest.filter((owners) => owners.length > 0);
  const into = rest.findIndex((owners) => owners.includes(beside[0] as Owner));
  if (into < 0) return [...rest.filter((owners) => owners.length > 0), [owner]];
  return rest
    .map((owners, i) => (i === into ? [...owners, owner] : owners))
    .filter((owners) => owners.length > 0);
}

/** What the device created to bind a replacement for one of an owner's resources. */
export interface Swap {
  readonly pipelines: number;
  readonly bindGroups: number;
}

export interface Placement {
  /** The owners each of the pipeline's groups holds, by group index; `output` is the pipeline's own. */
  readonly groups: readonly (readonly (Owner | 'output')[])[];
  readonly count: number;
  readonly limit: number;
  /** Whether the census finds the pipeline within the device's bind groups. */
  readonly fits: boolean;
  readonly swaps: Readonly<Record<Owner | 'output', Swap>>;
}

const shadowLayout = bindings.layout({ map: { texture: d.textureDepth2d() } });
const fogLayout = bindings.layout({
  volume: { texture: d.texture3d(d.f32) },
  density: { uniform: d.f32 },
});
const paletteLayout = bindings.layout({
  colors: { storage: d.arrayOf(d.vec4f), access: 'readonly' },
});
const tintLayout = bindings.layout({ tint: { uniform: d.vec4f } });
const output = tgpu.mutableAccessor(d.vec4f);

function handle<T>(make: () => T) {
  return {
    output: make(),
    swap() {
      this.output = make();
    },
  };
}

function partsOf(root: TgpuRoot) {
  const map = handle(() =>
    root
      .createTexture({ size: [4, 4], format: 'depth16unorm' })
      .$usage('sampled')
      .createView(d.textureDepth2d())
      .$name('shadow'),
  );
  const volume = handle(() =>
    root
      .createTexture({ size: [2, 2, 2], dimension: '3d', format: 'rgba8unorm' })
      .$usage('sampled')
      .createView(d.texture3d(d.f32))
      .$name('fog'),
  );
  const density = root.createUniform(d.f32).$name('fog');
  const colors = handle(() =>
    root.createBuffer(d.arrayOf(d.vec4f, 2)).$usage('storage').$name('palette'),
  );
  const color = handle(() => root.createUniform(d.vec4f).$name('tint'));
  return {
    shadow: {
      part: shadowLayout.bind({ map }),
      swap: () => map.swap(),
      fixed: {
        get map() {
          return map.output.$;
        },
      },
    },
    fog: {
      part: fogLayout.bind({ volume, density }),
      swap: () => volume.swap(),
      fixed: {
        get volume() {
          return volume.output.$;
        },
        get density() {
          return density.$;
        },
      },
    },
    palette: {
      part: paletteLayout.bind({ colors }),
      swap: () => colors.swap(),
      fixed: {
        get colors() {
          return colors.output.as('readonly').$;
        },
      },
    },
    tint: {
      part: tintLayout.bind({ tint: color }),
      swap: () => color.swap(),
      fixed: {
        get tint() {
          return color.output.$;
        },
      },
    },
  };
}

/** The pipeline's bind groups with each owner's bindings where `shares` puts them. */
export function createProgram(shares: Shares = OPENING): Placement {
  const { root, log } = recordingRoot();
  const limit = root.device.limits.maxBindGroups;
  const counted = census.create(root, { limits: { maxBindGroups: limit } });

  const owned = partsOf(root);
  const groupsOfParts = shares.map((owners) =>
    bindings.share(
      root,
      owners.map((owner) => owned[owner].part),
    ),
  );
  const shared = new Set(shares.flat());
  const { shadow, fog, palette, tint } = owned;
  const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const lit = std.textureLoad(shadow.part.$.map, d.vec2i(), 0);
    const haze = std.textureLoad(fog.part.$.volume, d.vec3i(), 0) * fog.part.$.density;
    output.$ = haze * palette.part.$.colors[0] * tint.part.$.tint * lit;
  });

  const written = () => root.createMutable(d.vec4f).$name('output');
  const first = written();
  const build = (replaced?: Owner | 'output') => {
    let cfg = root.with(output, replaced === 'output' ? written() : first);
    for (const group of groupsOfParts) cfg = cfg.pipe(group.inject());
    if (!shared.has('shadow')) cfg = cfg.pipe(shadow.part.inject(shadow.fixed));
    if (!shared.has('fog')) cfg = cfg.pipe(fog.part.inject(fog.fixed));
    if (!shared.has('palette')) cfg = cfg.pipe(palette.part.inject(palette.fixed));
    if (!shared.has('tint')) cfg = cfg.pipe(tint.part.inject(tint.fixed));
    return cfg.createComputePipeline({ compute: kernel });
  };

  /** One frame's pass, with every shared group set. */
  const dispatch = (pipeline: ReturnType<typeof build>) =>
    groupsOfParts
      .reduce((bound, group) => bound.with(group.group()), pipeline)
      .dispatchWorkgroups(1);

  const pipeline = build();
  dispatch(pipeline);

  const named = [...OWNERS, 'output' as const];
  const groups: (Owner | 'output')[][] = [];
  const declarations = log.shaders
    .join('\n')
    .matchAll(/@group\((\d+)\) @binding\(\d+\) var(?:<[^>]+>)? (\w+)/g);
  for (const [, group, name] of declarations) {
    const owner =
      named.find((each) => name!.startsWith(each)) ??
      OWNERS.find((each) =>
        Object.keys(owned[each].part.entries).some((key) => name!.includes('_' + key)),
      )!;
    const holds = (groups[Number(group)] ??= []);
    if (!holds.includes(owner)) holds.push(owner);
  }
  const count = counted.pipelines[0].groups;
  const fits = counted.overBudget.length === 0;

  // What the next frame creates once an owner has a new resource to bind
  const swaps = {} as Record<Owner | 'output', Swap>;
  for (const owner of named) {
    const before = log.counts();
    if (owner !== 'output') owned[owner].swap();
    dispatch(owner !== 'output' && shared.has(owner) ? pipeline : build(owner));
    const after = log.counts();
    swaps[owner] = {
      pipelines: after.pipelines - before.pipelines,
      bindGroups: after.bindGroups - before.bindGroups,
    };
  }

  return { groups, count, limit, fits, swaps };
}
