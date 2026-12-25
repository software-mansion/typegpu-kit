import { appendFileSync, writeFileSync } from 'node:fs';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { meshes } from '@typegpu/kit/geometry';
import type { TgpuRoot } from 'typegpu';
import { it } from 'vitest';
import * as cameras from '../../src/cameras.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';
import * as instances from '../../src/render/instances.ts';
import * as lighting from '../../src/render/lighting.ts';
import * as meshPool from '../../src/render/meshPool.ts';
import * as oldInstances from './old/instances.ts';
import * as oldPool from './old/meshPool.ts';

const SIZE = { width: 2560, height: 1440 };
const PARTS = 5;
const report = (line: string) => appendFileSync(process.env.LAB_OUT ?? '/dev/stdout', `${line}\n`);
const median = (list: number[]) => list.toSorted((a, b) => a - b)[list.length >> 1]!;

/** A character of five balls, 288 triangles each, as a model of five meshes with its own look. */
const character = (): meshPool.ModelData => {
  const ball = meshes.sphere({ radius: 0.3, segments: 16, rings: 10 });
  const corners = Array.from({ length: ball.vertexCount }, (_, i) => ball.vertexAt(i));
  const indices = Uint32Array.from({ length: ball.indexCount }, (_, i) => ball.indexAt(i));
  return {
    images: [],
    meshes: Array.from({ length: PARTS }, (_, part) => ({
      positions: Float32Array.from(
        corners.flatMap(({ position: p }) => [p.x, p.y + part * 0.4, p.z]),
      ),
      normals: Float32Array.from(corners.flatMap(({ normal: n }) => [n.x, n.y, n.z])),
      uvs: Float32Array.from(corners.flatMap(({ uv }) => [uv.x, uv.y])),
      indices,
      material: {
        color: [part / PARTS, 0.5, 1 - part / PARTS, 1] as const,
        roughness: 0.6,
        metallic: 0,
        emission: [0, 0, 0] as const,
        textures: {},
      },
    })),
  };
};

/** Counts what a device makes, and what one frame draws and dispatches. */
function count(root: TgpuRoot) {
  const { device } = root;
  const made = { buffers: 0, bytes: 0, pipelines: 0 };
  const createBuffer = device.createBuffer.bind(device);
  device.createBuffer = (descriptor) => {
    made.buffers++;
    made.bytes += descriptor.size;
    return createBuffer(descriptor);
  };
  for (const name of ['createRenderPipelineAsync', 'createComputePipelineAsync'] as const) {
    const create = device[name].bind(device) as (descriptor: never) => Promise<never>;
    device[name] = ((descriptor: never) => {
      made.pipelines++;
      return create(descriptor);
    }) as never;
  }
  return made;
}

interface Version {
  readonly name: string;
  /** Moves every character on the CPU, uploads and records the frame's passes. */
  frame(
    encoder: ReturnType<TgpuRoot['createCommandEncoder']>,
    move: boolean,
    last?: GPURenderPassTimestampWrites,
  ): void;
  readonly made: ReturnType<typeof count>;
}

async function build(
  root: TgpuRoot,
  name: 'old' | 'new' | 'early',
  characters: number,
  spacing: number,
  cull: boolean,
  shadow: boolean,
): Promise<Version> {
  const made = count(root);
  const before = { ...made };
  if (process.env.DUMP) {
    const create = root.device.createShaderModule.bind(root.device);
    let at = 0;
    root.device.createShaderModule = (descriptor) => {
      writeFileSync(`${process.env.DUMP}/${name}-${at++}.wgsl`, descriptor.code);
      return create(descriptor);
    };
  }
  const side = Math.ceil(Math.sqrt(characters));
  const view = cameras.orbit(root, {
    size: SIZE,
    target: [0, 0, 0],
    distance: side * spacing * 0.7,
    pitch: 0.5,
  });
  const light = lighting.create(root, shadow ? { shadow: { extent: side * spacing } } : {});
  const screen = targets.create(root, SIZE, {
    color: { format: 'rgba16float' },
    depth: { format: 'depth24plus' },
  });
  screen.fit();
  const into = passes.create(root, { color: screen.color, depth: screen.depth, camera: view });
  const at = (i: number): [number, number, number] => [
    ((i % side) - side / 2) * spacing,
    0,
    (Math.floor(i / side) - side / 2) * spacing,
  ];
  const data = character();

  let flush: () => void;
  let culling: ((pass: never) => void) | undefined;
  let fields: { set(id: never, x: number, y: number, z: number): unknown };
  let ids: unknown[];
  let renderer: passes.Compound<never, never>;
  if (name === 'old') {
    const pool = oldPool.create(root, oldPool.roomFor([data]));
    const model = pool.add(data as oldPool.ModelData);
    const things = oldInstances.create(root, pool, { capacity: characters * PARTS });
    ids = Array.from({ length: characters }, (_, i) =>
      things.add(model as never, { position: at(i) } as never),
    );
    const drawing = things.renderer({ cull }).pipe(light.inject());
    flush = () => things.flush();
    if (cull) culling = (pass) => drawing.cull(pass);
    fields = things.fields.position as never;
    renderer = drawing as never;
  } else {
    const pool = meshPool.create(root);
    const model = pool.add(data);
    const things = instances.create(root, pool, { capacity: characters });
    ids = Array.from({ length: characters }, (_, i) => things.add(model, { position: at(i) }));
    flush = () => {};
    fields = things.fields.position as never;
    renderer = things.renderer({ cull }).pipe(light.inject()) as never;
  }
  const drawn = into.add(renderer as never) as passes.Drawn;
  const cast = shadow && light.shadow!.add(renderer as never);
  const prepares = [cast, drawn].flatMap((each) => {
    if (!each || name !== 'early') return [];
    const prepare = each.prepare.bind(each);
    each.prepare = () => {};
    return [prepare];
  });
  await Promise.all([into.initAsync(), light.shadow?.initAsync()]);
  let tick = 0;
  const frame: Version['frame'] = (encoder, move, last) => {
    tick++;
    if (move) {
      const lift = Math.sin(tick * 0.1) * 0.1;
      for (let i = 0; i < ids.length; i++) {
        const [x, , z] = at(i);
        fields.set(ids[i] as never, x, lift, z);
      }
    }
    flush();
    if (culling) {
      const pass = encoder.beginComputePass();
      culling(pass as never);
      pass.end();
    }
    for (const prepare of prepares) prepare(encoder);
    if (cast) light.shadow!.record(encoder, [cast]);
    into.record(encoder, drawn, (last ? { timestampWrites: last } : {}) as never);
  };
  const encoder = root.createCommandEncoder();
  frame(encoder, true);
  encoder.submit();
  return {
    name,
    frame,
    made: {
      buffers: made.buffers - before.buffers,
      bytes: made.bytes - before.bytes,
      pipelines: made.pipelines - before.pipelines,
    },
  };
}

const SCENES = [
  {
    what: '4096 moving, culled, shadow',
    characters: 4096,
    spacing: 1.2,
    cull: true,
    shadow: true,
    move: true,
    repeats: 4,
  },
  {
    what: '4096 still, culled, shadow',
    characters: 4096,
    spacing: 1.2,
    cull: true,
    shadow: true,
    move: false,
    repeats: 4,
  },
  {
    what: '4096 still, culled',
    characters: 4096,
    spacing: 1.2,
    cull: true,
    shadow: false,
    move: false,
    repeats: 4,
  },
  {
    what: '4096 still, unculled',
    characters: 4096,
    spacing: 1.2,
    cull: false,
    shadow: false,
    move: false,
    repeats: 4,
  },
  {
    what: '16 close up, unculled',
    characters: 16,
    spacing: 0.7,
    cull: false,
    shadow: false,
    move: false,
    repeats: 64,
  },
];

it.each(SCENES)(
  '$what',
  async ({ what, characters, spacing, cull, shadow, move, repeats }) => {
    const root = await gpuRoot({ features: ['indirect-first-instance', 'timestamp-query'] });
    const { device } = root;
    const versions: Version[] = [];
    for (const name of ['old', 'new', 'early'] as const) {
      versions.push(await build(root, name, characters, spacing, cull, shadow));
    }

    const querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
    const resolved = device.createBuffer({ size: 16, usage: 0x200 | 0x4 });
    const read = device.createBuffer({ size: 16, usage: 0x1 | 0x8 });
    // A pass without a dispatch writes no timestamp
    const nothing = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: '@compute @workgroup_size(1) fn main() {}' }),
      },
    });
    const cpu: Record<string, number[]> = { old: [], new: [], early: [] };
    const gpu: Record<string, number[]> = { old: [], new: [], early: [] };
    for (let round = 0; round < 44; round++) {
      for (const { name, frame } of round % 2 ? versions : versions.toReversed()) {
        const start = performance.now();
        const encoder = root.createCommandEncoder();
        frame(encoder, move);
        const commands = root.unwrap(encoder).finish();
        const took = performance.now() - start;
        device.queue.submit([commands]);

        const timed = root.createCommandEncoder();
        const raw = root.unwrap(timed);
        const opening = raw.beginComputePass({
          timestampWrites: { querySet, beginningOfPassWriteIndex: 0 },
        });
        opening.setPipeline(nothing);
        opening.dispatchWorkgroups(1);
        opening.end();
        for (let i = 0; i < repeats; i++) {
          frame(timed, false, i === repeats - 1 ? { querySet, endOfPassWriteIndex: 1 } : undefined);
        }
        raw.resolveQuerySet(querySet, 0, 2, resolved, 0);
        raw.copyBufferToBuffer(resolved, 0, read, 0, 16);
        timed.submit();
        await read.mapAsync(1);
        const [from, to] = new BigUint64Array(read.getMappedRange());
        read.unmap();
        if (round < 4) continue;
        cpu[name]!.push(took);
        gpu[name]!.push(Number(to! - from!) / 1e6 / repeats);
      }
    }
    report(`\n${what}`);
    for (const { name, made } of versions) {
      report(
        `  ${name}: cpu ${median(cpu[name]!).toFixed(3)} ms, gpu ${median(gpu[name]!).toFixed(3)} ms, ${made.buffers} buffers of ${(made.bytes / 1e6).toFixed(2)} MB, ${made.pipelines} pipelines`,
      );
    }
  },
  60_000,
);
