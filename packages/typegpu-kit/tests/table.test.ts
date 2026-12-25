import { d, tgpu } from 'typegpu';
import { describe, expect, expectTypeOf, it } from 'vitest';
import * as frames from '../src/frames.ts';
import * as history from '../src/history.ts';
import * as lists from '../src/lists.ts';
import * as table from '../src/table.ts';
import { recordingRoot } from '../src/testing.ts';

// host: pos 0..12, kind 12, scale 16; stride 32. device: health 0, vel 8; stride 16.
const Enemy = table.define('Enemy', {
  host: { pos: d.vec3f, kind: d.u32, scale: d.f32 },
  device: { health: d.f32, vel: d.vec2f },
});

function setup(options: Partial<table.Options<typeof Enemy>> = {}) {
  const { root, log, bytes } = recordingRoot();
  const enemies = table.create(root, Enemy, { capacity: 8, ...options });
  const gpu = {
    host: () => new Float32Array(bytes(enemies.buffers.host!).buffer),
    hostU32: () => new Uint32Array(bytes(enemies.buffers.host!).buffer),
    device: () => new Float32Array(bytes(enemies.buffers.device!).buffer),
    live: () => new Uint32Array(bytes(enemies.buffers.live).buffer),
    span: () => new Uint32Array(bytes(enemies.buffers.span.buffer).buffer),
  };
  const buffers = {
    host: root.unwrap(enemies.buffers.host!),
    device: root.unwrap(enemies.buffers.device!),
    live: root.unwrap(enemies.buffers.live),
    span: root.unwrap(enemies.buffers.span.buffer),
  };
  const name = (buffer: GPUBuffer) =>
    Object.entries(buffers).find(([, each]) => each === buffer)?.[0] ?? 'other';
  /** Flushes, with no frame, and returns the uploads as `name offset+size`. */
  const flush = () => {
    const before = log.writes.length;
    enemies.flush();
    return log.writes.slice(before).map((w) => `${name(w.buffer)} ${w.offset}+${w.size}`);
  };
  return { root, enemies, gpu, flush };
}

const define = (host: table.Props) => () => table.define('Enemy', { host });

describe('definition', () => {
  it('exposes each part as a typed array schema, named types and typed getters', () => {
    const host = table.rows(Enemy, 'host', 8);
    const device = table.rows(Enemy, 'device', 8);
    expectTypeOf(host).toEqualTypeOf<table.RowArray<{ pos: d.Vec3f; kind: d.U32; scale: d.F32 }>>();
    expectTypeOf(device).toEqualTypeOf<table.RowArray<{ health: d.F32; vel: d.Vec2f }>>();
    expect(device.elementType.propTypes).toEqual({ health: d.f32, vel: d.vec2f });
    expect([d.sizeOf(host), d.sizeOf(device)]).toEqual([8 * 32, 8 * 16]);

    const { root } = recordingRoot();
    const options: table.Options<typeof Enemy> = { capacity: 4, defaults: { health: 10 } };
    const enemies: table.Table<typeof Enemy> = table.create(root, Enemy, options);
    const scale: table.Fields<typeof Enemy>['scale'] = enemies.fields.scale;
    expect(scale.get(enemies.add())).toBe(0);
    // @ts-expect-error: an enemy has no speed
    table.create(root, Enemy, { capacity: 4, defaults: { speed: 1 } });
    const Light = table.define('Light', { host: { kind: d.f32 } });
    // @ts-expect-error: kind is an f32 here
    const kind: table.Getter<d.U32> = Light.kind;
    void kind;
  });

  it('refuses keywords, f16, reserved and doubled names, empty tables and missing parts', () => {
    expect(define({ from: d.vec3f })).toThrow("Invalid property key 'from'");
    expect(define({ heat: d.f16 })).toThrow("'heat' has type f16");
    expect(define({ tint: d.vec4h })).toThrow("'tint' has type vec4h");
    for (const key of ['host', 'device', 'row', 'alive', 'span', 'slotOf', '~parts']) {
      expect(define({ [key]: d.u32 })).toThrow(`'${key}' is reserved`);
    }
    // @ts-expect-error: `alive` would hide the definition's own
    expect(() => table.define('Enemy', { device: { alive: d.u32 } })).toThrow('is reserved');
    expect(() =>
      // @ts-expect-error: a field has one writer
      table.define('Enemy', { host: { pos: d.vec3f }, device: { pos: d.vec3f } }),
    ).toThrow("'pos' is both a host and a device field");
    expect(() => table.define('Enemy', { host: {} })).toThrow('A table needs a field');

    // An empty part is none
    const Coin = table.define('Coin', { host: { pos: d.vec2f }, device: {} });
    const Spark = table.define('Spark', { device: { pos: d.vec2f } });
    expect(
      table.create(recordingRoot().root, Coin, { capacity: 4 }).buffers.device,
    ).toBeUndefined();
    expect(() => table.rows(Coin, 'device', 8)).toThrow("'Coin' has no device part");
    expect(() => table.rows(Spark, 'host', 8)).toThrow("'Spark' has no host part");
    expect(() => table.rows(Enemy, 'device', 0)).toThrow(RangeError);
    for (const capacity of [0, 2 ** 20 + 1, 1.5]) {
      expect(() => table.create(recordingRoot().root, Enemy, { capacity })).toThrow(RangeError);
    }
  });
});

describe('slots and ids', () => {
  it('brands ids with the definition, and another table of it rejects them', () => {
    const { root } = recordingRoot();
    const Coin = table.define('Coin', { host: { position: d.vec2f } });
    const Gem = table.define('Gem', { host: { position: d.vec2f } });
    const Token = table.define('Coin', { host: { value: d.f32 } });
    const gems = table.create(root, Gem, { capacity: 4 });
    const tokens = table.create(root, Token, { capacity: 4 });
    const coin: table.RowId<typeof Coin> = table.create(root, Coin, { capacity: 4 }).add();
    // @ts-expect-error: a coin's id is not a gem's
    gems.has(coin);
    // @ts-expect-error: nor a row's of another definition with the same name
    tokens.has(coin);
    // The types accept an id from another table of coins, and that table rejects it
    const purse = table.create(root, Coin, { capacity: 4 });
    purse.add();
    expect(purse.has(coin)).toBe(false);
    expect(() => purse.remove(coin)).toThrow('another table');
  });

  it('takes the lowest free slot, bumps the generation on reuse and rejects stale ids', () => {
    const { enemies } = setup(); // 8 rows: 3 bits of slot
    const [a, b, c] = [enemies.add(), enemies.add(), enemies.add()];
    expect([a, b, c].map((id) => enemies.slotOf(id))).toEqual([0, 1, 2]);
    expect(enemies.span).toBe(3);
    enemies.remove(b);
    const reused = enemies.add();
    const generation = a >>> 3;
    expect([b, reused]).toEqual([generation * 8 + 1, (generation + 1) * 8 + 1]);
    expect([enemies.count, enemies.idAt(1)]).toEqual([3, reused]);
    expect(enemies.has(b)).toBe(false);
    expect(() => enemies.slotOf(b)).toThrow('stale');
    expect(() => enemies.remove(b)).toThrow('stale');
    expect(() => enemies.write(b, { scale: 1 })).toThrow('stale');
    expect(() => enemies.fields.scale.set(b, 1)).toThrow('stale');
    expect(() => enemies.idAt(3)).toThrow('holds no row');

    // The span shrinks to the highest live slot
    enemies.remove(c);
    expect(enemies.span).toBe(2);
    enemies.remove(a);
    expect(enemies.span).toBe(2);
    enemies.remove(reused);
    expect(enemies.span).toBe(0);
  });

  it('gives the slot the bits the capacity needs, and wraps the generation past 0', () => {
    const { root } = recordingRoot();
    // The first table of a definition starts its generations at 1
    const first = (capacity: number) =>
      table.create(root, table.define('Bullet', { host: { speed: d.f32 } }), { capacity }).add();
    expect([1, 2, 5, 2 ** 20].map(first)).toEqual([0b10, 0b10, 0b1000, 2 ** 20]);

    const Bullet = table.define('Bullet', { host: { speed: d.f32 } });
    const bullets = table.create(root, Bullet, { capacity: 2 ** 20 }); // 12 bits of generation
    const start = bullets.add();
    let id = start;
    let highest = 0;
    for (let i = 0; i < 4095; i++) {
      bullets.remove(id);
      id = bullets.add();
      highest = Math.max(highest, id);
    }
    expect([highest, id]).toEqual([0xfff00000, start]);
    expect(bullets.has(0 as typeof id)).toBe(false);
  });

  it('fills every slot across bitset words, then throws, and frees a slot whose write fails', () => {
    const capacity = 32 * 32 + 5;
    const { enemies, gpu, flush } = setup({ capacity });
    const slots = Array.from({ length: capacity }, () => enemies.slotOf(enemies.add()));
    expect(slots).toEqual(Array.from({ length: capacity }, (_, i) => i));
    expect(() => enemies.add()).toThrow('full');
    enemies.remove(enemies.idAt(1000));
    enemies.remove(enemies.idAt(40));
    expect([enemies.add(), enemies.add()].map((id) => enemies.slotOf(id))).toEqual([40, 1000]);
    // A refilled slot of the last, partial word leaves the table full
    enemies.remove(enemies.idAt(capacity - 2));
    expect(enemies.slotOf(enemies.add())).toBe(capacity - 2);
    expect(() => enemies.add()).toThrow('The table is full');
    expect([enemies.count, enemies.span]).toEqual([capacity, capacity]);

    flush();
    const cleared = enemies.idAt(0);
    enemies.clear();
    expect([enemies.count, enemies.span, enemies.has(cleared)]).toEqual([0, 0, false]);
    flush();
    expect([gpu.live()[0], gpu.span()[0]]).toEqual([0, 0]);
    expect(() => enemies.add({ vel: null as never })).toThrow(TypeError);
    expect([enemies.count, enemies.span]).toEqual([0, 0]);
    expect(enemies.slotOf(enemies.add())).toBe(0);
  });
});

describe('values and flush', () => {
  it('starts fields at zero or their default, and writes them through add, fields and write', () => {
    const { enemies, gpu, flush } = setup({ defaults: { scale: 1, health: 100 } });
    enemies.add({ scale: 3, kind: 2 }); // dirties the slot before reuse
    enemies.remove(enemies.idAt(0));
    const first = enemies.add();
    const second = enemies.add({ pos: [1, 2, 3], scale: 2, vel: new Float32Array([4, 5, 6]) });
    flush();
    expect([...gpu.host().subarray(0, 16)]).toEqual([
      0, 0, 0, 0, 1, 0, 0, 0, 1, 2, 3, 0, 2, 0, 0, 0,
    ]);
    expect([...gpu.device().subarray(0, 8)]).toEqual([100, 0, 0, 0, 100, 0, 4, 5]);

    const { pos, kind, vel } = enemies.fields;
    pos.set(first, 1, 2, 3);
    kind.set(first, 7);
    vel.write(first, d.vec2f(8, 9));
    pos.write(second, [4, 5, 6]);
    enemies.write(second, { scale: 4, health: 5 });
    expect(pos.get(first, d.vec3f())).toEqual(d.vec3f(1, 2, 3));
    expect(pos.get(second, new Float32Array(3))).toEqual(new Float32Array([4, 5, 6]));
    expect(kind.get(first)).toBe(7);
    flush();
    expect([...gpu.host().subarray(0, 3), gpu.hostU32()[3], ...gpu.host().subarray(8, 13)]).toEqual(
      [1, 2, 3, 7, 4, 5, 6, 0, 4],
    );
    expect([...gpu.device().subarray(2, 5)]).toEqual([8, 9, 5]);
  });

  it('uploads new rows whole, then each run of written fields, bridging short gaps', () => {
    const { enemies, flush } = setup();
    const ids = Array.from({ length: 6 }, () => enemies.add());
    expect(flush()).toEqual(['host 0+192', 'device 0+96', 'live 0+4', 'span 0+4']);
    expect(flush()).toEqual([]);

    // Device runs cross the padding within a row and join rows written end to end
    enemies.fields.vel.set(ids[0]!, 1, 1);
    enemies.fields.health.set(ids[0]!, 5);
    enemies.fields.scale.set(ids[2]!, 2);
    for (const at of [2, 3, 5]) enemies.write(ids[at]!, { health: at, vel: [at, at] });
    expect(flush()).toEqual(['host 64+32', 'device 0+16', 'device 32+32', 'device 80+16']);
    // Health sits between each row's velocity, so these can't merge
    for (const at of [1, 2]) enemies.fields.vel.set(ids[at]!, 0, 0);
    expect(flush()).toEqual(['device 24+8', 'device 40+8']);

    // Rows added since the last flush go whole, in runs, swallowing their field writes
    enemies.remove(ids[1]!);
    enemies.remove(ids[4]!);
    const b = enemies.add();
    enemies.add();
    enemies.add();
    enemies.fields.health.set(b, 1);
    enemies.write(ids[3]!, { health: 1, vel: [1, 1] });
    // Host rows join across gaps under 4096 bytes of clean rows
    expect(flush()).toEqual([
      'host 32+192',
      'device 16+16',
      'device 48+32',
      'device 96+16',
      'live 0+4',
      'span 0+4',
    ]);

    const wide = setup({ capacity: 512 });
    const many = Array.from({ length: 512 }, () => wide.enemies.add());
    wide.flush();
    for (const at of [0, 128, 257, 511]) wide.enemies.fields.scale.set(many[at]!, 2);
    expect(wide.flush()).toEqual(['host 0+4128', 'host 8224+32', 'host 16352+32']);
  });

  it('gives each device field past the 32nd a bit of its own', () => {
    const { root, log } = recordingRoot();
    const fields = Object.fromEntries(Array.from({ length: 34 }, (_, i) => [`f${i}`, d.f32]));
    const wide = table.create(root, table.define('Wide', { device: fields }), { capacity: 2 });
    const id = wide.add();
    wide.flush();
    const before = log.writes.length;
    wide.fields.f31!.set(id, 1);
    wide.fields.f33!.set(id, 1);
    wide.flush();
    expect(log.writes.slice(before).map((w) => `${w.offset}+${w.size}`)).toEqual([
      '124+4',
      '132+4',
    ]);
  });

  it('keeps what a kernel wrote between two written fields of a row, with history too', () => {
    const Trio = table.define('Trio', { device: { a: d.u32, b: d.u32, c: d.u32 } });
    for (const keeps of [false, true]) {
      const { root, bytes } = recordingRoot();
      const trio = table.create(root, Trio, { capacity: 2, history: keeps });
      const frame = () => {
        const encoder = root.createCommandEncoder();
        trio.flush(encoder);
        encoder.submit();
      };
      const id = trio.add();
      frame();
      const device = new Uint32Array(bytes(trio.buffers.device!).buffer);
      device[1] = 99; // a kernel's b
      trio.write(id, { a: 11, c: 22 });
      frame();
      expect([...device.subarray(0, 3)]).toEqual([11, 99, 22]);
    }
  });
});

/** Resource declarations, sorted. */
const vars = (wgsl: string) => (wgsl.match(/var<[^>]+> \w+: [^;]+/g) ?? []).toSorted();

describe('shaders', () => {
  const step = tgpu.computeFn({ workgroupSize: [64], in: { gid: d.builtin.globalInvocationId } })(({
    gid,
  }) => {
    'use gpu';
    const i = gid.x;
    if (!Enemy.alive(i)) return;
    Enemy.device.$[Enemy.slotOf(i)].health = Enemy.health(i) - Enemy.scale(i);
  });
  const vertex = tgpu.vertexFn({
    in: { iid: d.builtin.instanceIndex },
    out: { position: d.builtin.position },
  })(({ iid }) => {
    'use gpu';
    const row = Enemy.row(iid);
    return { position: d.vec4f(row.pos, row.health) };
  });
  const fragment = tgpu.fragmentFn({ out: d.vec4f })(() => {
    'use gpu';
    return d.vec4f(1);
  });
  const targets = { format: 'rgba8unorm' } as const;

  it('binds device rows read-write in compute and read-only in render, named after the definition', () => {
    const { root, enemies } = setup();
    const piped = root.pipe(enemies.inject());
    const compute = tgpu.resolve([piped.createComputePipeline({ compute: step })]);
    const render = tgpu.resolve([piped.createRenderPipeline({ vertex, fragment, targets })]);
    expect(vars(compute)).toEqual([
      'var<storage, read> Enemy_host: array<EnemyHost, 8>',
      'var<storage, read> Enemy_live: array<u32, 1>',
      'var<storage, read_write> Enemy_device: array<EnemyDevice, 8>',
      'var<uniform> Enemy_span: u32',
    ]);
    expect(vars(render)).toEqual([
      'var<storage, read> Enemy_device: array<EnemyDevice, 8>',
      'var<storage, read> Enemy_host: array<EnemyHost, 8>',
    ]);
    expect(compute).toContain('fn Enemy_slotOf(id: u32) -> u32 {\n  return (id & 7u);\n}');
    const names = (compute + render)
      .match(/(?<=fn |struct )\w+/g)!
      .filter((n) => n.startsWith('Enemy'));
    expect(new Set(names)).toEqual(
      new Set([
        'Enemy_alive',
        'Enemy_slotOf',
        'EnemyDevice',
        'Enemy_health',
        'EnemyHost',
        'Enemy_scale',
        'EnemyRow',
        'Enemy_row',
      ]),
    );
    expect(() => tgpu.resolve([root.createComputePipeline({ compute: step })])).toThrow(
      'The pipeline is missing a fill for `Enemy_live`. Create it from `root.pipe(rows.inject())`, where `rows` is a `table.create` of `Enemy`.',
    );
  });

  it('reads and writes two tables of one definition in one kernel through gpu, unpiped', () => {
    const { root, enemies: reds } = setup();
    const blues = table.create(root, Enemy, { capacity: 8 });
    const [red, blue] = [reds.gpu, blues.gpu];
    const defect = tgpu.computeFn({
      workgroupSize: [64],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (!red.alive(i)) return;
      blue.device.$[i].health = red.health(i) + Enemy.health(i);
      red.device.$[i].health = 0;
    });
    // The definition's own members, filled from reds, share reds' bindings
    const wgsl = tgpu.resolve([
      root.pipe(reds.inject()).createComputePipeline({ compute: defect }),
    ]);
    expect(vars(wgsl)).toEqual([
      'var<storage, read> Enemy_live: array<u32, 1>',
      'var<storage, read_write> Enemy_device: array<EnemyDevice, 8>',
      'var<storage, read_write> Enemy_device_1: array<EnemyDevice, 8>',
      'var<uniform> Enemy_span: u32',
    ]);
    expect(() => tgpu.resolve([root.createComputePipeline({ compute: defect })])).toThrow(
      /The pipeline is missing a fill for `Enemy_device`/,
    );
  });
});

/** A table that keeps history, with its buffers found by label and a frame that flushes. */
function kept() {
  const { root, bytes } = recordingRoot();
  const made: GPUBuffer[] = [];
  const create = root.device.createBuffer.bind(root.device);
  root.device.createBuffer = (descriptor) => {
    const buffer = create(descriptor);
    made.push(buffer);
    return buffer;
  };
  const enemies = table.create(root, Enemy, { capacity: 8, history: true });
  const floats = (label: string) =>
    new Float32Array(bytes(made.find((each) => each.label === label)!).buffer);
  /** Each slot's `pos.x | health`, now and before this frame, which follows from slot 8. */
  const rows = (slots: number) => {
    const of = (label: string, stride: number, from: number) =>
      Array.from({ length: slots }, (_, slot) => floats(label)[(from + slot) * stride]).join(',');
    const at = (from: number) => `${of('Enemy_host', 8, from)}|${of('Enemy_device', 4, from)}`;
    return `${at(0)} from ${at(8)}`;
  };
  const frame = () => {
    const encoder = root.createCommandEncoder();
    enemies.flush(encoder);
    encoder.submit();
  };
  return { root, enemies, floats, rows, frame };
}

describe('history', () => {
  it('starts new rows last frame where they are, and moves written rows from where they were', () => {
    const { enemies, floats, rows, frame } = kept();
    const a = enemies.add({ pos: [1, 0, 0], health: 10 });
    frame();
    expect(rows(1)).toBe('1|10 from 1|10');
    enemies.fields.pos.set(a, 2, 0, 0);
    const b = enemies.add({ pos: [5, 0, 0], health: 20 });
    frame();
    expect(rows(2)).toBe('2,5|10,20 from 1,5|10,20');
    // A kernel wrote after the last flush; the next frame uploads nothing and catches up
    floats('Enemy_device')[0] = 9;
    frame();
    expect(rows(2)).toBe('2,5|9,20 from 2,5|9,20');
    // A device write overwrites the kernel's, and starts last frame where it is
    enemies.fields.health.set(b, 30);
    frame();
    expect(rows(2)).toBe('2,5|9,30 from 2,5|9,30');
  });

  it('flushes again what a frame that threw recorded, and keeps last frame through two flushes', () => {
    const { root, enemies, rows } = kept();
    const a = enemies.add({ pos: [1, 0, 0], health: 10 });
    let record = (frame: frames.LoopFrame) => enemies.flush(frame);
    const loop = frames.create(root, (frame) => record(frame));
    loop.run(0);
    enemies.fields.pos.set(a, 2, 0, 0);
    record = (frame) => {
      enemies.flush(frame);
      throw new Error('lost');
    };
    expect(() => loop.run(1)).toThrow('lost');
    enemies.fields.health.set(a, 15);
    record = (frame) => {
      enemies.flush(frame);
      enemies.fields.health.set(a, 20);
      enemies.add({ pos: [5, 0, 0], health: 50 });
      enemies.flush(frame);
    };
    loop.run(2);
    // The frame that threw counts as the last one
    expect(rows(2)).toBe('2,5|20,50 from 2,5|20,50');
  });

  it('keeps what an early submit sent when its frame then throws, and last frame through submits', () => {
    const { root, enemies, floats, rows } = kept();
    const a = enemies.add({ pos: [1, 0, 0], health: 10 });
    let record = (frame: frames.LoopFrame) => enemies.flush(frame);
    const loop = frames.create(root, (frame) => record(frame));
    loop.run(0);
    loop.run(1);
    enemies.fields.pos.set(a, 2, 0, 0);
    enemies.fields.health.set(a, 15);
    record = (frame) => {
      enemies.flush(frame);
      frame.submit();
      floats('Enemy_device')[0] = 9; // a kernel moves the sent health
      throw new Error('lost');
    };
    expect(() => loop.run(2)).toThrow('lost');
    enemies.fields.pos.set(a, 3, 0, 0);
    record = (frame) => {
      enemies.flush(frame);
      frame.submit();
      enemies.fields.pos.set(a, 4, 0, 0);
      enemies.flush(frame);
    };
    loop.run(3);
    expect(rows(1)).toBe('4|9 from 2|9');
  });

  it('retries discarded copies and advances history once across manual frame views', () => {
    const { root, enemies, rows } = kept();
    const host = frames.manual();
    const id = enemies.add({ health: 9 });
    const lost = host.begin(root.createCommandEncoder(), 0);
    enemies.flush(lost);
    host.settle(lost, 'discarded');
    const first = host.begin(root.createCommandEncoder(), 1);
    enemies.flush(first);
    first.encoder.submit();
    host.settle(first, 'submitted');
    expect(rows(1)).toBe('0|9 from 0|9');
    const second = host.begin(root.createCommandEncoder(), 2);
    enemies.fields.pos.set(id, 3, 0, 0);
    enemies.flush(second);
    enemies.flush(second.with({ dt: 0 }));
    second.encoder.submit();
    host.settle(second, 'submitted');
    expect(rows(1)).toBe('3|9 from 0|9');
  });

  it('takes the frame to flush, and reads last frame’s rows in code compiled with previously', () => {
    const { root, enemies } = kept();
    const message =
      "The table 'Enemy' keeps history and needs the frame when you flush it. Call `flush(frame)`.";
    // @ts-expect-error a table with history copies last frame's rows in the frame
    expect(() => enemies.flush()).toThrow(message);
    const plain: table.Table<typeof Enemy> = enemies;
    expect(() => plain.flush()).toThrow(message);

    const lastFrame = history.previously((i: number) => {
      'use gpu';
      return d.vec4f(Enemy.pos(i), Enemy.health(i));
    });
    const vertex = tgpu.vertexFn({
      in: { iid: d.builtin.instanceIndex },
      out: { position: d.builtin.position, before: d.vec4f },
    })(({ iid }) => {
      'use gpu';
      return { position: d.vec4f(Enemy.pos(iid), Enemy.health(iid)), before: lastFrame(iid) };
    });
    const fragment = tgpu.fragmentFn({ in: { before: d.vec4f }, out: d.vec4f })(({ before }) => {
      'use gpu';
      return before;
    });
    const pipeline = root
      .pipe(enemies.inject())
      .createRenderPipeline({ vertex, fragment, targets: { format: 'rgba8unorm' } });
    const wgsl = tgpu.resolve([pipeline]);
    expect(vars(wgsl)).toEqual([
      'var<storage, read> Enemy_device: array<EnemyDevice, 16>',
      'var<storage, read> Enemy_host: array<EnemyHost, 16>',
    ]);
    expect(wgsl).toContain('return Enemy_host[(i + 8u)].pos;');
  });
});

it('borrows both parts without a GPU allocation or a destroy handle', () => {
  const { root, log } = recordingRoot();
  const owner = table.create(root, Enemy, { capacity: 8, history: true });
  const before = log.counts();
  expect(owner.live().alive).toBe(owner.gpu.alive);
  const { host, device } = owner.buffers;
  const rows: table.Rows<typeof Enemy> = table.view(Enemy, { host: host!, device: device! });
  expect(rows.capacity).toBe(16);
  expect(rows).not.toHaveProperty('destroy');
  expect(log.counts()).toEqual(before);
  // @ts-expect-error Enemy also needs a device buffer
  expect(() => table.view(Enemy, { host: owner.buffers.host! })).toThrow('device');
  expect(() => table.view(Enemy, { host: host!, device: device!, live: { capacity: 17 } })).toThrow(
    'host',
  );
  const listed = lists.create(root, owner.live()).groups[0];
  // @ts-expect-error a list names slots, so it cannot say whether one is live
  table.view(Enemy, { host: host!, device: device!, live: listed });
  owner.destroy();
});
