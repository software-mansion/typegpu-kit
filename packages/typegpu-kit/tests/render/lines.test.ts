import * as cameras from '../../src/cameras.ts';
import * as lines from '../../src/render/lines.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';
import { recordingRoot } from '@typegpu/kit/testing';
import { describe, expect, it } from 'vitest';

function setup(options: Partial<lines.Options> = {}) {
  const recording = recordingRoot();
  const { root } = recording;
  const view = cameras.orbit(root, {
    size: { width: 4, height: 3 },
    target: [0, 0, 0],
    distance: 5,
  });
  const screen = targets.create(
    root,
    { width: 4, height: 3 },
    { color: { format: 'rgba16float' }, depth: { format: 'depth24plus' } },
  );
  screen.fit();
  const into = passes
    .create(root, { color: screen.color, depth: screen.depth })
    .pipe(view.inject());
  const paths = lines.create(root, { capacity: 3, length: 4, ...options });
  const drawn = into.add(paths.drawing);

  const frame = () => {
    const encoder = root.createCommandEncoder();
    const pass = into.begin(encoder);
    drawn.draw(pass);
    pass.end();
    encoder.submit();
  };

  /** Draws `set` once, which creates its buffers. */
  const drawOnce = (set: lines.Lines) => {
    const encoder = root.createCommandEncoder();
    const pass = into.begin(encoder);
    into.add(set.drawing).draw(pass);
    pass.end();
    encoder.submit();
  };

  return { recording, root, view, into, paths, frame, drawOnce };
}

const floats = (bytes: Uint8Array) => [...new Float32Array(bytes.slice().buffer)];
const words = (bytes: Uint8Array) => [...new Uint32Array(bytes.slice().buffer)];

describe('lines', () => {
  it('draws every segment of every line in one indexed draw of one pipeline', () => {
    const { recording, frame } = setup();
    frame();

    expect(recording.log.pipelines).toBe(1);
    expect(recording.log.events.filter((event) => event.startsWith('draw'))).toEqual([
      'draw-indexed',
    ]);
  });

  it('draws the segments of the shown lines alone, and refuses a count past its capacity', () => {
    const { paths } = setup({ closed: true });
    const draws: number[] = [];
    const pass = {
      drawIndexed: (_indices: number, instances: number) => draws.push(instances),
    } as unknown as Parameters<typeof paths.drawing.draw>[0];

    paths.drawing.draw(pass);
    paths.shown = 1;
    paths.drawing.draw(pass);
    paths.shown = 0;
    paths.drawing.draw(pass);
    expect(draws).toEqual([3 * 4, 4]);
    expect(() => (paths.shown = 4)).toThrow('`shown` takes an integer from 0 to the capacity, 3');
  });

  it('creates nothing in a steady frame', () => {
    const { recording, paths, frame } = setup();
    frame();
    const before = recording.log.counts();

    paths.write(1, [0, 0, 0, 1, 0, 0]);
    frame();
    frame();
    expect(recording.log.counts()).toEqual(before);
  });

  it('writes points with the distance along the line, and the count it keeps', () => {
    const { recording, root, paths } = setup();
    paths.write(1, [0, 0, 0, 3, 4, 0, 3, 4, 2, 9, 9, 9, 7, 7, 7], {
      width: [1, 2, 3, 4],
      color: [1, 0, 0, 1],
    });

    const points = floats(recording.bytes(root.unwrap(paths.points!))).slice(4 * 12, 8 * 12);
    expect(points.filter((_, i) => i % 12 === 8)).toEqual(
      [0, 5, 7, 7 + Math.hypot(6, 5, 7)].map(Math.fround),
    );
    expect(points.filter((_, i) => i % 12 === 3)).toEqual([1, 2, 3, 4]);
    expect(points.slice(16, 20)).toEqual([1, 0, 0, 1]);
    expect(words(recording.bytes(root.unwrap(paths.counts!)))).toEqual([0, 4, 0]);

    paths.write(1, []);
    expect(words(recording.bytes(root.unwrap(paths.counts!)))).toEqual([0, 0, 0]);

    // Points equal once rounded to the f32 the GPU reads lie no distance apart
    paths.write(1, [0.1, 0, 0, 0.1 + 1e-12, 0, 0]);
    const rounded = floats(recording.bytes(root.unwrap(paths.points!))).slice(4 * 12, 6 * 12);
    expect(rounded[12 + 8]).toBe(0);
  });
});
