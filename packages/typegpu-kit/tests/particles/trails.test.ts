import * as cameras from '../../src/cameras.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';
import { recordingRoot } from '@typegpu/kit/testing';
import { describe, expect, it } from 'vitest';
import * as trails from '../../src/particles/trails.ts';

function setup() {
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
  const into = passes.create(root, { color: screen.color }).pipe(view.inject());
  const wakes = trails.create(root, { capacity: 3, length: 4 });
  const drawn = into.add(wakes.drawing);

  const frame = () => {
    const encoder = root.createCommandEncoder();
    const pass = into.begin(encoder);
    drawn.draw(pass);
    pass.end();
    encoder.submit();
  };

  return { recording, root, view, screen, into, wakes, frame };
}

const words = (bytes: Uint8Array) => [...new Uint32Array(bytes.slice().buffer)];

const floats = (bytes: Uint8Array) => [...new Float32Array(bytes.slice().buffer)];

describe('trails', () => {
  it('draws every segment of every trail in one indexed draw of one pipeline', () => {
    const { recording, frame } = setup();
    frame();

    expect(recording.log.pipelines).toBe(1);
    expect(recording.log.events.filter((event) => event.startsWith('draw'))).toEqual([
      'draw-indexed',
    ]);
  });

  it('creates nothing in a steady frame', () => {
    const { recording, wakes, frame } = setup();
    frame();
    const before = recording.log.counts();

    wakes.write(1, [0, 0, 0, 1, 0, 0]);
    frame();
    frame();
    expect(recording.log.counts()).toEqual(before);
  });

  it('writes the newest points it keeps, oldest first, and the ring that finds them', () => {
    const { recording, root, wakes } = setup();
    wakes.write(1, [0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0, 0, 5, 0, 0]);

    const points = floats(recording.bytes(root.unwrap(wakes.points)));
    const second = points.slice(4 * 4, 8 * 4);
    expect(second.filter((_, i) => i % 4 === 0)).toEqual([2, 3, 4, 5]);
    expect(words(recording.bytes(root.unwrap(wakes.rings)))).toEqual([0, 0, 0, 4, 0, 0]);

    wakes.write(2, [7, 8, 9]);
    expect(words(recording.bytes(root.unwrap(wakes.rings))).slice(4)).toEqual([1, 1]);

    wakes.write(1, []);
    expect(words(recording.bytes(root.unwrap(wakes.rings))).slice(2, 4)).toEqual([0, 0]);
  });
});
