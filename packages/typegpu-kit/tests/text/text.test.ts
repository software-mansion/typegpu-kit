import { readFileSync } from 'node:fs';
import * as cameras from '../../src/cameras.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';
import { recordingRoot } from '@typegpu/kit/testing';
import { d, tgpu } from 'typegpu';
import { describe, expect, it } from 'vitest';
import * as text from '../../src/text/text.ts';
const inter = text.read(
  readFileSync(new URL('../../fonts/inter.json', import.meta.url), 'utf8'),
  readFileSync(new URL('../../fonts/inter.rgba', import.meta.url)),
);

function setup() {
  const recording = recordingRoot();
  const { root } = recording;
  const size = { width: 64, height: 32 };
  const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });
  const sans = text.font(root, inter);
  const screen = targets.create(root, size, { color: { format: 'rgba8unorm' } });
  screen.fit();
  const into = passes.create(root, { color: screen.color });
  const labels = text.create(root, sans, {
    camera: view,
    capacity: 3,
    length: 8,
    place: text.screen,
  });
  const drawn = into.add(labels.drawing);

  const frame = () => {
    const encoder = root.createCommandEncoder();
    const pass = into.begin(encoder);
    drawn.draw(pass);
    pass.end();
    encoder.submit();
  };

  return { recording, root, size, view, sans, into, labels, frame };
}

/** Adds a text set's drawing to `into` and compiles it. */
const warmed = (
  into: { add(drawing: text.TextSet['drawing']): unknown; initAsync(): Promise<void> },
  labels: text.TextSet,
) => {
  into.add(labels.drawing);
  return into.initAsync();
};

const floats = (bytes: Uint8Array) => [...new Float32Array(bytes.slice().buffer)];

const words = (bytes: Uint8Array) => [...new Uint32Array(bytes.slice().buffer)];

/** Each quad of a label as its glyph index plus 1. */
const glyphsOf = (bytes: Uint8Array, label: number, length = 8) =>
  words(bytes)
    .slice(label * length * 4, (label + 1) * length * 4)
    .filter((_, i) => i % 4 === 2);

/** A height a custom `place` lifts its text by. */
const lift = tgpu.accessor(d.f32);

describe('font', () => {
  it('holds each glyph’s quad and its cell of the atlas, and the atlas’s texels', () => {
    const { recording, root, sans } = setup();
    const a = sans.glyphOf('A'.codePointAt(0)!);
    const [l, t, r, b] = inter.data.glyphs.A!.atlas!;
    const { width, height } = inter.data.atlas;

    const glyph = floats(recording.bytes(root.unwrap(sans.glyphs))).slice(a * 8, a * 8 + 8);
    expect(glyph).toEqual(
      [...inter.data.glyphs.A!.plane!, l / width, t / height, r / width, b / height].map(
        Math.fround,
      ),
    );
    expect(sans.atlas.props.size).toEqual([width, height]);
  });

  it('takes the missing glyph for a character it lacks, and kerns only the pairs the font does', () => {
    const { sans } = setup();
    const missing = Object.keys(inter.data.glyphs).length;

    expect(sans.glyphOf(0x4e00)).toBe(missing);
    expect(sans.inked(sans.glyphOf(' '.codePointAt(0)!))).toBe(false);
    expect(sans.kerning(sans.glyphOf(65), sans.glyphOf(86))).toBe(inter.data.kerning.AV);
    expect(sans.kerning(sans.glyphOf(65), missing)).toBe(0);
  });
});

describe('text', () => {
  it('draws every label in one draw of one pipeline', () => {
    const { recording, frame } = setup();
    frame();

    expect(recording.log.pipelines).toBe(1);
    expect(recording.log.events.filter((event) => event.startsWith('draw'))).toEqual(['draw']);
  });

  it('creates and uploads nothing in a steady frame', () => {
    const { recording, labels, frame } = setup();
    labels.write(0, 'Score', { em: 16 });
    frame();
    const before = recording.log.counts();
    const writes = recording.log.writes.length;

    frame();
    frame();
    expect(recording.log.counts()).toEqual(before);
    expect(recording.log.writes.length).toBe(writes);
  });

  it('uploads only the label it writes, and clears what longer text left', () => {
    const { recording, sans, labels } = setup();
    const writes = recording.log.writes.length;

    labels.write(1, 'Hi there', { em: 16 });
    const first = recording.log.writes.slice(writes);
    expect(first.map(({ offset, size }) => [offset, size])).toEqual([[8 * 16, 7 * 16]]);

    const buffer = first[0].buffer;
    const index = (character: string) => sans.glyphOf(character.codePointAt(0)!) + 1;
    expect(glyphsOf(recording.bytes(buffer), 1)).toEqual([...'Hithere'.split('').map(index), 0]);

    labels.write(1, 'Ok', { em: 16 });
    expect(recording.log.writes.at(-1)).toMatchObject({ offset: 8 * 16, size: 7 * 16 });
    expect(glyphsOf(recording.bytes(buffer), 1)).toEqual([
      index('O'),
      index('k'),
      0,
      0,
      0,
      0,
      0,
      0,
    ]);
    expect(glyphsOf(recording.bytes(buffer), 0)).toEqual([0, 0, 0, 0, 0, 0, 0, 0]);

    labels.write(1, 'Ok', { em: 16 });
    expect(recording.log.writes.at(-1)).toMatchObject({ offset: 8 * 16, size: 2 * 16 });
  });

  it('places with the mode it is given, reading the camera and viewport only when it needs them', async () => {
    const { recording, root, view, sans, into } = setup();
    const options = { capacity: 1, length: 1 } as const;

    await warmed(into, text.create(root, sans, { ...options, place: text.screen }));
    expect(recording.log.shaders.at(-1)).not.toMatch(/viewProjection/);

    await warmed(into, text.create(root, sans, { camera: view, ...options, place: text.pinned }));
    expect(recording.log.shaders.at(-1)).toMatch(/viewProjection/);

    const raised = text.create(root, sans, {
      camera: view,
      ...options,
      place: tgpu
        .fn((position: d.v3f, offset: d.v2f) => {
          'use gpu';
          return text.facing(position + d.vec3f(0, lift.$, 0), offset);
        })
        .pipe((cfg) => cfg.with(lift, 2)),
    });
    await warmed(into, raised);
    expect(recording.log.shaders.at(-1)).toMatch(/\+ vec3f\(0, 2/);

    const swell = root.createReadonly(d.arrayOf(d.f32, 1));
    const swelled = text.create(root, sans, {
      camera: view,
      ...options,
      place: (position, offset, glyph) => {
        'use gpu';
        return text.pinned(position, offset * swell.$[glyph.label]);
      },
    });
    await warmed(into, swelled);
    expect(recording.log.shaders.at(-1)).toMatch(
      /Placed\(label, k, \(\*quad\)\.pen, \(\*quad\)\.em\)/,
    );
  });
});
