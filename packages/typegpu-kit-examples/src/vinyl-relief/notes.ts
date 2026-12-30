// The melody as a printer draws it: each note jumps off the groove as the needle strikes it and
// drifts away in the wind, and goes back in as the record turns back

import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { EIGHTHS, heightAt, notes, ROAD_SHARE } from './score.ts';
import { NEEDLE, PAPER, RED, roadAt, type Stage } from './stage.ts';

/** Half the height of a note, in world units. */
const SIZE = 0.0145;
/** Eighths until a note is gone, and its share of the land's speed. */
const LIFE = 8;
const DRIFT = 0.42;
/** Eighths of the land behind the needle where a note comes out, clear of the cartridge. */
const CLEAR = 0.2;
/** How far above the road a note floats: the lowest, more for a high one, and by the end. */
const FLOAT = { least: 0.022, pitch: 0.05, end: 0.045 };
const TURN = Math.PI * 2;

const Row = d.struct({
  /** Eighths into the side where the needle strikes it. */
  at: d.f32,
  radius: d.f32,
  /** The road's height there, 0 to 1. */
  height: d.f32,
  /** 1 for a long note, whose head is hollow. */
  long: d.f32,
});

/** Distance to the line from `a` to `b`. */
const toLine = (p: d.v2f, a: d.v2f, b: d.v2f) => {
  'use gpu';
  const along = b - a;
  const t = std.saturate(std.dot(p - a, along) / std.dot(along, along));
  return std.distance(p, a + along * t);
};

export function createNotes(root: TgpuRoot, stage: Stage) {
  const { now } = stage;
  const rows = root.createReadonly(
    d.arrayOf(Row, notes.length),
    notes.map(({ at, length }) => {
      const turns = (at + 0.5) / EIGHTHS;
      return { at: at + 0.5, radius: roadAt(turns), height: heightAt(turns), long: +(length > 3) };
    }),
  );

  const Vertex = d.struct({ position: d.vec4f, own: d.vec2f, long: d.f32 });
  return passes.drawing({
    label: 'notes',
    Vertex,
    interpolate: { long: 'flat' },
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const row = Row(rows.$[instanceIndex]!);
      const corner = d.vec2f(
        d.f32((d.u32(0x32) >>> vertexIndex) & 1),
        d.f32((d.u32(0x2c) >>> vertexIndex) & 1),
      );
      const own = (corner * 2 - 1) * 1.2;
      const since = now.$.played * EIGHTHS - row.at;
      const age = std.clamp(since, 0, LIFE);
      const alive =
        std.step(0.06, since) * std.step(since, LIFE) * std.saturate(now.$.country * 3 - 1.4);
      // Jumps out a little too big, and shrinks away at the end
      const jump = 1 - std.exp(-age * 5) * std.cos(age * 7);
      const full = alive * jump * (1 - std.smoothstep(LIFE - 2.5, LIFE, age)) * SIZE;

      const angle = NEEDLE + ((age * DRIFT + CLEAR) / EIGHTHS) * TURN;
      const rise = 1 - std.exp(-age * 1.6);
      const flat = d.vec2f(std.cos(angle), std.sin(angle)) * row.radius;
      const up =
        stage.raised(row.height * ROAD_SHARE, flat) +
        rise * (FLOAT.least + FLOAT.pitch * row.height) +
        (FLOAT.end * age) / LIFE;
      const middle = d.vec3f(flat.x, up, flat.y);

      // Never much larger by the camera than at the needle
      const near = std.distance(cameras.current.$.position, middle);
      const size = full * std.min(near / 0.42, 1);
      // Faces the eye and rocks as it goes
      const view = std.normalize(cameras.current.$.position - middle);
      const right = std.normalize(std.cross(d.vec3f(0, 1, 0), view));
      const above = std.cross(view, right);
      const rock = std.sin(age * 2.4 + row.at) * 0.22;
      const c = std.cos(rock);
      const s = std.sin(rock);
      const turned = d.vec2f(own.x * c - own.y * s, own.x * s + own.y * c) * size;
      const world = middle + right * turned.x + above * turned.y;
      return Vertex({ position: cameras.toClip(world), own, long: row.long });
    },
    cutout: ({ own }) => {
      'use gpu';
      return shapeOf(own) > 0.17;
    },
    pixelOf: ({ own, long }) => {
      'use gpu';
      const width = std.max(std.fwidth(own.y), 1e-4);
      const fill = std.saturate(0.5 - shapeOf(own) / width);
      const hole = std.saturate(0.5 - (headOf(own) + 0.15) / width) * long;
      return d.vec4f(std.mix(PAPER, RED, fill * (1 - hole)), 1);
    },
    draw: (pass) => pass.draw(6, notes.length),
  });
}

/** Distance to a note's head, a leaning ellipse. */
const headOf = (p: d.v2f) => {
  'use gpu';
  const off = p - d.vec2f(-0.22, -0.62);
  const own = d.vec2f(off.x * 0.93 + off.y * 0.36, (off.y * 0.93 - off.x * 0.36) * 1.38);
  return (std.length(own) - 0.38) * 0.8;
};

/** Distance to a whole note of the height 2: its head, stem and flag. */
const shapeOf = (p: d.v2f) => {
  'use gpu';
  const stem = toLine(p, d.vec2f(0.1, -0.55), d.vec2f(0.1, 0.86)) - 0.055;
  const upper = toLine(p, d.vec2f(0.12, 0.8), d.vec2f(0.5, 0.42)) - 0.1;
  const lower = toLine(p, d.vec2f(0.5, 0.42), d.vec2f(0.5, 0.08)) - 0.065;
  return std.min(std.min(headOf(p), stem), std.min(upper, lower));
};
