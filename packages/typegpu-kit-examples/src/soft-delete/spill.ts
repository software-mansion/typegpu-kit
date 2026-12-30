import { srgbToLinear } from '@typegpu/color';
import { cameras, passes } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import type { Fleet } from './canopy.ts';
import { HEAVY } from './files.ts';
import { heightAt } from './ground.ts';
import { hazed, SKYLIGHT, SUN, SUNLIGHT } from './light.ts';

/** Small files that burst out of the heavy folder as it hits the ground. */
const SMALL = 900;
/** Seconds within which they leave it. */
const BURST = 0.22;
/** Speed at which one falls through the air, and how quickly the air takes its own speed. */
const FLUTTER = 3.4;
const DRAG = 1.5;
/** How far from the ground one lies. */
const OFF = 0.05;

const rgb = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));
const PAPER = rgb(1, 0.98, 0.94);
const LINES = rgb(0.6, 0.64, 0.7);
const TINTS = tgpu.const(d.arrayOf(d.vec3f, 6), [
  PAPER,
  rgb(0.25, 0.5, 0.91),
  PAPER,
  rgb(1, 0.73, 0.22),
  rgb(0.13, 0.17, 0.24),
  rgb(1, 0.4, 0.42),
]);

const Sheet = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  across: d.vec2f,
  tint: d.vec3f,
});

/** What was in the heavy folder: a shower of small files that flutter down and lie round it. */
export function createSpill(fleet: Fleet) {
  const body = fleet.bodies.as('readonly');
  return passes.drawing({
    label: 'spilt files',
    Vertex: Sheet,
    interpolate: { tint: 'flat' },
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4, SMALL),
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      randf.seed2(d.vec2f(d.f32(instanceIndex) * 0.37, 3.1));
      const age = body.$[HEAVY].landed - BURST * randf.sample();
      if (age <= 0) return Sheet();
      const corner = d.vec2f(d.f32(vertexIndex & 1) * 2 - 1, d.f32(vertexIndex >>> 1) * 2 - 1);
      const foot = body.$[HEAVY].at[2];
      const turn = randf.sample() * Math.PI * 2;
      const out = 1.5 + 11 * randf.sample();
      const rise = 7 + 17 * randf.sample();
      const gone = (1 - std.exp(-DRAG * age)) / DRAG;
      const x = foot.x + std.cos(turn) * out * gone;
      const z = foot.z + std.sin(turn) * out * gone;
      const flight = (rise + FLUTTER) * gone - FLUTTER * age;
      // It tumbles on the way, and lies flat at the end
      const tumble = std.smoothstep(0, 0.7, flight) * (randf.sample() * 6 + age * 7 + 1);
      const facing = randf.sample() * Math.PI * 2;
      const right = d.vec3f(std.cos(facing), 0, std.sin(facing));
      const level = d.vec3f(-right.z, 0, right.x);
      const up = level * std.cos(tumble) + d.vec3f(0, std.sin(tumble), 0);
      const size = 0.15 + 0.13 * randf.sample();
      const middle = d.vec3f(x, heightAt(x, z) + std.max(flight, 0) + OFF, z);
      const world = middle + (right * corner.x * 0.78 + up * corner.y) * size;
      return Sheet({
        position: cameras.toClip(world),
        world,
        normal: std.cross(up, right),
        across: corner,
        tint: TINTS.$[instanceIndex % 6],
      });
    },
    pixelOf: ({ world, normal, across, tint }) => {
      'use gpu';
      const row = std.step(0.5, std.fract(across.y * 2.5)) * std.step(std.abs(across.x), 0.7);
      const albedo = std.mix(tint, LINES, row * 0.55);
      const n = std.normalize(normal);
      const lit = std.dot(n, SUN);
      const sun = SUNLIGHT * (std.max(lit, 0) + std.max(-lit, 0) * 0.45 + 0.12);
      const color = albedo * (sun + SKYLIGHT * 1.05);
      return d.vec4f(hazed(color, world, cameras.current.$.position), 1);
    },
  });
}
