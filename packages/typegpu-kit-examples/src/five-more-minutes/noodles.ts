import { passes, shading } from '@typegpu/kit';
import * as cameras from '@typegpu/kit/cameras';
import { srgbToLinear } from '@typegpu/color';
import type { Vec3 } from 'wgpu-matrix';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { mix } from './easing.ts';
import { MARKS, rings, snores, type Dot } from './noise.ts';
import type { Quilt } from './quilt.ts';
import type { Sleeper } from './sleeper.ts';
import type { Story } from './story.ts';

/** A tube along a cubic curve, thicker or thinner at either end. */
const Noodle = d.struct({
  /** Control points, with the radius in the first's and last's w. */
  a: d.vec4f,
  b: d.vec4f,
  c: d.vec4f,
  d: d.vec4f,
  color: d.vec3f,
  /** 0 in the world, 1 in a hand's frame, 2 from the world into it. */
  frame: d.u32,
  hand: d.u32,
});

/** Where a hand is and how it holds. */
export const Grasp = d.struct({
  /** Where it is when it holds nothing. */
  free: d.vec3f,
  /** From 0, free, to 1, on the duvet. */
  held: d.f32,
  /** Unit vectors along its fingers and out of its back, when free. */
  along: d.vec3f,
  /** The drawn vertex of the duvet it holds. */
  vertex: d.u32,
  back: d.vec3f,
  /** How big it is drawn, 1 as it was made. */
  size: d.f32,
  /** 1 while it slaps the duvet with a flat hand. */
  slaps: d.f32,
});

/** Where a hand is, and its directions, as long as it is big. */
const Palm = d.struct({ at: d.vec3f, along: d.vec3f, back: d.vec3f, side: d.vec3f });

const RINGS = 26;
const CAP = 5;
const ROUND = 12;
const VERTICES = (RINGS - 1) * ROUND * 6;
const FINGERS = 4;
const HAIRS = 5;
/** Per hand: an arm, a cuff, a palm, a thumb and the fingers. Then the legs, the hair and the snores. */
const PER_HAND = 4 + FINGERS;
/** How much bigger the gloves are than their points below say. */
const GLOVES = 1.22;
/** Metres from its shoulder at which a hand begins to let go, and has. */
const REACH = { lets: 1.5, ends: 1.9 };
/** How far over the fabric a slapping hand's middle lies, in metres. */
const LIES = 0.105;
const COUNT = PER_HAND * 2 + 2 + HAIRS + MARKS;

const paint = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));
const GLOVE = paint(0.99, 0.96, 0.9);
const LIMB = paint(0.17, 0.13, 0.19);
const HAIR = paint(0.36, 0.18, 0.11);
const INK = paint(0.3, 0.37, 0.6);
const CUFF = paint(0.93, 0.29, 0.17);

const dot = (p: Vec3): Dot => [p[0], p[1], p[2]];

/** The sleeper's arms, gloves, legs and hair: tubes bent in the vertex shader. */
export function createNoodles(root: TgpuRoot, quilt: Quilt) {
  const noodles = root.createUniform(d.arrayOf(Noodle, COUNT));
  const grasps = root.createUniform(d.arrayOf(Grasp, 2));
  const frames = root.createBuffer(d.arrayOf(Palm, 2)).$usage('storage');
  const framesRW = frames.as('mutable');
  const framesIn = frames.as('readonly');

  /** Puts each hand on the drawn duvet, or where the CPU has it. */
  const settle = tgpu.computeFn({
    workgroupSize: [2],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const k = gid.x;
    if (k >= 2) return;
    const grasp = grasps.$[k];
    const spot = quilt.frameAt(grasp.vertex);
    // An arm lets go before it stretches across the room
    const far = std.distance(grasp.free, spot.at);
    const held = grasp.held * (1 - std.smoothstep(REACH.lets, REACH.ends, far));
    // A slap keeps its own direction and lies on the fabric rather than closing round its edge
    const closes = held * (1 - grasp.slaps);
    const over = d.vec3f(0, grasp.slaps * LIES, 0);
    const at = std.mix(grasp.free, spot.at + over, held);
    const along = std.normalize(std.mix(grasp.along, spot.along, closes));
    const raw = std.mix(grasp.back, spot.back, closes);
    const back = std.normalize(raw - along * std.dot(raw, along));
    const size = grasp.size;
    framesRW.$[k] = Palm({
      at,
      along: along * size,
      back: back * size,
      side: std.cross(along, back) * size,
    });
  });
  const settling = root.createComputePipeline({ compute: settle });

  const inHand = (p: d.v3f, hand: number) => {
    'use gpu';
    const frame = framesIn.$[hand];
    const q = p * GLOVES;
    return frame.at + frame.side * q.x + frame.back * q.y + frame.along * q.z;
  };

  const Skin = d.struct({
    position: d.vec4f,
    world: d.vec3f,
    normal: d.vec3f,
    color: d.vec3f,
  });
  const CORNERS = tgpu.const(d.arrayOf(d.vec2u, 6), [
    d.vec2u(0, 0),
    d.vec2u(1, 0),
    d.vec2u(0, 1),
    d.vec2u(0, 1),
    d.vec2u(1, 0),
    d.vec2u(1, 1),
  ]);

  const drawing = passes.drawing({
    label: 'limbs',
    Vertex: Skin,
    draw: (pass) => pass.draw(VERTICES, COUNT),
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const noodle = noodles.$[instanceIndex];
      const quad = std.intdiv(vertexIndex, 6);
      const corner = CORNERS.$[vertexIndex % 6];
      const ring = d.f32(std.intdiv(quad, ROUND) + corner.x);
      const angle = (d.f32((quad % ROUND) + corner.y) / ROUND) * Math.PI * 2;

      let a = d.vec3f(noodle.a.xyz);
      let b = d.vec3f(noodle.b.xyz);
      let c = d.vec3f(noodle.c.xyz);
      let e = d.vec3f(noodle.d.xyz);
      if (noodle.frame >= 1) {
        c = inHand(noodle.c.xyz, noodle.hand);
        e = inHand(noodle.d.xyz, noodle.hand);
      }
      if (noodle.frame === 1) {
        a = inHand(noodle.a.xyz, noodle.hand);
        b = inHand(noodle.b.xyz, noodle.hand);
      }
      if (noodle.frame === 2) {
        // A long reach arches over what lies between
        const lift = d.vec3f(0, std.max(std.distance(a, e) - 0.55, 0) * 0.32, 0);
        b += lift;
        c += lift;
      }
      // The first and last rings close the ends with half a sphere
      const start = std.saturate(1 - ring / CAP);
      const end = std.saturate((ring - (RINGS - 1 - CAP)) / CAP);
      const t = std.saturate((ring - CAP) / (RINGS - 1 - 2 * CAP));
      const s = 1 - t;
      const middle = a * (s * s * s) + b * (3 * s * s * t) + c * (3 * s * t * t) + e * (t * t * t);
      const along = std.normalize(
        (b - a) * (s * s) + (c - b) * (2 * s * t) + (e - c) * (t * t) + 1e-6,
      );
      const size = std.length(framesIn.$[noodle.hand].along) * GLOVES;
      const radius =
        std.mix(noodle.a.w, noodle.d.w, t) * std.select(d.f32(1), size, noodle.frame === 1);
      const cap = (end - start) * (Math.PI / 2);
      // One reference for the whole tube, off the plane it bends in, so that no ring twists
      const bends = std.cross(b - a, e - b);
      const chord = std.abs(e - a);
      const off = std.select(
        d.vec3f(0, 1, 0),
        d.vec3f(1, 0, 0),
        chord.y > std.max(chord.x, chord.z),
      );
      const spare = std.select(
        off,
        bends,
        std.length(bends) > 0.02 * std.length(b - a) * std.length(e - b),
      );
      const side = std.normalize(std.cross(along, spare));
      const over = std.cross(side, along);
      const round = side * std.cos(angle) + over * std.sin(angle);
      const normal = round * std.cos(cap) + along * std.sin(cap);
      const world = middle + normal * radius;
      return Skin({
        position: cameras.toClip(world),
        world,
        normal,
        color: noodle.color,
      });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const point = shading.pointAt(vertex.world, vertex.normal);
      const material = shading.Material();
      material.color = d.vec3f(vertex.color);
      material.roughness = 0.62;
      material.occlusion = 1;
      return d.vec4f(shading.shade(material, point), 1);
    },
  });

  const state = Array.from({ length: COUNT }, () => ({
    a: d.vec4f(),
    b: d.vec4f(),
    c: d.vec4f(),
    d: d.vec4f(),
    color: d.vec3f(GLOVE),
    frame: 0,
    hand: 0,
  }));
  const put = (k: number, dots: readonly [Dot, Dot, Dot, Dot], from: number, to: number) => {
    const each = state[k];
    each.a = d.vec4f(...dots[0], from);
    each.b = d.vec4f(...dots[1], 0);
    each.c = d.vec4f(...dots[2], 0);
    each.d = d.vec4f(...dots[3], to);
  };
  for (const [k, each] of state.entries()) {
    if (k < PER_HAND * 2) {
      each.hand = Math.floor(k / PER_HAND);
      each.frame = k % PER_HAND === 0 ? 2 : 1;
      each.color = k % PER_HAND === 0 ? LIMB : k % PER_HAND === 1 ? CUFF : GLOVE;
    } else {
      each.color = k < PER_HAND * 2 + 2 ? LIMB : k < PER_HAND * 2 + 2 + HAIRS ? HAIR : INK;
    }
  }

  return {
    drawing,
    grasps,

    /** Finds the hands on the duvet, after it is smoothed. */
    prepare(pass: TgpuComputePass) {
      settling.with(pass).dispatchWorkgroups(1);
    },

    /**
     * Bends the limbs between the sleeper's joints as the story has them, and draws its noise.
     * `room` is the share of a wide screen's wall beside the bed that shows.
     */
    update(sleeper: Sleeper, now: Story['now'], seconds: number, room: number) {
      const { shoulders, hips, knees, ankles, crown, up, right, out } = sleeper.joints;
      for (const k of [0, 1]) {
        const side = k === 0 ? -1 : 1;
        const first = k * PER_HAND;
        const { curl, slack } = now.hands[k];
        const shoulder = shoulders[k];
        const bow = 0.12 + slack * 0.3;
        // To slap Snooze the left arm comes out over the hem, not through the duvet
        const over = k === 0 ? now.slapping : 0;
        put(
          first,
          [
            [
              mix(shoulder[0], side * 0.34, over),
              mix(shoulder[1], 0.52, over),
              mix(shoulder[2], -0.72, over),
            ],
            [
              mix(shoulder[0] + side * (0.1 + bow), side * 0.5, over),
              mix(shoulder[1] + 0.1 + slack * 0.12, 1.05, over),
              mix(shoulder[2] + 0.05, -0.55, over),
            ],
            [side * bow * 0.6, mix(-0.02, 0.34, over), mix(-0.3, -0.34, over)],
            [0, -0.022, -0.1],
          ],
          0.044,
          0.04,
        );
        put(
          first + 1,
          [
            [0, -0.022, -0.125],
            [0, -0.022, -0.115],
            [0, -0.022, -0.105],
            [0, -0.022, -0.095],
          ],
          0.047,
          0.05,
        );
        put(
          first + 2,
          [
            [0, -0.02, -0.075],
            [0, -0.018, -0.05],
            [0, -0.014, -0.02],
            [0, -0.012, 0.005],
          ],
          0.05,
          0.062,
        );
        put(
          first + 3,
          [
            [-side * 0.045, -0.02, -0.05],
            [-side * 0.09, -0.02, -0.03],
            [-side * 0.1, mix(-0.01, 0.035, curl), 0.01],
            [-side * mix(0.115, 0.07, curl), mix(0, 0.045, curl), 0.045],
          ],
          0.03,
          0.026,
        );
        for (let f = 0; f < FINGERS; f++) {
          const across = (f - (FINGERS - 1) / 2) * 0.041;
          const spread = across * mix(1.45, 1.05, curl);
          const long = 1 - Math.abs(f - 1.4) * 0.09;
          put(
            first + 4 + f,
            [
              [across, -0.01, -0.005],
              [across, mix(0.0, 0.055, curl), mix(0.04, -0.005, curl)],
              [spread, mix(0.002, 0.082, curl), mix(0.08, 0.035, curl) * long],
              [spread, mix(-0.004, 0.05, curl), mix(0.128, 0.098, curl) * long],
            ],
            0.028,
            0.0245,
          );
        }
        const hip = hips[k];
        const knee = knees[k];
        const ankle = ankles[k];
        const bend = (from: number, to: number) => knee[to] * 1.34 - (hip[to] + ankle[to]) * from;
        put(
          PER_HAND * 2 + k,
          [
            dot(hip),
            [bend(0.17, 0), bend(0.17, 1), bend(0.17, 2) - 0.1],
            [bend(0.17, 0), bend(0.17, 1), bend(0.17, 2) + 0.1],
            dot(ankle),
          ],
          0.042,
          0.036,
        );
      }
      for (let h = 0; h < HAIRS; h++) {
        const lean = (h - (HAIRS - 1) / 2) / HAIRS;
        const wave = Math.sin(seconds * 1.7 + h * 1.9) * 0.012;
        const long = 0.23 - Math.abs(lean) * 0.1 + ((h * 37) % 5) * 0.01;
        const place = (side: number, high: number, near: number): Dot => [
          crown[0] + right[0] * side + up[0] * high + out[0] * near,
          crown[1] + right[1] * side + up[1] * high + out[1] * near,
          crown[2] + right[2] * side + up[2] * high + out[2] * near,
        ];
        put(
          PER_HAND * 2 + 2 + h,
          [
            place(lean * 0.05, 0, 0),
            place(lean * 0.12, long * 0.5, 0.05),
            place(lean * 0.3 + wave, long * 0.95, 0.09 + wave),
            place(
              lean * 0.5 + wave * 2,
              long * (1.05 - Math.abs(lean) * 0.5),
              0.02 + Math.abs(lean) * 0.12,
            ),
          ],
          0.032,
          0.011,
        );
      }
      const marks = now.ringing > 0 ? rings(sleeper, seconds) : snores(now.snores, seconds, room);
      for (const [k, { dots, radius }] of marks.entries())
        put(COUNT - MARKS + k, dots, radius, radius);
      noodles.write(state);
    },
  };
}
