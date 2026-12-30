// The tonearm, and the traveller who rides its cartridge with a long scarf in the wind

import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { createSolids, faceOf, INKS, SolidVertex } from './solids.ts';
import { INK, LIGHT, PAPER, PIVOT, RED, THICKNESS, type createStage } from './stage.ts';

/** What moves each solid. */
const PARTS = { head: 0, arm: 1, base: 2, rider: 3 } as const;
/** Top of the headshell above the needle's tip, where the traveller stands. */
const DECK = 0.047;
/** The scarf: links, length and half-width in world units, and how high the neck is. */
const SCARF = { links: 40, length: 0.15, width: 0.0036, neck: 0.0445 };
/** The traveller's size, as a share of the one drawn in `build`. */
const GROWN = 1.2;
/** Where along the headshell the traveller stands. */
const STAND = 0.004;

export const Rig = d.struct({
  /** Unit direction from the needle to the pivot, flat on the record. */
  ahead: d.vec2f,
  /** Flat distance between them. */
  length: d.f32,
  /** The traveller's lean against the pull, in radians. */
  lean: d.f32,
  /** Wind along the scarf: 1 streams back at speed 1, negative forwards. */
  wind: d.f32,
  /** How deep the traveller's knees bend, 0 to 1. */
  crouch: d.f32,
});

function build() {
  const { ink, paper, red } = INKS;
  const solids = createSolids();
  const { head, arm, base, rider } = PARTS;

  // The head, its nose towards -z: a stylus, its cantilever, the cartridge and the shell over it
  solids.lathe([0, 0, 0], [0, 0.011, 0], [0.0004, 0.0021], paper, head, 6);
  solids.box([0, 0.0135, -0.008], [0.0034, 0.0045, 0.022], ink, head);
  solids.box([0, 0.026, -0.017], [0.026, 0.02, 0.036], red, head);
  solids.box([0, 0.0262, 0.0014], [0.018, 0.011, 0.002], paper, head);
  solids.box([0, 0.0385, -0.018], [0.03, 0.005, 0.042], paper, head);
  solids.box([0, 0.0445, -0.022], [0.037, 0.005, 0.062], ink, head, [0.92, 0.97]);
  solids.box([0.028, 0.0455, -0.01], [0.022, 0.0025, 0.006], ink, head);
  solids.lathe([0.0125, 0.047, 0.004], [0.0125, 0.049, 0.004], [0.003, 0.003], paper, head, 8);
  solids.lathe([-0.0125, 0.047, 0.004], [-0.0125, 0.049, 0.004], [0.003, 0.003], paper, head, 8);
  solids.lathe([0, 0.0445, -0.05], [0, 0.0445, -0.068], [0.0085, 0.0085], ink, head, 12);

  // The arm: z runs from 0 at the head to 1 at the pivot and beyond, to the counterweight
  solids.lathe([0, 0, 0], [0, 0, 1.1], [0.0085, 0.0095], ink, arm, 12);
  solids.lathe([0, 0, 1.09], [0, 0, 1.17], [0.042, 0.042], red, arm, 20);

  const [x, y, z] = PIVOT;
  solids.lathe([x, -THICKNESS, z], [x, 0.02, z], [0.155, 0.15], ink, base, 40);
  solids.lathe([x, 0.02, z], [x, 0.035, z], [0.135, 0.13], paper, base, 40);
  solids.lathe([x, 0.035, z], [x, y + 0.035, z], [0.062, 0.055], ink, base, 24);
  solids.lathe([x, y + 0.035, z], [x, y + 0.042, z], [0.03, 0.028], red, base, 16);

  // The traveller, sideways like a surfer: boots, a long coat, arms out, and a hat
  solids.lathe([0.002, 0, 0.0095], [0.001, 0.018, 0.0025], [0.0026, 0.0024], ink, rider, 6);
  solids.lathe([0.002, 0, -0.0095], [0.001, 0.018, -0.0025], [0.0026, 0.0024], ink, rider, 6);
  solids.lathe([0, 0.0115, 0], [0, 0.0425, 0], [0.0088, 0.0064, 0.0052, 0.0034], ink, rider, 8);
  solids.lathe([0, 0.038, 0.002], [0.002, 0.0405, 0.0175], [0.0026, 0.0016], ink, rider, 6);
  solids.lathe([0, 0.038, -0.002], [0.002, 0.0365, -0.0175], [0.0026, 0.0016], ink, rider, 6);
  solids.lathe([0, 0.0405, 0], [0, 0.0465, 0], [0.0048, 0.0053, 0.0042], red, rider, 8);
  solids.ball([0, 0.0495, 0], 0.0048, paper, rider);
  solids.lathe([0, 0.0525, 0], [0, 0.0536, 0], [0.0108, 0.0104], ink, rider, 14);
  solids.lathe([0, 0.0532, 0], [0, 0.0612, 0], [0.0056, 0.0057, 0.0042], ink, rider, 10);
  return solids;
}

export function createRig(root: TgpuRoot, stage: ReturnType<typeof createStage>) {
  const { now } = stage;
  const solids = build();
  const vertices = solids.upload(root);
  const rig = root.createUniform(Rig);

  /** Turns the head's own x, y and z to the world's: -z ahead, along the arm. */
  const turned = (v: d.v3f) => {
    'use gpu';
    const ahead = rig.$.ahead;
    return d.vec3f(-ahead.y * v.x - ahead.x * v.z, v.y, ahead.x * v.x - ahead.y * v.z);
  };

  /** Bends and leans a point or a direction of the traveller about the boots. */
  const leaned = (v: d.v3f) => {
    'use gpu';
    const c = std.cos(rig.$.lean);
    const s = std.sin(rig.$.lean);
    return d.vec3f(v.x, v.y * c - v.z * s, v.y * s + v.z * c);
  };
  const crouched = (v: d.v3f) => {
    'use gpu';
    return leaned(d.vec3f(v.x, v.y * (1 - 0.22 * rig.$.crouch * std.saturate(v.y * 40)), v.z));
  };
  /** Turns the traveller a little from sideways to three quarters. */
  const posed = (v: d.v3f) => {
    'use gpu';
    return turned(d.vec3f(v.x * 0.94 + v.z * 0.34, v.y, v.z * 0.94 - v.x * 0.34));
  };

  const armFrom = () => {
    'use gpu';
    return now.$.needle + turned(d.vec3f(0, 0.0445, -0.06));
  };
  const armOf = () => {
    'use gpu';
    return d.vec3f(PIVOT[0], PIVOT[1], PIVOT[2]) - armFrom();
  };
  /** Turns the arm's own x, y and z to the world's: z from the head to the pivot. */
  const alongArm = (v: d.v3f) => {
    'use gpu';
    const forward = std.normalize(armOf());
    const side = std.normalize(std.cross(forward, d.vec3f(0, 1, 0)));
    return side * v.x + std.cross(forward, side) * v.y + forward * v.z;
  };

  const placed = (position: d.v3f, part: number) => {
    'use gpu';
    const needle = now.$.needle;
    if (part < 0.5) return needle + turned(position);
    if (part < 1.5) {
      const reach = armOf();
      return armFrom() + reach * position.z + alongArm(d.vec3f(position.xy, 0));
    }
    if (part < 2.5) return d.vec3f(position);
    return needle + turned(d.vec3f(0, DECK, STAND)) + posed(crouched(position) * GROWN);
  };

  const faced = (normal: d.v3f, part: number) => {
    'use gpu';
    if (part > 1.5 && part < 2.5) return d.vec3f(normal);
    if (part > 2.5) return posed(leaned(normal));
    if (part > 0.5) return alongArm(normal);
    return turned(normal);
  };

  const Vertex = d.struct({
    position: d.vec4f,
    own: d.vec3f,
    normal: d.vec3f,
    facing: d.vec3f,
    ink: d.f32,
    part: d.f32,
  });
  const body = passes.drawing({
    label: 'rig',
    Vertex,
    interpolate: { normal: 'flat', ink: 'flat', facing: 'flat', part: 'flat' },
    at: (vertexIndex) => {
      'use gpu';
      const vertex = SolidVertex(vertices.$[vertexIndex]!);
      return Vertex({
        position: cameras.toClip(placed(vertex.position, vertex.part)),
        own: vertex.position,
        normal: vertex.normal,
        facing: faced(vertex.normal, vertex.part),
        ink: vertex.ink,
        part: vertex.part,
      });
    },
    pixelOf: ({ own, normal, facing, ink, part }) => {
      'use gpu';
      const sun = std.saturate(std.dot(facing, LIGHT) * 1.2);
      const top = std.saturate(facing.y);
      const red = std.step(1.5, ink);
      const light = std.select(sun * 0.3 + top * 0.05, 0.42 + sun * 0.6 + top * 0.2, ink > 0.5);
      // The traveller is too small for half tones, but for the coat
      const small = std.step(2.5, part) * std.step(0.5, ink);
      const tone = std.max(std.select(light, 0.62 + sun + top * 0.6, ink > 1.5), small);
      const covered = stage.dots(
        faceOf(own, normal),
        faceOf(std.dpdx(own), normal),
        faceOf(std.dpdy(own), normal),
        tone,
        0.6,
      );
      return d.vec4f(std.mix(INK, std.mix(PAPER, RED, red), covered), 1);
    },
    draw: (pass) => pass.draw(solids.vertices.length),
  });

  /** A paper line around the whole rig, as a cut-out has: its solids grown, seen from inside. */
  const Outline = d.struct({ position: d.vec4f });
  const outline = passes.drawing({
    label: 'rig outline',
    Vertex: Outline,
    primitive: { cullMode: 'front' },
    at: (vertexIndex) => {
      'use gpu';
      const vertex = SolidVertex(vertices.$[vertexIndex]!);
      const world = placed(vertex.position, vertex.part);
      const distance = std.distance(world, cameras.current.$.position);
      const grown = world + faced(vertex.out, vertex.part) * distance * 0.0042;
      return Outline({ position: cameras.toClip(grown) });
    },
    pixelOf: () => {
      'use gpu';
      return d.vec4f(PAPER, 1);
    },
    draw: (pass) => pass.draw(solids.vertices.length),
  });

  /** The scarf's middle `t` along it. */
  const trail = (t: number) => {
    'use gpu';
    const wind = rig.$.wind;
    const blown = std.clamp(wind, -1.4, 1.4);
    const calm = 1 - std.saturate(Math.abs(wind) * 1.6);
    const wave = std.sin(t * 8 - now.$.time * 9) * t * 0.012 + std.sin(t * 13 - now.$.time * 13) * t * 0.003;
    const away = now.$.needle + turned(d.vec3f(0, DECK, STAND)) + posed(crouched(d.vec3f(0, SCARF.neck, 0)) * GROWN);
    // Behind the head is +z, with a little to the open side
    const back = d.vec3f(-0.5, 0.16 - calm * 0.85, 0.85 * std.sign(blown));
    const flow = back * (SCARF.length * t * (1 - 0.45 * calm));
    return away + turned(flow + d.vec3f(wave * 1.1, wave * 1.3 - t * t * 0.012, 0));
  };

  const Ribbon = d.struct({ position: d.vec4f, across: d.vec2f });
  const scarf = passes.drawing({
    label: 'scarf',
    Vertex: Ribbon,
    primitive: { topology: 'triangle-strip' },
    at: (vertexIndex) => {
      'use gpu';
      const t = d.f32(vertexIndex >>> 1) / SCARF.links;
      const v = d.f32(vertexIndex & 1) * 2 - 1;
      const middle = trail(t);
      // Turned to the eye, and twisting as it waves
      const along = trail(t + 0.02) - middle;
      const eye = cameras.current.$.position - middle;
      const side = std.normalize(std.cross(along, eye));
      const wide = SCARF.width * (0.75 + 0.45 * t) * (0.82 + 0.18 * std.sin(t * 13 - now.$.time * 8));
      const world = middle + side * v * wide;
      return Ribbon({ position: cameras.toClip(world), across: d.vec2f(t, v) });
    },
    // Two tails
    cutout: ({ across }) => {
      'use gpu';
      return across.x > 0.86 + Math.abs(across.y) * 0.14;
    },
    pixelOf: ({ across }) => {
      'use gpu';
      const width = std.fwidth(across.y);
      const seam = std.saturate((Math.abs(across.y) - 1) / width + 2.1);
      return d.vec4f(std.mix(RED, PAPER, seam), 1);
    },
    draw: (pass) => pass.draw((SCARF.links + 1) * 2),
  });

  return {
    drawings: [outline, body, scarf],
    /** Aims the arm at its pivot from the needle's place. */
    write(needle: ArrayLike<number>, pose: { lean: number; wind: number; crouch: number }) {
      const x = PIVOT[0] - needle[0]!;
      const z = PIVOT[2] - needle[2]!;
      const length = Math.hypot(x, z);
      rig.write({ ahead: d.vec2f(x / length, z / length), length, ...pose });
    },
  };
}
