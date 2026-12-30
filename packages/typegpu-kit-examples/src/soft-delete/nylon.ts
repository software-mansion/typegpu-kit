import { cameras, passes, pipelines } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { AROUND, CORD, flatRadius, PANEL, PARTICLES, RINGS, SEAMS, type Fleet } from './canopy.ts';
import { FILTER, toShade } from './shade.ts';
import { BOUNCE, hazed, SKYLIGHT, SUN, SUNLIGHT } from './light.ts';

/**
 * What a canopy is sewn from: the colours of its two sets of panels, and their pattern. Its cords are
 * drawn from `tie` below the top of what hangs on them, where that has its shoulders.
 */
export const Dye = d.struct({ first: d.vec3f, pattern: d.u32, second: d.vec3f, tie: d.f32 });

/** Points a cord is drawn through, and its half width in units. */
const PIECES = 10;
const THREAD = 0.013;

const Skin = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  /** Panel round the canopy, 0 to `SEAMS`, and the share of the way from the vent to the hem. */
  panel: d.vec2f,
  fold: d.f32,
  file: d.u32,
});

const Cord = d.struct({ position: d.vec4f, world: d.vec3f, across: d.f32, shade: d.f32 });

/** Light through and off a sheet of nylon dyed `dye`, seen from `eye`. */
export const nylon = (
  world: d.v3f,
  outward: d.v3f,
  dye: d.v3f,
  thickness: number,
  fold: number,
  eye: d.v3f,
) => {
  'use gpu';
  const view = std.normalize(eye - world);
  const outside = std.dot(outward, view) > 0;
  const n = outward * std.select(d.f32(-1), 1, outside);
  const lit = std.dot(n, SUN);
  const hollow = std.saturate(1 - std.abs(fold) * 1.6);

  // Sun on the far side comes through the threads and takes their colour with it
  const deep = std.pow(dye, d.vec3f(1.15)) * std.mix(1, 0.4, thickness);
  const through = deep * SUNLIGHT * (std.pow(std.saturate(-lit), 0.75) * 1.12);
  // and glows most where it stands before the sun
  const blaze = 1 + 0.8 * std.pow(std.saturate(std.dot(view, SUN) * -1), 5);
  const face = dye * SUNLIGHT * (std.saturate(lit) * 0.62);

  // The sky and the meadow, and light caught inside the canopy, which every panel passes on
  const up = n.y * 0.5 + 0.5;
  const around = std.mix(BOUNCE, SKYLIGHT, up) * hollow;
  const caught = dye * dye * SUNLIGHT * std.select(d.f32(0.2), 0.11, outside) * hollow;
  let color = dye * around * 0.62 + caught + through * blaze + face;

  const half = std.normalize(SUN + view);
  const gleam = std.pow(std.saturate(std.dot(n, half)), 36) * 0.3 * std.step(0, lit);
  const graze = std.pow(1 - std.saturate(std.dot(n, view)), 4);
  color +=
    SUNLIGHT * gleam +
    (SKYLIGHT + SUNLIGHT * 0.16 * std.saturate(std.dot(view, SUN) * -1)) * graze * 0.34;
  return color;
};

export function createNylon(
  root: TgpuRoot,
  fleet: Fleet,
  dyes: readonly d.InferInput<typeof Dye>[],
) {
  const points = fleet.points.as('readonly');
  const normals = fleet.normals.as('readonly');
  const live = fleet.live.as('readonly');
  const body = fleet.bodies.as('readonly');
  const order = fleet.orders.as('readonly');
  const { air } = fleet;
  const dye = root.createReadonly(d.arrayOf(Dye, dyes.length), [...dyes]);

  const corners: number[] = [];
  for (let r = 0; r < RINGS - 1; r++) {
    for (let u = 0; u < AROUND; u++) {
      const a = r * (AROUND + 1) + u;
      const b = a + AROUND + 1;
      corners.push(a, b, a + 1, a + 1, b, b + 1);
    }
  }
  const indices = root.createBuffer(d.arrayOf(d.u32, corners.length), corners).$usage('index');

  const skinAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const file = live.$[instanceIndex];
    const u = vertexIndex % (AROUND + 1);
    const r = std.intdiv(vertexIndex, d.u32(AROUND + 1));
    const i = file * PARTICLES + r * AROUND + (u % AROUND);
    const world = points.$[i].xyz;
    const n = normals.$[i];
    return Skin({
      position: cameras.toClip(world),
      world,
      normal: n.xyz,
      panel: d.vec2f((d.f32(u) / AROUND) * SEAMS, d.f32(r) / (RINGS - 1)),
      fold: n.w,
      file,
    });
  };

  /** Colour of a canopy at `panel`. */
  const dyed = (file: number, panel: d.v2f) => {
    'use gpu';
    const cloth = dye.$[file];
    const gore = d.u32(panel.x) % SEAMS;
    let odd = false;
    if (cloth.pattern === 0) {
      odd = gore % 2 === 1;
    } else if (cloth.pattern === 1) {
      odd = panel.y > 0.42 && panel.y < 0.72;
    } else if (cloth.pattern === 2) {
      odd = gore % 4 === 0 || panel.y > 0.86;
    } else {
      odd = gore % 8 < 4 !== panel.y > 0.55;
    }
    return std.select(cloth.first, cloth.second, odd);
  };

  const skinOf = (skin: d.Infer<typeof Skin>) => {
    'use gpu';
    const eye = cameras.current.$.position;
    const wide = std.fwidth(skin.panel);
    // Seams and the hem are folded over and sewn, so less light comes through
    const seam = std.abs(std.fract(skin.panel.x + 0.5) - 0.5);
    const tape = 0.045;
    let thick = 1 - std.smoothstep(tape - wide.x * 0.5, tape + wide.x + 0.01, seam);
    thick = std.max(thick, std.smoothstep(0.972 - wide.y, 0.976, skin.panel.y));
    thick = std.max(thick, 1 - std.smoothstep(0.03, 0.035 + wide.y, skin.panel.y));
    // Ripstop: a thicker thread every so often both ways
    const ring = flatRadius(skin.panel.y * (RINGS - 1));
    const cell = d.vec2f(skin.panel.x * ring * ((Math.PI * 2) / SEAMS), ring) * 7;
    const step = std.fwidth(cell);
    const line = d.vec2f(0.5) - std.abs(std.fract(cell) - 0.5);
    const thread = 1 - std.smoothstep(d.vec2f(0.03), d.vec2f(0.06) + step, line);
    const fine = std.saturate(1 - std.max(step.x, step.y) * 2.2);
    thick = std.max(thick * 0.75, std.max(thread.x, thread.y) * 0.34 * fine);

    const color = nylon(
      skin.world,
      std.normalize(skin.normal),
      dyed(skin.file, skin.panel),
      thick,
      skin.fold,
      eye,
    );
    return d.vec4f(hazed(color, skin.world, eye), 1);
  };

  let shown = 0;
  const canopies = passes.drawing({
    label: 'canopies',
    Vertex: Skin,
    at: skinAt,
    pixelOf: skinOf,
    indices,
    interpolate: { file: 'flat' },
    draw: (pass) => {
      if (shown > 0) pass.drawIndexed(corners.length, shown);
    },
  });

  /** The light a canopy lets through, tinted, as the land below it sees the sun. */
  const shadows = passes.drawing({
    label: 'light through canopies',
    Vertex: Skin,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const skin = skinAt(vertexIndex, instanceIndex);
      skin.position = toShade(skin.world);
      return Skin(skin);
    },
    indices,
    interpolate: { file: 'flat' },
    blend: FILTER,
    pixelOf: (skin: d.Infer<typeof Skin>) => {
      'use gpu';
      const tint = dyed(skin.file, skin.panel);
      // The sun crosses the dome twice, by its near side and its far one
      return d.vec4f(std.sqrt(std.mix(tint, d.vec3f(1), 0.3) * 0.85), 1);
    },
    draw: (pass) => {
      if (shown > 0) pass.drawIndexed(corners.length, shown);
    },
  });

  /** A point along a cord: straight when it pulls, and hanging in a loop when it is slack. */
  const along = (file: number, cord: number, t: number) => {
    'use gpu';
    const rim = file * PARTICLES + (RINGS - 1) * AROUND + cord * PANEL;
    const end = points.$[rim].xyz;
    const corner = std.select(
      d.u32(0),
      1,
      std.cos(((d.f32(cord) + 0.5) / SEAMS) * Math.PI * 2) > 0,
    );
    const down = body.$[file].at[2] - (body.$[file].at[0] + body.$[file].at[1]) * 0.5;
    const start = body.$[file].at[corner] + std.normalize(down) * dye.$[file].tie;
    const length = std.length(end - start);
    const slack = std.max(CORD * std.sqrt(order.$[file].size) - length, 0);
    const sag = std.sqrt(slack * (length + slack) * 0.375);
    const bow = 4 * t * (1 - t);
    const phase = d.f32(cord) * 2.4 + d.f32(file);
    const time = air.$.time;
    const sway = d.vec3f(
      std.sin(phase + t * 5 + time * 5),
      -0.75,
      std.cos(phase * 1.7 + t * 4 - time * 4),
    );
    return std.mix(start, end, t) + sway * (std.min(sag, 1.1) * bow * 0.6);
  };

  const cordAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const slot = std.intdiv(instanceIndex, d.u32(SEAMS));
    const file = live.$[slot];
    const cord = instanceIndex % SEAMS;
    const t = d.f32(vertexIndex >>> 1) / PIECES;
    const side = d.f32(vertexIndex & 1) * 2 - 1;
    const world = along(file, cord, t);
    const ahead = along(file, cord, t + 0.02) - along(file, cord, t - 0.02);
    const eye = cameras.current.$.position;
    const toward = eye - world;
    const across = std.normalize(std.cross(ahead, toward) + d.vec3f(1e-5));
    // Never thinner than most of a pixel; the pixel shader fades it instead
    const pixel =
      std.length(toward) /
      (cameras.current.$.viewProjection.columns[1].y * passes.viewport.$.size.y * 0.5);
    const wide = std.max(THREAD, pixel * 0.55);
    const place = world + across * (side * wide);
    return Cord({
      position: cameras.toClip(place),
      world: place,
      across: side,
      // Gone with the nylon as it folds away
      shade: std.min(1, (THREAD * 1.6) / wide) * std.smoothstep(0.28, 0.08, body.$[file].stowed),
    });
  };

  const cords = passes.drawing({
    label: 'cords',
    Vertex: Cord,
    at: cordAt,
    pixelOf: (cord: d.Infer<typeof Cord>) => {
      'use gpu';
      const eye = cameras.current.$.position;
      const rim = 1 - cord.across * cord.across * 0.4;
      const color = d.vec3f(1.05, 0.86, 0.66) * rim;
      return d.vec4f(hazed(color, cord.world, eye) * cord.shade, cord.shade);
    },
    blend: pipelines.blend.over,
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => {
      if (shown > 0) pass.draw((PIECES + 1) * 2, shown * SEAMS);
    },
  });

  return {
    canopies,
    cords,
    shadows,
    show(count: number) {
      shown = count;
    },
  };
}
