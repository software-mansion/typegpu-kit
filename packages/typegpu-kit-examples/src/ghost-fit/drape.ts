// Draws a garment: its cloth curved between the simulated points, two faces a thread's width apart
// joined by rolled hems, and shaded as silk, cotton, jersey or velvet under studio lights

import { cameras, passes, shading } from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Cloth } from './cloth.ts';
import { Rest } from './weave.ts';
import { PART, TUBE, type Pattern } from './pattern.ts';
import { bounce, softboxes } from './studio.ts';

/** Quads each quad of the mesh is drawn as, along each side. */
const SMOOTH = 2;
/** Quads round a rolled hem. */
const ROLL = 4;
/** How far a face curves away from flat between its corners. */
const CURVE = 0.6;
/** Metres into a garment that half the light of its openings is lost. */
const DARKENING = 0.16;
/** Metres from a hem to its stitches. */
const STITCHES = 0.017;

export const Look = d
  .struct({
    outer: d.vec3f,
    /** Metres from the middle of the cloth to its face. */
    thick: d.f32,
    inner: d.vec3f,
    /** Soft light off the fibres at a grazing angle. */
    sheen: d.f32,
    trim: d.vec3f,
    /** How much of a satin's gleam it has. */
    satin: d.f32,
    second: d.vec3f,
    /** Light that comes through from the other side. */
    through: d.f32,
    /** Depth of the weave's relief. */
    weave: d.f32,
    /** The least of the light that is left deep inside it. */
    depths: d.f32,
    /** Where the garment is drawn into, and how much of it has gone. */
    into: d.vec4f,
  })
  .$name('Look');

const Quad = d.struct({ corners: d.vec4u, cloth: d.vec4f, part: d.u32 }).$name('Quad');

const drape = tgpu.bindGroupLayout({
  points: { storage: d.arrayOf(d.vec4f), access: 'readonly' },
  normals: { storage: d.arrayOf(d.vec4f), access: 'readonly' },
  rest: { storage: d.arrayOf(Rest), access: 'readonly' },
  quads: { storage: d.arrayOf(Quad), access: 'readonly' },
  hems: { storage: d.arrayOf(d.vec4u), access: 'readonly' },
  look: { uniform: Look },
});

const Vertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  /** The way the warp runs. */
  warp: d.vec3f,
  uv: d.vec2f,
  /** Metres to the nearest opening, below 0 on a rolled hem. */
  edge: d.f32,
  part: d.u32,
});

const quadCorner = (vertexIndex: number) => {
  'use gpu';
  const corner = vertexIndex % 6;
  return d.vec2f(
    std.select(d.f32(0), d.f32(1), corner === 1 || corner === 4 || corner === 5),
    std.select(d.f32(0), d.f32(1), corner === 2 || corner === 3 || corner === 5),
  );
};

const between = (a: d.v3f, b: d.v3f, c: d.v3f, e: d.v3f, at: d.v2f) => {
  'use gpu';
  return std.mix(std.mix(a, b, at.x), std.mix(c, e, at.x), at.y);
};

/** `flat` moved onto the plane through `at` that `normal` stands on. */
const onto = (flat: d.v3f, at: d.v3f, normal: d.v3f) => {
  'use gpu';
  return flat - normal * std.dot(flat - at, normal);
};

/** `world` on its way into the bag, what is nearest going first. */
const bagged = (world: d.v3f) => {
  'use gpu';
  const into = drape.$.look.into;
  const far = std.saturate(std.distance(world, into.xyz) / 1.7);
  const gone = std.saturate(into.w * 2 - far);
  return std.mix(world, into.xyz, gone * gone * (3 - 2 * gone));
};

/** A face of the cloth: `side` 1 outside and -1 inside, `pieces` quads along each side of one. */
const face = (side: 1 | -1, pieces: number) => (vertexIndex: number, instanceIndex: number) => {
  'use gpu';
  const quad = Quad(drape.$.quads[instanceIndex]);
  const cell = std.intdiv(vertexIndex, d.u32(6));
  const place = d.vec2f(d.f32(cell % pieces), d.f32(std.intdiv(cell, d.u32(pieces))));
  const at = (place + quadCorner(vertexIndex)) / pieces;
  const corners = quad.corners;
  const pa = drape.$.points[corners.x].xyz;
  const pb = drape.$.points[corners.y].xyz;
  const pc = drape.$.points[corners.z].xyz;
  const pe = drape.$.points[corners.w].xyz;
  const na = drape.$.normals[corners.x].xyz;
  const nb = drape.$.normals[corners.y].xyz;
  const nc = drape.$.normals[corners.z].xyz;
  const ne = drape.$.normals[corners.w].xyz;
  const flat = between(pa, pb, pc, pe, at);
  const normal = std.normalize(between(na, nb, nc, ne, at) + d.vec3f(0, 0, 1e-6));
  // Curved as its corners' normals say (Boubekeur and Alexa's Phong tessellation)
  const curved = between(
    onto(flat, pa, na),
    onto(flat, pb, nb),
    onto(flat, pc, nc),
    onto(flat, pe, ne),
    at,
  );
  const above = std.mix(drape.$.rest[corners.x].edge.x, drape.$.rest[corners.y].edge.x, at.x);
  const below = std.mix(drape.$.rest[corners.z].edge.x, drape.$.rest[corners.w].edge.x, at.x);
  const edge = std.mix(above, below, at.y);
  // Two faces only near an opening, where its thickness shows
  const thick = drape.$.look.thick * (1 - std.smoothstep(0.01, 0.03, edge));
  const world = bagged(std.mix(flat, curved, CURVE) + normal * (thick * side));
  return Vertex({
    position: cameras.toClip(world),
    world,
    normal: normal * side,
    warp: std.mix(pc - pa, pe - pb, at.x) + d.vec3f(0, -1e-6, 0),
    uv: std.mix(quad.cloth.xy, quad.cloth.zw, at),
    edge,
    part: quad.part,
  });
};

/** The rolled edge between the two faces, half round. */
const hem = (vertexIndex: number, instanceIndex: number) => {
  'use gpu';
  const ends = d.vec4u(drape.$.hems[instanceIndex]);
  const corner = quadCorner(vertexIndex);
  const turn = (d.f32(std.intdiv(vertexIndex, d.u32(6))) + corner.y) / ROLL - 0.5;
  const second = corner.x > 0.5;
  const point = std.select(ends.x, ends.y, second);
  const behind = std.select(ends.z, ends.w & 0xffff, second);
  const at = drape.$.points[point].xyz;
  const normal = drape.$.normals[point].xyz;
  const along = drape.$.points[ends.y].xyz - drape.$.points[ends.x].xyz + d.vec3f(1e-6, 0, 0);
  const inward = drape.$.points[behind].xyz - at;
  const beside = std.normalize(std.cross(normal, along) + d.vec3f(0, 1e-6, 0));
  const out = beside * -std.sign(std.dot(beside, inward) + 1e-9);
  const round = normal * std.sin(turn * Math.PI) + out * std.cos(turn * Math.PI);
  const world = bagged(at + round * (drape.$.look.thick * 1.15));
  return Vertex({
    position: cameras.toClip(world),
    world,
    normal: round,
    warp: along,
    uv: d.vec2f(),
    edge: -1,
    part: ends.w >>> 16,
  });
};

/** A line across `x` every `every`, `wide` of it raised, faded out where it is finer than a pixel. */
const ribs = (x: number, every: number) => {
  'use gpu';
  const wide = std.fwidth(x) / every;
  return std.cos((x / every) * Math.PI * 2) * (1 - std.smoothstep(0.25, 0.5, wide));
};

/** The maker's label: white satin, eight columns of the yoke wide, with a woven name across it. */
const label = (uv: d.v2f) => {
  'use gpu';
  const u = std.fract((uv.x - 0.04) / 0.1);
  const v = (uv.y - 0.02) / 0.03;
  const letters = std.step(-0.25, std.sin(u * 95) + std.sin(u * 41) * 0.7);
  const across = std.step(0.12, u) * std.step(u, 0.68);
  const down = std.step(0.36, v) * std.step(v, 0.64);
  return std.mix(d.vec3f(0.86, 0.84, 0.8), d.vec3f(0.03), letters * across * down);
};

/** How much of a point down a buttoned edge is button, four of them 13 cm apart. */
const horn = (uv: d.v2f) => {
  'use gpu';
  const at = d.vec2f(uv.x - 0.021, (std.fract(uv.y / 0.13) - 0.4) * 0.13);
  const soft = std.fwidth(uv.x) + 0.0002;
  const round = 1 - std.smoothstep(0.012 - soft, 0.012 + soft, std.length(at));
  const holes = std.smoothstep(0.0016, 0.0028, std.length(d.vec2f(std.abs(at.x) - 0.0036, at.y)));
  return round * holes * std.step(uv.y, 0.55);
};

/** Metres into the pocket on a hoodie's front, whose sides slant open for the hands. */
const pouch = (uv: d.v2f) => {
  'use gpu';
  const wide = std.mix(d.f32(0.075), d.f32(0.13), std.saturate((uv.y - 0.2) / 0.09));
  return std.min(wide - std.abs(uv.x - 0.188), uv.y - 0.19);
};

/** The light of the cloth at a pixel, seen from outside or, at `seen` 1, from in it. */
const shaded = (vertex: d.Infer<typeof Vertex>, seen: number) => {
  'use gpu';
  const part = vertex.part % TUBE;
  // A sleeve's creases may pass through one another, and must not show its lining there
  const deep = std.smoothstep(0.05, 0.09, vertex.edge) * std.step(d.f32(TUBE), d.f32(vertex.part));
  const inside = seen * (1 - deep);
  const look = drape.$.look;
  const env = shading.settings();
  const toSun = shading.towardsSun();
  const eye = std.normalize(cameras.current.$.position - vertex.world);
  let normal = std.normalize(vertex.normal);
  const warp = std.normalize(vertex.warp - normal * std.dot(vertex.warp, normal));
  const weft = std.cross(normal, warp);

  // Every texture's lines are taken here, before the parts branch
  const rib = ribs(vertex.uv.x, 0.0085);
  const twill = ribs(vertex.uv.x + vertex.uv.y, 0.008);
  const slub = perlin3d.sample(d.vec3f(vertex.uv * d.vec2f(260, 34), 1));
  const pucker = perlin3d.sample(d.vec3f(vertex.uv.x * 70, vertex.edge * 40, 5));
  const stitchWide = std.fwidth(vertex.edge);
  const dash = std.smoothstep(-0.2, 0.2, std.cos((vertex.uv.x / 0.007) * Math.PI));

  const pocket = pouch(vertex.uv);

  let color = std.mix(look.outer, look.inner, inside);
  let relief = twill * look.weave * 0.5 + slub * look.weave * 0.6;
  let sheen = look.sheen;
  const satin =
    look.satin * (1 - inside * 0.55) * std.select(d.f32(1), d.f32(0.2), vertex.edge < 0);
  if (part === PART.trim) color = std.mix(look.trim, color, inside * 0.7);
  if (part === PART.second) color = std.mix(look.second, look.inner, inside);
  if (part === PART.band) color = std.mix(look.second, look.inner, inside);
  if (part === PART.collar) color = d.vec3f(look.trim);
  if (part === PART.rib || part === PART.band) {
    relief = rib * 0.55;
    color *= 0.86 + rib * 0.1;
  }
  if (part === PART.label && seen > 0.5) color = label(vertex.uv);
  const button = std.select(d.f32(0), horn(vertex.uv), part === PART.placket && seen < 0.5);
  color = std.mix(color, look.trim * 0.12 + 0.02, button);
  if (part === PART.pouch && seen < 0.5) {
    // The pocket lies on the front: its edge casts a little shade, and a seam runs inside it
    const shade = std.exp(-std.abs(pocket) / 0.0035) * std.step(pocket, 0);
    const seam = std.smoothstep(0.0011 + stitchWide, 0.0011, std.abs(pocket - 0.006));
    color *= (1 - shade * 0.5) * (1 - seam * (0.12 + 0.22 * dash));
    relief += std.smoothstep(0.004, 0, std.abs(pocket)) * std.sign(vertex.uv.x - 0.188) * 1.2;
  }
  // Velvet drinks the light that meets it head on
  const pile = std.saturate(look.sheen - 1.5) * 0.6;
  if (vertex.edge < 0) color *= 0.9;
  // The hem's turned-up cloth pulls at its stitches, and lies thicker below them
  const nearHem = std.exp(-std.abs(vertex.edge - STITCHES) / 0.006) * (1 - inside);
  const line =
    std.smoothstep(0.0011 + stitchWide, 0.0011, std.abs(vertex.edge - STITCHES)) * (1 - inside);
  relief += pucker * nearHem * 0.35;
  color *= 1 - line * (0.12 + 0.22 * dash);
  normal = std.normalize(normal + weft * (relief * 0.32) + warp * (slub * look.weave * 0.12));

  const facing = std.saturate(std.dot(normal, eye));
  const graze = 1 - facing;

  // One look at the shadow, from the side of the cloth the sun is on
  const toward = std.dot(normal, toSun);
  const sunny = std.select(normal * -1, normal, toward > 0);
  const lift = std.mix(d.f32(0.012), d.f32(0.004), std.saturate(std.abs(toward) * 2));
  const share = shading.sunShare(shading.pointAt(vertex.world + sunny * lift, sunny));
  // The shadow map's cloth is flat between its points, so the sun fades out before it turns away
  const lit = share * std.smoothstep(0, 0.35, toward);
  const beam = env.sunColor * env.sunIntensity;
  const sun = beam * share;

  let open = std.exp((-std.max(vertex.edge, 0) * inside * 0.69) / DARKENING);
  open = std.mix(
    d.f32(1),
    std.mix(look.depths, d.f32(1), open),
    inside * std.select(d.f32(1), d.f32(0), part === PART.collar),
  );
  const ao = shading.occlusion.$ === null ? 1 : shading.occlusion.$(vertex.world);
  // A little of the cloth's own colour fills its folds
  const shade = std.pow(d.vec3f(open * ao), 1.15 - color * 0.75);

  const wrapped = std.saturate((toward + 0.18) / 1.18);
  color *= 1 - pile * facing;
  // Satin's long floats mirror what a plain weave would scatter
  color *= 1 - satin * 0.2;
  let light = color * beam * (lit * wrapped);
  // Light through a thin cloth takes its colour twice
  light += color * std.sqrt(color) * sun * (std.saturate(-toward + 0.1) * look.through);
  light += color * bounce(normal) * shade;

  // Fibres standing off the cloth catch light at its outline (Estevez and Kulla's Charlie sheen,
  // simplified)
  const fuzz = graze * graze * graze * sheen;
  light += button * std.pow(std.saturate(std.dot(normal, std.normalize(toSun + eye))), 40) * 0.5;
  light += (std.sqrt(color) * 0.6 + 0.12) * (bounce(normal) * shade + sun * 0.35) * fuzz;

  // A satin's floats gleam in long bands across the warp
  if (look.satin > 0) {
    // Cloth stretched flat still waves a little, and its threads break the gleam up
    const wave = perlin3d.sample(d.vec3f(vertex.uv * d.vec2f(9, 4), 9));
    const turned = std.reflect(
      eye * -1,
      std.normalize(normal + weft * (wave * 0.16) + warp * (slub * 0.05)),
    );
    const gleam = softboxes(turned, 0.6) * 1.25 + softboxes(turned, 0.24) * 0.3;
    const halfway = std.normalize(toSun + eye);
    const th = std.dot(warp, halfway);
    const bh = std.dot(weft, halfway);
    const nh = std.saturate(std.dot(normal, halfway));
    const lobe = std.exp((-(th * th) / 0.1 - (bh * bh) / 0.018) / std.max(nh * nh, 0.01));
    const fresnel = 0.05 + 0.95 * std.pow(graze, 5);
    const tint = std.mix(std.pow(color, d.vec3f(0.62)), d.vec3f(1), 0.13 + fresnel * 0.5);
    const amount = satin * (0.115 + fresnel * 0.4);
    light +=
      tint *
      (gleam * shade * std.mix(d.f32(0.4), d.f32(1), lit) * amount * 2 +
        sun * (lobe * satin * 0.4 * std.smoothstep(0, 0.35, toward)));
  }
  return d.vec4f(light, 1);
};

const outsideOf = (vertex: d.Infer<typeof Vertex>) => {
  'use gpu';
  return shaded(vertex, d.f32(0));
};
const insideOf = (vertex: d.Infer<typeof Vertex>) => {
  'use gpu';
  // At an outline a quad may turn away before the smooth surface does: that is still its outside
  const turned = std.dot(vertex.normal, cameras.current.$.position - vertex.world) > 0;
  const seen = Vertex(vertex);
  seen.normal = std.select(vertex.normal * -1, vertex.normal, turned);
  return shaded(seen, std.select(d.f32(0), d.f32(1), turned));
};

/** Makes the drawings of every garment shown, `solid` for depth alone. */
export function createDrapes(root: TgpuRoot) {
  type Hung = ReturnType<typeof hang>;
  const hung: Hung[] = [];

  /** Adds a garment's cloth to what is drawn. */
  const hang = (cloth: Cloth) => {
    const { quads, corners, cloth: uv, parts, hems }: Pattern = cloth.pattern;
    const packed = new ArrayBuffer(quads * d.sizeOf(Quad));
    const ints = new Uint32Array(packed);
    const floats = new Float32Array(packed);
    const stride = d.sizeOf(Quad) / 4;
    for (let i = 0; i < quads; i++) {
      ints.set(corners.subarray(i * 4, i * 4 + 4), i * stride);
      floats.set(uv.subarray(i * 4, i * 4 + 4), i * stride + 4);
      ints[i * stride + 8] = parts[i]!;
    }
    const quadBuffer = root.createBuffer(d.arrayOf(Quad, quads)).$usage('storage');
    quadBuffer.write(packed);
    const edges = hems.length / 4;
    const hemBuffer = root.createBuffer(d.arrayOf(d.vec4u, edges)).$usage('storage');
    hemBuffer.write(hems.buffer as ArrayBuffer);
    const look = root.createUniform(Look);
    const group = root.createBindGroup(drape, {
      points: cloth.points,
      normals: cloth.normals,
      rest: cloth.rest,
      quads: quadBuffer,
      hems: hemBuffer,
      look,
    });
    root.unwrap(group);
    return { look, group, quads, edges, shown: false, casts: true };
  };

  const faces = (side: 1 | -1, only?: 'depth') =>
    passes.drawing({
      label: `garment ${side > 0 ? 'outside' : 'inside'}`,
      Vertex,
      at: face(side, only ? 1 : SMOOTH),
      pixelOf: side > 0 ? outsideOf : insideOf,
      primitive: { cullMode: only ? 'none' : side > 0 ? 'back' : 'front' },
      ...(only && { only }),
      draw(pass) {
        for (const { shown, casts, group, quads } of hung) {
          if (!shown || (only && !casts)) continue;
          pass.setBindGroup(group);
          pass.draw(only ? 6 : SMOOTH * SMOOTH * 6, quads);
        }
      },
    });

  return {
    add(cloth: Cloth) {
      const added = hang(cloth);
      hung.push(added);
      return added;
    },
    outside: faces(1),
    inside: faces(-1),
    solid: faces(1, 'depth'),
    hems: passes.drawing({
      label: 'hems',
      Vertex,
      at: hem,
      pixelOf: outsideOf,
      draw(pass) {
        for (const { shown, group, edges } of hung) {
          if (!shown) continue;
          pass.setBindGroup(group);
          pass.draw(ROLL * 6, edges);
        }
      },
    }),
  };
}
