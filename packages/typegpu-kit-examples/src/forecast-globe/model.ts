import { cameras, passes, targets } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { paperOf, type Dither } from './dither.ts';
import { PART, PARTS } from './parts.ts';
import { ModelVertex } from './shapes.ts';

/** What the shaders read of the weather and the globe, written once a frame. */
export const Stage = d.struct({
  /** Towards the sun. */
  sun: d.vec3f,
  time: d.f32,
  /** The globe's middle and its axis in the world. */
  centre: d.vec3f,
  level: d.f32,
  up: d.vec3f,
  /** The globe's own x axis. */
  right: d.vec3f,
  fog: d.f32,
  /** Towards the eye. */
  near: d.vec3f,
  /** Slope of the liquid's surface along the globe's x and z. */
  slope: d.vec2f,
  /** Where the dog is over it. */
  wake: d.vec2f,
  direct: d.f32,
  ambient: d.f32,
  zenith: d.f32,
  horizon: d.f32,
  ground: d.f32,
  snow: d.f32,
  lamps: d.f32,
  sunUp: d.f32,
  /** Pixels between dots, and radians a pixel spans. */
  spacing: d.f32,
  pixel: d.f32,
  whirl: d.f32,
  swimming: d.f32,
  /** 1 while lightning swaps ink and paper. */
  flash: d.f32,
  /** The way the dog heads, along the globe's x and z. */
  heading: d.vec2f,
  /** Where the globe hit the table, and how far the new inks have run from there. */
  wave: d.vec4f,
  /** Where the glass was last knocked, on its surface, and the seconds since. */
  knock: d.vec4f,
});
export type StageValues = d.InferInput<typeof Stage>;

/** Pixels a pass draws for each pixel of the final picture. */
export const density = tgpu.accessor(d.f32, 1);

const SHADOW = 1536;
/** World units over which the new inks take the old ones' dots. */
const FRONT = 0.9;
/** Half the width of what the sun's view covers. */
export const SUN_REACH = 2.5;

export const ModelPoint = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  uv: d.vec2f,
  /** Tone, snow and glow. */
  material: d.vec3f,
  part: d.u32,
});

/** What a pass leaves: how much paper shows, and whether it lies in front of the glass. */
export const Ink = d.struct({ color: d.vec4f });

/** The town, its cast, the plinth and the table: one buffer of triangles moved part by part. */
export function createModel(root: TgpuRoot, bytes: ArrayBuffer, count: number, dither: Dither) {
  const vertices = root.createBuffer(d.arrayOf(ModelVertex, count)).$usage('storage');
  vertices.write(bytes);
  const model = vertices.as('readonly');
  const parts = root.createUniform(d.arrayOf(d.mat4x4f, PARTS));
  const stage = root.createUniform(Stage);

  const shade = targets.create(
    root,
    { width: SHADOW, height: SHADOW },
    { map: { format: 'depth32float', sampled: true } },
  );
  const sunView = cameras.custom(root);
  const compare = root.createComparisonSampler({
    compare: 'less-equal',
    magFilter: 'linear',
    minFilter: 'linear',
  });

  const at = (vertexIndex: number) => {
    'use gpu';
    const vertex = ModelVertex(model.$[vertexIndex]);
    const matrix = parts.$[vertex.part];
    const world = matrix * d.vec4f(vertex.position, 1);
    // A squashed part's normals lean the other way
    const x = matrix.columns[0].xyz;
    const y = matrix.columns[1].xyz;
    const z = matrix.columns[2].xyz;
    const scale = std.max(d.vec3f(std.dot(x, x), std.dot(y, y), std.dot(z, z)), d.vec3f(1e-6));
    return ModelPoint({
      position: cameras.toClip(world.xyz),
      world: world.xyz,
      normal: (matrix * d.vec4f(vertex.normal / scale, 0)).xyz,
      uv: vertex.uv,
      material: d.vec3f(vertex.tone, vertex.snow, vertex.glow),
      part: vertex.part,
    });
  };

  /** The share of the sun that reaches `world`, from its shadow map. */
  const sunlit = (world: d.v3f, normal: d.v3f, soft: number) => {
    'use gpu';
    const clip = sunView.uniform.$.viewProjection * d.vec4f(world + normal * 0.012, 1);
    const uv = clip.xy * d.vec2f(0.5, -0.5) + 0.5;
    let lit = d.f32(0);
    for (const x of tgpu.unroll([-0.7, 0.7])) {
      for (const y of tgpu.unroll([-0.7, 0.7])) {
        const tap = uv + d.vec2f(x, y) * (soft / SHADOW);
        lit += std.textureSampleCompareLevel(shade.map.$, compare.$, tap, clip.z - 0.0015);
      }
    }
    const inside = std.max(std.abs(clip.x), std.abs(clip.y)) < 0.99 && clip.z < 1;
    return std.select(d.f32(1), lit * 0.25, inside);
  };

  /** The glass's shadow on the table: a soft ring round the light it gathers. */
  const throughGlass = (world: d.v3f) => {
    'use gpu';
    const away = world - stage.$.centre;
    const off = std.length(away - stage.$.sun * std.dot(away, stage.$.sun));
    const inside = 1 - std.smoothstep(0.94, 1.06, off);
    const gathered = std.smoothstep(0.42, 0.05, off);
    return 1 - inside * (0.62 - 0.62 * gathered);
  };

  /** How far the new inks have taken `world`, from 0 to 1. */
  const takenAt = (world: d.v3f) => {
    'use gpu';
    const wave = stage.$.wave;
    return std.saturate((wave.w - std.length(world - wave.xyz)) / FRONT);
  };

  /** Dots of `brightness` at `uv`, as this pass draws them, and the share of new inks in them. */
  const inkOf = (uv: d.v2f, brightness: number, dark: boolean, world: d.v3f) => {
    'use gpu';
    const spacing = stage.$.spacing;
    const dx = std.dpdx(uv) * density.$;
    const dy = std.dpdy(uv) * density.$;
    const dots = dither.dotsAt(uv, dx, dy, spacing);
    return d.vec2f(
      paperOf(dots, brightness, spacing, dark),
      paperOf(dots, takenAt(world), spacing, true),
    );
  };

  /** 1 where `world` lies between the eye and the glass. */
  const inFront = (world: d.v3f) => {
    'use gpu';
    const eye = cameras.current.$.position;
    const along = world - eye;
    const reach = std.length(along);
    const direction = along / reach;
    const middle = std.dot(stage.$.centre - eye, direction);
    const miss = std.length(eye + direction * middle - stage.$.centre);
    const entry = middle - std.sqrt(std.max(1 - miss * miss, 0));
    return std.select(d.f32(0), d.f32(1), reach < entry);
  };

  const pixelOf = (point: d.Infer<typeof ModelPoint>) => {
    'use gpu';
    const s = Stage(stage.$);
    const tone = point.material.x;
    const glow = point.material.z;
    const away = point.world - s.centre;
    const height = std.dot(away, s.up);
    const normal = std.normalize(point.normal);
    /** Its place on the globe's x and z. */
    const placed = d.vec2f(std.dot(away, s.right), std.dot(away, std.cross(s.right, s.up)));

    let bright = d.f32(tone);
    if (point.part === PART.sky) {
      bright = std.mix(s.horizon, s.zenith, std.smoothstep(-0.35, 0.75, height));
      // The paper sun lights the sky round it in rings
      const sun = std.length(away - d.vec3f(0.5, 0.52, -0.6));
      bright += s.sunUp * 0.5 * std.exp(-sun * sun * 2.2);
    } else if (point.part === PART.table) {
      // A pool of light, with dots gathering away from it
      const far = std.length(point.world - d.vec3f(0, -0.4, 0));
      const pool = 1 - 0.13 * std.smoothstep(2.1, 5.2, far);
      bright = pool * std.mix(0.16, 1, sunlit(point.world, normal, 5) * throughGlass(point.world));
    } else if (point.part === PART.bones || point.part === PART.boneHead) {
      // Paper with a line of ink round it, in the flash and after
      bright = std.mix(1 - tone, tone, s.flash);
    } else if (glow < -0.5) {
      bright = std.max(tone, s.lamps);
    } else if (glow < 0.5) {
      const base = std.select(tone, s.ground, tone < 0);
      const facing = std.dot(normal, s.up);
      const cover = point.material.y * s.snow * std.smoothstep(0.3, 0.55, facing);
      const surface = std.mix(base, 1, cover);
      const direct = std.max(std.dot(normal, s.sun), 0) * sunlit(point.world, normal, 1);
      const light = s.ambient * (0.8 + 0.35 * normal.y) + s.direct * direct;
      // A tone over 1 glows a little
      const seen = surface * light * 1.16 + std.max(tone - 1, 0) * 0.5;
      // Pushed towards its two inks, so shapes part at a distance
      bright = std.mix(seen, std.smoothstep(0.06, 0.88, seen), 0.85);
    }
    // Water and fog hide what is in them, but the dog and its legs, which are at work
    if (point.part >= PART.town) {
      const dog = (point.part >= PART.dogBody && point.part < PART.bones) || point.part > PART.bolt;
      const toEye = std.dot(away, s.near);
      const depth = std.smoothstep(0.7, -0.5, toEye);
      const under = std.smoothstep(0.012, -0.012, height - s.level - std.dot(placed, s.slope));
      const murk = std.select(under * (0.62 + 0.33 * depth), d.f32(0), dog);
      bright = std.mix(bright, 0.2 - 0.1 * depth, murk * (1 - s.fog));

      const deep = 0.35 + 0.65 * std.smoothstep(0.62, 0.1, toEye);
      const veil = std.smoothstep(s.level + 0.24, s.level - 0.06, height) * deep;
      const sunk = std.smoothstep(s.level + 0.02, s.level - 0.08, height);
      const lost = std.select(veil, d.f32(0), dog || point.part === PART.sky);
      bright = std.mix(bright, 1, s.fog * std.max(lost, sunk));
    }
    const dark = point.part === PART.sky || (tone >= 0 && tone < 0.45);
    const ink = inkOf(point.uv, bright, dark, point.world);
    return d.vec4f(ink.x, inFront(point.world), ink.y, 1);
  };

  /** Draws runs of vertices, each its first and its end, asked for anew in each pass. */
  const drawing = (runs: () => readonly (readonly [number, number])[]) =>
    passes.drawing({
      label: 'model',
      Vertex: ModelPoint,
      at,
      pixelOf,
      draw: (pass) => {
        for (const [first, end] of runs()) if (end > first) pass.draw(end - first, 1, first);
      },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      interpolate: { part: 'flat', material: 'flat' },
    });

  const casting = passes.create(root, {
    camera: sunView,
    depth: shade.map,
    bias: { constant: 2, slope: 2 },
    label: 'sun shadow',
  });

  return { stage, parts, drawing, casting, sunView, shade, inkOf, takenAt, sunlit };
}

export type Model = ReturnType<typeof createModel>;
