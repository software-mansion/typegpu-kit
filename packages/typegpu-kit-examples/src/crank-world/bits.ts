import { cameras, instances, meshPool, shading, type Inject } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, tgpu } from 'typegpu';
import { dotted, mapFlat, mapRound, mapTurned, Mapped } from './dots.ts';

/** How the dots lie on a part: by direction, by face, round its axis, or not at all. */
export const WRAP = { round: 0, flat: 1, turned: 2, plain: 3 } as const;

/** The radius of the screen, which is centred on the origin and faces +y. */
export const SCREEN = 1;
/** How far under the glass a thing must be to count as inside, clear of the bezel's own wall. */
const UNDER = -0.14;

export const Look = d.struct({
  /** The two colours, as light before the tone curve. */
  paper: d.vec3f,
  ink: d.vec3f,
  /** Pixels between dots. */
  spacing: d.f32,
  /** The width of an outline in world units. */
  outline: d.f32,
  /** 1 swaps the two colours. */
  negative: d.f32,
  /** How strongly the dots shade, from 0 for flat paper and ink. */
  depth: d.f32,
});

export const look = tgpu.accessor(Look);

/**
 * Whether the ray from the eye to a point under the glass came through the screen. What is inside
 * shows only there, and what is outside never does, so the world has room the case lacks.
 */
export const throughScreen = (point: d.v3f) => {
  'use gpu';
  const eye = cameras.current.$.position;
  const at = std.mix(eye, point, eye.y / std.max(eye.y - point.y, 1e-4));
  return std.length(at.xz) < SCREEN;
};

export const isUnder = (point: d.v3f) => {
  'use gpu';
  return point.y < UNDER;
};

/** A part of the 1-bit world: paper or ink, shaded by dots of the other. */
export const Bit = instances.define('Bit', {
  host: {
    /** The part's own size, by which its dots stay even on a stretched mesh. */
    grain: d.vec3f,
    wrap: d.f32,
    /** Paper at 1, ink at 0, or the mesh's own paint below 0. */
    tone: d.f32,
    /**
     * 0 outside. 1 in the screen: it shows only there while under the glass, and takes no shadow
     * from outside. 2 while all of it must stay in the screen, even what stands over the glass.
     */
    inside: d.f32,
    /** A point that draws the part's near end towards it, and by how much. */
    pull: d.vec4f,
  },

  deform: (vertex, part) => {
    'use gpu';
    const moved = meshes.Vertex(vertex);
    const size = std.max(part.scale, d.vec3f(1e-4));
    if (vertex.uv.y > 0.5) {
      moved.position += (std.normalize(vertex.normal / size) * look.$.outline) / size;
    }
    if (part.pull.w > 0.001) {
      const world = instances.rotate(part.rotation, moved.position * size) + part.position;
      const way = part.pull.xyz - world;
      const near = std.exp(-std.dot(way, way) * 0.12);
      const drawn = way * std.saturate(part.pull.w * (0.35 + near));
      const back = part.rotation * d.vec4f(-1, -1, -1, 1);
      moved.position += instances.rotate(back, drawn) / size;
    }
    return moved;
  },

  // The dots hold on to where a vertex rests, however the part turns, grows or is drawn out
  carry: (vertexIndex, part) => {
    'use gpu';
    return d.vec4f(meshPool.vertexAt(vertexIndex).position * part.grain, 0);
  },

  material: (pixel) => {
    'use gpu';
    const part = pixel.instance;
    const point = pixel.point;
    const at = pixel.carried.xyz;
    const dx = std.dpdx(at);
    const dy = std.dpdy(at);
    const paint = std.select(point.uv.x, part.tone, part.tone >= 0) - 0.5;
    const edge = std.max(std.fwidth(paint), 1e-4);
    const flat = std.cross(dx, dy);

    if (part.inside > 0.5) {
      if (isUnder(point.position) || part.inside > 1.5) {
        if (!throughScreen(point.position)) std.discard();
      }
    } else if (isUnder(point.position) && std.length(part.position.xz) > SCREEN * 1.4) {
      // One on the far side of the case. Those nearer are on their way through the screen
      if (throughScreen(point.position)) std.discard();
    }

    const paper = std.saturate(paint / edge + 0.5);
    let shown = paper;
    if (part.wrap < 2.5 && point.uv.y <= 0.5) {
      let place = Mapped();
      if (part.wrap < 0.5) {
        place = mapRound(at, dx, dy);
      } else if (part.wrap < 1.5) {
        place = mapFlat(at, dx, dy, flat);
      } else {
        place = mapTurned(at, dx, dy);
      }

      const facing = std.dot(point.normal, shading.towardsSun());
      let open = d.f32(1);
      if (part.inside < 0.5) {
        open = shading.sunShare(point);
      }
      const lit = std.saturate(facing * 0.62 + 0.38) * (0.3 + 0.7 * open);
      // Ink dots darken paper, paper dots light ink
      const inked = (1 - std.smoothstep(0.08, 0.8, lit)) * 0.52;
      const papered = std.pow(lit, 2.6) * 0.46;
      const share = std.mix(papered, inked, paper) * look.$.depth;
      const dots = dotted(place, share, look.$.spacing);
      shown = std.mix(dots, 1 - dots, paper);
    }
    shown = std.select(shown, d.f32(0), point.uv.y > 0.5);
    shown = std.mix(shown, 1 - shown, look.$.negative);
    return shading.Material({
      color: d.vec3f(),
      roughness: 1,
      emission: std.mix(look.$.ink, look.$.paper, shown),
      metallic: 0,
      occlusion: 1,
    });
  },
});

/** Shows a part's two colours as they are, without light of the scene's. */
const unlit = (material: shading.Material) => {
  'use gpu';
  return d.vec3f(material.emission);
};

export const flatly: Inject = (cfg) => cfg.with(instances.shade, unlit);
