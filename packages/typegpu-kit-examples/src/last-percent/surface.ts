// How the near hill looks in the light of the sky: grass, boards, leaves, and the lit window

import { perlin2d } from '@typegpu/noise';
import { opSmoothUnion, sdLine } from '@typegpu/sdf';
import { d, std } from 'typegpu';
import {
  BARK,
  createHill,
  DOOR_HALF,
  DOORWAY,
  GRASS,
  HALF,
  homeward,
  HOUSE_AT,
  JUMPER,
  LEAF,
  PANE,
  ROOF,
  SKIN,
  WALL,
  WINDOW,
} from './hill.ts';
import { EYE, type Inside, LAMP } from './inside.ts';

const LIFT = 0.012;

export function createSurface(inside: Inside) {
  const { atmosphere, world, skyLight } = inside;
  const { things, sceneAt, normalAt, sunShadow } = createHill(inside);

  /** What the big window shows: a warm room, and somebody at the glass who looks for the plug. */
  const windowAt = (pane: d.v2f) => {
    'use gpu';
    const t = world.$.time;
    const peek = world.$.peek;
    let color = d.vec3f(1.0, 0.82, 0.62) * (0.62 - 0.26 * std.length(pane - d.vec2f(0.6, 0.6)));
    // A hanging lamp, and a picture on the back wall
    const shade = std.max(
      std.abs(pane.x - 0.62) - 0.26 + pane.y * 0.16,
      std.abs(pane.y - 0.62) - 0.13,
    );
    color += d.vec3f(1.2, 1.0, 0.7) * std.smoothstep(0.02, -0.02, shade);
    const art = std.max(std.abs(pane.x + 0.62) - 0.2, std.abs(pane.y - 0.3) - 0.24);
    color *= 1 - 0.45 * std.smoothstep(0.02, -0.02, art);
    // Leaning to the right with a hand on the glass, and a mitten that waves for help
    const at = d.vec2f(-0.36 + peek * 0.18, -0.24 + 0.015 * std.sin(t * 2.1) + 0.05 * peek);
    const q = pane - at;
    const lean = q.x - (q.y + 0.5) * 0.2 * peek;
    const torso = std.length(d.vec2f(lean, (q.y + 0.72) * 0.6)) - 0.36;
    const neck = sdLine(d.vec2f(lean, q.y), d.vec2f(0, -0.4), d.vec2f(0, 0.12)) - 0.11;
    const swing = std.sin(t * 11) * 0.12 * world.$.wave;
    const elbow = d.vec2f(0.46, std.mix(-0.52, -0.24, world.$.wave));
    const mitten = d.vec2f(
      std.mix(0.36, 0.62, world.$.wave) + swing,
      std.mix(-0.8, 0.3, world.$.wave),
    );
    const press = d.vec2f(-0.38, 0.02);
    const arms = std.min(
      std.min(sdLine(q, d.vec2f(0.16, -0.24), elbow), sdLine(q, elbow, mitten)),
      std.min(
        sdLine(q, d.vec2f(-0.14, -0.24), d.vec2f(-0.42, -0.42)),
        sdLine(q, d.vec2f(-0.42, -0.42), press),
      ),
    );
    const coat = opSmoothUnion(opSmoothUnion(torso, neck, 0.1), arms - 0.075, 0.05);
    const head = d.vec2f(lean, q.y - 0.2);
    const face = std.length(head) - 0.25;
    const hat = std.min(
      std.max(std.length(head - d.vec2f(0, 0.03)) - 0.28, 0.05 - head.y),
      std.length(head - d.vec2f(0, 0.35)) - 0.09,
    );
    const mittens = std.min(std.length(q - mitten) - 0.135, std.length(q - press) - 0.115);
    const shown = world.$.inside;
    const edge = d.vec2f(0.018, -0.018);
    color = std.mix(
      color,
      d.vec3f(0.042, 0.004, 0.003),
      std.smoothstep(edge.x, edge.y, coat) * shown,
    );
    color = std.mix(
      color,
      d.vec3f(0.04, 0.016, 0.009),
      std.smoothstep(edge.x, edge.y, face) * shown,
    );
    const red = std.min(hat, mittens);
    color = std.mix(
      color,
      d.vec3f(0.085, 0.006, 0.004),
      std.smoothstep(edge.x, edge.y, red) * shown,
    );
    // Drapes tied to the sides
    const drape = std.abs(pane.x) - 0.86 + 0.12 * std.sin((pane.y + 1) * 1.4);
    const pleats = 0.75 + 0.25 * std.sin(pane.x * 44);
    color = std.mix(color, d.vec3f(0.5, 0.2, 0.09) * pleats, std.smoothstep(-0.015, 0.015, drape));
    // A sash with its bar above everybody's head
    return color * std.smoothstep(0.02, 0.04, std.abs(pane.y - 0.78));
  };

  /** The light a point of the hill sends to the eye. */
  const near = (ray: d.v3f, t: number, kind: number, sun: d.v3f, light: d.v3f) => {
    'use gpu';
    const p = EYE + ray * t;
    let normal = normalAt(p);
    let albedo = d.vec3f(0.03);
    let shine = d.f32(0);
    let glow = d.vec3f();
    let through = d.f32(0);
    const lamp = LAMP * world.$.lamp;
    if (kind === GRASS) {
      const blades = perlin2d.sample(p.xz * d.vec2f(16, 5));
      const patches = perlin2d.sample(p.xz * 0.9);
      albedo = std.mix(
        d.vec3f(0.06, 0.115, 0.018),
        d.vec3f(0.17, 0.17, 0.035),
        std.saturate(patches * 0.7 + blades * 0.55 + 0.42),
      );
      const bloom = std.smoothstep(0.62, 0.7, perlin2d.sample(p.xz * 6.3 + 20));
      albedo = std.mix(albedo, d.vec3f(0.75, 0.6, 0.42), bloom);
      // The path to the door
      const path = std.abs(p.x - 3.35 + std.sin(p.z * 0.9) * 0.35) - 0.3 + patches * 0.12;
      const walked = std.smoothstep(0.12, -0.05, path) * std.smoothstep(-7.3, -6.9, p.z);
      albedo = std.mix(albedo, d.vec3f(0.3, 0.21, 0.13), walked);
      normal = std.normalize(normal + d.vec3f(blades * 0.45, 0, patches * 0.3));
      through = 0.35;
      // The window's light on the grass
      const pool = p - d.vec3f(HOUSE_AT.x - 0.75, HOUSE_AT.y + 0.7, HOUSE_AT.z + 1.2);
      const spread = std.max(
        std.dot(std.normalize(pool), std.normalize(d.vec3f(-0.15, -0.45, 1))),
        0,
      );
      glow =
        lamp *
        std.mix(albedo, d.vec3f(0.16, 0.13, 0.09), 0.7) *
        ((std.pow(spread, 3) * 4.5) / (0.5 + std.dot(pool, pool)));
    } else if (kind === WALL) {
      const q = homeward(p);
      const boards = std.smoothstep(0.02, 0.05, std.abs(std.fract(q.y * 4.2) - 0.5));
      albedo = d.vec3f(0.74, 0.68, 0.58) * (0.8 + 0.2 * boards);
      // Stones at the foot, and boards up the corners
      const row = std.floor(q.y * 7);
      const stone = std.abs(std.fract((q.x + q.z) * 2.6 + row * 0.5) - 0.5);
      if (q.y < 0.28)
        albedo = d.vec3f(0.2, 0.18, 0.17) * (0.7 + 0.6 * std.smoothstep(0.03, 0.07, stone));
      else if (std.abs(q.x) > HALF.x - 0.13) albedo = d.vec3f(0.85, 0.82, 0.76);
      if (q.z > HALF.z - 0.03) {
        const pane = (q.xy - WINDOW) / PANE;
        if (std.max(std.abs(pane.x), std.abs(pane.y)) < 1) {
          const drape = std.abs(pane.x) - 0.86 + 0.12 * std.sin((pane.y + 1) * 1.4);
          const bar = std.min(std.abs(pane.y - 0.78) - 0.03, -drape);
          albedo = std.mix(
            d.vec3f(0.02),
            d.vec3f(0.62, 0.52, 0.4) * (0.75 + 0.25 * std.sin(pane.x * 44)),
            std.smoothstep(-0.015, 0.015, drape),
          );
          shine = std.smoothstep(0.015, -0.015, -bar);
          glow = lamp * windowAt(pane);
        }
        const door = std.abs(q.xy - DOORWAY) - DOOR_HALF;
        if (std.max(door.x, door.y) < 0) {
          albedo = d.vec3f(0.09, 0.2, 0.22);
          const small = std.length(q.xy - DOORWAY - d.vec2f(0, 0.32)) - 0.13;
          glow = lamp * (0.8 * std.smoothstep(0.02, -0.02, small));
        }
        const attic = std.length(q.xy - d.vec2f(0, 2.2)) - 0.2;
        if (attic < 0) {
          albedo = d.vec3f(0.02);
          shine = 1;
        }
      }
    } else if (kind === ROOF) {
      const q = homeward(p);
      albedo =
        d.vec3f(0.42, 0.11, 0.06) *
        (0.6 +
          0.25 * std.smoothstep(0.1, 0.3, std.fract(std.abs(q.x) * 4.4)) +
          0.25 * std.smoothstep(0.05, 0.2, std.abs(std.fract(q.z * 3.3) - 0.5)));
    } else if (kind === BARK) {
      albedo = d.vec3f(0.12, 0.075, 0.05);
    } else if (kind === LEAF) {
      const tint = perlin2d.sample(p.xy * 2.7 + p.z) * 0.5 + 0.5;
      const speck = std.sin(p * 31 + std.sin(p.yzx * 17) * 2);
      const leaf = speck.x * speck.y * speck.z;
      albedo = std.mix(
        d.vec3f(0.06, 0.115, 0.018),
        d.vec3f(0.25, 0.21, 0.035),
        std.saturate(tint + leaf * 0.5),
      );
      normal = std.normalize(normal + d.vec3f(leaf, -leaf * 0.5, leaf * 0.6) * 0.9);
      through = 0.8;
    } else if (kind === JUMPER) {
      albedo = d.vec3f(0.85, 0.085, 0.045);
      through = 1;
    } else if (kind === SKIN) {
      albedo = d.vec3f(0.7, 0.42, 0.28);
      through = 0.6;
    }

    // Eyes lose colour in the dark, and blue last
    const dark = std.smoothstep(6, 12, std.log2(world.$.exposure)) * 0.75;
    albedo = std.mix(
      albedo,
      d.vec3f(0.7, 0.95, 1.35) * std.dot(albedo, d.vec3f(0.25, 0.6, 0.15)),
      dark,
    );
    const facing = std.dot(normal, sun);
    const shadow = sunShadow(p + normal * LIFT, sun);
    // Leaves and grass let the light through from behind
    const back = through * std.pow(std.saturate(std.dot(ray, sun)), 4) * 0.6;
    const direct = light * shadow * (std.max(facing, 0) * 0.42 + back);
    const ambient = skyLight(normal) * 1.5;
    const occluded = 0.45 + 0.55 * std.saturate(things(p + normal * 0.35).distance / 0.35);
    // Somebody small has to be seen against the sun
    const seen = std.select(d.f32(1), 2.2, kind === JUMPER || kind === SKIN);
    let color = albedo * (direct + ambient * occluded * seen) + glow;
    const mirrored = std.reflect(ray, normal);
    const edge = std.pow(1 - std.saturate(-std.dot(ray, normal)), 4);
    const rim = std.select(edge * 0.05, 0.42 + edge * 0.5, shine > 0.5);
    color +=
      atmosphere.skyRadiance(
        std.normalize(d.vec3f(mirrored.x, std.abs(mirrored.y) + 0.05, mirrored.z)),
      ) * rim;
    return color;
  };

  return { sceneAt, near };
}
