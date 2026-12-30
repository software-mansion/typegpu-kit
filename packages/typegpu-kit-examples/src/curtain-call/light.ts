import { cameras, targets } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { mat4 } from 'wgpu-matrix';

/** The house's lamp: the way to it, and its linear colour. */
export const TO_LAMP = std.normalize(d.vec3f(-0.5, 0.62, 0.72));
const LAMP = d.vec3f(1, 0.95, 0.87);
/** The footlights' and the stage's linear colours. */
const FOOT = d.vec3f(1, 0.62, 0.26);
const STAGE = d.vec3f(1, 0.8, 0.52);
/** Corner radius of the window. */
export const WINDOW_CORNER = 0.045;
/** Texels along each side of the shadow map, and the world units it covers. */
const MAP = { texels: 1536, reach: 2.3 };
/** Radians the taps of a small soft edge are turned by, off the map's own grid. */
export const TURN = 0.34;
/** World units a point is lifted along its normal before it is looked up in the shadow map. */
const LIFT = 0.012;

/** Light and dye, written once a frame. */
export const Mood = d.struct({
  /** From the lamp's view to the shadow map. */
  shadow: d.mat4x4f,
  dye: d.vec3f,
  /** How far the house lights are up, and the footlights and the stage's. */
  house: d.f32,
  window: d.vec2f,
  foot: d.f32,
  stage: d.f32,
  sheen: d.f32,
  time: d.f32,
  /** How far the velvet shows its solver's batches instead of its dye. */
  nerds: d.f32,
  /** 0 while nothing can be seen of the stage, which then is not marched. */
  awake: d.f32,
  /** Middle and half width of the part of the window where the stage can be seen. */
  gap: d.vec2f,
  /** Height of the stage above its place in the wide window, and how near the view is to it. */
  lift: d.f32,
  near: d.f32,
});

/** Distance from `p` to a rounded box of half size `half`, negative inside. */
export const box = (p: d.v2f, half: d.v2f, corner: number) => {
  'use gpu';
  const q = std.abs(p) - half + corner;
  return std.length(std.max(q, d.vec2f())) + std.min(std.max(q.x, q.y), 0) - corner;
};

/** The house's lamp with its shadows, the footlights along the sill, and the glow of the stage. */
export function createLight(root: TgpuRoot) {
  const mood = root.createUniform(Mood);
  const maps = targets.create(
    root,
    { width: MAP.texels, height: MAP.texels },
    { depth: { format: 'depth32float', sampled: true } },
  );
  const view = cameras.custom(root);
  const far = 6;
  const eye = [TO_LAMP.x * 3, TO_LAMP.y * 3, TO_LAMP.z * 3];
  const lookAt = mat4.lookAt(eye, [0, 0, 0], [0, 1, 0]);
  const reach = MAP.reach;
  const ortho = mat4.ortho(-reach, reach, -reach * 0.8, reach * 0.8, 0.1, far);
  view.write(lookAt, ortho);
  mood.patch({ shadow: mat4.multiply(ortho, lookAt, d.mat4x4f()) });
  const compare = root.createComparisonSampler({
    compare: 'less',
    magFilter: 'linear',
    minFilter: 'linear',
  });

  /** Share of the lamp's light that reaches a point past the velvet, softened over nine taps turned by `turn` radians. */
  const pastVelvet = (point: d.v3f, normal: d.v3f, soft: number, turn: number) => {
    'use gpu';
    const at = mood.$.shadow * d.vec4f(point + normal * LIFT, 1);
    const uv = d.vec2f(at.x * 0.5 + 0.5, 0.5 - at.y * 0.5);
    const cos = std.cos(turn) * (soft / MAP.texels);
    const sin = std.sin(turn) * (soft / MAP.texels);
    let lit = d.f32(0);
    for (let y = -1; y <= 1; y++) {
      for (let x = -1; x <= 1; x++) {
        const tap = uv + d.vec2f(d.f32(x) * cos + d.f32(y) * sin, d.f32(y) * cos - d.f32(x) * sin);
        lit += std.textureSampleCompareLevel(maps.depth.$, compare.$, tap, at.z);
      }
    }
    return lit / 9;
  };

  /** Share of the lamp's light that comes through the window to a point behind it. */
  const throughWindow = (point: d.v3f) => {
    'use gpu';
    const depth = std.max(-point.z, 0);
    const at = point.xy + (TO_LAMP.xy / TO_LAMP.z) * depth;
    const soft = 0.012 + depth * 0.22;
    const inside = 1 - std.smoothstep(-soft, soft, box(at, mood.$.window, WINDOW_CORNER));
    return std.max(inside, std.smoothstep(-0.01, 0.02, point.z));
  };

  /** The lamp's colour, dimmed and warmed as the house lights go down. */
  const lamp = () => {
    'use gpu';
    return std.mix(d.vec3f(0.34, 0.24, 0.3), LAMP * 1.25, mood.$.house);
  };

  return {
    mood,
    map: maps.depth,
    view,
    pastVelvet,
    throughWindow,
    lamp,
    footColor: FOOT,
    stageColor: STAGE,
  };
}

export type Light = ReturnType<typeof createLight>;
