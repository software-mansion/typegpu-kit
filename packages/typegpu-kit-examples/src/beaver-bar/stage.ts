// The installer: a dialog standing on a coloured wall, and the moulded tray that holds the bar

import { cameras, passes, shading } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { outlineAt, roomIn } from './land.ts';
import { DAM, DEPTH, FRONT } from './relief.ts';

/** Where the dialog stands, its middle, half its size and its corner radius. */
export const WALL = -DEPTH / 2 - 0.34;
/** How far the dialog leans back, in radians, about its line at y = 0. */
const LEAN = 0.27;
/** A place on the dialog: across, up it, and off its face. */
export const onWall = (x: number, up: number, off: number) => {
  'use gpu';
  return d.vec3f(
    x,
    up * Math.cos(LEAN) + off * Math.sin(LEAN),
    WALL - up * Math.sin(LEAN) + off * Math.cos(LEAN),
  );
};
export const DIALOG = { x: 0, y: 1.2, half: d.vec2f(5.95, 3.0), corner: 0.42, bar: 0.5 } as const;

const ROOM = d.vec3f(0.93, 0.33, 0.13);
const PAPER = d.vec3f(0.86, 0.8, 0.68);
const STRIP = d.vec3f(0.73, 0.65, 0.52);
const INK = d.vec3f(0.035, 0.045, 0.09);

const WallCorner = d.struct({ position: d.vec4f, world: d.vec3f, at: d.vec2f });
const TrayCorner = d.struct({ position: d.vec4f, world: d.vec3f, normal: d.vec3f });

/** Steps round the tray, and its moulding from the inside over the lip to the bottom. */
const ROUND = 220;
const PROFILE = tgpu.const(d.arrayOf(d.vec4f, 11), [
  // Out from the bar, height, and the way the surface faces there
  d.vec4f(0.005, -0.1, -1, 0),
  d.vec4f(0.005, 0.1, -1, 0),
  d.vec4f(0.025, 0.145, -0.7, 0.7),
  d.vec4f(0.07, 0.165, 0, 1),
  d.vec4f(0.15, 0.165, 0, 1),
  d.vec4f(0.215, 0.135, 0.7, 0.7),
  d.vec4f(0.245, 0.07, 1, 0),
  d.vec4f(0.245, -0.18, 1, 0),
  d.vec4f(0.215, -0.26, 0.7, -0.7),
  d.vec4f(0.14, -0.3, 0, -1),
  d.vec4f(-0.6, -0.3, 0, -1),
]);

const lightAt = (world: d.v3f, normal: d.v3f) => {
  'use gpu';
  const env = shading.settings();
  const point = shading.pointAt(world, normal);
  const direct = std.saturate(std.dot(normal, shading.towardsSun())) * shading.sunShare(point);
  return (
    env.sunColor * (env.sunIntensity * direct * 0.318) +
    std.mix(env.skyBottom, env.skyTop, normal.y * 0.5 + 0.5) * env.skyIntensity
  );
};

/** Where the tray's gauge starts along x, how far it is filled, and how much taller the dialog is. */
const Panel = d.struct({ start: d.f32, share: d.f32, taller: d.f32 });

export function createStage(root: TgpuRoot) {
  const panel = root.createUniform(Panel);

  const wall = passes.drawing({
    label: 'dialog',
    Vertex: WallCorner,
    at: (vertexIndex: number, _instanceIndex: number) => {
      'use gpu';
      const x = [-1, 1, -1, -1, 1, 1][vertexIndex] as number;
      const y = [-1, -1, 1, 1, -1, 1][vertexIndex] as number;
      const at = d.vec2f(d.f32(x) * 60, d.f32(y) * 40);
      const world = onWall(at.x, at.y, d.f32(0));
      return WallCorner({ position: cameras.toClip(world), world, at });
    },
    pixelOf: (corner) => {
      'use gpu';
      if (passes.depthOnly.$) {
        return d.vec4f();
      }
      const world = corner.world;
      const half = DIALOG.half + d.vec2f(0, panel.$.taller / 2);
      const at = corner.at - d.vec2f(DIALOG.x, DIALOG.y + panel.$.taller / 2);
      const edge = sdRoundedBox2d(at, half, DIALOG.corner);
      const soft = std.fwidth(edge) * 0.75;
      const inside = std.smoothstep(soft, -soft, edge);
      const facing = d.vec3f(0, Math.sin(LEAN), Math.cos(LEAN));
      const env = shading.settings();
      // A big window fills in the shadows on the wall
      const light = lightAt(world, facing) * 0.78 + env.sunColor * (env.sunIntensity * 0.056);

      // The dialog floats off the wall: a soft shadow down and to the right
      const drop = sdRoundedBox2d(at - d.vec2f(0.24, -0.34), half, DIALOG.corner);
      const shade = std.smoothstep(-0.35, 0.6, drop);
      let color = ROOM * std.mix(0.55, 1, shade);

      const top = half.y - DIALOG.bar - at.y;
      const strip = std.smoothstep(soft, -soft, top);
      let paper = std.mix(PAPER, STRIP, strip);
      paper = std.mix(paper, INK * 3, std.smoothstep(soft * 1.5, 0, std.abs(top)) * 0.35);
      // Its rounded edge catches the light above and loses it below
      const rim = std.smoothstep(-0.06, -0.01, edge);
      paper = paper * (1 + rim * std.clamp(at.y / half.y, -1, 1) * 0.28);

      // Close, shrink and grow
      for (const k of tgpu.unroll([0, 1, 2])) {
        const middle = d.vec2f(half.x - 0.36 - k * 0.38, half.y - DIALOG.bar / 2);
        const from = std.length(at - middle);
        const tint = [
          d.vec3f(0.85, 0.12, 0.07),
          d.vec3f(0.95, 0.55, 0.05),
          d.vec3f(0.12, 0.5, 0.28),
        ][k];
        paper = std.mix(
          paper,
          tint * (1.1 - (at.y - middle.y) * -2),
          std.smoothstep(0.115 + soft, 0.115 - soft, from),
        );
      }
      color = std.mix(color, paper, inside);
      return d.vec4f(color * light, 1);
    },
    draw(pass) {
      pass.draw(6);
    },
  });

  const tray = passes.drawing({
    label: 'tray',
    Vertex: TrayCorner,
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const right = [0, 1, 0, 0, 1, 1][vertexIndex % 6] as number;
      const up = [0, 0, 1, 1, 0, 1][vertexIndex % 6] as number;
      const p = PROFILE.$[std.intdiv(vertexIndex, 6) + d.u32(up)];
      const at = outlineAt((d.f32(instanceIndex) + d.f32(right)) / ROUND, p.x);
      // A lip in the rim lets the river out
      const spout = std.smoothstep(0.36, 0.27, std.abs(at.x - DAM.x)) * std.step(1, at.y);
      const world = d.vec3f(at.x, p.y - spout * std.max(p.y - 0.06, 0), at.y);
      return TrayCorner({
        position: cameras.toClip(world),
        world,
        normal: d.vec3f(at.z * p.z, p.w, at.w * p.z),
      });
    },
    pixelOf: (corner) => {
      'use gpu';
      if (passes.depthOnly.$) {
        return d.vec4f();
      }
      const normal = std.normalize(corner.normal);
      const view = cameras.towards(cameras.current.$, corner.world);
      const facing = std.saturate(std.dot(normal, view));
      const fresnel = 0.045 + 0.7 * std.pow(1 - facing, 5);
      const mirror = roomIn(std.reflect(view * -1, normal)) * fresnel;
      const half = std.normalize(view + shading.towardsSun());
      const glint = std.pow(std.saturate(std.dot(normal, half)), 220) * 1.6;
      const light = lightAt(corner.world, normal);
      let color = d.vec3f(0.88, 0.85, 0.78) * light + mirror + glint;

      // The gauge let into its front, filled as far as the river runs
      const at = corner.world.xy - d.vec2f((panel.$.start + FRONT.to) / 2, -0.03);
      const long = (FRONT.to - panel.$.start) / 2;
      // Until it is done, the gap that is left can be seen
      const full = long * 2;
      const short = std.select(d.f32(0), 0.14, panel.$.share < 1);
      const filled = panel.$.start + std.min(full * panel.$.share, full - short);
      const groove = std.length(d.vec2f(std.max(std.abs(at.x) - long, 0), at.y)) - 0.052;
      const soft = std.fwidth(groove) * 0.7;
      const front = std.smoothstep(0.6, 0.9, normal.z);
      const hollow = d.vec3f(0.36, 0.33, 0.28) * light * std.smoothstep(0.075, -0.05, at.y);
      const head = std.length(d.vec2f(std.max(corner.world.x - filled, 0), at.y)) - 0.052;
      const shine = std.smoothstep(0.02, 0, std.abs(at.y - 0.022));
      const fill = d.vec3f(0.0, 0.2, 0.95) * (0.55 + light * 0.6) + shine * 0.45;
      const inside = std.mix(hollow, fill, std.smoothstep(soft, -soft, head));
      color = std.mix(color, inside, std.smoothstep(soft, -soft, groove) * front);
      // A mark at every quarter
      const quarter = std.abs(std.fract((at.x + long) / (long / 2) + 0.5) - 0.5) * (long / 2);
      const mark =
        std.smoothstep(0.013, 0.006, quarter) * std.smoothstep(0.035, 0.03, std.abs(at.y + 0.1));
      const within = std.step(std.abs(at.x), long + 0.1);
      color = color * (1 - mark * within * front * 0.6);
      return d.vec4f(color, 1);
    },
    draw(pass) {
      pass.draw(60, ROUND);
    },
  });

  return { wall, tray, panel };
}
