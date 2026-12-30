import { cameras, passes, pipelines, text, type Font } from '@typegpu/kit';
import { opSmoothUnion, sdCapsule, sdRoundedBox2d, sdTorus } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { Card, corner } from './card.ts';
import type { Skin } from './skin.ts';
import { AWAY, cover, DEPTH, hex, landAt, LAYER, NIGHT, type StageView, WIDTH } from './stage.ts';

/** Half the size of the picture, in world units, and how big the swimmer is in it. */
const HALF = 1;
const STEPS = 26;
const RING = hex('#ff5fa2');
const SKIN = hex('#f2b98a');
const CAP = hex('#ffd23f');

const Body = d.struct({
  /** Place on the grid in world units, and height. */
  at: d.vec2f,
  height: d.f32,
  /** Speed along the grid, and up. */
  speed: d.vec2f,
  rise: d.f32,
  /** 1 while in the picture. */
  here: d.f32,
  turn: d.f32,
  /** How far they have tipped over, going down the fall. */
  tip: d.f32,
});
const Orders = d.struct({
  /** Where to fall in: grid x and distance, whether at all, and whether now. */
  drop: d.vec4f,
  dt: d.f32,
  /** Grid x they keep to, and where they leave. */
  home: d.f32,
  exit: d.f32,
});

const Pixel = d.struct({ color: d.vec4f, depth: d.f32 });

/** Someone in a rubber ring, buying the dip. The water carries them where it goes. */
export function createSwimmer(root: TgpuRoot, stage: StageView, skin: Skin, font: Font) {
  const { uniform } = stage;
  const buffer = root.createBuffer(Body).$usage('storage');
  const body = buffer.as('mutable');
  const seen = buffer.as('readonly');
  const orders = root.createUniform(Orders);
  let drop: readonly [number, number] | undefined;

  const float = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const dt = orders.$.dt;
    if (orders.$.drop.w > 0) {
      body.$.at = orders.$.drop.xy;
      body.$.height = d.f32(5);
      body.$.speed = d.vec2f();
      body.$.rise = 0;
      body.$.here = orders.$.drop.z;
      body.$.tip = 0;
    }
    const uv = d.vec2f(body.$.at.x / WIDTH + 0.5, std.saturate(body.$.at.y / DEPTH));
    const field = skin.fieldAt(uv);
    const slope = skin.slopeAt(uv);
    const level = field.x + field.y;
    const afloat = std.saturate(field.y * 9);
    if (body.$.at.y > 0) {
      const push = (d.vec2f(field.z, field.w) - body.$.speed) * std.min(dt * 5 * afloat, 1);
      body.$.speed += push - slope.xy * (2.4 * dt * afloat);
      body.$.speed *= std.exp(-dt * (0.4 + (1 - afloat) * 5));
      // Keeps off the glass, unless the water goes over it
      if (body.$.at.y < 0.7 && uniform.$.broken < 0.5) {
        body.$.speed.y += dt * 6;
        body.$.at.y = std.max(body.$.at.y, 0.55);
      }
      // Keeps before the whale
      const whale = uniform.$.whale.y > AWAY && uniform.$.broken < 0.5;
      if (whale && body.$.at.y > 0.6) {
        body.$.speed.y -= dt * 7;
      }
      // Once the dam is gone there is one way out
      body.$.speed.y -= dt * 15 * uniform.$.broken;
      // They stay where the picture is, and leave by the left fall
      const home = orders.$.home + (orders.$.exit - orders.$.home) * uniform.$.broken;
      const pull = std.mix(1.2 + uniform.$.scared * 4, 9, uniform.$.broken);
      body.$.speed.x -= (body.$.at.x - home) * dt * pull;
      const under = level + 0.02 - body.$.height;
      body.$.rise += (std.select(d.f32(-8), under * 110, under > 0) - body.$.rise * 7) * dt;
    } else {
      body.$.rise -= dt * 4;
      body.$.tip += dt * 3.4;
    }
    body.$.at += body.$.speed * dt;
    body.$.height += body.$.rise * dt;
    body.$.turn += (body.$.speed.x * 0.8 + 0.25) * dt;
    if (body.$.height < -4) {
      body.$.here = 0;
    }
  });
  const floating = root.createComputePipeline({ compute: float });

  const place = () => {
    'use gpu';
    const spot = landAt(d.vec2f(seen.$.at.x / WIDTH + 0.5, seen.$.at.y / DEPTH));
    return d.vec3f(spot.x, seen.$.height, spot.y);
  };

  /** The water where they are. */
  const waterHere = () => {
    'use gpu';
    return skin.fieldAt(d.vec2f(seen.$.at.x / WIDTH + 0.5, seen.$.at.y / DEPTH));
  };
  const levelHere = () => {
    'use gpu';
    const field = waterHere();
    return field.x + field.y;
  };

  /** Head over heels, as they go down. */
  const tipped = (p: d.v3f) => {
    'use gpu';
    const c = std.cos(seen.$.tip);
    const s = std.sin(seen.$.tip);
    const up = p.y - 0.3;
    return d.vec3f(p.x * c - up * s, p.x * s + up * c + 0.3, p.z);
  };

  const near = (from: d.v3f) => {
    'use gpu';
    const p = tipped(from);
    const ring = sdTorus(p, 0.62, 0.23);
    const chest = sdCapsule(p, d.vec3f(0, -0.1, 0), d.vec3f(0, 0.42, 0), 0.26);
    const head = std.length(p - d.vec3f(0, 0.95, 0.02)) - 0.31;
    // One arm waves; scared, both do
    const scared = uniform.$.scared;
    const wave = std.sin(uniform.$.time * 7) * 0.18 * (1 - scared);
    const flail = std.sin(uniform.$.time * 21) * 0.24 * scared;
    const arm = sdCapsule(
      p,
      d.vec3f(0.25, 0.42, 0),
      d.vec3f(0.68 + wave + flail, 1.05, 0.05),
      0.09,
    );
    const rest = d.vec3f(-0.62, 0.24, 0.3);
    const thrown = d.vec3f(-0.68 + flail, 1.05, 0.05);
    const other = sdCapsule(p, d.vec3f(-0.25, 0.4, 0), std.mix(rest, thrown, scared), 0.09);
    const skinned = opSmoothUnion(std.min(chest, head), std.min(arm, other), 0.08);
    return d.vec2f(std.min(ring, skinned), std.select(d.f32(1), d.f32(0), ring < skinned));
  };

  /** The shade under the ring on the water, and the rings they paddle into it. */
  const wake = passes.drawing({
    label: 'wake',
    Vertex: Card,
    blend: pipelines.blend.over,
    draw: (pass) => pass.draw(6),
    at: (vertex) => {
      'use gpu';
      const local = corner(vertex) * 1.5;
      if (seen.$.here <= 0 || seen.$.at.y <= 0) {
        return Card({ position: d.vec4f(2, 2, 0, 1), local });
      }
      const field = waterHere();
      const spot = place();
      const world = d.vec3f(spot.x + local.x, field.x + field.y + 0.05, spot.z - local.y);
      return Card({ position: cameras.toClip(world), local });
    },
    pixelOf: ({ local }) => {
      'use gpu';
      const far = std.length(local);
      const time = uniform.$.time;
      const field = waterHere();
      // None while they are still in the air
      const down =
        std.saturate(1 - (seen.$.height - field.x - field.y) * 1.5) * std.step(0.02, field.y);
      const shade = std.smoothstep(0.95, 0.35, std.length(local - d.vec2f(-0.12, -0.12))) * 0.6;
      const pace = 1 + uniform.$.scared * 1.5;
      const rings = std.smoothstep(0.55, 1, std.sin(far * 17 - time * 6 * pace));
      const foam =
        (rings * 0.4 + std.smoothstep(0.09, 0.02, std.abs(far - 0.64)) * 0.55) *
        std.smoothstep(1.4, 0.6, far) *
        std.step(0.55, far);
      const alpha = std.max(shade, foam) * down;
      return d.vec4f(d.vec3f(0.75, 0.96, 1) * foam * down, alpha);
    },
  });

  const figure = passes.drawing({
    label: 'swimmer',
    Vertex: Card,
    blend: pipelines.blend.over,
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less' },
    draw: (pass) => pass.draw(6),
    at: (vertex) => {
      'use gpu';
      const local = corner(vertex);
      const world = place() + d.vec3f(local.x * HALF, (local.y + 0.36) * HALF, 0.3);
      const clip = cameras.toClip(world);
      if (seen.$.here <= 0) {
        return Card({ position: d.vec4f(2, 2, 0, 1), local });
      }
      return Card({ position: clip, local });
    },
    pixelOf: ({ local }) => {
      'use gpu';
      // The view from above, tilted as the eye is
      const c = d.f32(0.84);
      const s = d.f32(0.54);
      const ray = d.vec3f(0, -s, -c);
      const up = d.vec3f(0, c, -s);
      let far = d.f32(-1.6);
      let least = d.f32(9);
      const start = d.vec3f(local.x * 1.45, 0, 0) + up * (local.y * 1.45 + 0.42);
      let p = d.vec3f();
      for (let i = 0; i < STEPS; i++) {
        p = start + ray * far;
        const gap = near(p).x;
        least = std.min(least, gap);
        if (gap < 0.004) {
          break;
        }
        far += gap;
      }
      const alpha = std.saturate(1 - least / 0.04);
      // The water hides what is under it
      const world = place() + p * (HALF / 1.45);
      const dry = std.select(
        d.f32(1),
        std.smoothstep(-0.09, -0.04, world.y - levelHere()),
        seen.$.at.y > 0,
      );
      if (alpha * dry <= 0) {
        return Pixel({ color: d.vec4f(), depth: 1 });
      }
      const e = 0.02;
      const n = std.normalize(
        d.vec3f(
          near(p + d.vec3f(e, 0, 0)).x - near(p - d.vec3f(e, 0, 0)).x,
          near(p + d.vec3f(0, e, 0)).x - near(p - d.vec3f(0, e, 0)).x,
          0.0001 + near(p + d.vec3f(0, 0, e)).x - near(p - d.vec3f(0, 0, e)).x,
        ),
      );
      const own = tipped(p);
      const angle = std.atan2(own.z, own.x) + seen.$.turn;
      const stripe = std.step(0.5, std.fract((angle / 6.2832) * 6));
      let base = std.mix(RING, d.vec3f(0.95), stripe);
      if (near(p).y > 0.5) {
        base = std.mix(SKIN, CAP, std.step(1.02, own.y) * std.step(std.abs(own.x), 0.33));
        const eyes = std.length(d.vec2f(std.abs(own.x) - 0.12, own.y - 0.95));
        base = std.mix(base, d.vec3f(0.01), std.step(eyes, 0.05) * std.step(0, own.z));
      }
      const light = std.saturate(n.y * 0.55 + n.z * 0.4 + n.x * 0.15) * 1.1 + 0.28;
      const rim = std.saturate(1 - n.z * 0.7 - n.y * 0.7) * 0.2;
      // A little nearer than it is, as the water would cut into its far side
      const clip = cameras.toClip(world + std.normalize(uniform.$.eye - world) * 0.4);
      const colour = base * light + d.vec3f(1, 0.85, 0.7) * rim;
      return Pixel({ color: d.vec4f(colour, 1) * (alpha * dry), depth: clip.z / clip.w });
    },
    depthOf: ({ depth }) => {
      'use gpu';
      return depth;
    },
  });

  const plate = root.createUniform(d.vec2f, d.vec2f(1));
  /** A caption over their head, in points from its middle. */
  const over = (offset: d.v2f) => {
    'use gpu';
    if (seen.$.here <= 0) {
      return d.vec4f(2, 2, 0, 1);
    }
    const size = passes.viewport.$.size;
    const pixelRatio = passes.viewport.$.pixelRatio;
    const clip = text.pinned(place() + d.vec3f(0, 1.75, 0.3), d.vec2f());
    const middle = clip.xy / clip.w;
    // It stays in sight at the edge, and in front of the candles
    const reach = 1 - ((plate.$.x + 8) * 2 * pixelRatio) / size.x;
    const x = std.clamp(middle.x, -reach, reach);
    return d.vec4f(d.vec2f(x, middle.y) + (offset * 2 * pixelRatio) / size, 0, 1);
  };
  const pill = passes.drawing({
    label: 'caption',
    Vertex: Card,
    blend: pipelines.blend.over,
    depthStencil: LAYER,
    draw: (pass) => pass.draw(6),
    at: (vertex) => {
      'use gpu';
      const local = corner(vertex) * (plate.$ + 2);
      return Card({ position: over(local), local });
    },
    pixelOf: ({ local }) => {
      'use gpu';
      const box = sdRoundedBox2d(local, plate.$, plate.$.y);
      const alpha = cover(box, 1 / uniform.$.pixelRatio);
      const edge = cover(std.abs(box + 1) - 1, 1 / uniform.$.pixelRatio);
      return d.vec4f(std.mix(NIGHT, d.vec3f(0.5, 0.85, 1), edge * 0.5), 1) * alpha * 0.94;
    },
  });
  const words = text.create(root, font, {
    capacity: 1,
    length: 20,
    label: 'order',
    place: (_position, offset) => {
      'use gpu';
      return over(offset);
    },
  });
  let line = '';
  let em = 0;

  return {
    wake,
    figure,
    pill,
    words: words.drawing,
    /** What they say they are doing. */
    say(next: string) {
      const { unit, tall } = stage.layout;
      const size = (tall ? 24 : 30) * unit;
      if (next === line && size === em) return;
      line = next;
      em = size;
      const { width } = words.write(0, line, { em, baseline: 'middle' });
      plate.write(d.vec2f(width / 2 + em * 0.62, em * 0.78));
    },
    /** Lets the swimmer fall in at grid x and distance z. */
    dropAt(x: number, z: number) {
      drop = [x, z];
    },
    record(pass: TgpuComputePass, dt: number) {
      const { tall } = stage.layout;
      const [x, z] = drop ?? [0, 0];
      const there = z > 0 ? 1 : 0;
      orders.write({
        drop: d.vec4f(x, z, there, drop ? 1 : 0),
        dt: Math.min(dt, 1 / 30),
        // Off to the side of what comes up
        home: tall ? 2 : 2.2 - stage.state.scared * 3.3,
        exit: tall ? 5.4 : -2.2,
      });
      drop = undefined;
      floating.with(pass).dispatchWorkgroups(1);
    },
  };
}

export type Swimmer = ReturnType<typeof createSwimmer>;
