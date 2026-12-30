import { instances, materials, rows, type Drawn, type MeshPool } from '@typegpu/kit';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { hex, uvOf } from './relief.ts';
import { bush, paintOf } from './shapes.ts';
import type { Afloat } from './afloat.ts';
import type { Water } from './water.ts';

/** Bushes a well-brewed bed can hold, and the space between them. */
const MOST = 390;
const SPACE = 0.088;
/** Seconds a bush takes to grow, and to wither when fresh grounds come. */
const GROWING = 1.1;
const WITHERING = 0.35;

/** What grows: from 0 to 1 as the bed has drained, and how fast time passes. */
export const Season = d.struct({ ripe: d.f32, dt: d.f32, time: d.f32 });

const STRAW = hex(0x8a6a35);

const Bush = instances.define('Bush', {
  host: { seed: d.f32 },
  device: { grown: d.f32, health: d.f32 },
  transform: 'device',
  material: (pixel) => {
    'use gpu';
    const paint = paintOf(pixel.point.uv);
    const age = 0.75 + 0.5 * pixel.instance.seed;
    // Where the water rushed through or never came, they wither
    const lively = std.smoothstep(0.35, 0.75, pixel.instance.health);
    const dry = STRAW * (0.35 + 2.2 * std.dot(paint.xyz, d.vec3f(0.3, 0.5, 0.2)));
    return materials.glossy(std.mix(dry, paint.xyz * age, lively), std.mix(0.9, paint.w, lively));
  },
});

/** Places for the bushes, as even as a planted field, without randomness of its own. */
const planted = () => {
  const places: [number, number][] = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let k = 0; places.length < MOST && k < 2000; k++) {
    const out = SPACE * 0.56 * Math.sqrt(k + 0.5);
    if (out > 0.96) break;
    const x = Math.cos(k * golden) * out;
    const z = Math.sin(k * golden) * out;
    places.push([x, z]);
  }
  return places;
};

/** The coffee farm that sprouts where the brew went through the bed evenly. */
export function createFarm(root: TgpuRoot, pool: MeshPool, water: Water, afloat: Afloat) {
  const plants = instances.create(root, pool, { kind: Bush, capacity: MOST });
  const model = pool.add(bush());
  for (const [k, [x, z]] of planted().entries()) {
    plants.add(model, {
      position: [x, 0, z],
      scale: [0, 0, 0],
      seed: (k * 0.618) % 1,
      grown: 0,
      health: 0,
    });
  }
  const season = root.createUniform(Season, { ripe: 0, dt: 0, time: 0 });
  const bushes = plants.gpu;

  const growing = rows.each(root, plants.live(), (i) => {
    'use gpu';
    const row = bushes.device.$[i];
    const seed = bushes.seed(i);
    const uv = uvOf(row.position.xz);
    const shape = water.shapeAt(uv);
    const past = water.pastAt(uv);
    const dt = season.$.dt;
    // Under a sip of water nothing grows, and where it all rushed through the good is gone
    const health = std.smoothstep(0.22, 0.5, past.w) * std.smoothstep(1.45, 0.95, past.w);
    const fed = std.smoothstep(0.04, 0.1, past.w) * std.smoothstep(1.7, 1.45, past.w);
    const shown = std.smoothstep(seed * 0.7, seed * 0.7 + 0.3, season.$.ripe) * fed;
    const aground = std.step(shape.y - shape.x, 0.012);
    // None come up through the boat or the house, wherever they went aground
    const boat = afloat.bodies.$[0];
    const house = afloat.bodies.$[1];
    const off = row.position.xz - boat.at;
    const ahead = d.vec2f(std.cos(boat.yaw), -std.sin(boat.yaw));
    const hull = d.vec2f(std.dot(off, ahead) / 0.5, (off.x * ahead.y - off.y * ahead.x) / 0.26);
    const clear =
      std.step(1, std.length(hull)) * std.step(0.25, std.length(row.position.xz - house.at));
    const goal = shown * aground * clear;
    const speed = std.select(dt / WITHERING, dt / GROWING, goal > row.grown);
    if (goal > row.grown) row.health = health;
    row.grown += std.clamp(goal - row.grown, -speed, speed);
    // It overshoots as it unfolds
    const g = row.grown;
    const size = g * (1 + std.sin(g * Math.PI) * 0.35) * (0.055 + 0.055 * row.health + seed * 0.06);
    row.scale = d.vec3f(size);
    row.position.y = shape.x - 0.004;
    const sway = std.sin(season.$.time * 1.7 + row.position.x * 6 + seed * 3) * 0.05;
    const turn = seed * 40;
    row.rotation = std.normalize(d.vec4f(sway, std.sin(turn), sway * 0.6, std.cos(turn)));
  });

  /** Seconds since anything last grew: withered bushes are not drawn at all. */
  let barren = Number.POSITIVE_INFINITY;
  const renderer = plants.renderer();
  const drawing = (pass: Parameters<typeof renderer>[0]): Drawn => {
    const drawn = renderer(pass);
    return {
      ...drawn,
      draw(commands, layer) {
        if (barren < WITHERING * 2) drawn.draw(commands, layer);
      },
    };
  };

  return {
    drawing,
    plants,
    /** Follows how `ripe` the farm is, from 0 to 1. */
    update(ripe: number, dt: number, time: number) {
      barren = ripe > 0 ? 0 : barren + dt;
      season.write({ ripe, dt, time });
    },
    grow(pass: TgpuComputePass) {
      growing.dispatch(pass);
    },
  };
}
