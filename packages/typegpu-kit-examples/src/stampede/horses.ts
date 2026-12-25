import * as impostors from '@typegpu/kit/impostors';
import * as poses from '@typegpu/kit/poses';
import {
  readback,
  instances,
  shading,
  type OrbitCamera,
  type MeshPool,
  type Picker,
} from '@typegpu/kit';
import { srgbToLinear } from '@typegpu/color';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Model } from '../models.ts';
import { CAPACITY, HORSE_SCALE, MIXES, PHASES, POSES, RESTING_POSES, type Herd } from './herd.ts';

const FADE_METRES = 8;
/** Where the pool swaps a horse for its card; `distance` moves it to the slider's `handOff`. */
const SWAP_METRES = 40;
/** Body-bound centre height above the hooves and radius in model units. */
const BODY_HEIGHT = 1.2 / HORSE_SCALE;
const BODY_RADIUS = 2 / HORSE_SCALE;
const ATLAS_VIEWS = 5;
const ATLAS_TEXELS = 64;
/** Captured card phases, gallop first and walk second. */
const CARD_GALLOP = 6;
const CARD_WALK = 4;
const COUNTS_HZ = 15;
const WORKGROUP = 64;
const TINT = [0.25, 0.7, 1.4] as const;
const WARM = d.vec3f(1.15, 1, 0.8);
const GLOW = d.vec3f(0.35, 0.2, 0.06);
const GLOW_BASE = d.vec3f(0.02, 0.01, 0.002);
const RIM_POWER = 3;
const ROUGHNESS = 0.72;

type Triple = readonly [number, number, number];

/** Body and mane colours in sRGB, with coat frequency weights. */
const COATS = [
  { name: 'bay', body: [0.45, 0.25, 0.13], mane: [0.07, 0.05, 0.04], weight: 5 },
  { name: 'chestnut', body: [0.56, 0.3, 0.14], mane: [0.5, 0.27, 0.12], weight: 4 },
  { name: 'brown', body: [0.28, 0.17, 0.1], mane: [0.06, 0.05, 0.04], weight: 3 },
  { name: 'black', body: [0.11, 0.1, 0.095], mane: [0.05, 0.05, 0.05], weight: 2 },
  { name: 'grey', body: [0.62, 0.62, 0.6], mane: [0.36, 0.36, 0.36], weight: 2 },
  { name: 'white', body: [0.85, 0.83, 0.79], mane: [0.9, 0.88, 0.84], weight: 1 },
  { name: 'palomino', body: [0.8, 0.6, 0.31], mane: [0.94, 0.89, 0.76], weight: 2 },
  { name: 'dun', body: [0.7, 0.57, 0.4], mane: [0.14, 0.11, 0.09], weight: 2 },
] as const;
/** Model coat-material brightness multipliers. */
const SHADES: Readonly<Record<string, number>> = {
  Main: 1,
  Main_Dark: 0.6,
  Main_Light: 1.45,
  Muzzle: 0.35,
};
const MANE = 'Hair';
/** Neutral grey a coated mesh has in the pool, which a card's coat multiplies. */
const CAPTURED = 0.5;
const CAPTURED_MANE = 0.45;
const GOLDEN = (Math.sqrt(5) - 1) / 2;

const linear = (color: Triple): Triple => {
  const value = srgbToLinear(d.vec3f(...color));
  return [value.x, value.y, value.z];
};
const scaled = (color: Triple, by: number): Triple => [color[0] * by, color[1] * by, color[2] * by];
const coats = COATS.map(({ body, mane }) => ({ body: linear(body), mane: linear(mane) }));
const totalWeight = COATS.reduce((sum, { weight }) => sum + weight, 0);

/** Assigns coats by weighted frequency across horse indices, with brightness variation. */
function coatOf(member: number) {
  let pick = ((member * GOLDEN) % 1) * totalWeight;
  let coat = 0;
  while (pick >= COATS[coat].weight) pick -= COATS[coat++].weight;
  const shade = 0.88 + 0.24 * ((member * GOLDEN * GOLDEN * 7) % 1);
  const { body, mane } = coats[coat];
  return { body: scaled(body, shade), mane };
}

/** How each mesh takes its coat: the body's at a brightness, the mane's, or none. */
const OWN = -1;
const IN_MANE = 0;
const coatingOf = ({ material }: Model['meshes'][number]) =>
  material.name === MANE ? IN_MANE : (SHADES[material.name ?? ''] ?? OWN);

/** The model with its coated meshes in grey, as cards capture them. */
const greyed = (model: Model) => ({
  ...model,
  meshes: model.meshes.map((mesh) => {
    const coating = coatingOf(mesh);
    if (coating === OWN) return mesh;
    const grey = coating === IN_MANE ? CAPTURED_MANE : CAPTURED * coating;
    return { ...mesh, material: { ...mesh.material, color: [grey, grey, grey, 1] as const } };
  }),
});

/** Animation clip names in the model file. */
const CLIPS = { gallop: 'Gallop', walk: 'Walk', idle: 'Idle', graze: 'Eating' };

/** Shared figures ordered to match herd pose ids. */
export function createPoses(root: TgpuRoot, model: Model) {
  const clip = (name: string) => poses.clip(model, name);
  const clips = {
    gallop: clip(CLIPS.gallop),
    walk: clip(CLIPS.walk),
    idle: clip(CLIPS.idle),
    graze: clip(CLIPS.graze),
  };
  const figures = poses.create(
    root,
    model.skin!,
    { moving: [clips.walk, clips.gallop], idle: clips.idle, graze: clips.graze },
    { capacity: POSES },
  );
  // Hold every phase of the walk-to-gallop cycle at each mix, so a horse changing gait keeps its
  // phase and steps through the mixes
  const moving = Array.from({ length: MIXES * PHASES }, (_, i) => {
    const mix = Math.floor(i / PHASES) / (MIXES - 1);
    const cycle = clips.walk.duration + (clips.gallop.duration - clips.walk.duration) * mix;
    return figures.add('moving', 0, { from: ((i % PHASES) / PHASES) * cycle, mix, speed: 0 });
  });
  const playing = (name: 'idle' | 'graze') =>
    Array.from({ length: RESTING_POSES }, (_, i) =>
      figures.add(name, 0, { from: (clips[name].duration * i) / RESTING_POSES }),
    );
  const gallop = moving.slice((MIXES - 1) * PHASES);
  const walk = moving.slice(0, PHASES);
  const ids = [...moving, ...playing('idle'), ...playing('graze')];
  return {
    poses: figures,
    ids: ids as readonly number[],
    /** Captures every fourth gallop phase and every sixth walk phase. */
    captured: [
      ...Array.from({ length: CARD_GALLOP }, (_, i) => gallop[(i * PHASES) / CARD_GALLOP]),
      ...Array.from({ length: CARD_WALK }, (_, i) => walk[(i * PHASES) / CARD_WALK]),
    ],
  };
}

export type Posed = ReturnType<typeof createPoses>;

interface HorsesOptions {
  readonly model: Model;
  readonly posed: Posed;
  readonly herd: Herd;
  readonly picked: Picker;
  readonly view: OrbitCamera;
}

/** Draws nearby horses as skins and distant horses as cards, culled for scene and shadow views. */
export function createHorses(root: TgpuRoot, pool: MeshPool, options: HorsesOptions) {
  const { model, posed, herd, picked, view } = options;
  const body = pool.add(greyed(model));
  const first = body.meshes[0].index;
  const coatings = model.meshes.map(coatingOf);
  const coatingAt = tgpu.const(d.arrayOf(d.f32, coatings.length), coatings);
  const tinted = root.createUniform(d.vec3f, d.vec3f(1));

  /** The hovered and the followed horse, which stay skinned and glow. */
  const selectedOf = (member: number) => {
    'use gpu';
    return member === picked.found() || member === herd.controls.$.followed;
  };

  const Horse = instances.define('Horse', {
    host: { member: d.u32, coat: d.vec3f, mane: d.vec3f },
    place: (horse) => {
      'use gpu';
      const facing = herd.horses.$[horse.member].facing;
      return instances.Placement({
        rotation: instances.toward(d.vec3f(facing.x, 0, facing.y)),
        position: herd.drawnAt(horse.member),
        scale: horse.scale,
      });
    },
    deform: (vertex, horse, i) => {
      'use gpu';
      return poses.skinned(i, vertex, herd.horses.$[horse.member].pose);
    },
    bounds: (horse) => {
      'use gpu';
      return instances.Sphere({
        center: herd.drawnAt(horse.member) + d.vec3f(0, BODY_HEIGHT, 0) * horse.scale,
        radius: BODY_RADIUS * horse.scale.x,
      });
    },
    material: (pixel, base) => {
      'use gpu';
      const horse = pixel.instance;
      const point = pixel.point;
      const selected = selectedOf(horse.member);
      const mesh = pixel.mesh - first;
      let coated = d.vec3f(base.color);
      if (mesh >= coatings.length) {
        coated = base.color * (horse.coat / CAPTURED) * tinted.$;
      } else if (coatingAt.$[mesh] === IN_MANE) {
        coated = d.vec3f(horse.mane);
      } else if (coatingAt.$[mesh] !== OWN) {
        coated = std.min(horse.coat * coatingAt.$[mesh], d.vec3f(1));
      }
      const rim = std.pow(1 - std.saturate(std.dot(point.normal, point.view)), RIM_POWER);
      const lit = shading.Material(base);
      lit.color = coated * std.select(d.vec3f(1), WARM, selected);
      lit.emission = base.emission + std.select(d.vec3f(), GLOW * rim + GLOW_BASE, selected);
      return lit;
    },
  });
  /** Moves the hand-off to the cards by the slider, and keeps the selected horses skinned. */
  const distanceOf = (row: number, metres: number) => {
    'use gpu';
    if (selectedOf(Horse.member(row))) return 0;
    return metres + SWAP_METRES - herd.controls.$.handOff;
  };
  /** The captured stride a card shows, a gallop's or a walk's. */
  const strideOf = (row: number) => {
    'use gpu';
    const member = Horse.member(row);
    const cycle = herd.horses.$[member].phase;
    return std.select(
      CARD_GALLOP + (d.u32(cycle * CARD_WALK) % CARD_WALK),
      d.u32(cycle * CARD_GALLOP) % CARD_GALLOP,
      herd.gaits.gpu.state(member) === herd.gaits.definition.galloping,
    );
  };
  const atlas = impostors.create(root, pool, [{ model: body, pose: posed.captured }], {
    views: ATLAS_VIEWS,
    size: ATLAS_TEXELS,
    poses: posed.poses,
  });
  // Evaluate capture figures earlier in the same encoder
  const capture = root.createCommandEncoder();
  const posing = capture.beginComputePass();
  posed.poses.animate(posing, 0);
  posing.end();
  atlas.record(capture);
  capture.submit();
  pool.lod(body, atlas.model, { from: SWAP_METRES, fade: FADE_METRES });

  const horses = instances.create(root, pool, { kind: Horse, capacity: CAPACITY });
  const populate = () => {
    horses.clear();
    for (let member = 0; member < herd.count; member++) {
      const { body: coat, mane } = coatOf(member);
      const scale = herd.traits[member].size * HORSE_SCALE;
      horses.add(body, { member, scale, coat, mane, roughness: ROUGHNESS, metallic: 0 });
    }
    picked.result.reset();
  };
  populate();
  const tally = readback.counters(root, ['skinned', 'impostors'], { hz: COUNTS_HZ, per: 'frame' });

  const count = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const member = gid.x;
    if (member >= herd.controls.$.count) return;
    const metres = std.distance(view.uniform.$.position, herd.horses.$[member].position);
    if (metres < herd.controls.$.handOff || selectedOf(member)) tally.add.skinned(1);
    else tally.add.impostors(1);
  });
  const counting = root.createComputePipeline({ compute: count });

  return {
    ready: body.ready,
    capture: tally.capture,
    get counts() {
      return tally.latest;
    },
    renderer: horses
      .renderer({ cull: true, eye: view })
      .pipe(posed.poses.inject())
      .pipe(impostors.sampled('nearest'))
      .pipe((cfg) => cfg.with(instances.distance, distanceOf).with(impostors.phase, strideOf)),
    populate,
    /** Shows which horses are cards. */
    tint: (show: boolean) => tinted.write(show ? d.vec3f(...TINT) : d.vec3f(1)),
    initAsync: () => counting.initAsync(),
    count(pass: TgpuComputePass) {
      pass.setPipeline(counting);
      pass.dispatchWorkgroups(Math.ceil(herd.count / WORKGROUP));
    },

    destroy() {
      tally.destroy();
      horses.destroy();
      atlas.destroy();
    },
  };
}
