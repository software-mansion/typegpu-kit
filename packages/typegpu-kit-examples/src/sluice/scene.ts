import {
  bloom,
  cameras,
  clock,
  finish,
  lighting,
  passes,
  shading,
  targets,
  text,
  tone,
  type Baked,
  type Font,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createControls } from './controls.ts';
import { createDirector } from './director.ts';
import { createGarden } from './garden.ts';
import { createGauges } from './gauges.ts';
import { createGrain } from './grain.ts';
import { createGrowth } from './growth.ts';
import {
  AIRPLANE,
  APPEARANCE,
  BASE,
  DROP,
  plan as planPage,
  ROWS,
  terraceOf,
  TOP,
  type Plan,
} from './layout.ts';
import { drawPlants } from './plants.ts';
import { createProps } from './props.ts';
import { createRelief } from './relief.ts';
import { createStone } from './stone.ts';
import { createWater, TICK } from './water.ts';

/** Low morning sun from beyond the page's top left. */
const SUN = [-0.62, 0.66, -0.42] as const;
const LENS = { fov: 0.36, pitch: 1.0 };
/** Distance that shows the longest page whole. */
const FARTHEST = 80;
/** Room left around the slab, as a share of the picture. */
const MARGIN = 0.955;
/** How far the camera comes in on the row it looks at, and turns to it. */
const CLOSE = { in: 0.07, down: 0.2 };
/** The same for the frog, with its label in the picture: `aside` is a share of the page. */
const NEARER = { in: 0.4, down: 0.6, aside: 0.08 };
/** How far the camera turns round the garden, dips and backs off. */
const TURN = { yaw: 0.34, pitch: 0.16, out: 0.1 };
/** Change of shape that lays the page out again, and the seconds it has to last. */
const RESHAPE = 0.06;
const SETTLED = 0.25;
type Vec3 = [number, number, number];

export interface SceneOptions {
  /** The labels' font. */
  readonly font: Baked;
}

const morning = (color: d.v3f, _uv: d.v2f) => {
  'use gpu';
  const light = std.saturate(tone.luminance(color) * 1.6);
  return color * std.mix(d.vec3f(0.95, 0.97, 1.06), d.vec3f(1.02, 1, 0.965), light);
};

/** A settings page carved in sandstone, whose toggles are sluice gates that water a garden. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = { spring: 1, growth: 1, drought: 1, sway: true, sound: true };
  const font: Font = text.font(root, options.font);
  const seconds = root.createUniform(d.f32);
  const sim = clock.fixedStep({ step: TICK, maxSteps: 3 });

  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0.8, 0],
    distance: 30,
    ...LENS,
    near: 4,
    far: 90,
    pitchRange: [0.5, 1.45],
    distanceRange: [8, FARTHEST],
  });
  const light = lighting.create(root, {
    shadow: { extent: 25, size: 4096, reach: 20, filter: 9 },
    shading: { sunShadow: shading.softSun(0.035) },
    settings: {
      sunDirection: [...SUN],
      sunColor: [1, 0.86, 0.66],
      sunIntensity: 3.1,
      skyTop: [0.62, 0.74, 0.95],
      skyBottom: [0.72, 0.56, 0.42],
      skyIntensity: 0.62,
    },
  });
  const fill = light.inject();

  const stone = createStone(root, font);
  const grain = createGrain(root);
  const water = createWater(root, stone);
  const growth = createGrowth(root, stone, water);
  const garden = createGarden(root, stone, water, growth);
  const { orchard } = garden;
  const relief = createRelief(root, { stone, growth, grain, seconds, orchard, fill });
  const plants = drawPlants(stone, garden, growth, seconds, fill);
  const props = createProps(root);
  const gauges = createGauges(root, stone, water);
  const audio = createAudio();
  const controls = createControls();
  const director = createDirector(controls, (at, k) => {
    props.tap(at, k);
    audio.click(values.sound);
  });

  const screen = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: 'rgba16float', sampled: true },
  });
  const scene = passes
    .create(root, {
      color: screen.color,
      resolve: screen.hdr,
      depth: screen.depth,
      camera: view,
      label: 'page',
    })
    .pipe(fill);
  scene.add(relief.drawing, ...plants, props.renderer, relief.table);
  light.shadow!.add(relief.drawing, ...plants, props.renderer);
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.1, knee: 0.4 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    grade: morning,
    settings: { glowIntensity: 0.1, vignette: 0.22 },
  });
  await root.compile();

  let page: Plan;
  let framed = 0;
  let shaped = 0;
  let settled = 0;
  let bare = false;
  let whole: { distance: number; target: Vec3 } = { distance: 30, target: [0, 0, 0] };
  /**
   * Keeps the slab in the picture, and lays the page out again for another shape. That starts the
   * garden over, so it waits until the surface has settled, and small changes only move the camera.
   */
  const fit = (dt: number) => {
    const aspect = surface.width / Math.max(1, surface.height);
    settled = aspect === framed ? settled + dt : 0;
    if (Math.abs(aspect / shaped - 1) > RESHAPE && (shaped === 0 || settled > SETTLED)) {
      shaped = aspect;
      page = planPage(aspect, font);
      water.fit(...page.grid);
      relief.fit(page);
      bare = true;
    } else if (aspect === framed) return;
    framed = aspect;
    frameSlab(aspect);
  };

  /** Backs the camera away until every corner of the slab is in the picture. */
  const frameSlab = (aspect: number) => {
    const { pitch, fov } = LENS;
    const [sin, cos] = [Math.sin(pitch), Math.cos(pitch)];
    const tall = Math.tan(fov / 2) * MARGIN;

    let [low, high] = [4, FARTHEST];
    let shift = 0;
    for (let i = 0; i < 40; i++) {
      const distance = (low + high) / 2;
      let [up, down, side] = [-Infinity, Infinity, 0];
      for (const z of [-page.height / 2, page.height / 2]) {
        for (const y of [0, z < 0 ? TOP : BASE]) {
          const near = distance - (y * sin + z * cos);
          const rise = (y * cos - z * sin) / near;
          [up, down] = [Math.max(up, rise), Math.min(down, rise)];
          side = Math.max(side, page.width / 2 / near);
        }
      }
      shift = ((up + down) / 2) * distance;
      if ((up - down) / 2 < tall && side < tall * aspect) high = distance;
      else low = distance;
    }
    whole = { distance: high, target: [0, shift * cos, -shift * sin] };
    look();
    view.jump();
  };
  /** What a visitor turned and zoomed the camera by, and what was last asked of it. */
  const theirs = { yaw: 0, pitch: 0, zoom: 1 };
  const asked = { ...view.goal };
  /** Follows a visitor's turn of the camera, and lets go of it once the play goes on. */
  const follow = (dt: number) => {
    const yaw = view.goal.yaw - asked.yaw;
    const pitch = view.goal.pitch - asked.pitch;
    const zoom = view.goal.distance / asked.distance;
    if (Math.max(Math.abs(yaw), Math.abs(pitch), Math.abs(zoom - 1)) > 1e-4) director.touch();
    theirs.yaw += yaw;
    theirs.pitch += pitch;
    theirs.zoom *= zoom;
    if (!director.playing) return;
    const stays = 1 - clock.ease(dt, 1.5);
    theirs.yaw *= stays;
    theirs.pitch *= stays;
    theirs.zoom = 1 + (theirs.zoom - 1) * stays;
  };
  /** Points the camera at the whole slab, or nearer to where the director looks. */
  const look = () => {
    const { close, frog, at } = director.shot;
    // A tall page has little room to turn in
    const turn = director.shot.turn * Math.min(1, framed) ** 2;
    const [x, y, z] = whole.target;
    const goal: Vec3 = [
      x,
      y + (BASE + DROP * 2 - y) * close * CLOSE.down,
      z + (at - page.height / 2 - z) * close * CLOSE.down,
    ];
    const [left, top] = page.stand;
    const stand = [
      left - page.width * (0.5 + NEARER.aside),
      BASE,
      top - page.row * 0.5 - page.height / 2,
    ] as const;
    const share = frog * NEARER.down;
    view.goal.target = [
      goal[0] + (stand[0] - goal[0]) * share,
      goal[1] + (stand[1] - goal[1]) * share,
      goal[2] + (stand[2] - goal[2]) * share,
    ];
    asked.distance = whole.distance * (1 - close * CLOSE.in) * (1 - frog * NEARER.in) * theirs.zoom;
    asked.distance *= 1 + turn * TURN.out;
    asked.pitch = LENS.pitch - turn * TURN.pitch + theirs.pitch;
    asked.yaw = values.sway ? Math.sin(sim.time * 0.31) * 0.045 + turn * TURN.yaw : 0;
    asked.yaw += theirs.yaw;
    view.goal.distance = asked.distance;
    view.goal.pitch = asked.pitch;
    view.goal.yaw = asked.yaw;
  };
  fit(0);

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      spring: { label: 'reservoir', min: 0, max: 2, step: 0.05, folder: 'water' },
      drought: { min: 0.2, max: 4, step: 0.1, folder: 'garden' },
      growth: { min: 0.2, max: 4, step: 0.1, folder: 'garden' },
      sway: { label: 'camera sway', folder: 'look' },
      sound: { folder: 'look' },
    },
    actions: { reset: () => director.reset() },
  };

  const spot: Vec3 = [0, 0, 0];
  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  /** Height of the terraces under a place in the world. */
  const terrace = (_x: number, z: number) => {
    const k = Math.floor((z + page.height / 2 - page.header) / page.row);
    return k < 0 ? TOP : terraceOf(Math.min(k, ROWS - 1));
  };
  /** The place on the page under a point of the picture. */
  const under = (x: number, y: number) => {
    view.rayAt(x, y, ray);
    const hit = cameras.hitHeight(ray, terrace, spot, { reach: 90, step: 0.05 });
    return hit ? ([spot[0] + page.width / 2, spot[2] + page.height / 2] as const) : undefined;
  };
  const pointing: Pointing = {
    press(x, y) {
      audio.wake();
      const at = under(x, y);
      if (at) director.press(page, at);
    },
    drag(x, y, start) {
      audio.wake();
      const at = under(x, y);
      if (at) director.drag(page, at, start);
    },
    end: () => director.end(page),
  };

  const thirst = Array.from({ length: ROWS + 1 }, () => d.vec4f());
  const pucks = Array.from({ length: ROWS }, () => d.vec4f());
  const paddles = Array.from({ length: ROWS }, () => d.vec4f());

  /** Hands the water and the garden what the controls stand at. */
  const steer = () => {
    for (let k = -1; k < ROWS; k++) thirst[k + 1]!.x = controls.thirst(k) * values.drought;
    for (let k = 0; k < ROWS; k++) {
      const [x, y] = controls.puck(page, k);
      const puck = pucks[k]!;
      puck.x = x;
      puck.y = y;
      puck.z = page.tracks[k]!.radius;
      puck.w = k === APPEARANCE ? 0.42 * page.unit : 0;
      const paddle = page.paddles[k];
      if (!paddle) continue;
      const board = paddles[k]!;
      [board.x, board.y] = paddle.at;
      board.z = paddle.half;
      board.w = controls.shut(k);
    }
    water.controls.write({
      pucks,
      paddles,
      thirst,
      pour: director.pour,
      level: controls.level + (values.spring - 1) * 0.06,
      flood: controls.flooding ? 1 : 0,
    });
    growth.pace.write(d.vec2f(values.growth, values.drought * controls.withers));
  };

  return {
    view,
    settings,
    pointing,

    frame(frame: Frame) {
      screen.fit();
      fit(frame.dt);
      const steps = sim.update(frame.dt);
      const dt = steps * TICK;
      const called = controls.fed(AIRPLANE) ? gauges.at(AIRPLANE) : 0;
      director.update(dt, page, called);
      controls.update(dt);
      seconds.write(sim.time);
      orchard.write(controls.orchard);

      steer();

      if (bare) {
        grain.record(frame.encoder);
        stone.record(frame.encoder, page);
      }
      const compute = frame.encoder.beginComputePass();
      if (bare) {
        water.clear(compute);
        growth.clear(compute);
        garden.sow(compute);
        bare = false;
      }
      for (let i = 0; i < steps; i++) {
        water.step(compute);
        growth.step(compute);
        garden.step(compute);
      }
      if (steps > 0) gauges.step(compute);
      compute.end();
      gauges.capture(frame);

      let running = 0;
      for (let k = 0; k < ROWS; k++) running += Math.min(1, gauges.at(k) / 0.12) / ROWS;
      audio.follow(running, controls.flooding, values.sound);
      props.update(frame.dt, page, controls, gauges, called, sim.time);
      follow(frame.dt);
      look();
      view.update(frame.dt);
      light.shadow!.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },

    destroy: () => audio.destroy(),
  };
}
