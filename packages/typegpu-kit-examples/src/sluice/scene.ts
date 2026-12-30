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
import { createGauges, POND } from './gauges.ts';
import { createGrain } from './grain.ts';
import { createGrowth } from './growth.ts';
import { BASE, DROP, plan as planPage, ROWS, type Plan } from './layout.ts';
import { drawPlants } from './plants.ts';
import { createProps } from './props.ts';
import { createRelief } from './relief.ts';
import { createStone } from './stone.ts';
import { createWater, TICK } from './water.ts';

/** Low morning sun from beyond the page's top left. */
const SUN = [-0.62, 0.66, -0.42] as const;
const LENS = { fov: 0.36, pitch: 1.0 };
/** Room left around the slab, as a share of the picture. */
const MARGIN = 0.955;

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
    distanceRange: [8, 60],
  });
  const light = lighting.create(root, {
    shadow: { extent: 20, size: 4096, reach: 20, filter: 9 },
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
  const relief = createRelief(root, { stone, growth, grain, seconds, fill });
  const garden = createGarden(root, stone, water, growth);
  const plants = drawPlants(stone, garden, seconds, fill);
  const props = createProps(root);
  const gauges = createGauges(root, stone, water);
  const audio = createAudio();
  const controls = createControls();
  const director = createDirector(controls, {
    touched: () => audio.wake(),
    clicked: () => audio.click(values.sound),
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
  grain.bake();

  let page: Plan;
  let shaped = 0;
  let bare = false;
  /** Lays the page out again when the surface takes another shape. */
  const fit = () => {
    const aspect = surface.width / Math.max(1, surface.height);
    if (Math.abs(aspect / shaped - 1) < 0.02) return;
    shaped = aspect;
    page = planPage(aspect, font);
    stone.carve(page);
    water.fit(...page.grid);
    relief.fit(page);
    bare = true;
    frameSlab(aspect);
  };

  /** Backs the camera away until every corner of the slab is in the picture. */
  const frameSlab = (aspect: number) => {
    const { pitch, fov } = view.goal;
    const [sin, cos] = [Math.sin(pitch), Math.cos(pitch)];
    const tall = Math.tan(fov / 2) * MARGIN;
    const top = BASE + DROP * ROWS;
    let [low, high] = [4, 80];
    let shift = 0;
    for (let i = 0; i < 40; i++) {
      const distance = (low + high) / 2;
      let [up, down, side] = [-Infinity, Infinity, 0];
      for (const z of [-page.height / 2, page.height / 2]) {
        for (const y of [0, z < 0 ? top : BASE]) {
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
    view.goal.distance = high;
    view.goal.target = [0, shift * cos, -shift * sin];
    view.jump();
  };
  fit();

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

  const spot: [number, number, number] = [0, 0, 0];
  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  /** The place on the page under a point of the picture. */
  const under = (x: number, y: number) => {
    view.rayAt(x, y, ray);
    const hit = cameras.hitHeight(ray, BASE + DROP * 2, spot);
    return hit ? ([spot[0] + page.width / 2, spot[2] + page.height / 2] as const) : undefined;
  };
  const pointing: Pointing = {
    press(x, y) {
      const at = under(x, y);
      if (at) director.press(page, at);
    },
    drag(x, y, start) {
      const at = under(x, y);
      if (at) director.drag(page, at, start);
    },
    end: () => director.end(),
  };

  const thirst = Array.from({ length: ROWS + 1 }, () => d.vec4f());
  const pucks = Array.from({ length: ROWS }, () => d.vec4f());

  return {
    view,
    settings,
    pointing,

    frame(frame: Frame) {
      screen.fit();
      fit();
      const steps = sim.update(frame.dt);
      director.update(frame.dt, gauges.at(POND) > 0.05);
      controls.update(frame.dt);
      seconds.write(sim.time);

      for (let k = -1; k < ROWS; k++) thirst[k + 1]!.x = controls.thirst(k) * values.drought;
      for (let k = 0; k < ROWS; k++) {
        const [x, y] = controls.puck(page, k);
        const puck = pucks[k]!;
        puck.x = x;
        puck.y = y;
        puck.z = page.tracks[k]!.radius;
      }
      water.controls.write({
        pucks,
        thirst,
        pour: director.pour,
        level: controls.level + (values.spring - 1) * 0.06,
        flood: controls.flooding ? 1 : 0,
      });
      growth.pace.write(
        d.vec2f(values.growth, controls.drying ? 9 : controls.flooding ? 6 : values.drought),
      );

      const compute = frame.encoder.beginComputePass();
      if (bare) {
        water.rinse(compute);
        growth.clean(compute);
        garden.sow(compute);
        bare = false;
      }
      for (let i = 0; i < steps; i++) {
        water.step(compute);
        growth.step(compute);
        garden.step(compute);
      }
      if (steps > 0) gauges.record(compute);
      compute.end();
      gauges.capture(frame);

      let running = 0;
      for (let k = 0; k < ROWS; k++) running += Math.min(1, gauges.at(k) / 0.12) / ROWS;
      audio.follow(running, controls.flooding, values.sound);
      props.update(frame.dt, page, controls, gauges, sim.time);
      view.goal.yaw = values.sway ? Math.sin(sim.time * 0.31) * 0.045 : 0;
      view.update(frame.dt);
      light.shadow!.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },

    destroy: () => audio.destroy(),
  };
}
