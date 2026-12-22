import {
  ao,
  areaLights,
  bloom,
  cameras,
  clock,
  finish,
  instances,
  lighting,
  materials,
  meshPool,
  passes,
  pipelines,
  table,
  targets,
  tone,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import * as poses from '@typegpu/kit/poses';
import { clamp } from 'math';
import { d, type TgpuRoot } from 'typegpu';
import { quatn } from 'wgpu-matrix';
import type { Loaded } from '../assets.ts';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import type { assets } from './assets.ts';

const HDR = 'rgba16float';
const SAMPLES = 4;

/** The room's inside, in world units, open towards the camera. */
const ROOM = { side: 5.2, back: -5, height: 14, depth: 24 };
const DOOR = 3.8;
/** Width of the crack a shut doorway leaves, and of one under the pointer. */
const CRACK = 0.05;
const AJAR = 0.22;
/** Thickness of the glowing box that shows a doorway. */
const THIN = 0.02;
/** The brightest a doorway itself is drawn, so it keeps its colour. */
const SHOWN = 3;
/** Seconds before the first doorway slides open by itself, and between one and the next. */
const OPENING = 0.6;
const APART = 0.9;

/** The doorways: the middle of the sill, which way the light falls, and its colour. */
const DOORS = [
  { x: 0.6, z: ROOM.back, ahead: 0, back: 1, color: d.vec3f(1, 0.4, 0.1), power: 30 },
  { x: -ROOM.side, z: -0.8, ahead: 1, back: 0, color: d.vec3f(0.08, 0.25, 1), power: 5 },
  { x: ROOM.side, z: -0.8, ahead: -1, back: 0, color: d.vec3f(1, 0.08, 0.4), power: 5 },
] as const;

/** Where the robot stands, how big it is, and how close the walker comes to it. */
const ROBOT = { x: -1, z: -1.7, yaw: Math.PI, scale: 1.3, apart: 1.1 };
/** The middle and half the size of the round the walker strolls until a click sends them elsewhere. */
const STROLL = { x: 1.6, z: -1, wide: 1.8, deep: 1.1 };
/** World units a second at which the walking clip's feet don't slide. */
const PACE = 0.8;

export const defaults = { width: 1.3, floor: 0.36, brightness: 1, shadows: true };

const Person = instances.define('Person', {
  host: { pose: d.u32 },
  pose: (row) => {
    'use gpu';
    return row.pose;
  },
});

const yawed = (yaw: number) => quatn.fromAxisAngle([0, 1, 0], yaw);
/** Wraps an angle to between -π and π. */
const wrapped = (angle: number) => angle - Math.PI * 2 * Math.round(angle / (Math.PI * 2));

/** Lights two figures in a dark room from doorways that slide open and shut. */
export async function createScene(
  root: TgpuRoot,
  surface: Surface,
  options: Loaded<typeof assets>,
) {
  const values = { ...defaults };
  const screen = targets.create(root, surface, {
    scene: { format: HDR, samples: SAMPLES },
    depth: { format: 'depth24plus', samples: SAMPLES },
    hdr: { format: HDR, sampled: true },
    early: { format: 'depth32float', sampled: true, scale: 0.5 },
    normal: { format: 'rg16float', sampled: true, scale: 0.5 },
  });
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0.8, -0.9],
    distance: 9.6,
    yaw: 0,
    pitch: 0.42,
    fov: 0.75,
    pitchRange: [0.05, 1.3],
    distanceRange: [3, 14],
  });
  const light = lighting.create(root, { settings: { sunIntensity: 0, skyIntensity: 0.012 } });

  const lights = table.create(root, areaLights.AreaLight, {
    capacity: DOORS.length,
    defaults: { ...areaLights.WHITE, range: 20 },
  });
  const areas = areaLights.create(root, lights, {
    shadow: {
      camera: view,
      depth: screen.early,
      normal: screen.normal,
      count: DOORS.length,
      enabled: () => values.shadows,
    },
  });

  // Both figures share the walker's skeleton, so one set of poses moves them
  const skin = options.walker.skin!;
  const clip = (name: string) => poses.clip(options.clips, name);
  const figures = poses.create(
    root,
    skin,
    { moving: [clip('Idle_A'), clip('Walking_A')], idle: clip('Idle_B') },
    { capacity: 2 },
  );
  const bodies = [options.walker, poses.rebind(options.robot, options.robot.skin!, skin)] as const;
  const ground = meshes.plane({ width: ROOM.side * 2, depth: ROOM.depth });
  const cube = meshes.box();
  const space = meshPool.roomFor([...bodies, ground, cube]);
  const pool = meshPool.create(root, space);
  const [walkerBody, robotBody] = [pool.add(bodies[0]), pool.add(bodies[1])];
  const plane = pool.add(ground);
  const block = pool.add(cube);

  // One row for each mesh of a figure
  const people = instances.create(root, pool, { kind: Person, capacity: space.capacity });
  // Nothing seen lies behind the walls or the doorways, so they stay out of the shadow maps
  const room = instances.create(root, pool, { capacity: 4 + DOORS.length });

  const wall = materials.matte(d.vec3f(0.62));
  const floor = room.add(plane, {
    position: [0, 0, ROOM.back + ROOM.depth / 2],
    ...materials.glossy(d.vec3f(0.8), defaults.floor),
  });
  room.add(block, {
    position: [0, ROOM.height / 2, ROOM.back - 0.5],
    scale: [ROOM.side * 2, ROOM.height, 1],
    ...wall,
  });
  for (const side of [-1, 1]) {
    room.add(block, {
      position: [side * (ROOM.side + 0.5), ROOM.height / 2, ROOM.back + ROOM.depth / 2],
      scale: [1, ROOM.height, ROOM.depth],
      ...wall,
    });
  }

  const doors = DOORS.map((door) => {
    const { x, z, ahead, back, color } = door;
    const position = d.vec3f(x + ahead * THIN, DOOR / 2, z + back * THIN);
    return {
      ...door,
      id: lights.add({ position, color }),
      box: room.add(block, { position, rotation: yawed(Math.atan2(ahead, back)) }),
      open: false,
      /** Set once it has slid open by itself or been clicked. */
      used: false,
      width: CRACK,
    };
  });
  type Door = (typeof doors)[number];
  areas.shadow.cast(doors.map(({ id }) => id));

  people.add(robotBody, {
    pose: figures.add('idle', 0),
    position: [ROBOT.x, 0, ROBOT.z],
    rotation: yawed(ROBOT.yaw),
    scale: ROBOT.scale,
    roughness: 0.35,
  });
  const walker = { x: STROLL.x - STROLL.wide, z: STROLL.z, yaw: 0, speed: PACE, goal: [0, 0] };
  const walking = figures.add('moving', 0, { mix: 1 });
  const body = people.add(walkerBody, { pose: walking, roughness: 0.55 });

  const early = passes.create(root, {
    depth: screen.early,
    camera: view,
    outputs: { normal: { target: screen.normal, write: ao.normal } },
  });
  const scene = passes
    .create(root, {
      color: screen.scene,
      depth: screen.depth,
      camera: view,
      resolve: screen.hdr,
      shared: [areas.shadow],
    })
    .beneath(light.inject())
    .beneath(areas.inject());
  const posed = () => people.renderer().pipe(figures.inject());
  const cast = areas.shadow.add(posed());
  const surfaces = [early.add(posed()), early.add(room.renderer())];
  const drawn = [scene.add(posed()), scene.add(room.renderer())];
  const glow = bloom.create(root, { source: screen.hdr });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    tone: tone.aces,
    glow,
    settings: { glowIntensity: 0.05, vignette: 0.2 },
  });
  await Promise.all([
    walkerBody.ready,
    robotBody.ready,
    figures.initAsync(),
    pipelines.compile([areas, early, scene, glow, final]),
  ]);

  const slide = ({ id, box, ahead, back, color, power, width }: Door) => {
    const intensity = power * values.brightness;
    lights.write(id, { ...areaLights.facing(d.vec3f(ahead, 0, back), width, DOOR), intensity });
    room.write(box, {
      scale: [width, DOOR, THIN],
      ...materials.glow(color, Math.min(intensity, SHOWN)),
    });
  };
  const settings: Settings<typeof values> = {
    values,
    knobs: {
      width: { label: 'doorway width', min: 0.2, max: 4, step: 0.05 },
      floor: { label: 'floor roughness', min: 0, max: 1, step: 0.01 },
      brightness: { min: 0, max: 2, step: 0.05 },
      shadows: {},
    },
    write() {
      room.write(floor, { roughness: values.floor });
      doors.forEach(slide);
    },
  };

  const ray = { origin: new Float32Array(3), direction: new Float32Array(3) };
  /** Finds the doorway under a point of the view, as wide as it opens even while it is shut. */
  const doorAt = (x: number, y: number) => {
    view.rayAt(x, y, ray);
    const [ox, oy, oz] = ray.origin;
    const [dx, dy, dz] = ray.direction;
    return doors.find((door) => {
      const along =
        ((door.x - ox) * door.ahead + (door.z - oz) * door.back) /
        (dx * door.ahead + dz * door.back);
      const aside =
        (ox + dx * along - door.x) * door.back - (oz + dz * along - door.z) * door.ahead;
      const height = oy + dy * along;
      return along > 0 && Math.abs(aside) < values.width / 2 && height > 0 && height < DOOR;
    });
  };
  let hovered: Door | undefined;
  let strolling = true;
  const pointing: Pointing = {
    move: (x, y) => void (hovered = doorAt(x, y)),
    leave: () => void (hovered = undefined),
    press(x, y) {
      const door = doorAt(x, y);
      if (door) {
        door.open = !door.open;
        door.used = true;
        return;
      }
      const point = [0, 0, 0];
      if (cameras.hitHeight(ray, 0, point) === undefined) return;
      strolling = false;
      const reach = ROOM.side - 0.6;
      walker.goal = [clamp(point[0], -reach, reach), clamp(point[2], ROOM.back + 0.6, 5)];
    },
  };

  const walk = (seconds: number, dt: number) => {
    if (strolling) {
      const turn = (seconds * PACE) / STROLL.wide;
      const [across, along] = [Math.cos(turn) * STROLL.wide, Math.sin(turn) * STROLL.deep];
      walker.goal = [STROLL.x - across, STROLL.z + along];
    }
    const [x, z] = [walker.goal[0] - walker.x, walker.goal[1] - walker.z];
    const left = Math.hypot(x, z);
    const pace = left < 0.08 ? 0 : Math.min(left * 2, PACE * 1.25);
    walker.speed += (pace - walker.speed) * clock.ease(dt, 6);
    if (pace) walker.yaw += wrapped(Math.atan2(x, z) - walker.yaw) * clock.ease(dt, 5);
    walker.x += Math.sin(walker.yaw) * walker.speed * dt;
    walker.z += Math.cos(walker.yaw) * walker.speed * dt;

    // Around the robot, not through it
    const [offX, offZ] = [walker.x - ROBOT.x, walker.z - ROBOT.z];
    const push = Math.max(ROBOT.apart / Math.hypot(offX, offZ), 1);
    walker.x = ROBOT.x + offX * push;
    walker.z = ROBOT.z + offZ * push;

    people.write(body, { position: [walker.x, 0, walker.z], rotation: yawed(walker.yaw) });
    figures.mix(walking, Math.min(walker.speed / PACE, 1), seconds);
  };

  let seconds = 0;

  return {
    view,
    settings,
    pointing,

    frame(frame: Frame) {
      seconds += frame.dt;
      view.update(frame.dt);

      for (const [i, door] of doors.entries()) {
        if (!door.used && seconds > OPENING + i * APART) door.open = door.used = true;
        const goal = door.open ? values.width : door === hovered ? AJAR : CRACK;
        if (Math.abs(goal - door.width) < 1e-3) continue;
        door.width += (goal - door.width) * clock.ease(frame.dt, 3);
        slide(door);
      }
      walk(seconds, frame.dt);

      screen.fit();
      lights.flush();
      people.flush();
      room.flush();
      figures.animate(frame, seconds);
      if (areas.shadow.enabled) early.record(frame, surfaces);
      areas.shadow.record(frame, cast);
      scene.record(frame, drawn);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },

    destroy() {
      const owned = [screen, areas, lights, figures, pool, people, room, glow];
      for (const made of owned) made.destroy();
    },
  };
}
