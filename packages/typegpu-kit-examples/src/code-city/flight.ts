// The camera's one move, from straight above the page down into the avenue, and the pilot that
// flies there. The page and the city are one scene, so nothing cuts between them

import { clock, type cameras } from '@typegpu/kit';
import { mat4 } from 'wgpu-matrix';
import { AVENUE, LINE } from './city.ts';
import { mix, ramp } from './curves.ts';
import type { Layout } from './layout.ts';

const clamp = (x: number, low: number, high: number) => Math.min(high, Math.max(low, x));

/** Vertical fields of view over the page, of the whole city and in it, in radians. */
const FOV = { page: 0.95, vista: 0.66, city: 0.98 };
/** World units the eye keeps over the roofs on its way between the vista and the street. */
const OVER = 18;
/** World units ahead of the eye that the view turns round once in the city. */
const AHEAD = 14;
/**
 * The view the dive passes through halfway: the whole city on its page, with the sun behind. Where
 * it looks, x and up in world units and z as a share of the city's length, from how far and which
 * way.
 */
const VISTA = { x: 25, y: 6, z: 0.5, distance: 150, yaw: 0.26, pitch: 0.29 };
/** Seconds from page to city, and back. */
const DIVE = { down: 2.7, up: 2.1 };
/** How many times nearer the page the view leans in on a word, there and when tall, and how fast. */
const LEAN = { near: 2.8, tall: 1.6, rate: 5 };
/** World units a second along the avenue, and how near the bug lets anyone come. */
const PACE = 7;
const KEEP = 15;
/** The sun's height over the horizon and its radius, in radians. */
const SUN = { height: 0.085, radius: 0.115 };
const NEAR = 0.3;
/** How far a heavy landing throws the eye, in world units, how fast it shakes and settles. */
const JOLT = { by: 0.5, rate: 44, settle: 6 };

/** The way a pitch down and a yaw to the right look, over a world whose north is -z. */
const facing = (pitch: number, yaw: number) =>
  [Math.sin(yaw) * Math.cos(pitch), -Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch)] as const;

/** The view's right, up and ahead. */
export interface Axes {
  readonly right: readonly number[];
  readonly up: readonly number[];
  readonly ahead: readonly number[];
}

export interface Steer {
  /** Where the pointer is, each -1 to 1, right and up. */
  x: number;
  y: number;
  /** Radians a drag has turned the view, right and up. */
  yaw: number;
  pitch: number;
}

export function createFlight(view: cameras.CustomCamera, lines: number) {
  const depth = lines * LINE;
  /** How far the dive has gone, 0 to 1, evenly in time, where it is bound and how fast. */
  let dive = 0;
  let speed = 0;
  let goal: 0 | 1 = 0;
  /** How far the view leans in on a point of the page, 0 to 1, and that point. */
  let lean = 1;
  let leant = { x: 0, z: 0 };
  /** The pilot in the avenue. */
  const pilot = { x: AVENUE.x, y: 5, z: depth, yaw: 0, pitch: 0 };
  let north = true;
  let turn = 0;
  /** Seconds since something heavy landed nearby. */
  let jolted = 99;

  const viewing = mat4.create();
  const projection = mat4.create();
  const eye = [0, 0, 0];
  let axes: Axes = { right: [1, 0, 0], up: [0, 0, -1], ahead: [0, -1, 0] };
  /** World units seen from top to bottom for each one away. */
  let lens = 1;
  const sun: [number, number, number] = [0, 0, 1];

  /** Writes the camera for how far the dive has gone. */
  const look = (layout: Layout, size: { readonly width: number; readonly height: number }) => {
    const { width, height } = size;
    const aspect = width / height;
    const vista = ramp(0, 0.56, dive);
    const street = ramp(0.5, 1, dive);
    const wide = aspect < 1 ? 0.22 : 0;
    /** Passes from the page through the vista to the street. */
    const blend = (page: number, middle: number, end: number) =>
      mix(mix(page, middle, vista), end, street);
    const fov = blend(FOV.page, FOV.vista, FOV.city + wide);

    // The page fills the screen exactly from here, unless the view leans in
    const { scale, origin } = layout;
    const flat = height / 2 / scale / Math.tan(FOV.page / 2);
    const near = aspect < 1 ? LEAN.tall : LEAN.near;
    const above = flat / mix(1, near, lean);
    // It leans no further than the page goes
    const within = (at: number, whole: number, start: number) => {
      const [middle, half] = [(whole / 2 - start) / scale, whole / 2 / scale];
      const room = half * (1 - 1 / near);
      return mix(middle, clamp(at, middle - room, middle + room), lean);
    };
    const across = within(leant.x, width, origin[0]);
    const down = within(leant.z, height, origin[1]);
    const far = VISTA.distance * Math.max(1, 1.15 / aspect);
    const distance = Math.exp(blend(Math.log(above), Math.log(far), Math.log(AHEAD)));
    const pitch = blend(Math.PI / 2, VISTA.pitch, pilot.pitch);
    const yaw = blend(0, VISTA.yaw, pilot.yaw);

    const [px, py, pz] = facing(pilot.pitch, pilot.yaw);
    const target = [
      blend(across, VISTA.x, pilot.x + px * AHEAD),
      blend(0, VISTA.y, pilot.y + py * AHEAD),
      blend(down, VISTA.z * depth, pilot.z + pz * AHEAD),
    ] as const;
    const [fx, fy, fz] = facing(pitch, yaw);
    eye[0] = target[0] - fx * distance;
    eye[1] = target[1] - fy * distance + OVER * Math.sin(Math.PI * street);
    eye[2] = target[2] - fz * distance;

    const shake = JOLT.by * Math.exp(-jolted * JOLT.settle);
    eye[0]! += shake * 0.5 * Math.sin(jolted * JOLT.rate * 0.7);
    eye[1]! += shake * Math.cos(jolted * JOLT.rate);

    const [rx, rz] = [Math.cos(yaw), Math.sin(yaw)];
    const [ux, uy, uz] = [
      Math.sin(yaw) * Math.sin(pitch),
      Math.cos(pitch),
      -Math.cos(yaw) * Math.sin(pitch),
    ];
    axes = { right: [rx, 0, rz], up: [ux, uy, uz], ahead: [fx, fy, fz] };
    const [ex, ey, ez] = eye as [number, number, number];
    viewing.set([rx, ux, -fx, 0, 0, uy, -fy, 0, rz, uz, -fz, 0]);
    viewing.set(
      [-(rx * ex + rz * ez), -(ux * ex + uy * ey + uz * ez), fx * ex + fy * ey + fz * ez, 1],
      12,
    );
    lens = 2 * Math.tan(fov / 2);
    mat4.perspectiveReverseZ(fov, aspect, NEAR, Infinity, projection);
    view.write(viewing, projection);

    // The tab's dot, where the tilting page has taken it, swells into the sun and goes to the sky
    const dot = [layout.dot[0] / width, layout.dot[1] / height, 0];
    view.projectAt(
      [(layout.dot[0] - origin[0]) / scale, 0, (layout.dot[1] - origin[1]) / scale],
      dot,
    );
    const [sy, sz] = [Math.sin(SUN.height), -Math.cos(SUN.height)];
    const toward = sy * fy + sz * fz;
    const pixels = height / 2 / Math.tan(fov / 2);
    const before = Math.max(toward, 0.12);
    const place = [
      width / 2 + ((sz * rz) / before) * pixels,
      height / 2 - ((sy * uy + sz * uz) / before) * pixels,
    ] as const;
    const rise = ramp(0.08, 0.56, dive);
    sun[0] = mix(dot[0]! * width, toward < 0.05 && dive > 0.9 ? -9999 : place[0], rise);
    sun[1] = mix(dot[1]! * height, clamp(place[1], -height, 2 * height), rise);
    sun[2] = mix(4.6 * layout.unit, Math.tan(SUN.radius) * pixels, ramp(0.05, 0.56, dive));
  };

  return {
    pilot,
    eye,
    sun,
    get lens() {
      return lens;
    },
    get axes() {
      return axes;
    },
    /** Where it is bound: 0 for the page and 1 for the city. */
    get goal() {
      return goal;
    },
    /** Sends the view to the page, 0, or the city, 1. */
    head(to: 0 | 1) {
      goal = to;
    },
    get dive() {
      return dive;
    },
    /** Whether the pilot flies towards the sun. */
    get north() {
      return north;
    },
    /** 1 while the city is seen whole, 0 in its streets. */
    get whole() {
      return 1 - ramp(0.5, 0.82, dive);
    },
    /** Shakes the view, as something heavy landing does. */
    jolt() {
      jolted = 0;
    },
    /** Lifts the city by hand, as a drag on the map does. */
    hold(amount: number) {
      speed = 0;
      dive = amount;
    },
    /** Sets the pilot down in the avenue at a world z, facing the sun. */
    enter(z: number) {
      if (dive > 0.35) return;
      pilot.z = clamp(z, 30, depth + 6);
      pilot.x = AVENUE.x;
      north = true;
      turn = 0;
    },

    update(
      dt: number,
      layout: Layout,
      size: { readonly width: number; readonly height: number },
      steer: Steer,
      options: {
        readonly held: boolean;
        readonly pace: number;
        readonly bug: number | undefined;
        readonly slowly: boolean;
        /** The point of the page to lean in on, and whether to. */
        readonly word: { readonly x: number; readonly z: number };
        readonly lean: boolean;
      },
    ) {
      if (!options.held && dive !== goal) {
        const wanted = goal > dive ? 1 / DIVE.down : -1 / DIVE.up;
        speed += (wanted - speed) * clock.ease(dt, 7);
        dive = clamp(dive + speed * dt, 0, 1);
        if (dive === goal) speed = 0;
      }

      lean += ((options.lean ? 1 : 0) - lean) * clock.ease(dt, LEAN.rate);
      leant = options.word;

      // The pilot flies on, turns at the city's ends, and stops short of the bug
      const heading = north ? -1 : 1;
      const keep = KEEP / Math.min(1, size.width / size.height / 0.62);
      let room = 1;
      const ahead = options.bug === undefined ? -1 : (options.bug - pilot.z) * heading;
      if (ahead > 0) room = clamp((ahead - keep) / 14, 0, 1);
      const flying = ramp(0.7, 1, dive);
      pilot.z += heading * PACE * options.pace * room * flying * dt * (options.slowly ? 0.3 : 1);
      if (north && pilot.z < 26) north = false;
      if (!north && pilot.z > depth - 22) north = true;
      turn += ((north ? 0 : Math.PI) - turn) * clock.ease(dt, 1.3);
      const banking = Math.sin(turn);
      const settle = clock.ease(dt, 3.2);
      const side = Math.cos(turn);
      pilot.x += (AVENUE.x + steer.x * 2.3 * side - pilot.x) * settle;
      const high = 5.4 + (steer.y > 0 ? steer.y * 13 : steer.y * 3.2) + banking * 12;
      pilot.y += (high - pilot.y) * settle;
      pilot.yaw += (turn + steer.x * 0.3 + steer.yaw - pilot.yaw) * clock.ease(dt, 6);
      const down = 0.015 + Math.max(0, steer.y) * 0.3 + banking * 0.35 - steer.pitch;
      pilot.pitch += (down - pilot.pitch) * clock.ease(dt, 6);

      jolted += dt;
      look(layout, size);
    },

    /** How many times nearer the map is than flat on the page. */
    closeness(layout: Layout, height: number) {
      const above = height / 2 / layout.scale / Math.tan(FOV.page / 2);
      return above / Math.max(1, eye[1]!);
    },
  };
}

export type Flight = ReturnType<typeof createFlight>;
