import type { cameras } from '@typegpu/kit';
import type { Pointing } from '../contract.ts';
import { WINDOWS } from './atmosphere.ts';
import { HALF, PLAQUE } from './shape.ts';
import type { Flight } from './flight.ts';
import type { Sounds } from './audio.ts';
import type { Shades } from './shades.ts';
import { DUSK } from './views.ts';

/** How near a shade's edge a drag takes the shade rather than the plane, in metres. */
const REACH = 0.09;
/** Radians the plane turns and rolls for a metre dragged across a window. */
const STEER = { heading: 1.3, roll: 1.1 };

type Grip =
  | { readonly kind: 'shade'; readonly index: number; readonly lead: number }
  | { readonly kind: 'plane' | 'wall'; x: number; y: number };

export interface TouchOptions {
  readonly camera: Pick<cameras.CustomCamera, 'rayAt'>;
  readonly shades: Shades;
  readonly flight: Flight;
  readonly sounds: Sounds;
  /** Width of the picture over its height. */
  readonly aspect: () => number;
}

/** Turns strokes over the picture into hands on shades, the plane and the wall. */
export function createTouch({ camera, shades, flight, sounds, aspect }: TouchOptions) {
  const ray = { origin: new Float32Array(3), direction: new Float32Array(3) };
  let grip: Grip | undefined;
  let wanted = 0;
  /** The shade's edge moved since the last frame took it. */
  let moved = false;
  let pointer: readonly [number, number] | undefined;

  /** Where the pointer's ray meets the wall. */
  const onWall = (x: number, y: number): [number, number] => {
    camera.rayAt(x, y, ray);
    const t = -ray.origin[2]! / Math.min(ray.direction[2]!, -1e-3);
    return [ray.origin[0]! + ray.direction[0]! * t, ray.origin[1]! + ray.direction[1]! * t];
  };
  const inWindow = (x: number, y: number) => {
    if (Math.abs(y) > HALF.y + 0.03) return -1;
    for (let i = 0; i < WINDOWS; i++) {
      if (Math.abs(x - flight.windowX(i)) < HALF.x + 0.03) return i;
    }
    return -1;
  };

  const onPlaque = (x: number, y: number) => {
    if (Math.abs(y - PLAQUE.y) > PLAQUE.half.y + 0.02) return -1;
    for (let i = 0; i < WINDOWS; i++) {
      if (Math.abs(x - flight.plaqueX(i)) < PLAQUE.half.x + 0.02) return i;
    }
    return -1;
  };

  const drop = () => {
    if (grip?.kind === 'shade') {
      // A quick flick can start and end between two frames
      if (moved) shades.pull(grip.index, wanted, 1 / 60);
      moved = false;
      shades.release(grip.index);
      if (shades.isOpen(grip.index)) flight.tell(grip.index);
    }
    grip = undefined;
    flight.steer.held = false;
  };

  const pointing: Pointing = {
    move(x, y) {
      pointer = onWall(x, y);
    },
    leave() {
      pointer = undefined;
    },
    press(px, py) {
      const [x, y] = onWall(px, py);
      sounds.open();
      flight.touch();
      // Hosts start a stroke before they know it is a tap, so its end must not move the shade
      if (grip?.kind === 'shade') shades.drop(grip.index);
      grip = undefined;
      const seat = onPlaque(x, y);
      if (seat >= 0) {
        if (!flight.selling) flight.buy(seat);
        return;
      }
      const index = inWindow(x, y);
      if (index < 0) return;
      shades.set(index, !shades.isOpen(index));
      if (shades.isOpen(index)) flight.tell(index);
    },
    drag(px, py, start) {
      const [x, y] = onWall(px, py);
      pointer = [x, y];
      if (start) {
        drop();
        sounds.open();
        flight.touch();
        flight.steer.held = true;
        const index = inWindow(x, y);
        const edge = index < 0 ? 0 : shades.all[index]!.edge;
        if (index >= 0 && y > edge - REACH) {
          grip = { kind: 'shade', index, lead: edge - y };
          wanted = edge;
          shades.grab(index);
        } else {
          grip = { kind: index >= 0 ? 'plane' : 'wall', x: px, y: py };
        }
        return;
      }
      if (!grip) return;
      if (grip.kind === 'shade') {
        wanted = y + grip.lead;
        moved = true;
        return;
      }
      const wide = flight.shot.height;
      const across = (px - grip.x) * wide * aspect();
      const down = (py - grip.y) * wide;
      grip.x = px;
      grip.y = py;
      if (grip.kind === 'wall') {
        flight.pan(-across);
      } else {
        flight.steer.heading = clamp(flight.steer.heading + across * STEER.heading, 0.75);
        flight.steer.roll = clamp(flight.steer.roll + down * STEER.roll, 0.5);
      }
    },
    end() {
      sounds.open();
      drop();
    },
    zoom(by) {
      flight.touch();
      flight.widen(by);
    },
  };

  return {
    pointing,
    update(dt: number) {
      if (grip?.kind === 'shade') shades.pull(grip.index, wanted, dt);
      moved = false;
    },
    /** Which way whoever is on the wing looks: at the pointer, or at you. */
    gaze(): [number, number] {
      if (!pointer) return [-0.45, 0.05];
      const off = pointer[0] - flight.windowX(DUSK);
      return [clamp(off * 1.4, 1), clamp(pointer[1] * 1.6, 0.8)];
    },
  };
}

const clamp = (x: number, limit: number) => Math.min(Math.max(x, -limit), limit);
