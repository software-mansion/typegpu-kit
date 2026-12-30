// What the pointer does: drags the cloud, pulls logs, digs, tickles, and presses Done in vain

import { cameras, clock } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Acting } from './acting.ts';
import type { Audio } from './audio.ts';
import { TALL } from './beaver.ts';
import type { Log, Logs } from './logs.ts';
import { DONE } from './models.ts';
import { DAM, outside } from './relief.ts';
import type { Spray } from './spray.ts';
import type { Story } from './story.ts';

type Vec3 = [number, number, number];
type Grip = 'cloud' | 'spade' | 'beaver' | 'done' | Log;

/** Metres a step of a tap and of a stroke takes. */
const DEEP = { tap: 0.05, stroke: 0.12 } as const;

interface Parts {
  readonly view: ReturnType<typeof cameras.orbit>;
  readonly cloud: { x: number; y: number; readonly z: number };
  readonly story: Story;
  readonly logs: Logs;
  readonly acting: Acting;
  readonly spray: Spray;
  readonly audio: Audio;
  readonly height: (x: number, z: number) => number;
}

export function createHands({ view, cloud, story, logs, acting, spray, audio, height }: Parts) {
  /** A stroke of the spade no step has dug yet, and how many steps it stays down. */
  const spade = { from: d.vec2f(9, 9), to: d.vec2f(9, 9), down: 0, deep: 0 };
  let grip: Grip | undefined;
  /** Where the pointer wants the log it holds, and how fast the log gets there. */
  let wanted: Vec3 | undefined;
  const moved: Vec3 = [0, 0, 0];
  const ray = { origin: new Float32Array(3), direction: new Float32Array(3) };

  /** Where the ray crosses the upright plane at `z`. */
  const atDepth = (z: number): Vec3 => {
    const t = (z - ray.origin[2]!) / ray.direction[2]!;
    return [0, 1, 2].map((k) => ray.origin[k]! + ray.direction[k]! * t) as Vec3;
  };
  const near = (x: number, y: number, z: number, radius: number) => {
    const to = [x - ray.origin[0]!, y - ray.origin[1]!, z - ray.origin[2]!];
    const ahead =
      to[0]! * ray.direction[0]! + to[1]! * ray.direction[1]! + to[2]! * ray.direction[2]!;
    return to[0]! ** 2 + to[1]! ** 2 + to[2]! ** 2 - ahead ** 2 < radius ** 2;
  };
  const onLand = () => {
    const at = new Float32Array(3);
    const met = cameras.hitHeight(ray, height, at, { reach: 60 }) !== undefined;
    return met && outside(at[0]!, at[2]!) < 0 ? at : undefined;
  };

  /** What lies under the pointer. */
  const pick = (): Grip => {
    if (near(cloud.x, cloud.y, cloud.z, 0.6)) return 'cloud';
    if (near(DONE.x, DONE.y + DONE.tall, DONE.z, 0.5)) return 'done';
    const log = logs.under(ray.origin, ray.direction, 0.06);
    if (log) return log;
    const { x, y, z } = acting.now;
    const met = near(x, y + TALL * 0.75, z, 0.42) || near(x, y + TALL * 0.4, z, 0.4);
    return met ? 'beaver' : 'spade';
  };

  const pointing: Pointing = {
    move(x, y) {
      view.rayAt(x, y, ray);
      story.watch(atDepth(DAM.z + 0.9));
    },
    leave() {
      story.watch(undefined);
    },
    press(x, y) {
      audio.wake();
      view.rayAt(x, y, ray);
      const hit = pick();
      if (hit === 'done') story.pressDone();
      else if (hit === 'beaver') story.tickle();
      else if (typeof hit === 'object') {
        logs.free(hit, [0.4, 2.8, 1.5], 3.5);
        audio.play('pat');
      } else if (hit === 'spade') {
        const at = onLand();
        if (!at) return;
        spade.from = d.vec2f(at[0]!, at[2]!);
        spade.to = d.vec2f(at[0]!, at[2]!);
        spade.down = 3;
        spade.deep = DEEP.tap;
        spray.splash([at[0]!, at[1]! + 0.05, at[2]!], [0, 1.1, 0.3], 0.7, 0.012, 1);
      }
    },
    drag(x, y, start) {
      audio.wake();
      view.rayAt(x, y, ray);
      story.watch(atDepth(DAM.z + 0.9));
      if (start) {
        // Only a stroke acts here, as a tap also starts one
        grip = pick();
        moved.fill(0);
        const at = grip === 'spade' ? onLand() : undefined;
        if (at) {
          spade.from = d.vec2f(at[0]!, at[2]!);
          spade.to = d.vec2f(at[0]!, at[2]!);
        }
        return;
      }
      if (grip === 'cloud') {
        const to = atDepth(cloud.z);
        cloud.x = Math.min(Math.max(to[0], -4.6), 4.6);
        cloud.y = Math.min(Math.max(to[1], 1.9), 3.4);
      } else if (grip === 'beaver') {
        story.tickle();
        grip = undefined;
      } else if (grip === 'spade') {
        const at = onLand();
        if (!at) return;
        spade.to = d.vec2f(at[0]!, at[2]!);
        spade.down = 3;
        spade.deep = DEEP.stroke;
      } else if (typeof grip === 'object') {
        if (grip.state === 'set') grip.state = 'pulled';
        wanted = atDepth(DAM.z + 0.55);
      }
    },
    end() {
      if (typeof grip === 'object' && grip.state === 'pulled') {
        const up = Math.max(moved[1]! * 0.7, 0.4);
        logs.free(grip, [moved[0]! * 0.7, up, 1], moved[0]! * -1.5);
      }
      grip = undefined;
      wanted = undefined;
    },
  };

  return {
    pointing,
    /** Whether the cloud hangs from the pointer. */
    get raining() {
      return grip === 'cloud';
    },
    /** Brings the log it holds after the pointer. */
    carry(dt: number) {
      if (!wanted || dt <= 0 || typeof grip !== 'object' || grip.state !== 'pulled') return;
      const share = clock.ease(dt, 26);
      for (let k = 0; k < 3; k++) {
        const step = (wanted[k]! - grip.position[k]!) * share;
        moved[k]! += (step / dt - moved[k]!) * clock.ease(dt, 30);
        grip.position[k]! += step;
      }
      grip.roll = Math.max(Math.min(moved[0]! * -0.12, 0.7), -0.7);
    },
    /** The stroke for the next `steps` steps, which use it up. */
    dig(steps: number) {
      const stroke = d.vec4f(spade.from, spade.to);
      const deep = spade.down > 0 ? spade.deep : 0;
      if (steps > 0) {
        spade.down -= steps;
        spade.from = d.vec2f(spade.to);
      }
      return { dig: stroke, spade: d.vec2f(0.16, deep) };
    },
  };
}
