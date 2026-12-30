// What the pointer does: drags the cloud, pulls logs, digs, tickles, and presses Done in vain

import { cameras, clock } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Acting } from './acting.ts';
import type { Audio } from './audio.ts';
import { TALL } from './body.ts';
import type { Log, Logs } from './logs.ts';
import { DONE } from './models.ts';
import { BASIN, DAM, outside } from './relief.ts';
import type { Spray } from './spray.ts';
import type { Story } from './story.ts';

type Vec3 = [number, number, number];
type Grip = 'cloud' | 'spade' | 'beaver' | 'done' | Log;

/** Metres a tap takes, and a step of a stroke. */
const DEEP = { tap: 0.15, stroke: 0.24 } as const;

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
  /** A stroke of the spade no step has dug yet: how deep a step of it goes, and all of a tap. */
  const spade = { from: d.vec2f(9, 9), to: d.vec2f(9, 9), stroke: 0, tap: 0 };
  /** Whether the pointer was on land, so the stroke goes on from there. */
  let digging = false;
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
    const { button } = story.stage;
    for (const across of [-0.4, -0.13, 0.13, 0.4]) {
      const y = DONE.y + Math.cos(button) * DONE.tall;
      if (near(DONE.x + across, y, DONE.z + Math.sin(button) * DONE.tall, 0.27)) return 'done';
    }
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
      // What a jittery tap has taken hold of already
      const hit = grip ?? pick();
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
        spade.tap = DEEP.tap;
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
        digging = false;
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
        if (at) spade.to = d.vec2f(at[0]!, at[2]!);
        if (at && !digging) spade.from = d.vec2f(spade.to);
        digging = at !== undefined;
        if (at) spade.stroke = DEEP.stroke;
      } else if (typeof grip === 'object') {
        if (grip.state === 'set') grip.state = 'pulled';
        wanted = atDepth(DAM.z + 0.55);
      }
    },
    end() {
      if (grip === 'done' && story.stage.lit > 0) story.pressDone();
      if (typeof grip === 'object' && grip.state === 'pulled') {
        const up = Math.max(moved[1]! * 0.7, 0.4);
        // Back over the lake, or off the bar in front of the dam
        const out = grip.position[0] + moved[0]! * 0.2 < BASIN ? -0.9 : 1;
        logs.free(grip, [moved[0]! * 0.7, up, out], moved[0]! * -1.5);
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
      const deep = Math.max(spade.stroke, spade.tap / Math.max(steps, 1));
      if (steps > 0) {
        spade.stroke = 0;
        spade.tap = 0;
        spade.from = d.vec2f(spade.to);
      }
      return { dig: stroke, spade: d.vec2f(0.16, deep) };
    },
  };
}
