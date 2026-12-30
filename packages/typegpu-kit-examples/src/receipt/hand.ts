// The hand of whoever is there: it looks around, flicks, pulls and tears the paper, and presses
// the button

import { clock } from '@typegpu/kit';
import type { Pointing } from '../contract.ts';
import type { Audio } from './audio.ts';
import type { Director, Ticket } from './director.ts';
import { BUTTON } from './printer.ts';
import { smooth } from './room.ts';
import type { Vec3 } from './sheet.ts';
import type { View } from './view.ts';

const { min, max, abs, hypot } = Math;
const within = (x: number, low: number, high: number) => min(max(x, low), high);

/** How far toward the eye a pull brings the paper. */
const ARM = 0.35;

export function createHand({ view, pointer }: View, director: Director, audio: Audio) {
  const { state } = director;
  const origin: [number, number, number] = [0, 0, 0];
  const direction: [number, number, number] = [0, 0, 0];
  /** Where it holds the paper, from -1 to 1. */
  const at: [number, number] = [0, 0];
  /** The plane it moves in, where that was as it took the paper, and how far it has moved since. */
  let plane = 0;
  let taken = 0;
  let pulled = 0;

  /** Sends the ray through a point of the view, from -1 to 1. */
  const cast = (x: number, y: number) => {
    view.rayAt((x + 1) / 2, (y + 1) / 2, { origin, direction });
  };
  /** The nearest ticket under the ray. */
  const pick = () => {
    let best: { ticket: Ticket; hit: NonNullable<ReturnType<Ticket['sheet']['hit']>> } | undefined;
    for (const ticket of director.tickets) {
      if (!ticket.alive) continue;
      const hit = ticket.sheet.hit(origin, direction);
      if (hit && (!best || hit.distance < best.hit.distance)) best = { ticket, hit };
    }
    return best;
  };
  /** How far along the ray the button is. */
  const button = () => {
    const [x, y, z] = BUTTON.at;
    const t = (y - origin[1]) / direction[1];
    const off = hypot(origin[0] + direction[0] * t - x, origin[2] + direction[2] * t - z);
    return t > 0 && off < BUTTON.radius ? t : Infinity;
  };
  const point = (x: number, y: number) => {
    pointer.x = x;
    pointer.y = y;
  };
  const letGo = () => {
    if (state.held) state.held.sheet.state.grab = undefined;
    state.held = undefined;
  };
  const take = () => {
    const found = pick();
    if (!found) return;
    const { ticket, hit } = found;
    plane = taken = hit.point[2];
    pulled = 0;
    state.held = ticket;
    ticket.sheet.state.grab = { s: hit.s, x: hit.x, target: hit.point, grip: 0.5 };
    audio.play('grab');
  };

  const pointing: Pointing = {
    move(x, y) {
      state.idle = 0;
      if (pointer.over) {
        state.gust[0] += (x - pointer.x) * 9;
        state.gust[1] -= (y - pointer.y) * 4;
        state.gust[2] -= abs(x - pointer.x) * 5;
      }
      point(x, y);
      pointer.over = true;
    },
    leave() {
      pointer.over = false;
    },
    press(x, y) {
      state.idle = 0;
      audio.wake();
      cast(x * 2 - 1, y * 2 - 1);
      const found = pick();
      // A tap flicks the paper, unless the button is before it
      if (button() < (found?.hit.distance ?? Infinity)) director.skip();
      else found?.ticket.sheet.flick([direction[0] * 2, 0.4, direction[2] * 3.4], 1 / 120);
    },
    drag(x, y, start) {
      state.idle = 0;
      audio.wake();
      const [px, py] = [x * 2 - 1, y * 2 - 1];
      if (start) {
        letGo();
        cast(px, py);
        take();
      } else if (state.held) {
        pulled = min(pulled + hypot(px - at[0], py - at[1]) * 0.9, 1);
      }
      at[0] = px;
      at[1] = py;
      if (!state.held) pointer.over = true;
      // While it holds the paper the view stays, and its next move starts from here
      if (pointer.over) point(x, y);
    },
    end: letGo,
    zoom(by) {
      state.idle = 0;
      pointer.zoom = within(pointer.zoom * by, 0.22, 1.5);
    },
  };

  return {
    pointing,
    at,

    /** Moves the paper it holds, through the view as it is now. */
    update(dt: number) {
      const { held } = state;
      const grab = held?.sheet.state.grab;
      if (!grab) return;
      // It comes toward the eye as it pulls, as an arm does
      plane += (taken + (ARM - taken) * pulled - plane) * clock.ease(dt, 6);
      // A ticket torn off stays in view, even as the hand goes to the edge
      const loose = smooth(held.torn / 0.4);
      cast(
        at[0] + (within(at[0], -0.5, 0.5) - at[0]) * loose,
        at[1] + (within(at[1], -0.42, 0.4) - at[1]) * loose,
      );
      const t = (plane - origin[2]) / min(direction[2], -0.05);
      const target: Vec3 = [origin[0] + direction[0] * t, origin[1] + direction[1] * t, plane];
      grab.target = target;
    },
  };
}
