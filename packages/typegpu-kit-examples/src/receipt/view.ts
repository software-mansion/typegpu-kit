// Points the camera: round the open picture and into it by itself, and after the pointer

import { cameras, clock, type Scope, type Surface } from '@typegpu/kit';
import type { Director } from './director.ts';
import { TASKS } from './pictures.ts';
import { smooth } from './room.ts';

const FOV = 0.62;
/** Height of the view a unit away. */
export const TALL = 2 * Math.tan(FOV / 2);
/** What the view must hold: from below the printer's button to over the paper, and past its sides. */
const VIEW = { middle: 0.53, height: 1.62, width: 1.14 };
/** The middle of the picture, where the camera dives. */
const PICTURE = 0.62;
/** Width of the paper with a margin, which the camera keeps in view as it dives. */
const PAPER_WIDE = 1.02;

const { sin, min, max } = Math;

/** How far a ticket is held up, by the seconds since it was torn. */
const raised = (torn: number) => smooth(torn / 0.3) * (1 - smooth((torn - 1.7) / 0.5));

export type View = ReturnType<typeof createView>;

export function createView(root: Scope, surface: Surface, director: Director) {
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, VIEW.middle, 0],
    distance: 3,
    yaw: 0,
    pitch: 0.15,
    fov: FOV,
    near: 0.1,
    far: 30,
    damping: 7,
  });
  /** The pointer, when it is over the canvas, and how far the wheel has zoomed. */
  const pointer = { x: 0.5, y: 0.5, over: false, zoom: 1 };
  /** Where the pictures look, from -1 to 1. */
  const look: [number, number] = [0, 0];

  const update = (dt: number) => {
    const { goal } = view;
    const { current, time, idle } = director.state;
    const { width, height } = surface;
    const far = max(VIEW.height / TALL, VIEW.width / TALL / (width / height));
    const woken = current.open && current.torn === 0 ? current.finished : 0;
    const mine = smooth((idle - 1.5) / 1.5);
    const active = 1 - mine;
    // On a phone held upright the paper has no room to spare
    const narrow = 1 - smooth((width / height - 0.6) / 0.6);
    // By itself the view swings round the open picture and dives into it
    const side = current.task % 2 ? -1 : 1;
    const swung = 0.4 * min(width / height + 0.1, 1);
    const t = max(woken - 0.3, 0);
    const swing = woken > 0 ? side * swung * sin(t * 1.6) : 0.05 * sin(time * 0.7);
    const dive = woken > 0 ? smooth((t - 0.4) / 0.8) * (1 - smooth((t - 3.1) / 0.5)) : 0;
    // First right up to the dots, as what is nearest comes out
    const close = woken > 0 ? smooth((t - 0.45) / 0.75) * (1 - smooth((t - 1.55) / 0.7)) : 0;
    // A ticket torn off is held up in view while it is ticked
    let lift = 0;
    let back = 0;
    let aside = 0;
    for (const ticket of director.tickets) {
      if (!ticket.alive) continue;
      const up = raised(ticket.torn);
      lift = max(lift, up);
      // One in the hand stays under the hand, so the view backs off instead
      const held = ticket === director.state.held;
      back = max(back, up * (held ? 0.3 : 0.08 + 0.34 * narrow));
      if (!held) aside += up * ticket.sheet.middle()[0];
    }
    // The view recoils as something lands on the glass
    const since = woken - (TASKS[current.task]!.hit ?? Infinity);
    const knock = since > 0 ? smooth(since / 0.06) * max(1 - since / 0.4, 0) : 0;
    const px = pointer.over ? (pointer.x - 0.5) * 2 : 0;
    const py = pointer.over ? (pointer.y - 0.5) * 2 : 0;
    goal.yaw = swing * mine + px * 0.5 * active;
    goal.pitch = 0.13 + 0.05 * dive * mine + py * 0.16 * active;
    // While it prints, the view starts at the blade and backs off as the paper grows
    const grown =
      woken > 0 ? 1 : smooth(current.torn > 0 ? 1 : current.sheet.state.feed / 1.1 + lift);

    const deepest = max(0.6, PAPER_WIDE / ((far * TALL * width) / height));
    const dived = 1 - ((1 - deepest) * dive + (0.13 - 0.03 * narrow) * close) * mine;
    const started = 1 - 0.3 * (1 - grown) * mine;
    const near = dived * started * (1 + back + 0.13 * knock * mine);
    if (mine === 1) pointer.zoom += (1 - pointer.zoom) * clock.ease(dt, 0.8);
    goal.distance = far * near * pointer.zoom;
    const into = min(max(1 - near * pointer.zoom, 0) * 1.7, 1) * grown;
    goal.target[0] = 0.06 * close * mine + (0.75 + 0.35 * narrow) * aside;
    goal.target[1] =
      VIEW.middle +
      (PICTURE - VIEW.middle) * into -
      0.3 * (1 - grown) * mine -
      0.065 * close * mine +
      0.26 * lift -
      0.08 * narrow;
    view.update(dt);

    const lx = pointer.over && active > 0 ? px : sin(-view.pose.yaw) * -2;
    const ly = pointer.over && active > 0 ? py : 0;
    look[0] += (min(max(lx, -1), 1) - look[0]) * clock.ease(dt, 6);
    look[1] += (min(max(ly, -1), 1) - look[1]) * clock.ease(dt, 6);
  };

  return { view, pointer, look, update };
}
