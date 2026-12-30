import {
  bloom,
  clock,
  finish,
  lighting,
  passes,
  shading,
  targets,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createDiorama } from './diorama.ts';
import { createDirector, TICK, type Ticket } from './director.ts';
import { createPaper, SHEETS, STATE } from './paper.ts';
import { TASKS } from './pictures.ts';
import { BUTTON, createPrinter } from './printer.ts';
import { smooth } from './room.ts';
import { PADDED, SPACING, type Vec3 } from './sheet.ts';
import { createView, TALL } from './view.ts';

const HDR = 'rgba16float';
const SAMPLES = 4;
/** Share of the view between dots at a middle tone, and the least in pixels. */
const GRID = { share: 1 / 115, least: 3.7 };

const { sin, min, max, abs, hypot } = Math;
export interface SceneOptions {
  /** The task on the paper as it starts, from 0. Default 0. */
  readonly first?: number;
}

/** A to-do list on a receipt printer, whose 1-bit pictures turn out to be rooms in the paper. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions = {}) {
  const { first = 0 } = options;
  const values = {
    /** Size of the dots, over the one that suits the view. */
    dots: 1,
    /** 0 inks darker tones with bigger dots, 1 with more of them. */
    stipple: 0.45,
    /** How deep the pictures are. */
    depth: 1,
    /** Seconds a ticket stays. */
    stay: 3.5,
    sound: true,
  };

  const audio = createAudio(() => values.sound);
  const director = createDirector({ slots: SHEETS, first, cue: audio.play });
  root.add({ destroy: audio.destroy });

  const screen = targets.create(root, surface, {
    color: { format: HDR, samples: SAMPLES },
    depth: { format: 'depth24plus-stencil8', samples: SAMPLES },
    hdr: { format: HDR, sampled: true },
  });
  const camera = createView(root, surface, director);
  const { view, pointer, look } = camera;
  const light = lighting.create(root, {
    settings: {
      sunDirection: [-0.62, 0.72, 0.66],
      sunColor: [1, 0.86, 0.66],
      sunIntensity: 2.5,
      skyTop: [0.62, 0.56, 0.6],
      skyBottom: [0.5, 0.3, 0.16],
      skyIntensity: 0.62,
    },
    shading: { sunShadow: shading.softSun(0.09) },
    shadow: { extent: 5.2, center: [0, 0.2, -0.6], reach: 6 },
  });
  const paper = createPaper(
    root,
    TASKS.map(({ title }) => title),
  );
  const diorama = createDiorama(root, paper);
  const printer = createPrinter(root);

  const scene = passes
    .create(root, {
      color: screen.color,
      resolve: screen.hdr,
      depth: screen.depth,
      camera: view,
    })
    .pipe(light.inject());
  scene.add(...printer.drawings, paper.drawing, diorama.drawing);
  light.shadow.add(...printer.casters, paper.drawing);
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.6 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    settings: { vignette: 0.3 },
  });
  await root.compile();

  const ray = {
    origin: [0, 0, 0] as [number, number, number],
    direction: [0, 0, 0] as [number, number, number],
  };
  /** The plane the hand moves in, through where it took the paper and facing the eye. */
  let plane = 0;
  /** Where it was then, and how far the hand has moved since, from 0 to 1. */
  let taken = 0;
  let pulled = 0;
  /** Where the hand that holds the paper is, for the picture to look at. */
  const hand: [number, number] = [0, 0];
  const sight = {
    origin: [0, 0, 0] as [number, number, number],
    direction: [0, 0, 0] as [number, number, number],
  };
  const shown = { width: 0, height: 0 };

  const touch = () => {
    director.state.idle = 0;
  };

  const order = director.tickets.map((_, k) => k);
  /** How far a ticket is toward the eye. */
  const toEye = ({ sheet }: Ticket) => {
    const [x, , z] = sheet.middle();
    return z * Math.cos(view.pose.yaw) + x * sin(view.pose.yaw);
  };

  const draw = () => {
    const { tickets, state } = director;
    view.rayAt(0.5, 0.5, sight);
    const eye = sight.origin;
    diorama.clear();
    tickets.forEach((ticket, k) => {
      paper.shown[k] = ticket.alive;
      if (!ticket.alive) return;
      const { sheet } = ticket;
      sheet.write(paper.points, k * PADDED * 2 * 4);
      const { printed, way } = director.print(ticket);
      const length = ticket.torn > 0 ? (sheet.state.rows - 1) * SPACING : sheet.state.feed + 0.02;
      const o = k * STATE;
      // A room seen edge on or from behind closes
      const deep = values.depth * smooth(sheet.facing(eye) * 3.5);
      paper.states[o] = length;
      paper.states[o + 1] = printed;
      paper.states[o + 2] = state.head;
      paper.states[o + 3] = ticket === state.current && director.printing() ? way : 0;
      paper.states[o + 4] = max(ticket.depth.value, 0) * deep;
      paper.states[o + 5] = max(ticket.reach.value, 0) * deep;
      paper.states[o + 6] = ticket.torn > 0 && ticket.finished > 0 ? (ticket.torn - TICK) * 2.2 : 0;
      paper.states[o + 7] = ticket.task;
      paper.states[o + 8] = ticket.torn > 0 ? 1 : 0;
      diorama.pen.begin(k);
      TASKS[ticket.task]!.draw(diorama.pen, {
        time: ticket.finished + (ticket.finished > 0 ? ticket.torn : 0),
        look: ticket === state.held ? hand : look,
        pull: ticket.pull,
        done: ticket.finished > 0 ? ticket.torn : 0,
        sway: ticket.sway.value,
      });
      diorama.take(k);
    });
    order.sort((a, b) => toEye(tickets[a]!) - toEye(tickets[b]!));
    diorama.flush(order);
    paper.flush();
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      dots: { min: 0.6, max: 3, step: 0.05, label: 'dot size' },
      stipple: { min: 0, max: 1, step: 0.05 },
      depth: { min: 0, max: 1.6, step: 0.05 },
      stay: { min: 1, max: 12, step: 0.1, label: 'seconds a task' },
      sound: {},
    },
    write() {
      director.state.stay = values.stay;
      shown.height = 0;
    },
    actions: { 'next task': director.skip },
  };

  const cast = (x: number, y: number) => {
    view.rayAt(x, y, { origin: ray.origin, direction: ray.direction });
  };
  const onPlane = (): Vec3 => {
    const { origin, direction } = ray;
    const t = (plane - origin[2]) / min(direction[2], -0.05);
    return [origin[0] + direction[0] * t, origin[1] + direction[1] * t, plane];
  };
  /** The nearest ticket under the ray. */
  const pick = () => {
    let best: { ticket: Ticket; hit: NonNullable<ReturnType<Ticket['sheet']['hit']>> } | undefined;
    for (const ticket of director.tickets) {
      if (!ticket.alive) continue;
      const hit = ticket.sheet.hit(ray.origin, ray.direction);
      if (hit && (!best || hit.distance < best.hit.distance)) best = { ticket, hit };
    }
    return best;
  };
  const hold = (x: number, y: number) => {
    hand[0] = x * 2 - 1;
    hand[1] = y * 2 - 1;
  };
  const letGo = () => {
    const { held } = director.state;
    if (held) held.sheet.state.grab = undefined;
    director.state.held = undefined;
  };

  const pointing: Pointing = {
    move(x, y) {
      touch();
      if (pointer.over) {
        director.state.gust[0] += (x - pointer.x) * 9;
        director.state.gust[1] -= (y - pointer.y) * 4;
        director.state.gust[2] -= abs(x - pointer.x) * 5;
      }
      pointer.x = x;
      pointer.y = y;
      pointer.over = true;
    },
    leave() {
      pointer.over = false;
    },
    press(x, y) {
      touch();
      audio.wake();
      cast(x, y);
      const { origin, direction } = ray;
      const t = (BUTTON.at[1] - origin[1]) / direction[1];
      const off = hypot(
        origin[0] + direction[0] * t - BUTTON.at[0],
        origin[2] + direction[2] * t - BUTTON.at[2],
      );
      if (t > 0 && off < BUTTON.radius) {
        director.skip();
        return;
      }
      const at = pick();
      // A tap flicks the paper
      if (at) at.ticket.sheet.flick([direction[0] * 2, 0.4, direction[2] * 3.4], 1 / 120);
    },
    drag(x, y, start) {
      touch();
      audio.wake();
      cast(x, y);
      const { state } = director;
      if (start) {
        letGo();
        const at = pick();
        if (at) {
          plane = at.hit.point[2];
          taken = plane;
          pulled = 0;
          hold(x, y);
          state.held = at.ticket;
          at.ticket.sheet.state.grab = {
            s: at.hit.s,
            x: at.hit.x,
            target: at.hit.point,
            grip: 0.5,
          };
          audio.play('grab');
        }
      }
      if (state.held) {
        pulled = min(pulled + hypot(x * 2 - 1 - hand[0], y * 2 - 1 - hand[1]) * 0.9, 1);
        hold(x, y);
        // Its next move starts from here, not from where it took the paper
        if (pointer.over) [pointer.x, pointer.y] = [x, y];
      } else {
        pointer.x = x;
        pointer.y = y;
        pointer.over = true;
      }
    },
    end: letGo,
    zoom(by) {
      touch();
      pointer.zoom = min(max(pointer.zoom * by, 0.22), 1.5);
    },
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const { dt } = frame;
      screen.fit();
      const { grab } = director.state.held?.sheet.state ?? {};
      if (grab) {
        // The hand comes toward the eye as it pulls, as an arm does
        plane += (taken + (0.35 - taken) * pulled - plane) * clock.ease(dt, 6);
        // A ticket in the hand stays in view, even as the hand goes to the edge
        const loose = smooth(director.state.held!.torn / 0.4);
        const x = hand[0] + (min(max(hand[0], -0.5), 0.5) - hand[0]) * loose;
        const y = hand[1] + (min(max(hand[1], -0.42), 0.4) - hand[1]) * loose;
        cast((x + 1) / 2, (y + 1) / 2);
        grab.target = onPlane();
      }
      director.update(dt);
      camera.update(dt);
      draw();
      const { state } = director;
      printer.write(state.head, state.pressed, director.printing() ? 1 : 0.12, state.jolt);

      const { width, height } = surface;
      if (shown.width !== width || shown.height !== height) {
        shown.width = width;
        shown.height = height;
        const across = min(height, width * 1.35);
        diorama.look.write({
          spacing: max(across * GRID.share, GRID.least) * values.dots,
          stipple: values.stipple,
          line: max(across / 620, 0.9),
          pixel: TALL / height,
        });
      }

      light.shadow.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
