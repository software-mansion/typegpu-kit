import {
  bloom,
  finish,
  lighting,
  passes,
  shading,
  targets,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createDiorama } from './diorama.ts';
import { createDirector, TICK, type Ticket } from './director.ts';
import { createHand } from './hand.ts';
import { createPaper, SHEETS } from './paper.ts';
import { TASKS } from './pictures.ts';
import { createPrinter } from './printer.ts';
import { smooth } from './room.ts';
import { PADDED, SPACING } from './sheet.ts';
import { createView, TALL } from './view.ts';

const HDR = 'rgba16float';
const SAMPLES = 4;
/** Share of the view between dots at a middle tone, and the least in pixels. */
const GRID = { share: 1 / 115, least: 3.7 };

const { sin, min, max } = Math;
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
  const { view, look } = camera;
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
  const listed = TASKS.filter(({ finale }) => !finale).length;
  const paper = createPaper(
    root,
    TASKS.map(({ title, finale }, k) => ({ title, count: finale ? '' : `${k + 1}/${listed}` })),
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

  const sight = {
    origin: [0, 0, 0] as [number, number, number],
    direction: [0, 0, 0] as [number, number, number],
  };
  const shown = { width: 0, height: 0 };

  const hand = createHand(camera, director, audio);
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
      const { finale, draw: picture } = TASKS[ticket.task]!;
      const { finished, torn } = ticket;
      // The pen strikes out what is torn off, and ticks the last ticket by itself
      const ticked = finale
        ? min(max(finished - 1, 0) * 2.2, 0.45)
        : torn > 0 && finished > 0
          ? (torn - TICK) * 2.2
          : 0;
      // A room seen edge on or from behind closes
      const deep = values.depth * smooth(sheet.facing(eye) * 3.5);
      paper.put(k, {
        length,
        printed,
        head: state.head,
        way: ticket === state.current && director.printing() ? way : 0,
        open: max(ticket.depth.value, 0) * deep,
        reach: max(ticket.reach.value, 0) * deep,
        done: ticked,
        task: ticket.task,
        torn: ticket.torn > 0 ? 1 : 0,
      });
      diorama.pen.begin(k);
      picture(diorama.pen, {
        time: finished + (finished > 0 ? torn : 0),
        look: ticket === state.held ? hand.at : look,
        pull: ticket.pull,
        done: finished > 0 ? torn : 0,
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

  return {
    settings,
    pointing: hand.pointing,

    frame(frame: Frame) {
      const { dt } = frame;
      screen.fit();
      hand.update(dt);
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
