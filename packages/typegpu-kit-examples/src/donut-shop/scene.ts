import {
  cameras,
  passes,
  targets,
  text,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import { mat4, vec3n } from 'wgpu-matrix';
import type { ExampleScene, Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import type { Bound } from '../ui.ts';
import { createKitchen } from './audio.ts';
import { createApp, layoutOf, type Layout } from './app.ts';
import { FLAVOURS, type Flavour } from './cues.ts';
import { createCrumbs, LETTERS } from './crumbs.ts';
import { BITES, createDonut } from './donut.ts';
import { CAPACITY, createFit, SAMPLES } from './fit.ts';
import { createIcing } from './icing.ts';
import { createPrint } from './print.ts';
import { placeBox, placeScooter, placeTown } from './props.ts';
import { createSolids } from './solids.ts';
import { createSprinkles, SPRINKLES } from './sprinkles.ts';
import { createStory } from './story.ts';
import { TALL } from './strokes.ts';
import { meet, toOwn, type Point } from './torus.ts';
import type { ui } from './ui.ts';

/** The camera's distance from what it looks at. */
const AWAY = 9;
/** Screen speed of a drag, in screens a second, that spins the donut once a second. */
const SPIN = 5;

export interface SceneOptions {
  readonly font: Baked;
}

const lookOf = (color: readonly [number, number, number], old: boolean) => ({
  page: d.vec3f(...color),
  classic: old ? 1 : 0,
});

/** donut.c, delivered: a donut iced, eaten and driven off as characters fitted by their shape. */
export async function createScene(
  root: Scope,
  surface: Surface,
  options: SceneOptions,
): Promise<ExampleScene<typeof ui> & { readonly ui: Bound<typeof ui> }> {
  const values = {
    /** Rows of characters over the donut. */
    rows: 28,
    flavour: 'strawberry' as Flavour,
    match: 'shape' as 'shape' | 'brightness',
    contrast: 1.5,
    /** How much colour the paper takes. */
    tint: 0.5,
    speed: 1,
    sound: true,
  };

  let layout: Layout = layoutOf(surface.width, surface.height, surface.pixelRatio);
  /** A cell in pixels, and the grid. */
  const cell = { width: 1, height: 1 };
  const grid = { columns: 1, rows: 1 };
  /** The samples behind the grid. */
  const size = { width: SAMPLES.across, height: SAMPLES.down };
  const fitGrid = () => {
    if (
      layout.width !== surface.width ||
      layout.height !== surface.height ||
      layout.pixelRatio !== surface.pixelRatio
    )
      layout = layoutOf(surface.width, surface.height, surface.pixelRatio);
    const { width, height, unit } = layout;
    const least = Math.sqrt((width * height) / (CAPACITY * 0.9) / TALL);
    cell.width = Math.max(
      Math.min(6 * layout.pixelRatio, unit / 6),
      Math.ceil(least),
      Math.round((unit * 3.12) / values.rows / TALL),
    );
    cell.height = cell.width * TALL;
    grid.columns = Math.ceil(width / cell.width);
    grid.rows = Math.ceil(height / cell.height);
    size.width = grid.columns * SAMPLES.across;
    size.height = grid.rows * SAMPLES.down;
  };
  fitGrid();

  const behind = targets.create(root, size, {
    color: { format: 'rgba16float', sampled: true },
    depth: targets.DEPTH,
  });
  const view = cameras.custom(root);
  const icing = createIcing(root);
  const donut = createDonut(root, icing);
  const solids = createSolids(root, { boxes: 160, balls: 340 });
  const counter = passes.create(root, {
    color: behind.color,
    depth: behind.depth,
    camera: view,
    label: 'counter',
  });
  counter.add(donut.drawing, ...solids.drawings);

  const fit = createFit(root, behind.color);
  const printer = createPrint(root, fit, { letters: LETTERS + SPRINKLES });
  const app = createApp(root, text.font(root, options.font));
  const page = passes.create(root, { color: surface, label: 'page' });
  page.add(printer.page, printer.loose, app.drawing);
  fit.say(['$ cc donut.c -o donut', '$ ./donut']);

  const kitchen = createKitchen();
  const crumbs = createCrumbs();
  const sprinkles = createSprinkles();
  const spot: Point = [0, 0, 0];
  /** The middle of the picture, in pixels, which the characters grow about, and how much. */
  const middle = { x: 0, y: 0, print: 1 };
  /** Where a point of the world is on the screen, in pixels. */
  const onScreen = (at: ArrayLike<number>) => {
    view.project(at, spot);
    const x = ((spot[0] + 1) / 2) * grid.columns * cell.width;
    const y = ((1 - spot[1]) / 2) * grid.rows * cell.height;
    return {
      x: middle.x + (x - middle.x) * middle.print,
      y: middle.y + (y - middle.y) * middle.print,
    };
  };
  const story = createStory(sprinkles, {
    crumbs(at, count, push) {
      const { x, y } = onScreen(at);
      const [r, g, b] = story.color;
      const colors: Point[] = [
        [r * 0.85, g * 0.6, b * 0.7],
        story.color,
        [0.82, 0.45, 0.14],
        [0.58, 0.27, 0.08],
        [0.98, 0.74, 0.36],
      ];
      crumbs.burst(x, y, layout.unit * state.shot.zoom, cell.height, count, push, colors);
    },
    splash(at) {
      const { x, y } = onScreen(at);
      const tall = cell.height * state.shot.print;
      crumbs.burst(x, y, layout.unit, tall, 60, 1.15, [story.color]);
    },
    sound: (name) => kitchen.play(name),
  });
  const { state } = story;
  await root.compile();

  const projection = mat4.create();
  const looking = mat4.create();
  const eye: Point = [0, 0, 0];
  const point = () => {
    const width = grid.columns * cell.width;
    const height = grid.rows * cell.height;
    middle.x = surface.width / 2 + (layout.x - surface.width / 2) * state.shot.aside;
    middle.y = layout.y;
    middle.print = state.shot.print;
    // The grid grows about the middle, so what it samples grows less than what is seen
    const reach = (layout.unit * AWAY * state.shot.zoom) / state.shot.print;
    const [near, far] = [1, 40];
    projection.fill(0);
    projection[0] = (2 * reach) / width;
    projection[5] = (2 * reach) / height;
    projection[8] = 1 - (2 * middle.x) / width;
    projection[9] = (2 * middle.y) / height - 1;
    projection[10] = far / (near - far);
    projection[11] = -1;
    projection[14] = (far * near) / (near - far);
    vec3n.set(0, Math.sin(state.shot.pitch) * AWAY, Math.cos(state.shot.pitch) * AWAY, eye);
    vec3n.add(eye, state.shot.focus, eye);
    view.write(mat4.lookAt(eye, state.shot.focus, [0, 1, 0], looking), projection);
  };

  // The hand: over the donut it pours or bites, beside it it spins or scatters
  const ray = { origin: [0, 0, 0] as Point, direction: [0, 0, 0] as Point };
  const under = (x: number, y: number) => {
    const across =
      (middle.x + (x * surface.width - middle.x) / middle.print) / (grid.columns * cell.width);
    const down =
      (middle.y + (y * surface.height - middle.y) / middle.print) / (grid.rows * cell.height);
    view.ray(across * 2 - 1, 1 - down * 2, ray);
    const at = meet(story.state.pose, ray.origin, ray.direction);
    return at && !story.eaten(toOwn(story.state.pose, at)) ? at : undefined;
  };
  /** Sends the order, and ends what the hand is doing. */
  const send = () => {
    stroke = 'none';
    story.send();
  };
  let stroke: 'none' | 'pour' | 'spin' = 'none';
  let lastX = 0;
  let turned = 0;
  const pointing: Pointing = {
    move(x, y) {
      story.lean(x - layout.x / surface.width, y - layout.y / surface.height);
    },
    leave() {
      story.lean(0, 0);
    },
    press(x, y) {
      kitchen.start();
      // A tap on the delivery brings a new donut, to start with sprinkles
      const at = story.away ? undefined : under(x, y);
      if (at) story.bite(at);
      else {
        if (story.away) {
          story.scatter([0, 0, 0]);
          return;
        }
        const { origin, direction } = ray;
        const t = -origin[1] / direction[1];
        story.scatter([origin[0] + direction[0] * t, 0, origin[2] + direction[2] * t]);
      }
    },
    drag(x, y, start) {
      if (!start && stroke === 'none') return;
      const at = under(x, y);
      if (start) {
        kitchen.start();
        stroke = at ? 'pour' : 'spin';
        lastX = x;
      }
      if (stroke === 'pour') story.pour(at);
      else turned += (x - lastX) * SPIN;
      lastX = x;
    },
    end() {
      stroke = 'none';
      story.pour(undefined);
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      rows: { label: 'letters over the donut', min: 18, max: 80, step: 1 },
      flavour: { options: Object.keys(FLAVOURS) as Flavour[] },
      match: { label: 'match letters by', options: ['shape', 'brightness'] },
      contrast: { label: 'edge contrast', min: 1, max: 4, step: 0.1 },
      tint: { label: 'paper colour', min: 0, max: 1, step: 0.05 },
      speed: { min: 0.2, max: 2, step: 0.05 },
      sound: {},
    },
    write() {
      story.flavour = values.flavour;
      kitchen.on = values.sound;
    },
    actions: { 'send it': () => send() },
  };

  const own: Point = [0, 0, 0];
  const axes = { right: d.vec3f(), up: d.vec3f(), ahead: d.vec3f() };
  const down: Point = [0, 0, 0];
  const towards: Point = [0, 0, 0];
  const bites = Array.from({ length: BITES }, () => d.vec4f());
  let comparing = false;
  let runs = 0;

  /** Uploads where everything is now. */
  const upload = (dt: number, steps: number) => {
    const { pose, iris } = state;
    for (const [name, way] of [
      ['right', [1, 0, 0]],
      ['up', [0, 1, 0]],
      ['ahead', [0, 0, 1]],
    ] as const)
      vec3n.transformQuat(way, pose.turn, axes[name]);
    for (let k = 0; k < story.bites.length; k++) bites[k] = d.vec4f(...story.bites[k]!);
    donut.body.write({
      ...axes,
      centre: d.vec3f(...pose.centre),
      scale: pose.scale,
      tube: state.tube,
      planet: state.planet ? 1 : 0,
      shadow: state.shadow,
      hollow: state.box.shown ? 0 : 1,
      left: d.vec4f(...state.left),
      bitten: state.planet ? 0 : story.bites.length,
      bites,
      spout: d.vec3f(...state.spout),
      landing: d.vec3f(...state.landing),
      stream: state.stream,
      pouring: d.vec3f(...story.color),
      seconds: runs,
    });

    vec3n.set(pose.centre[0], pose.centre[1] - 1, pose.centre[2], down);
    vec3n.normalize(toOwn(pose, down, down), down);
    icing.flow.write({
      gravity: d.vec3f(...down),
      dt: dt / steps,
      pour: d.vec3f(...toOwn(pose, state.landing, own)),
      width: 0.34,
      color: d.vec3f(...story.color),
      rate: state.rate,
      runny: state.runny,
      keep: story.takeWipe() ? 0 : 1,
    });

    const centre = onScreen(iris.centre);
    const far = Math.hypot(surface.width, surface.height) * 1.05;
    fit.print.write({
      cell: d.vec2f(cell.width * middle.print, cell.height * middle.print),
      grid: d.vec2u(grid.columns, grid.rows),
      centre: d.vec2f(centre.x, centre.y),
      radius: iris.open >= 1 ? 1e6 : far * iris.open ** 1.7,
      shape: comparing || values.match === 'brightness' ? 0 : 1,
      inside: lookOf(iris.inside, iris.insideOld),
      outside: lookOf(iris.outside, iris.outsideOld),
      crisp: values.contrast,
      origin: d.vec2f(middle.x * (1 - middle.print), middle.y * (1 - middle.print)),
      tint: values.tint,
    });

    solids.clear();
    printer.clear();
    const { pitch, zoom } = state.shot;
    vec3n.set(0, Math.sin(pitch), Math.cos(pitch), towards);
    if (!state.planet) {
      if (state.box.shown && state.box.walls > 0.2) sprinkles.place(solids, pose);
      else sprinkles.print(printer, pose, towards, layout.unit * zoom, onScreen);
    } else {
      placeTown(solids, pose);
      if (state.scooter.size > 0.05) placeScooter(solids, state.scooter, state.seconds, state.meal);
    }
    if (state.box.shown && state.box.size > 0.02)
      placeBox(solids, state.box, state.box.walls, state.box.lid);
    solids.flush();
    crumbs.place(printer, app.area.top, app.area.right);
    printer.flush();
    app.write(state.says, layout);
    app.show(state.typed, iris.insideOld ? 0 : iris.open, state.shot.print);
  };

  root.add({ destroy: () => kitchen.destroy() });

  return {
    settings,
    pointing,
    ui: {
      counter: {
        compare: { press: () => void (comparing = true), release: () => void (comparing = false) },
        send: { press: () => send() },
      },
    },

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.1) * values.speed;
      runs += dt;
      fitGrid();
      behind.fit();
      if (stroke !== 'none') story.hold();
      if (stroke === 'spin' || turned) story.spin(turned, dt);
      turned = 0;
      story.update(dt);
      if (!state.planet && sprinkles.step(dt, state.pose, story.eaten)) kitchen.play('land');
      kitchen.pour(state.rate > 0 ? 1 : 0);
      point();
      crumbs.step(dt, layout.unit, surface.height);
      const steps = icing.stepsOf(dt);
      upload(dt, steps);

      if (state.flows) {
        const film = frame.encoder.beginComputePass();
        icing.prepare(film, steps);
        film.end();
      }
      counter.record(frame, { discard: ['depth'] });
      const fitting = frame.encoder.beginComputePass();
      fit.prepare(fitting, grid.columns, grid.rows);
      fitting.end();
      page.record(frame);
    },
  };
}
