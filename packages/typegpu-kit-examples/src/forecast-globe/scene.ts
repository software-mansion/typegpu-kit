import { cameras, passes, targets, text, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { mat4, vec3 } from 'wgpu-matrix';
import { d } from 'typegpu';
import type { Loaded } from '../assets.ts';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createActors } from './actors.ts';
import { createAudio } from './audio.ts';
import type { assets } from './assets.ts';
import { addCast } from './cast.ts';
import { createDither } from './dither.ts';
import { createFlakes } from './flakes.ts';
import { createGlass } from './glass.ts';
import { createBody } from './globe.ts';
import { createLevel } from './level.ts';
import { createModel, density, SUN_REACH } from './model.ts';
import { TABLE } from './parts.ts';
import { createBuilder } from './shapes.ts';
import { createShow } from './show.ts';
import { addPlinth, addTable, addTown } from './town.ts';
import type { Forecast } from './weather.ts';
import { createWidget } from './widget.ts';

/** Height of the picture the dots are sized for. */
const HEIGHT = 800;
const FOV = 0.46;
/** World units from the eye to what it looks at when it is closest. */
const NEAREST = 1.9;
const PITCH = 0.15;
/** World units the picture must show across and up, and the height of its middle. */
const FRAME = { width: 2.7, height: 3.06, middle: -0.41 };
/** Towards the sun: from the left, above and in front. */
const SUN = vec3.normalize([-0.62, 0.95, 0.62]);
/** How much larger the glass shows what is in it. */
const MAGNIFIES = 1.3;
const STEP = 1 / 240;

const linear = (hex: number) => srgbToLinear(hexToRgb(hex));

/** A weather widget that is a snow globe: shake it, and tomorrow's forecast changes. */
export async function createScene(
  root: Scope,
  surface: Surface,
  options: Loaded<typeof assets> & { readonly flakes?: number },
) {
  const screen = targets.create(root, surface, {
    outsideDrawn: { format: 'rgba8unorm', samples: 4, transient: true },
    outsideDepth: { format: 'depth24plus', samples: 4, transient: true },
    outside: { format: 'rgba8unorm', sampled: true },
    insideDrawn: { format: 'rgba8unorm', samples: 4, transient: true },
    insideDepth: { format: 'depth24plus', samples: 4, transient: true },
    inside: { format: 'rgba8unorm', sampled: true },
  });
  const view = cameras.custom(root);
  /** The same view, cropped to the globe, so its picture has pixels to spare for the glass. */
  const close = cameras.custom(root);
  const crop = root.createUniform(d.f32, 1);

  const build = createBuilder();
  const town = addTown(build);
  const loose = build.count;
  const cast = addCast(build);
  const plinth = build.count;
  addPlinth(build);
  const table = build.count;
  addTable(build, TABLE);

  const dither = createDither(root);
  const sheet = { level: -1 };
  const model = createModel(root, build.bytes(), build.count, dither);
  const flakes = createFlakes(root, model, {
    build,
    first: town,
    end: loose,
    count: options.flakes ?? 2400,
  });
  const font = text.font(root, options.font);
  const widget = createWidget(root, model, font);

  /** What stands in the globe now: the bones and the sun or cloud only while they show. */
  const standing = (first: number, end: number) => () => [
    [first, cast.bones] as const,
    ...(show.bones ? [[cast.bones, cast.sky] as const] : []),
    [show.look.sunUp + show.look.cloudUp > 0.01 ? cast.sky : plinth, end] as const,
  ];
  model.casting.add(model.drawing(standing(town, table)));
  const inside = passes
    .create(root, {
      camera: close,
      color: screen.insideDrawn,
      resolve: screen.inside,
      depth: screen.insideDepth,
      shared: [model.shade.map],
      clearColor: [0, 0, 0, 1],
      label: 'inside',
    })
    .pipe((cfg) => cfg.with(density, crop));
  inside.add(model.drawing(standing(0, plinth)), createLevel(model, sheet), flakes.drawing);
  const outside = passes.create(root, {
    camera: view,
    color: screen.outsideDrawn,
    resolve: screen.outside,
    depth: screen.outsideDepth,
    shared: [model.shade.map],
    clearColor: [1, 0, 0, 1],
    label: 'outside',
  });
  outside.add(
    model.drawing(() => [[plinth, build.count]]),
    ...widget.drawings,
  );
  const glass = createGlass(root, {
    model,
    outside: screen.outside,
    inside: screen.inside,
    format: surface.format,
    view,
    close,
  });
  await root.compile();

  const values = {
    /** Size of the dots. */
    dots: 1,
    /** Shakes itself while nobody touches it. */
    restless: true,
    /** Lets lightning swap the inks. */
    lightning: true,
    sound: true,
  };
  const settings: Settings<typeof values> = {
    values,
    knobs: {
      dots: { min: 0.6, max: 3, step: 0.05 },
      restless: { label: 'shakes itself' },
      lightning: { label: 'lightning flips the ink' },
      sound: {},
    },
    write: () => audio.mute(!values.sound),
    actions: { shake: () => show.shake() },
  };

  const audio = root.add(createAudio());
  const body = createBody();
  const actors = createActors();
  const show = createShow(body, widget, values);

  const eye = vec3.create();
  const target = vec3.create();
  const lookAt = mat4.identity();
  const projection = mat4.identity();
  const cropped = mat4.identity();
  const crops = mat4.identity();
  model.sunView.write(
    mat4.lookAt(vec3.mulScalar(SUN, 6), [0, 0, 0], [0, 1, 0]),
    mat4.ortho(-SUN_REACH, SUN_REACH, -SUN_REACH, SUN_REACH, 1, 11),
  );
  const up = vec3.create();
  const right = vec3.create();
  const back = vec3.create();
  const downhill = vec3.create();
  const dragged = vec3.create();
  const lastCentre = vec3.create();
  const velocity = vec3.create();
  const toEye = vec3.create();
  let debt = 0;
  let distance = 8;
  let drawn = false;
  const watched = [0, -0.2];
  /** Where the glass was last knocked, and the seconds since. */
  const knocked = vec3.create(0, 0, 1);
  let sinceKnock = 9;
  let printed: readonly (Forecast | undefined)[] = [];

  /** Turns a world direction into the globe's frame. */
  const intoGlobe = (v: ArrayLike<number>, out: Float32Array) =>
    vec3.set(vec3.dot(v, right), vec3.dot(v, up), vec3.dot(v, back), out);

  const aim = (dt: number) => {
    const aspect = surface.width / surface.height;
    // The camera watches the dog, and in a tall picture keeps the widget out from under it
    const lift = Math.max(1 - aspect, 0) * 0.5;
    const [dogX = 0, dogY = 0] = actors.dog;
    const follow = 1 - Math.exp(-dt * 3);
    watched[0]! += (dogX * 1.15 + actors.heading[0] * 0.14 - watched[0]!) * follow;
    watched[1]! += (dogY * 0.9 + 0.19 + lift - watched[1]!) * follow;
    const tall = Math.tan(FOV / 2);
    const far = Math.max(FRAME.height / 2 / tall, FRAME.width / 2 / (tall * aspect)) + 0.6;
    const nearest = NEAREST * Math.max(1, 1 / aspect);
    distance = far * (1 - show.near) + nearest * show.near;
    const { yaw, pitch } = show;
    const tilt = PITCH + pitch;
    vec3.set(body.centre[0]! * 0.25, FRAME.middle + Math.max(body.centre[1]!, 0) * 0.85, 0, target);
    vec3.lerp(
      target,
      [body.centre[0]! + watched[0]!, body.centre[1]! + watched[1]!, 0.1],
      show.near,
      target,
    );
    vec3.set(
      target[0]! + Math.sin(yaw) * Math.cos(tilt) * distance,
      target[1]! + Math.sin(tilt) * distance,
      target[2]! + Math.cos(yaw) * Math.cos(tilt) * distance,
      eye,
    );
    mat4.lookAt(eye, target, [0, 1, 0], lookAt);
    mat4.perspective(FOV, aspect, 0.2, 40, projection);
    view.write(lookAt, projection);

    // The globe's bounds in clip space, and a window of the picture's shape round them
    const seen = vec3.transformMat4(body.centre, lookAt);
    const reach = 1.03 / Math.sqrt(Math.max(seen[2]! * seen[2]! - 1, 0.2)) / tall;
    const [x, y] = [-seen[0]! / seen[2]! / tall / aspect, -seen[1]! / seen[2]! / tall];
    const half = Math.min(Math.max(reach, reach / aspect), 1);
    const slack = 1 - half;
    const cx = Math.max(-slack, Math.min(slack, x));
    const cy = Math.max(-slack, Math.min(slack, y));
    mat4.identity(crops);
    crops[0] = crops[5] = 1 / half;
    crops[12] = -cx / half;
    crops[13] = -cy / half;
    mat4.multiply(crops, projection, cropped);
    close.write(lookAt, cropped);
    crop.write(1 / half / MAGNIFIES);
  };

  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  /** Where the ray through x, y crosses the upright plane through the globe's axis. */
  const reachAt = (x: number, y: number) => {
    view.rayAt(x, y, ray);
    const t = -ray.origin[2]! / Math.min(ray.direction[2]!, -0.05);
    return [
      ray.origin[0]! + ray.direction[0]! * t,
      ray.origin[1]! + ray.direction[1]! * t,
    ] as const;
  };
  /** Whether the ray through x, y meets the glass, and where, into `knocked`. */
  const touches = (x: number, y: number) => {
    view.rayAt(x, y, ray);
    const from = vec3.sub(ray.origin, body.centre);
    const middle = -vec3.dot(from, ray.direction);
    const under = 1 - vec3.lenSq(from) + middle * middle;
    if (under < 0) return false;
    vec3.addScaled(from, ray.direction, middle - Math.sqrt(under), knocked);
    return true;
  };
  const pointing: Pointing = {
    move: (x, y) => show.lean(x - 0.5, y - 0.5),
    leave: () => show.lean(0, 0),
    press(x, y) {
      audio.wake();
      if (!touches(x, y)) return;
      audio.clink(1);
      sinceKnock = 0;
      show.tap(knocked[0]!);
    },
    drag(x, y, start) {
      audio.wake();
      show.drag(...reachAt(x, y), start);
    },
    end() {
      // A browser may allow sound only once a finger lifts
      audio.wake();
      show.release();
    },
    zoom: (by) => show.zoom(by),
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 1 / 20);
      // A tall picture has no room to go as near without cutting the widget off
      const { width, height } = surface;
      show.update(dt, Math.min(1, Math.max(0.3, (width / height) * 1.6 - 0.43)));
      debt += dt;
      while (debt >= STEP) {
        debt -= STEP;
        show.drive(STEP);
        body.step(STEP);
        if (body.landed > 0.6) {
          const hard = Math.min(body.landed / 4, 1);
          audio.thud(hard);
          audio.clink(hard * 0.5);
        }
        show.felt(STEP);
      }
      const { look } = show;
      const flash = show.flash > 0 && values.lightning ? 1 : 0;
      actors.step(dt, body, look, show.forecast.dog);
      sinceKnock += dt;
      if (show.struck) audio.thunder();
      audio.follow({ whirl: body.whirl, rain: look.rain, storm: look.lamps });
      aim(dt);

      const m = body.matrix;
      vec3.set(m[0]!, m[1]!, m[2]!, right);
      vec3.set(m[4]!, m[5]!, m[6]!, up);
      vec3.set(m[8]!, m[9]!, m[10]!, back);
      if (dt > 0 && drawn)
        vec3.scale(vec3.sub(body.centre, lastCentre, velocity), -0.6 / dt, velocity);
      vec3.copy(body.centre, lastCentre);
      drawn = true;
      intoGlobe([0, -1, 0], downhill);
      intoGlobe(velocity, dragged);
      vec3.normalize(vec3.sub(eye, body.centre, toEye), toEye);

      actors.write(body, look, show.forecast.dog, show.bones, show.shock);
      actors.writeSky(body, look, show.bones);
      sheet.level = look.level;
      model.parts.write(actors.matrices);
      const slope = [body.slosh[0].value, -body.slosh[1].value] as const;
      model.stage.write({
        sun: d.vec3f(SUN[0], SUN[1], SUN[2]),
        time: show.time,
        centre: d.vec3f(body.centre[0], body.centre[1], body.centre[2]),
        level: look.level,
        up: d.vec3f(up[0], up[1], up[2]),
        right: d.vec3f(right[0], right[1], right[2]),
        fog: look.fog,
        near: d.vec3f(toEye[0], toEye[1], toEye[2]),
        slope: d.vec2f(slope[0], slope[1]),
        wake: d.vec2f(actors.dog[0], actors.dog[2]),
        direct: look.sun,
        ambient: look.ambient,
        zenith: look.zenith,
        horizon: look.horizon,
        ground: look.ground,
        snow: look.snow,
        lamps: look.lamps,
        sunUp: look.sunUp,
        spacing: values.dots * 6.4 * (Math.min(surface.height, surface.width * 1.25) / HEIGHT),
        pixel: (2 * Math.tan(FOV / 2)) / surface.height,
        whirl: body.whirl,
        swimming: show.forecast.dog === 'swim' && !body.loose ? 1 : 0,
        flash,
        heading: d.vec2f(...actors.heading),
        wave: d.vec4f(show.source[0]!, show.source[1]!, show.source[2]!, show.spread),
        knock: d.vec4f(knocked[0]!, knocked[1]!, knocked[2]!, sinceKnock),
      });

      const stirred = Math.min(Math.max(body.whirl * 1.6 - 0.35, 0), 1);
      const compute = frame.encoder.beginComputePass();
      flakes.step(compute, {
        down: d.vec3f(downhill[0], downhill[1], downhill[2]),
        dt,
        drag: d.vec3f(dragged[0], dragged[1], dragged[2]),
        whirl: body.whirl,
        time: show.time,
        spin: body.spin,
        fall: look.fall,
        rain: look.rain * (1 - stirred),
        // Every shake is a blizzard, whatever it settles as
        shown: Math.max(look.flakes * (show.bones ? 0.3 : 1), stirred * 0.62),
        level: look.level,
      });
      compute.end();

      model.casting.record(frame);
      inside.record(frame);
      outside.record(frame);
      const [from, to] = show.inks;
      if (from !== printed[0] || to !== printed[1]) {
        printed = [from, to];
        glass.print.write({
          ink: linear(from.ink),
          paper: linear(from.paper),
          nextInk: linear(to.ink),
          nextPaper: linear(to.paper),
        });
      }
      glass.record(frame, surface.view(frame));
    },
  };
}
