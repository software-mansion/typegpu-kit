import {
  cameras,
  clock,
  finish,
  lighting,
  passes,
  shading,
  targets,
  text,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createCards } from './cards.ts';
import { createCloth, STEP } from './cloth.ts';
import { createFabric, SUN } from './fabric.ts';
import { createFaces } from './faces.ts';
import { createGrip } from './grip.ts';
import { createLayers } from './layers.ts';
import { layoutFor } from './layout.ts';
import { createPage } from './page.ts';
import { createRig, type Aim, type Happening } from './rig.ts';
import { createShow } from './show.ts';
import { createStage } from './stage.ts';

const SAMPLES = 4;
const HDR = 'rgba16float';
/** The view covers 2 world units from top to bottom where the page hangs. */
const FOV = 0.6;
const DISTANCE = 1 / Math.tan(FOV / 2);
/** How far the view leans and backs away while the page is off the flat, from the left of its finger. */
const LEAN = { yaw: 0.11, aside: 0.44, pitch: 0.1, back: 0.05 };
/** Seconds after the last touch until the page shows itself again. */
const ALONE = 5;
/** Steps of the cloth a frame takes at most. */
const MOST_STEPS = 4;

/** Colours below the knee stay as printed; folds that catch the lamp roll off to white. */
const KNEE = 0.93;
const plainly = (color: d.v3f) => {
  'use gpu';
  const over = std.max(color - KNEE, d.vec3f());
  return std.min(color, d.vec3f(KNEE)) + (1 - std.exp(over * (-1 / (1 - KNEE)))) * (1 - KNEE);
};

export interface SceneOptions {
  readonly font: Baked;
}

/** A photo feed printed on a sheet of jersey, which a pull to refresh stretches, snaps or tears down. */
export async function createScene(root: Scope, surface: Surface, { font }: SceneOptions) {
  const values = {
    stretch: 1,
    draught: 0,
    faces: true,
    sound: true,
  };

  let layout = layoutFor(surface.width / surface.height);
  const screen = targets.create(root, surface, {
    color: { format: HDR, samples: SAMPLES },
    depth: { format: 'depth24plus', samples: SAMPLES },
    hdr: { format: HDR, sampled: true },
  });
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0, 0],
    distance: DISTANCE,
    pitch: 0,
    fov: FOV,
    near: 0.5,
    far: 12,
    damping: 5,
  });
  const light = lighting.create(root, {
    settings: { sunDirection: SUN },
    shadow: { extent: 5.2, size: 2048 },
    shading: { sunShadow: shading.softSun(0.16) },
  });

  const sans = text.font(root, font);
  const cloth = createCloth(root, layout);
  const grip = createGrip(root, cloth);
  const layers = createLayers(root, cloth);
  const page = createPage(root, cloth, layout);
  const cards = createCards(root, sans);
  const faces = createFaces(root, cloth);
  const stage = createStage(root, cloth, faces, cards, sans);
  const audio = createAudio();
  root.add(audio);

  const scene = passes
    .create(root, {
      color: screen.color,
      resolve: screen.hdr,
      depth: screen.depth,
      camera: view,
      label: 'feed',
    })
    .pipe(light.inject());
  scene.add(
    page.drawing(createFabric(cloth, cards, faces)),
    stage.front,
    stage.words,
    stage.wall,
    stage.finger,
  );
  light.shadow.add(page.shadow, stage.beamShadow);
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    tone: plainly,
    settings: { dither: 1 },
  });

  /** Seconds since someone last touched the page, who the show waits for. */
  let alone = Infinity;
  const happen = (what: Happening, how: number) => {
    // The show is silent
    if (alone === Infinity) return;
    if (what === 'slip') audio.play('click', how);
    else if (what === 'pop' || what === 'hook') audio.play('pop', how);
    else if (what === 'off') audio.play('fall');
    else if (what !== 'grab') audio.play('snap', what === 'let go' ? how * 0.8 : how);
  };
  const rig = createRig(cloth, grip, layout, happen);
  const show = createShow();
  const sim = clock.fixedStep({ step: STEP, maxSteps: MOST_STEPS });

  const fit = () => {
    stage.fit(layout);
    // Wide enough for the page's shadow on the wall
    light.shadow.setExtent(Math.hypot(layout.reach * 2 + 1, 2.8));
  };
  fit();
  await root.compile();
  cards.bake();

  const ray = { origin: [0, 0, 0], direction: [0, 0, 1] };
  const aimAt =
    (x: number, y: number): Aim =>
    (z) => {
      view.rayAt(x, y, ray);
      const t = (z - ray.origin[2]!) / ray.direction[2]!;
      return [ray.origin[0]! + ray.direction[0]! * t, ray.origin[1]! + ray.direction[1]! * t, z];
    };
  const eyeOf = () => {
    aimAt(0.5, 0.5)(0);
    return [...ray.origin];
  };

  let hover: Aim | undefined;
  /** Where the page's own finger is, while it shows itself. */
  let own: Aim | undefined;
  let refitted = true;
  /** Whether the finger came down beside the page, which holds nothing until it lands again. */
  let missed = false;
  /** How far the page is off the flat, which the view leans by. */
  let stir = 0;
  let shown = 0;
  let layoutAspect = surface.width / surface.height;

  const touch = () => {
    if (alone === Infinity) rig.letGo();
    alone = 0;
    audio.open();
  };
  const pointing: Pointing = {
    move(x, y) {
      hover = aimAt(x, y);
    },
    leave() {
      hover = undefined;
    },
    press(x, y) {
      touch();
      const [px, py] = aimAt(x, y)(0);
      rig.poke(px, py, -3.4, 0.17);
    },
    drag(x, y, start) {
      touch();
      const aim = aimAt(x, y);
      hover = aim;
      if (start) missed = false;
      if (missed) return;
      if (start || !rig.holding) rig.grab(aim, eyeOf());
      else rig.drag(aim);
    },
    end() {
      rig.letGo();
      hover = undefined;
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      stretch: { label: 'stretchiness', min: 0.2, max: 3, step: 0.05 },
      draught: { min: 0, max: 4, step: 0.05 },
      faces: { label: 'faces react' },
      sound: {},
    },
    write() {
      audio.set(values.sound);
    },
  };

  /** What the app bar says about the pull. */
  const stateOf = () => {
    const came = rig.brought * layout.columns;
    if (rig.mode === 'loading' || rig.mode === 'fallen') return 'Loading…';
    if (rig.giving) return 'Too far. TOO FAR.';
    if (rig.loose === 1) return 'Oh no.';
    if (rig.mode === 'fresh') return 'Unrolling a spare';
    if (rig.mended) return 'There. Gently now.';
    if (rig.askew) return 'Down. Not sideways.';
    if (rig.renewed) return 'Good as new';
    if (rig.mode === 'hanging') return 'Hooking it back up';
    if (rig.loose > 0) return 'Down. Not sideways.';
    if (rig.mode === 'held') {
      if (rig.share > 1.05) return 'Easy now…';
      return !rig.enough ? 'Pull a little more' : 'Let go!';
    }
    if (rig.mode === 'spinning' && came === 0) return 'Wheeeee';
    if (came > 0) return `${came} new ${came === 1 ? 'face' : 'faces'}`;
    return rig.since < 2.5 && rig.since > 0 && alone < 3 ? 'Nothing new' : 'Pull to refresh';
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const { dt } = frame;
      const aspect = surface.width / surface.height;
      if (screen.fit() && Math.abs(aspect - layoutAspect) > 1e-4) {
        layoutAspect = aspect;
        layout = layoutFor(aspect);
        cloth.fit(layout);
        page.fit(layout);
        rig.fit(layout);
        fit();
        show.restart();
        refitted = true;
      }

      if (rig.holding && alone !== Infinity) alone = 0;
      alone += dt;
      if (alone > ALONE && alone !== Infinity && rig.mode === 'calm') {
        alone = Infinity;
        show.restart();
      }
      if (alone === Infinity) {
        // No faster than the cloth, which falls behind on slow frames
        const finger = show.update(Math.min(dt, STEP * MOST_STEPS), layout);
        shown = finger.shown;
        if (finger.left) rig.letGo();
        if (finger.shown > 0) {
          const at: Aim = (z) => [finger.x, finger.y, z];
          own = at;
          if (finger.landed) rig.grab(at, eyeOf());
          else if (finger.holds && rig.holding) rig.drag(at);
        } else {
          own = undefined;
        }
      } else {
        shown = 0;
        own = undefined;
      }

      if (grip.slipped() && rig.holding) {
        rig.miss();
        missed = true;
      }
      const steps = sim.update(dt);
      rig.update(steps, sim.time, { wind: values.draught, stretch: values.stretch });
      audio.pull(rig.holding && alone !== Infinity ? rig.strain : 0);

      const off = rig.mode === 'calm' ? 0 : 1;
      stir += (off - stir) * (1 - Math.exp(-dt * (off ? 3 : 1.6)));
      const [hx, hy, hz] = rig.hand;
      view.goal.yaw = -LEAN.yaw * stir * Math.max(-1, Math.min(1, hx / layout.half + LEAN.aside));
      view.goal.pitch = LEAN.pitch * stir;
      view.goal.distance = DISTANCE * (1 + LEAN.back * stir);
      view.update(dt);

      const seen = own ?? hover;
      const looking = seen ?? (() => [0, 0, 1] as const);
      const at = rig.holding ? ([hx, hy, hz] as const) : looking(0.25);
      const upwards = rig.giving || rig.mode === 'fallen';
      faces.notice.write({
        at: upwards ? [hx, layout.slot + 0.3, 0] : at,
        drawn: values.faces && (seen || upwards || rig.holding) ? 1 : 0,
        dt,
        seconds: sim.time,
        rows: rig.rows,
        held: rig.holding ? 1 : 0,
        whirl: rig.whirl,
        react: values.faces ? 1 : 0,
      });
      const full = rig.mode === 'loading' || rig.mode === 'fallen' ? 0.3 : Math.min(rig.share, 1);
      stage.say(stateOf());
      stage.bar.write({
        turn: rig.mode === 'loading' || rig.mode === 'fallen' ? sim.time * 1.6 : rig.share * 0.4,
        full,
        gaze: seen || rig.holding ? [Math.max(-1, Math.min(1, at[0] + layout.half)), -0.8] : [0, 0],
        held: rig.holding ? 1 : 0,
        swell: rig.holding ? Math.min(rig.strain * 2, 1) : 0,
        alarm: rig.giving || rig.loose === 1 ? 1 : 0,
        finger: rig.holding ? [hx, hy, hz + 0.03, shown] : [...looking(0.03), shown],
        loading: rig.mode === 'loading' || rig.mode === 'fallen' ? 1 : 0,
      });

      const compute = frame.encoder.beginComputePass();
      if (steps > 0) grip.prepare(compute, layout);
      cloth.step(compute, steps, rig.mode === 'calm' && rig.since > 3 ? undefined : layers.part);
      if (steps > 0 || refitted) page.measure(compute, layout);
      refitted = false;
      faces.feel(compute);
      compute.end();
      grip.capture(frame);
      light.shadow.record(frame);
      scene.record(frame, { discard: ['depth'] });
      final.record(frame, surface.view(frame));
    },
  };
}
