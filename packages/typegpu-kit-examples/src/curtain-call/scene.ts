import {
  bloom,
  cameras,
  clock,
  finish,
  passes,
  post,
  targets,
  text,
  tone,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { srgbToLinear } from '@typegpu/color';
import { d } from 'typegpu';
import type { ExampleScene, Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { DURATION, SWAP } from './act.ts';
import { createAudio } from './audio.ts';
import { createCast } from './cast.ts';
import { createCloth } from './cloth.ts';
import { createCords } from './cords.ts';
import { createCursor } from './cursor.ts';
import { createDirector } from './director.ts';
import { createLabels } from './labels.ts';
import { layoutFor } from './layout.ts';
import { limbsOf } from './limbs.ts';
import { captionOf, GULPED, TITLES } from './captions.ts';
import { createLight } from './light.ts';
import { mix } from './math.ts';
import { castOff, isStretched } from './offstage.ts';
import { createPlayer, knobAt } from './player.ts';
import { STEP } from './rig.ts';
import { toStage, toWorld } from './staging.ts';
import { createStage } from './stage.ts';
import { createStats } from './stats.ts';
import { createVelvet } from './velvet.ts';

const HDR = 'rgba16float';
/** The graded picture, before its edges are smoothed. */
const LDR = 'rgba8unorm';
/** The lens: a long one, so the player stays square to the page. */
const FOV = 0.4;
/** Radians the view leans after the pointer, and how fast. */
const LEAN = { yaw: 0.075, pitch: 0.045, rate: 3 };
/** Steps a late frame may take. One later than that drops the rest. */
const STEPS = 6;
/** How far the view drops as the hem lands. */
const KNOCK = 0.022;
/** Beats of the act the view closes in for, and how near. */
const CLOSE = { from: 2.4, until: 14, near: 1.2 };
/** Velvet's dyes in display values. */
const DYES = {
  crimson: [0.66, 0.02, 0.09],
  emerald: [0.0, 0.36, 0.24],
  midnight: [0.1, 0.14, 0.56],
  plum: [0.42, 0.06, 0.4],
} satisfies Record<string, readonly [number, number, number]>;
type Dye = keyof typeof DYES;
/** Half the width of the stage that is drawn while only a gap shows it. */
const AT_GAP = 0.6;
/** Depth of the velvet's middle, which the hand and the pointer's strokes are read at. */
const VELVET = -0.13;

export interface SceneOptions {
  /** The font of the player's title and time, as `text.font` takes it. */
  readonly font: Baked;
}

/** A video player whose video is a tiny show behind a velvet curtain that its controls haul. */
export async function createScene(
  root: Scope,
  surface: Surface,
  options: SceneOptions,
): Promise<ExampleScene> {
  const values = {
    velvet: 'crimson' as Dye,
    sheen: 1,
    weight: 1,
    draught: 0.35,
    sound: true,
  };
  let layout = layoutFor(surface.width / surface.height);
  const screen = targets.create(root, surface, {
    scene: { format: HDR, samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: HDR, sampled: true },
    ldr: { format: LDR, sampled: true },
  });
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, layout.middle, 0],
    distance: 7,
    pitch: 0,
    fov: FOV,
    near: 2,
    far: 30,
    damping: Infinity,
  });

  const audio = createAudio();
  root.add(() => audio.close());
  const director = createDirector(audio);
  const light = createLight(root);
  const cloth = createCloth(root);
  const velvet = createVelvet(root, cloth, light);
  const cords = createCords(cloth, velvet);
  const players = createCast(root);
  const stage = createStage(players, light);
  const player = createPlayer(root, light);
  const font = text.font(root, options.font);
  const labels = createLabels(root, font, light);
  const stats = createStats(root, font, cloth.batches);
  const { pointer, cursor } = createCursor(root);

  const shadow = passes.create(root, {
    depth: light.map,
    camera: light.view,
    bias: { constant: 2, slope: 2 },
  });
  shadow.add(velvet.velvet);
  const scene = passes.create(root, {
    color: screen.scene,
    resolve: screen.hdr,
    depth: screen.depth,
    camera: view,
    shared: [light.map],
  });
  scene.add(velvet.velvet, velvet.fringe, cords, player.sheet, stage);
  scene.add(player.beads, labels.drawing, ...stats.drawings, cursor);
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.1 } });
  const final = finish.create(root, {
    format: LDR,
    source: screen.hdr,
    glow,
    tone: tone.neutral,
    settings: { vignette: 0.12, glowIntensity: 0.1 },
  });
  const smooth = post.fxaa(root, { format: surface.format, source: screen.ldr });
  await root.compile();

  const sim = clock.fixedStep({ step: STEP, maxSteps: STEPS });
  let time = 0;
  let hung = false;
  /** How far the view has closed in on the card, for full screen. */
  let zoomed = 0;
  /** How far the velvet shows its solver's colours. */
  let nerds = 0;
  /** Where the stage is. The view closes in on it for the best of the trick. */
  const staging = { lift: layout.lift, near: layout.near };
  const lean = { x: 0, y: 0, toX: 0, toY: 0 };
  const stroked: [number, number] = [9, 9];

  /** Frames the player in the view, whatever its shape. */
  const fitView = () => {
    const aspect = surface.width / surface.height;
    const { x, top, bottom } = layout.card;
    const wide = mix(layout.fit[0], x * 2 + 0.06, zoomed);
    const high = mix(layout.fit[1], top - bottom + 0.06, zoomed);
    const height = Math.max(high, wide / aspect);
    view.goal.distance = height / 2 / Math.tan(FOV / 2);
    view.goal.target = [0, mix(layout.middle, (top + bottom) / 2, zoomed), 0];
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      velvet: { options: Object.keys(DYES) as Dye[] },
      sheen: { min: 0, max: 2, step: 0.05 },
      weight: { min: 0.3, max: 2.5, step: 0.05 },
      draught: { min: 0, max: 2, step: 0.05 },
      sound: {},
    },
    write() {
      audio.on = values.sound;
      light.mood.patch({ dye: srgbToLinear(d.vec3f(...DYES[values.velvet])), sheen: values.sheen });
    },
  };

  /** What the stroke in progress moves. */
  let holding: 'scrubber' | 'volume' | 'velvet' | undefined;
  const ray = { origin: [0, 0, 0], direction: [0, 0, 1] };
  /** Where the pointer meets the plane at depth `z`. */
  const at = (x: number, y: number, z: number): [number, number] => {
    view.rayAt(x, y, ray);
    const t = (z - ray.origin[2]!) / ray.direction[2]!;
    return [ray.origin[0]! + ray.direction[0]! * t, ray.origin[1]! + ray.direction[1]! * t];
  };
  const follow = (x: number, y: number) => {
    lean.toX = x * 2 - 1;
    lean.toY = y * 2 - 1;
  };
  const pointing: Pointing = {
    move(x, y) {
      follow(x, y);
      const [px, py] = at(x, y, 0);
      director.hover(layout, px, py);
    },
    leave() {
      lean.toX = lean.toY = 0;
      director.leave();
    },
    press(x, y) {
      audio.wake();
      const [px, py] = at(x, y, 0);
      director.press(layout, px, py);
    },
    drag(x, y, start) {
      audio.wake();
      follow(x, y);
      const [px, py] = at(x, y, 0);
      if (start) {
        if (director.onScrubber(layout, px, py)) holding = 'scrubber';
        else if (director.onVolume(layout, px, py)) holding = 'volume';
        else if (Math.abs(px) < layout.window[0] && Math.abs(py) < layout.window[1]) {
          holding = 'velvet';
        }
      }
      if (holding === 'scrubber') director.scrub(layout, px);
      else if (holding === 'volume') director.turnVolume(layout, px);
      else if (holding === 'velvet') director.hold(...at(x, y, VELVET), start);
    },
    end() {
      holding = undefined;
      director.release();
    },
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.1);
      time += dt;
      const wanted = layoutFor(surface.width / surface.height);
      if (wanted !== layout) {
        layout = wanted;
        hung = false;
      }
      zoomed += ((director.state.full ? 1 : 0) - zoomed) * clock.ease(dt, 7);
      fitView();
      lean.x += (lean.toX - lean.x) * clock.ease(dt, LEAN.rate);
      lean.y += (lean.toY - lean.y) * clock.ease(dt, LEAN.rate);
      view.goal.yaw = (lean.x + Math.sin(time * 0.31) * 0.35) * LEAN.yaw;
      view.goal.pitch = (lean.y * -1 + Math.sin(time * 0.23) * 0.3) * LEAN.pitch;
      director.update(dt, time, layout);
      const { state } = director;
      view.goal.target[1]! += state.thud * KNOCK;
      view.update(dt);
      const [half, high] = layout.window;
      const close =
        layout.near === 1 && state.playing && state.beat > CLOSE.from && state.beat < CLOSE.until;
      staging.lift = layout.lift;
      staging.near += (layout.near * (close ? CLOSE.near : 1) - staging.near) * clock.ease(dt, 4);
      const cast = castOff(
        state.beat,
        { ...state.off, held: toStage(staging, state.off.held) },
        time,
      );
      players.pose(cast);

      const bare = state.torn[0] + state.torn[1] > 0;
      // A stretched nose needs more of a gap than a nose does
      const nosy = isStretched(state.beat);
      const [gapX, gapY] = toWorld(staging, [state.off.x, state.off.y, 0]);
      cloth.slide(layout, 0.085 - Math.max(0, state.hauled) * half * 0.36);
      const strokes = director.alone && state.pointer[0] > 8 ? state.cursor.at : state.pointer;
      const moved = Math.hypot(strokes[0] - stroked[0], strokes[1] - stroked[1]);
      const brush = moved > 0 && moved < 1 ? Math.min(1, moved * 14) / moved : 0;
      cloth.rig.patch({
        gravity: (5.2 + state.falling * 9) * values.weight,
        torn: d.vec2f(...state.torn),
        drawn: state.falling,
        gap: d.vec4f(
          gapX,
          gapY - 0.02,
          staging.near *
            Math.max(
              state.off.poke *
                (nosy ? mix(0.13, 0.25, state.off.peer) : 0.06 + state.off.peer * 0.19),
              Math.max(state.off.wave, bare ? state.off.fright : 0) * 0.27,
            ),
          0.2 + state.off.peer * 0.12 + state.off.wave * 0.3,
        ),
        hauled: d.vec2f(state.hauled),
        time,
        pulley: d.vec3f(half - 0.03, high * 0.1, -0.2),
        side: state.side,
        hand: d.vec4f(...(state.grasping ? state.from : state.hand), state.grip),
        knob: d.vec4f(
          knobAt(layout, state.show / DURATION),
          layout.scrubber,
          0.012,
          state.scrubbing ? 1 : 0,
        ),
        stroke: d.vec4f(
          ...strokes,
          (strokes[0] - stroked[0]) * brush,
          (strokes[1] - stroked[1]) * brush,
        ),
        frame: dt,
        draught: d.vec3f(0, 0, values.draught),
        limbs: limbsOf(
          state.beat < SWAP ? cast.magician : cast.rabbit,
          state.beat >= SWAP,
          state.off.seize > 0.2,
          staging,
        ),
      });
      stroked[0] = strokes[0];
      stroked[1] = strokes[1];

      // The dye comes back as the hooks give: what falls is velvet
      nerds += ((state.nerds && !bare ? 1 : 0) - nerds) * clock.ease(dt, 4.5);
      const { off } = state;
      const ajar =
        state.playing ||
        state.scrubbing ||
        state.grip > 0 ||
        state.hauled > 0.02 ||
        state.falling > 0.3 ||
        bare;
      const seen =
        state.playing ||
        state.scrubbing ||
        state.changing ||
        state.falling > 0.02 ||
        state.grip > 0 ||
        off.poke > 0.01 ||
        state.stage > 0.01;
      light.mood.patch({
        house: state.house,
        stage: state.stage,
        foot: Math.max(0, state.stage),
        window: d.vec2f(half, high),
        time,
        ...staging,
        // Shut, the stage is only seen round whoever is at the gap
        gap: ajar ? d.vec2f(0, half) : d.vec2f(gapX, AT_GAP),
        nerds,
        awake: seen ? 1 : 0,
      });
      player.controls.patch({
        played: state.show / DURATION,
        loaded: Math.min(1, state.show / DURATION + 0.22),
        playing: state.playing ? 1 : 0,
        volume: state.volume,
        gone: state.gone,
        over: state.over,
        pressed: state.pressed,
        knob: state.knob + state.thud * 0.5,
      });
      pointer.write({
        at: d.vec3f(...state.cursor.at, 0.01),
        shown: state.cursor.shown,
        pressed: state.cursor.pressed,
        touch: layout.lift < 0 ? 1 : 0,
      });
      labels.show(state.show);
      labels.title(state.beat < GULPED ? TITLES.before : TITLES.after);
      labels.caption(state.captions ? captionOf(state) : '');
      stats.update(state.nerds, dt, values.velvet, {
        buffering: state.changing,
        late: dt > STEPS * STEP + 1e-3,
        hooked: 1 - (state.torn[0] + state.torn[1]) / 2,
      });
      audio.update(state, dt, director.alone);

      const pass = frame.encoder.beginComputePass();
      if (!hung) {
        cloth.fit(layout);
        player.fit(layout);
        labels.fit(layout);
        stats.fit(layout);
        cloth.hang(pass);
        hung = true;
      }
      if (state.grasping) {
        cloth.grasp(pass);
        state.grasping = false;
      }
      for (let steps = sim.update(dt); steps > 0; steps--) cloth.step(pass);
      cloth.prepare(pass);
      pass.end();

      shadow.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, screen.ldr);
      smooth.record(frame, surface.view(frame));
    },
  };
}
