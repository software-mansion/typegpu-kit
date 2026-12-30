import {
  passes,
  targets,
  text,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createIdle, SITTING } from './idle.ts';
import { Inks, PRINTINGS, type Printing } from './inks.ts';
import { Layout } from './layout.ts';
import { createLedger, MOST, signed, wheelAt, type Entry } from './ledger.ts';
import { createLettering } from './lettering.ts';
import { createNote, DIAL, Print } from './note.ts';
import { createNumerals } from './numerals.ts';
import { createPortrait, Cut, PORTRAIT } from './portrait.ts';
import { createSitter, type Wish } from './sitter.ts';
import { createStage } from './stage.ts';
import { createToad } from './toad.ts';

export interface SceneOptions {
  /** The small print's font. */
  readonly font: Baked;
}

const TAU = Math.PI * 2;
/** Seconds the note waits, left alone, before its idle loop goes on. */
const PATIENCE = 4;
/** Radians the note tilts at the edge of the view, sideways and up. */
const TILT = [0.2, 0.15] as const;
/** The view's short side the line spacing is given at, and the least it shrinks to below that. */
const DRAWN_AT = 800;
const FINEST = 0.6;

const clamp = (value: number, most: number) => Math.min(Math.max(value, -most), most);

/** A wallet's balance as an engraved note, whose sitter minds what is spent. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = {
    printing: 'plum and vermilion' as Printing,
    /** Pixels between hatches, on a view 800 pixels high. */
    spacing: 6,
    weight: 1,
    sound: true,
  };

  const stage = createStage(root, surface);
  const layout = root.createUniform(Layout, stage.layout);
  const print = root.createUniform(Print);
  const inks = root.createUniform(Inks, PRINTINGS[values.printing]);
  const cut = root.createUniform(Cut);
  const toad = createToad(root);

  const screen = targets.create(root, surface, { portrait: PORTRAIT });
  const plate = passes.create(root, { color: screen.portrait, camera: stage.camera });
  plate.add(createPortrait({ toad, layout, cut }));

  const lettering = createLettering(root, text.font(root, options.font));
  const page = passes.create(root, {
    color: surface,
    camera: stage.camera,
    shared: [screen.portrait],
  });
  page.add(
    createNote({
      portrait: screen.portrait,
      layout,
      print,
      inks,
      cut,
      numerals: createNumerals(root),
    }),
    lettering.drawing,
  );
  await root.compile();

  const ledger = createLedger();
  const idle = createIdle();
  const audio = createAudio();
  const wish: Wish = { ...SITTING, wealth: ledger.shown / MOST };
  const sitter = createSitter(wish);

  /** The pointer on the surface, and seconds since it did anything. */
  const pointer = { x: 0.5, y: 0.5, still: Infinity };
  /** While the dial is in hand: the pointer's last angle round it, and the balance before. */
  let winding: { angle: number; from: number } | undefined;
  const pressed = [0, 0];
  let held = 0;
  let time = 0;
  let idling = true;

  const enter = (entry: Entry) => {
    lettering.enter(entry.item, signed(entry.amount));
    if (entry.amount !== 0) sitter.notice(entry.amount);
  };
  lettering.enter('HAT RETURNED', signed(61_250));

  const spend = () => {
    pressed[0] = 1;
    enter(ledger.spend());
    audio.spend();
  };
  const deposit = () => {
    pressed[1] = 1;
    enter(ledger.deposit());
    audio.deposit();
  };

  const touch = (x: number, y: number) => {
    Object.assign(pointer, { x, y, still: 0 });
    idling = false;
  };
  const angleAt = (x: number, y: number) => {
    const { dial } = stage.layout;
    const [on, up] = stage.noteAt(x, y);
    return {
      angle: Math.atan2(up - dial.y, on - dial.x),
      far: Math.hypot(up - dial.y, on - dial.x),
    };
  };

  const pointing: Pointing = {
    move: touch,
    leave() {
      pointer.still = Math.max(pointer.still, PATIENCE - 1);
    },
    press(x, y) {
      touch(x, y);
      const [on, up] = stage.noteAt(x, y);
      const { deposit: key, key: half } = stage.layout;
      if (Math.abs(on - key.x) < half.x && Math.abs(up - key.y) < half.y * 1.6) deposit();
      else spend();
    },
    drag(x, y, start) {
      touch(x, y);
      const { angle, far } = angleAt(x, y);
      if (start) {
        const near = far < stage.layout.dialRadius * 1.2;
        winding = near ? { angle, from: ledger.balance } : undefined;
        return;
      }
      if (!winding) return;
      const turned = winding.angle - angle;
      winding.angle = angle;
      ledger.wind(((turned - Math.round(turned / TAU) * TAU) / DIAL.sweep) * 1);
      const amount = ledger.balance - winding.from;
      lettering.enter(amount < 0 ? 'UNWOUND' : 'WOUND UP', signed(amount));
    },
    end() {
      if (winding) {
        const amount = ledger.balance - winding.from;
        if (Math.abs(amount) > MOST / 20) sitter.notice(amount);
      }
      winding = undefined;
    },
    zoom(by) {
      stage.zoom(by, stage.noteAt(pointer.x, pointer.y));
      pointer.still = 0;
      idling = false;
    },
  };

  /** Follows the pointer while someone is there, or the idle loop. */
  const direct = (dt: number) => {
    const { goal } = stage;
    const { sitter: head } = stage.layout;
    pointer.still += dt;
    if (!idling && !winding && pointer.still > PATIENCE) {
      idling = true;
      idle.restart();
      Object.assign(goal, { x: 0, y: 0, zoom: 1, tiltX: 0, tiltY: 0 });
      if (ledger.balance !== ledger.opening) enter(ledger.returnHat());
    }
    if (idling) {
      const cue = idle.update(dt);
      wish.yaw = cue.yaw;
      wish.pitch = cue.pitch;
      wish.lookX = cue.lookX;
      wish.lookY = cue.lookY;
      if (cue.fresh && cue.does === 'buy') {
        enter(ledger.buyHat());
        pressed[0] = 1;
      }
      if (cue.fresh && cue.does === 'return') {
        enter(ledger.returnHat());
        pressed[1] = 1;
      }
      goal.x = cue.close ? head.x * 0.62 : 0;
      goal.y = cue.close ? head.y * 0.75 : 0;
      goal.zoom = cue.close ? 1.7 : 1;
      return;
    }
    const [on, up] = stage.noteAt(pointer.x, pointer.y);
    wish.yaw = clamp((on - head.x) * 0.72, 1.15);
    wish.pitch = clamp((up - head.y) * 0.4, 0.4);
    wish.lookX = clamp((on - head.x) * 0.45, 0.42);
    wish.lookY = clamp((up - head.y) * 0.35, 0.3);
    goal.tiltX = (pointer.x - 0.5) * 2 * TILT[0];
    goal.tiltY = (0.5 - pointer.y) * 2 * TILT[1];
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      printing: { options: Object.keys(PRINTINGS) as Printing[], label: 'inks' },
      spacing: { min: 3, max: 16, step: 0.25, label: 'line spacing' },
      weight: { min: 0.5, max: 1.5, step: 0.05, label: 'line weight' },
      sound: {},
    },
    write() {
      const set = PRINTINGS[values.printing];
      inks.write(set);
      lettering.ink(set);
      audio.muted = !values.sound;
    },
    actions: { spend, deposit },
  };
  settings.write?.();

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const { dt } = frame;
      time += dt;
      if (stage.fit()) {
        layout.write(stage.layout);
        lettering.arrange(stage.layout);
      }
      direct(dt);
      stage.update(dt, idling ? 4 : 7);

      const shown = ledger.roll(dt, winding ? 30 : 5.5);
      audio.turn(shown);
      wish.wealth = shown / MOST;
      toad.pose.write(sitter.update(dt, wish));

      const fade = Math.exp(-dt * 7);
      pressed[0]! *= fade;
      pressed[1]! *= fade;
      held += ((winding ? 1 : 0) - held) * (1 - fade);
      const short = Math.min(surface.height, surface.width * 1.2) / DRAWN_AT;
      cut.write({
        spacing: values.spacing * Math.max(short, FINEST),
        weight: values.weight,
        pixel: stage.pixel,
      });
      print.write({
        ...stage.axes,
        wheels: d.vec4f(wheelAt(shown, 4), wheelAt(shown, 3), wheelAt(shown, 2), wheelAt(shown, 1)),
        units: wheelAt(shown, 0),
        wound: shown / MOST,
        spin: (shown / MOST) * 5 + time * 0.03,
        pressed: d.vec2f(pressed[0], pressed[1]),
        held,
        time,
      });

      plate.record(frame);
      page.record(frame);
    },

    destroy: () => audio.destroy(),
  };
}
