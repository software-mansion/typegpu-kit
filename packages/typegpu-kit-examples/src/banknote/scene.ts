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
import { createIdle, LOOP, SITTING } from './idle.ts';
import { Inks, PRINTINGS, type Printing } from './inks.ts';
import { Layout } from './layout.ts';
import { createLedger, HAT_BOUGHT, HAT_RETURNED, MOST, signed, type Entry } from './ledger.ts';
import { createLettering } from './lettering.ts';
import { createNote, DIAL, Print } from './note.ts';
import { createNumerals } from './numerals.ts';
import { createPortrait, Cut, PORTRAIT } from './portrait.ts';
import { createSitter, type Wish } from './sitter.ts';
import { createStage } from './stage.ts';
import { createStamp } from './stamp.ts';
import { createToad } from './toad.ts';

export interface SceneOptions {
  /** The small print's font. */
  readonly font: Baked;
}

const TAU = Math.PI * 2;
/** Seconds the note waits before its idle loop goes on: after a hover, and after an entry. */
const PATIENCE = { hover: 3, entry: 8, gone: 1 };
/** Radians a second the lace turns, by one of its repeats in a turn of the idle loop. */
const DRIFT = TAU / 6 / LOOP;
/** Seconds after money, or a hat, comes or goes that the stamp comes down. */
const VERDICT = { money: 0.16, hat: 0.56 };
/** Shares of the dial's radius: where a finger can wind it, and where it is too near the middle. */
const [RIM, HUB] = [1.2, 0.2];
/** The most radians a finger goes round the dial between two events. */
const ACROSS = 2.2;
/** How far round the sitter turns with nothing left, in radians. */
const BACK = 2.75;
/** Radians the note tilts at the edge of the view, sideways and up. */
const TILT = [0.2, 0.15] as const;
/** Pixels to a unit of the note the line spacing is given at, and the least it shrinks to below that. */
const DRAWN_AT = 350;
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

  const font = text.font(root, options.font);
  const lettering = createLettering(root, font);
  const stamp = createStamp(root, font);
  const page = passes.create(root, {
    color: surface,
    camera: stage.camera,
    shared: [screen.portrait],
  });
  const ledger = createLedger();
  const numerals = createNumerals(root, ledger.shown);
  page.add(
    createNote({
      portrait: screen.portrait,
      layout,
      print,
      inks,
      cut,
      numerals,
      stamp,
    }),
    lettering.drawing,
    stamp.drawing,
  );
  await root.compile();

  const idle = createIdle();
  const audio = createAudio();
  const wish: Wish = { ...SITTING, wealth: ledger.shown / MOST };
  const sitter = createSitter(wish);

  /** The pointer on the surface, and the seconds left until the idle loop takes over. */
  const pointer = { x: 0.5, y: 0.5, rest: 0 };
  /** Whether someone moved money since the idle loop, not only looked. */
  let used = false;
  /** While the dial is in hand: the pointer's last angle round it, and the balance before. */
  let winding: { angle?: number | undefined; from: number; ended?: boolean } | undefined;
  const pressed = [0, 0];
  let held = 0;
  /** How much the arrows beside the dial's grip show. */
  let hint = 1;
  let time = 0;
  let idling = true;

  const atEnd = () => ledger.balance === 0 || ledger.balance === MOST;
  /** Brings the stamp down, with a verdict of its own at either end of the dial. */
  const judge = (pleased: boolean, delay: number) => {
    const { balance } = ledger;
    const verdict =
      balance === 0
        ? 'OVERDRAWN'
        : balance === MOST
          ? 'POND IS FULL'
          : pleased
            ? 'MOST PLEASED'
            : 'DISAPPROVED';
    stamp.strike(verdict, delay);
    stage.strike(delay);
  };
  const enter = (entry: Entry) => {
    lettering.enter(entry.item, signed(entry.amount));
    const pleased = entry.amount > 0 || ledger.balance === MOST;
    sitter.notice(pleased ? 1 : -1);
    if (entry.item === HAT_BOUGHT) sitter.wear(true);
    if (entry.item === HAT_RETURNED) sitter.wear(false);
    // The hat lands first
    judge(pleased, entry.item === HAT_BOUGHT ? VERDICT.hat : VERDICT.money);
  };
  const rest = () => lettering.enter('SOLVENT, FOR NOW', '');
  rest();

  /** Takes over from the idle loop. */
  const wake = (seconds: number) => {
    pointer.rest = Math.max(pointer.rest, seconds);
    if (!idling) return;
    idling = false;
    // The idle loop may have been close to the sitter
    Object.assign(stage.goal, { x: 0, y: 0, zoom: 1 });
  };
  const spend = () => {
    used = true;
    wake(PATIENCE.entry);
    pressed[0] = 1;
    enter(ledger.spend());
    audio.spend();
  };
  const deposit = () => {
    used = true;
    wake(PATIENCE.entry);
    pressed[1] = 1;
    enter(ledger.deposit());
    audio.deposit();
  };

  const touch = (x: number, y: number) => {
    Object.assign(pointer, { x, y });
    wake(PATIENCE.hover);
  };
  /** What a point of the surface is over, and where it is round the dial. */
  const under = (x: number, y: number) => {
    const [on, up] = stage.noteAt(x, y);
    const { half, key, dial, dialRadius, spend: less, deposit: more } = stage.layout;
    const onKey = (at: d.v2f) => Math.abs(on - at.x) < key.x && Math.abs(up - at.y) < key.y * 1.6;
    const far = Math.hypot(up - dial.y, on - dial.x) / dialRadius;
    const what = onKey(more)
      ? 'deposit'
      : onKey(less)
        ? 'spend'
        : far < RIM
          ? 'dial'
          : Math.abs(on) < half.x && Math.abs(up) < half.y
            ? 'note'
            : 'desk';
    return { what, far, angle: Math.atan2(up - dial.y, on - dial.x) };
  };

  const pointing: Pointing = {
    move: touch,
    leave() {
      // Touch screens send this after every tap, which must not hurry the toad
      if (!used) pointer.rest = Math.min(pointer.rest, PATIENCE.gone);
    },
    press(x, y) {
      touch(x, y);
      const { what } = under(x, y);
      if (what === 'deposit') deposit();
      else if (what === 'spend' || what === 'note') spend();
    },
    drag(x, y, start) {
      touch(x, y);
      const { what, angle, far } = under(x, y);
      if (start) {
        winding = what === 'dial' ? { from: ledger.balance, ended: atEnd() } : undefined;
        if (winding && far > HUB) winding.angle = angle;
        return;
      }
      if (!winding) return;
      const turned = (winding.angle ?? angle) - angle;
      const step = turned - Math.round(turned / TAU) * TAU;
      winding.angle = far > HUB ? angle : undefined;
      // Near the middle, or across it, a small move is half a turn
      if (far < HUB || Math.abs(step) > ACROSS) return;
      used = true;
      wake(PATIENCE.entry);
      ledger.wind(step / DIAL.sweep);
      const { balance } = ledger;
      const amount = balance - winding.from;
      lettering.enter(amount < 0 ? 'UNWOUND' : 'WOUND UP', signed(amount));
      const end = atEnd();
      if (end && !winding.ended) {
        judge(balance > 0, VERDICT.money);
        sitter.notice(balance === 0 ? -1 : 1);
        if (balance === 0) audio.spend();
        else audio.deposit();
      }
      if (!end && winding.ended) stamp.lift();
      winding.ended = end;
    },
    end() {
      if (winding) {
        const amount = ledger.balance - winding.from;
        if (Math.abs(amount) > MOST / 20 && !winding.ended) sitter.notice(amount);
      }
      winding = undefined;
    },
    zoom(by) {
      used = true;
      wake(PATIENCE.entry);
      stage.zoom(by, stage.noteAt(pointer.x, pointer.y));
    },
  };

  /** Follows the pointer while someone is there, or the idle loop. */
  const direct = (dt: number) => {
    const { goal } = stage;
    const { sitter: head } = stage.layout;
    pointer.rest -= dt;
    if (!idling && !winding && pointer.rest < 0) {
      idling = true;
      used = false;
      idle.restart();
      Object.assign(goal, { x: 0, y: 0, zoom: 1, tiltX: 0, tiltY: 0 });
      sitter.wear(false);
      const short = ledger.balance < ledger.opening;
      const entry = ledger.settle();
      if (short) enter(entry);
      else rest();
    }
    if (idling) {
      const cue = idle.update(dt);
      wish.yaw = cue.yaw;
      wish.pitch = cue.pitch;
      wish.lookX = cue.lookX;
      wish.lookY = cue.lookY;
      if (cue.fresh && cue.does === 'wink') sitter.wink();
      if (cue.fresh && cue.does === 'buy') {
        enter(ledger.buyHat());
        pressed[0] = 1;
      }
      if (cue.fresh && cue.does === 'return') {
        enter(ledger.returnHat());
        pressed[1] = 1;
      }
      if (cue.fresh && cue.does === 'rest') rest();
      // Upright, the sitter is as wide as the view already
      const view = stage.layout.upright && (cue.view?.zoom ?? 1) < 2 ? undefined : cue.view;
      goal.zoom = view?.zoom ?? 1;
      if (cue.fresh && goal.zoom > 2) stamp.lift();
      goal.x = view ? head.x + view.x : 0;
      goal.y = view ? head.y + view.y : 0;
      return;
    }
    const [on, up] = stage.noteAt(pointer.x, pointer.y);
    // Broke, he has nothing more to say to you
    wish.yaw =
      ledger.balance === 0 ? (wish.yaw < 0 ? -BACK : BACK) : clamp((on - head.x) * 0.72, 1.15);
    wish.pitch = clamp((up - head.y) * 0.4, 0.4);
    wish.lookX = clamp((on - head.x) * 0.45, 0.42);
    wish.lookY = clamp((up - head.y) * 0.35, 0.3);
    goal.tiltX = (pointer.x - 0.5) * 2 * TILT[0];
    goal.tiltY = (0.5 - pointer.y) * 2 * TILT[1];
  };

  /** Sets how the lines are cut, by the settings and the size of the view. */
  const engrave = () =>
    cut.write({
      spacing: values.spacing * Math.max(stage.unit / DRAWN_AT, FINEST),
      weight: values.weight,
      pixel: stage.pixel,
    });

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
      stamp.ink(set.second);
      audio.muted = !values.sound;
      engrave();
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
        stamp.arrange(stage.layout);
        engrave();
      }
      direct(dt);
      stage.update(dt, idling ? 4 : 7);

      const shown = ledger.roll(dt);
      numerals.turn(dt, shown, ledger.aim);
      stamp.update(dt);
      if (!idling) audio.turn(shown);
      wish.wealth = shown / MOST;
      toad.pose.write(sitter.update(dt, wish));

      const fade = Math.exp(-dt * 7);
      pressed[0]! *= fade;
      pressed[1]! *= fade;
      held += ((winding ? 1 : 0) - held) * (1 - fade);
      const near = idling || under(pointer.x, pointer.y).what === 'dial';
      hint += ((near && !winding ? 1 : 0) - hint) * (1 - fade);
      print.write({
        ...stage.axes,
        wound: shown / MOST,
        spin: (shown / MOST) * 5 + time * DRIFT,
        pressed: d.vec2f(pressed[0], pressed[1]),
        held,
        hint,
      });

      plate.record(frame);
      page.record(frame);
    },

    destroy: () => audio.destroy(),
  };
}
