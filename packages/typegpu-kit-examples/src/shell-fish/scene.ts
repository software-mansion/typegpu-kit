import {
  bloom,
  clock,
  finish,
  targets,
  tone,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createCards } from './cards.ts';
import { createCritters } from './critters.ts';
import { createCells, createWindow } from './drawing.ts';
import { createFish } from './fish.ts';
import { createFlecks } from './flecks.ts';
import { glyphOf } from './font.ts';
import { createGlyphs } from './glyphs.ts';
import { createLetters } from './letters.ts';
import { createListing } from './listing.ts';
import { createMatcher } from './matcher.ts';
import { createScenery } from './scenery.ts';
import { linear } from './species.ts';
import { createStage, EYE, surfaceAt, WATERS, type Water } from './stage.ts';
import { createFloor } from './floor.ts';
import { GRIDS } from './kinds.ts';
import { createStory } from './story.ts';
import { createTank } from './tank.ts';
import { createTerminal, type FileKey } from './terminal.ts';

const HDR = 'rgba16float';
const TITLE = '~/reef - shell-fish';
/** Most letters in the tank at once. */
const LETTERS = 1400;
/** Seconds between crumbs while the pointer is dragged. */
const CRUMBS = 0.05;
/** Drops thrown up a second while the surface moves. */
const SPLASHES = 70;

/** A terminal you can look into: its listing is an aquarium, and the fish are its files. */
export async function createScene(root: Scope, surface: Surface) {
  const values = {
    water: 'dusk' as Water,
    /** Picks glyphs by the shape in their cell, or by its brightness alone. */
    matching: 'shape' as 'shape' | 'brightness',
    /** How far the eye follows the pointer. */
    parallax: 1,
    /** How much of the picture shows behind its characters. */
    fill: 1,
    sound: true,
  };

  const stage = createStage(root);
  const glyphs = createGlyphs(root);
  const cards = createCards(root, GRIDS, glyphOf);
  const matcher = createMatcher(root, cards, glyphs);
  const drawn = { cards, stage, format: HDR } as const;
  const pictures = [
    createFish(root, drawn),
    createCritters(root, drawn),
    createScenery(root, drawn),
  ];
  const letters = createLetters(root, { stage, glyphs, format: HDR, capacity: LETTERS });
  const cells = createCells(root, { cards, stage, glyphs, format: HDR });
  const window = createWindow(root, { stage, format: HDR });

  const screen = targets.create(root, surface, { hdr: { format: HDR, sampled: true } });
  const glow = bloom.create(root, {
    source: screen.hdr,
    levels: 5,
    settings: { threshold: 0.75, knee: 0.6 },
  });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: tone.neutral,
    settings: { glowIntensity: 0.16, exposure: 1.18 },
  });

  const room = { aspect: 1.6, time: 0, wake: 0, level: -9, eye: { x: 0, y: 0 } };
  const audio = root.add(createAudio());
  const terminal = createTerminal();
  const listing = createListing(terminal, letters);
  const tank = createTank(cards, room);
  const floor = createFloor(cards, room);
  const flecks = createFlecks();
  const story = createStory({ terminal, listing, tank, floor, flecks, audio, room });

  /** The window on the canvas, in pixels, and the glass under its title bar. */
  const layout = { x: 0, y: 0, unit: 1, bar: 0 };
  const fit = () => {
    const { width, height, pixelRatio } = surface;
    const point = Math.max(pixelRatio, Math.min(width, height) / 800);
    const margin = Math.min(width, height) * 0.05;
    const bar = Math.max(Math.min(30 * point, height * 0.08), height * 0.046);
    const half = d.vec2f(width / 2 - margin, height / 2 - margin);
    const unit = half.y - bar / 2;
    layout.unit = unit;
    layout.bar = bar / unit;
    layout.x = width / 2;
    layout.y = height / 2 + bar / 2;
    room.aspect = half.x / unit;
    window.frame.write({
      centre: d.vec2f(width / 2, height / 2),
      half,
      bar,
      corner: 13 * point,
      point,
    });
    stage.uniform.patch({
      centre: d.vec2f((layout.x / width) * 2 - 1, 1 - (layout.y / height) * 2),
      scale: d.vec2f((unit / width) * 2, (unit / height) * 2),
      canvas: d.vec2f(width, height),
      aspect: room.aspect,
      pixels: unit,
    });
  };
  fit();
  story.begin();
  await root.compile();

  /** The pointer on the glass, and whether it is there. */
  const hand = { x: 0, y: 0, over: false, since: 9, dragging: false };
  const tap = { x: 0, y: 9, age: 9 };
  let hover: FileKey | undefined;
  const stroke = { x: 0, y: 0 };
  let crumbs = 0;
  /** Drops the surface still owes. */
  let splashes = 0;
  /** Seconds that everybody still comes for the crumbs. */
  let fed = 0;

  const reach = (x: number, y: number) => {
    hand.x = (x * surface.width - layout.x) / layout.unit;
    hand.y = (layout.y - y * surface.height) / layout.unit;
    hand.over = true;
    hand.since = 0;
    story.visit();
  };
  /** The point of the tank at depth `z` behind the pointer. */
  const behind = (z: number) => {
    const away = (EYE + z) / EYE;
    return {
      x: room.eye.x + (hand.x - room.eye.x) * away,
      y: room.eye.y + (hand.y - room.eye.y) * away,
      z,
    };
  };

  const pointing: Pointing = {
    move: reach,
    leave() {
      hand.over = false;
      hover = undefined;
    },
    press(x, y) {
      reach(x, y);
      audio.wake();
      const file = listing.rowAt(hand.x, hand.y);
      if (file) {
        // A command at a time
        if (!story.busy) story.remove(file);
        return;
      }
      Object.assign(tap, { x: hand.x, y: hand.y, age: 0 });
      const { x: atX, y: atY } = behind(0.7);
      tank.startle(atX, atY);
      const { puffer } = tank;
      const away = (EYE + puffer.place.z) / EYE;
      const across = room.eye.x + (puffer.place.x - room.eye.x) / away - hand.x;
      const up = room.eye.y + (puffer.place.y - room.eye.y) / away - hand.y;
      if (Math.hypot(across, up) < puffer.card.size) story.unzip();
      for (let i = 0; i < 6; i++) flecks.bubble(atX, atY, 0.1);
      audio.tap();
    },
    drag(x, y, start) {
      reach(x, y);
      if (start) audio.wake();
      if (start) Object.assign(stroke, { x: hand.x, y: hand.y });
      // A tap is a short stroke too, and feeds nobody
      if (Math.hypot(hand.x - stroke.x, hand.y - stroke.y) > 0.05) hand.dragging = true;
    },
    end() {
      hand.dragging = false;
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      water: { options: Object.keys(WATERS) as Water[] },
      matching: { label: 'match glyphs by', options: ['shape', 'brightness'] },
      parallax: { min: 0, max: 2, step: 0.05 },
      fill: { label: 'colour behind glyphs', min: 0, max: 2, step: 0.05 },
      sound: {},
    },
    write() {
      const [deep, middle, shallow, beam] = WATERS[values.water];
      stage.uniform.patch({
        deep: linear(deep),
        middle: linear(middle),
        shallow: linear(shallow),
        beam: linear(beam),
      });
      matcher.look.patch({ flat: values.matching === 'shape' ? 0 : 1 });
      cells.fill.write(values.fill);
      audio.turn(values.sound);
    },
    actions: {
      'unzip puffer.zip': () => {
        story.visit();
        story.unzip();
      },
      'git reset --hard': () => story.reset(),
    },
  };
  void settings.write?.();

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 1 / 20);
      if (screen.fit()) fit();
      room.time += dt;
      hand.since += dt;
      tap.age += dt;
      story.update(dt);
      const { level } = story;
      const wake = Math.min(1, Math.max(0, (level + 1) / 2));
      room.level = level;
      room.wake = wake;

      // The eye goes with the pointer, and drifts when there is none
      const present = hand.over && hand.since < 8;
      const drift = Math.sin(room.time * 0.55) * 0.55;
      const lookX = present ? hand.x * 0.34 : drift * Math.min(1, room.aspect);
      const lookY = present ? hand.y * 0.24 : Math.sin(room.time * 0.37) * 0.14;
      const ease = clock.ease(dt, 3.2);
      room.eye.x += (lookX * values.parallax * wake - room.eye.x) * ease;
      room.eye.y += (lookY * values.parallax * wake - room.eye.y) * ease;

      hover = hand.over && !hand.dragging ? listing.rowAt(hand.x, hand.y) : undefined;
      fed = hand.dragging ? 2.5 : fed - dt;
      const here = present && !hover && Math.abs(hand.y) < 1;
      const food = here ? { ...behind(0.35), crumbs: fed > 0 } : undefined;
      tank.update(dt, food);
      floor.update(dt, tank.scale(), wake, listing.prompt);

      crumbs = hand.dragging ? crumbs + dt : 0;
      for (; crumbs >= CRUMBS; crumbs -= CRUMBS) {
        const { x, y, z } = behind(0.35);
        flecks.crumb(x, y, z);
      }
      for (const self of tank.swimmers) {
        const mouth = tank.mouthOf(self);
        if (
          !self.eaten &&
          self.card.shown > 0 &&
          flecks.eat(mouth.x, mouth.y, 0.07 + self.card.size * 0.12)
        ) {
          audio.bubble(0, 1.2 - self.card.size * 0.5);
        }
      }
      // Now and then somebody breathes out
      if (wake > 0.5 && Math.floor(room.time * 2.6) !== Math.floor((room.time - dt) * 2.6)) {
        const self = tank.swimmers[Math.floor(room.time * 2.6) % tank.swimmers.length]!;
        const { x, y, z } = tank.mouthOf(self);
        if (!self.eaten && self.card.shown > 0) flecks.bubble(x, y, z);
      }

      letters.clear();
      const { crab } = floor;
      const held = crab.holding
        ? { x: crab.x, y: crab.card.origin.y + crab.card.size * 0.7, z: 0.01 }
        : null;
      listing.place(room, dt, tank.swimmers, {
        hover,
        cursor: held,
        hunted: tank.hunted,
        fresh: flecks.fresh,
        rows: story.rows,
        dim: tank.solo,
      });
      const { place, card } = tank.tuna;
      const over = {
        x: Math.min(room.aspect - 0.35, Math.max(0.3 - room.aspect, place.x * 0.85)),
        y: Math.min(0.74, place.y * 0.85 + card.size * 0.52),
        scale: tank.scale(),
      };
      flecks.update(dt, letters, over, level);
      if (level > -1.1 && level < 1.1) {
        const top = (x: number) => surfaceAt(level, x, room.time);
        flecks.foam(letters, room.aspect, top, room.time);
        for (splashes += dt * SPLASHES; splashes >= 1; splashes--) {
          const x = Math.sin((room.time + splashes) * 37) * room.aspect;
          flecks.splash(x, top(x));
        }
      }
      const titleSize = layout.bar * 0.52;
      Array.from(TITLE, (character, i) =>
        letters.add({
          glyph: glyphOf(character),
          x: (i - (TITLE.length - 1) / 2) * titleSize * 0.5,
          y: 1 + layout.bar * 0.48,
          z: -0.0001,
          size: titleSize,
          color: [0.42, 0.36, 0.5],
          haze: 0,
        }),
      );
      letters.flush();
      cards.flush();
      stage.uniform.patch({
        eye: d.vec2f(room.eye.x, room.eye.y),
        time: room.time,
        level,
        tap: d.vec3f(tap.x, tap.y, tap.age),
      });

      glyphs.bake(frame);
      const tiles = frame.encoder.beginRenderPass({ colorAttachments: { view: cards.into } });
      for (const picture of pictures) picture.draw(tiles);
      tiles.end();
      const compute = frame.encoder.beginComputePass();
      matcher.record(compute);
      compute.end();

      const pass = frame.encoder.beginRenderPass({ colorAttachments: { view: screen.hdr.view } });
      window.drawWater(pass);
      // Cards and letters from the furthest to the nearest
      let from = 0;
      const order = cards.states.map((_, index) => ({ index, depth: floor.depthOf(index) }));
      order.sort((a, b) => b.depth - a.depth);
      for (const { index, depth } of order) {
        let end = from;
        while (end < letters.count && letters.depthAt(end) > depth) end++;
        letters.draw(pass, from, end);
        from = end;
        // One that isn't shown draws nothing
        cells.draw(pass, index);
      }
      let glass = from;
      while (glass < letters.count && letters.depthAt(glass) >= 0) glass++;
      letters.draw(pass, from, glass);
      window.drawShell(pass);
      letters.draw(pass, glass, letters.count);
      pass.end();

      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
