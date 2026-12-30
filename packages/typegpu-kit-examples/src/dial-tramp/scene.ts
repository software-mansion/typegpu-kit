import { clock, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import { createBalls } from './balls.ts';
import { createCloth } from './cloth.ts';
import { createDisplay } from './display.ts';
import { createFabric } from './fabric.ts';
import { createFaces } from './faces.ts';
import { createGlyphs } from './glyphs.ts';
import { TALL, WIDE } from './layout.ts';
import { createLcd } from './lcd.ts';
import { createSprings } from './springs.ts';
import { createStage } from './stage.ts';
import { BALLS, createState, HOPS, STEP, type OrderInput } from './state.ts';
import { createToy } from './toy.ts';

export async function createScene(root: Scope, surface: Surface) {
  const state = createState(root);
  const cloth = createCloth(root, state);
  const balls = createBalls(root, state);
  const stage = createStage(root, surface);
  const glyphs = createGlyphs(root);
  const toy = createToy(root, state);
  const fabric = createFabric(root, { cloth, state, glyphs });
  const springs = createSprings(root, { cloth, state });
  const faces = createFaces(root, state);
  const display = createDisplay(root);
  stage.add(toy.renderer, fabric, springs, faces.drawing);
  stage.addFlat(display.drawing);
  stage.addTable();
  await root.compile();

  const lcd = createLcd();
  const layout = surface.width >= surface.height ? WIDE : TALL;
  state.arrange(layout);
  cloth.lay(layout);
  toy.arrange(layout);
  display.arrange(layout);
  balls.deck.write(d.vec4f(layout.deck.x, layout.deck.z, layout.deck.w, layout.deck.d));
  lcd.write('555-2468', 4, 8, 2, 3);
  lcd.face('sheep', 88, 17, 1, false);
  display.show(lcd.bits);

  const sim = clock.fixedStep({ step: STEP });
  let ticks = 0;
  let time = 0;
  const orders: OrderInput[] = Array.from({ length: BALLS }, (_, i) => ({
    position: d.vec3f(layout.keys[i % 13]!.x, 3 + i * 0.2, layout.keys[i % 13]!.z),
    stamp: 1,
    velocity: d.vec3f(),
    live: i < 6 ? 1 : 0,
    hold: d.vec4f(),
    gaze: d.vec4f(),
    next: Array.from({ length: HOPS }, () => d.vec4f(0, 0, 0, -1)),
  }));
  state.orders.write(orders);
  Object.assign(stage.view.goal, { distance: 27, target: [layout.deck.x, -0.2, layout.deck.z - 0.6] });
  stage.view.jump();

  return {
    view: stage.view,
    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.1);
      time += dt;
      stage.view.update(dt);
      const steps = sim.update(dt);
      state.world.write({
        gravity: 38,
        thread: 1.2e5,
        bend: 1.5e3,
        coil: 1.6e5,
        taut: 0.93,
        drag: 2.2,
        hops: 6,
        tick: ticks,
      });
      ticks += steps;
      const { position } = stage.view.pose as never as { position: number[] };
      void position;
      const pass = frame.encoder.beginComputePass();
      for (let i = 0; i < steps; i++) {
        balls.step(pass);
        cloth.step(pass);
      }
      cloth.dress(pass);
      pass.end();
      faces.now.write(time);
      const { yaw, pitch, distance, target } = stage.view.pose;
      const eye = d.vec4f(
        target[0] + Math.sin(yaw) * Math.cos(pitch) * distance,
        target[1] + Math.sin(pitch) * distance,
        target[2] + Math.cos(yaw) * Math.cos(pitch) * distance,
        1,
      );
      faces.eye.write(eye);
      stage.focus(distance);
      stage.record(frame);
    },
  };
}
