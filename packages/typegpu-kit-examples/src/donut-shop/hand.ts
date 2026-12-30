// The hand on the order: over the donut it pours or bites, beside it it spins or scatters

import type { Pointing } from '../contract.ts';
import type { Story } from './story.ts';
import type { Point } from './torus.ts';

/** Turns, in radians, of a drag across the whole screen. */
const SPIN = 5;

/** What the hand finds out from the scene. Screen coordinates run from 0 to 1. */
export interface Sight {
  /** The donut under a point of the screen, in the world. */
  under(x: number, y: number): Point | undefined;
  /** The counter's middle plane under a point of the screen. */
  beside(x: number, y: number): Point;
  /** The donut's middle on the screen. */
  middle(): { readonly x: number; readonly y: number };
  /** The hand came down. */
  touched(): void;
}

export function createHand(story: Story, sight: Sight) {
  let stroke: 'none' | 'pour' | 'spin' = 'none';
  let lastX = 0;
  let turned = 0;
  /** Whether the hand came down on the delivery, with no donut on the counter yet. */
  let ordering = false;

  const pointing: Pointing = {
    move(x, y) {
      const middle = sight.middle();
      story.lean(x - middle.x, y - middle.y);
    },
    leave() {
      story.lean(0, 0);
    },
    press(x, y) {
      sight.touched();
      // A tap on the delivery brings a new donut, to start with sprinkles
      const fresh = ordering || story.away;
      ordering = false;
      const at = fresh ? undefined : sight.under(x, y);
      if (at) story.bite(at);
      else story.scatter(fresh ? [0, 0, 0] : sight.beside(x, y));
    },
    drag(x, y, start) {
      if (start) {
        sight.touched();
        ordering = story.away;
        story.take();
        stroke = ordering || sight.under(x, y) ? 'pour' : 'spin';
        lastX = x;
        if (ordering) return;
      }
      if (stroke === 'pour') story.pour(sight.under(x, y));
      if (stroke === 'spin') turned += (x - lastX) * SPIN;
      lastX = x;
    },
    end() {
      stroke = 'none';
      story.pour(undefined);
    },
  };

  return {
    pointing,
    /** Passes on what the hand did since the last frame. */
    update(dt: number) {
      if (stroke !== 'none') story.hold();
      if (stroke === 'spin' || turned) story.spin(turned, dt);
      turned = 0;
    },
    /** Sends the order, and ends what the hand is doing. */
    send() {
      stroke = 'none';
      turned = 0;
      story.send();
    },
  };
}
