// What the story asks of the scene, and the hinge the Done button hangs on

/** What the scene reads each frame. */
export const createCues = () => ({
  /** The camera's way in, from 0 to 1, and how hard it shakes. */
  close: 0,
  shake: 0,
  /** Real seconds that all but stand still, and how fast time runs otherwise. */
  hold: 0,
  tempo: 1,
  /** The rain, over the usual, and the share of ground and water a step puts back. */
  rain: 1,
  heal: 0,
  dry: 0,
  /** A push down on the water: x, z, radius and world units, which the scene takes. */
  push: [0, 0, 0.3, 0] as [number, number, number, number],
  /** The Done button's turn, and how lit it is. */
  button: 0,
  lit: 0,
  /** Runs true for one frame when the river must start again from the cloud. */
  fresh: false,
});
export type Cues = ReturnType<typeof createCues>;

/** How far the button has turned: it falls towards the viewer with a bounce, and stands up again. */
export function createHinge() {
  let to = 0;
  let angle = 0;
  let speed = 0;

  return {
    get down() {
      return to > 0;
    },
    fall() {
      to = 1.75;
    },
    stand() {
      to = 0;
    },
    /** A push that isn't enough. */
    nudge() {
      speed = Math.min(speed + 5, 6);
    },
    /** Moves it on, and returns its angle: 0 stands. */
    update(dt: number) {
      const pieces = Math.max(1, Math.ceil(dt * 120));
      const h = dt / pieces;
      for (let k = 0; k < pieces; k++) {
        speed += ((to - angle) * (to > 0 ? 130 : 90) - speed * 7) * h;
        angle += speed * h;
        if (angle < 0) {
          // Knocks against the ground behind it
          angle = 0;
          speed *= -0.3;
        }
      }
      if (Math.abs(speed) + Math.abs(to - angle) < 1e-3) {
        angle = to;
        speed = 0;
      }
      return angle;
    },
  };
}

export type Hinge = ReturnType<typeof createHinge>;
