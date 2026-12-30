import { mat4, quat, vec3 } from 'wgpu-matrix';
import { clock } from '@typegpu/kit';
import { PLINTH, TABLE } from './parts.ts';

/** How far from its place the globe can be carried, sideways and up. */
const REACH = { side: 0.95, up: 0.62 };
/** What a hand is to it: a stiff spring that still lags behind. */
const HAND = { stiffness: 330, damping: 24 };
/** What takes it home once it is let go, and gravity, in units per second squared. */
const HOME = { stiffness: 90, damping: 13 };
const GRAVITY = 26;
/** Speed left after it hits the table. */
const BOUNCE = 0.24;
/** The spring that rights it: loose in the hand, so it lags, and quick on the table, so it rocks. */
const RIGHT = { stiffness: 150, damping: 7 };
/** Radians it leans for each unit per second squared, and its most. */
const LEAN = 0.0062;
const MOST = 0.62;
/** How much of a jolt the liquid takes up, its most, and how fast it calms a second. */
const STIR = { gain: 0.03, most: 1.25, calm: 1.5 };

/** How stirred the liquid must be to carry things off. */
const LOOSE = 0.36;

/** The point of the rounded plinth farthest along `down`, both in the globe's frame. */
function lowest(down: Float32Array, out: Float32Array) {
  const { y, width, height, depth, corner, bevel } = PLINTH;
  const [dx, dy, dz] = [down[0]!, down[1]!, down[2]!];
  const round = (corner - bevel) / Math.max(Math.hypot(dx, dy), 1e-6);
  return vec3.set(
    Math.sign(dx) * (width / 2 - corner) + dx * (round + bevel),
    y + Math.sign(dy) * (height / 2 - corner) + dy * (round + bevel),
    Math.sign(dz) * (depth / 2 - bevel) + dz * bevel,
    out,
  );
}

/** The globe as a heavy thing full of liquid: where it is, how it leans, and how stirred it is. */
export function createBody() {
  const across = clock.spring({ ...HAND });
  const roll = clock.spring({ ...RIGHT });
  const pitch = clock.spring({ ...RIGHT });
  const turn = clock.spring({ stiffness: 30, damping: 6 });
  const slosh = [
    clock.spring({ stiffness: 60, damping: 2.4 }),
    clock.spring({ stiffness: 50, damping: 2.2 }),
  ] as const;

  let height = 0;
  let rising = 0;
  let speed = 0;
  let landed = 0;
  const goal = { held: false, x: 0, y: 0 };
  const rotation = quat.identity();
  const matrix = mat4.identity();
  const centre = vec3.create();
  const lever = vec3.create();
  const down = vec3.create();
  const foot = vec3.create();

  const body = {
    /** Moves the model's frame, the globe's middle at the origin, to the world. */
    matrix,
    rotation,
    centre,
    /** Its lowest point, where it meets the table. */
    foot,
    /** How stirred the liquid is, from 0, and which way it turns. */
    whirl: 0,
    spin: 1,
    /** How hard it is being shaken now, in units per second squared, sideways. */
    push: 0,
    /** Radians it is turned about its axis, on top of what the springs do. */
    yaw: 0,
    slosh,
    /** Whether it is stirred enough to pull the dog and the snowman off their feet. */
    get loose() {
      return body.whirl > LOOSE;
    },
    get held() {
      return goal.held;
    },
    get lifted() {
      return height > 0.004;
    },
    /** How hard it hit the table in this step, 0 when it did not. */
    get landed() {
      return landed;
    },

    /** Carries it to `x`, `y` from its place on the table. */
    hold(x: number, y: number) {
      goal.held = true;
      goal.x = Math.max(-REACH.side, Math.min(REACH.side, x));
      goal.y = Math.max(0, Math.min(REACH.up, y));
    },
    letGo() {
      goal.held = false;
    },
    /** A knock on the glass at `x` from its middle, -1 to 1. */
    knock(x: number, strength = 1) {
      roll.velocity -= x * 1.8 * strength;
      pitch.velocity -= 1.3 * strength;
      rising = Math.max(rising, 1.7 * strength);
      height += 0.001;
      body.whirl = Math.min(body.whirl + 0.3 * strength, STIR.most);
    },

    step(dt: number) {
      const before = speed;
      const climbing = rising;
      landed = 0;
      if (goal.held) {
        across.step(goal.x, dt);
        rising += ((goal.y - height) * HAND.stiffness - rising * HAND.damping) * dt;
      } else {
        // On the table it slides home; the spring below is the same one, let down
        across.velocity += (-HOME.stiffness * across.value - HOME.damping * across.velocity) * dt;
        across.value += across.velocity * dt;
        rising -= GRAVITY * dt;
      }
      height += rising * dt;
      if (height <= 0) {
        if (rising < -0.5) landed = -rising;
        height = 0;
        rising = rising < -0.9 ? -rising * BOUNCE : Math.max(rising, 0);
        if (landed > 0.8) {
          roll.velocity += roll.value * 9 + across.velocity * 0.9;
          pitch.velocity += landed * 0.34;
        }
      }
      speed = across.velocity;
      const push = (speed - before) / dt;
      const lift = landed ? 0 : (rising - climbing) / dt;
      body.push += (push - body.push) * Math.min(1, dt * 30);

      const airborne = goal.held || height > 0.02;
      const lean = airborne ? Math.max(-MOST, Math.min(MOST, body.push * LEAN - speed * 0.035)) : 0;
      roll.step(lean, dt);
      pitch.step(airborne ? 0.1 : 0, dt);
      turn.step(airborne ? across.value * 0.55 : 0, dt);

      const jolt = Math.hypot(push, lift * 0.6) + landed * 2.5;
      body.whirl += Math.max(jolt - 9, 0) * STIR.gain * dt;
      body.whirl = Math.min(body.whirl * Math.exp(-STIR.calm * dt), STIR.most);
      if (Math.abs(push) > 25) body.spin += (Math.sign(push) - body.spin) * Math.min(1, dt * 5);
      slosh[0].step(Math.max(-0.45, Math.min(0.45, -push * 0.006)) - roll.value, dt);
      slosh[1].step(-pitch.value, dt);

      const tilt = Math.max(-0.8, Math.min(0.8, roll.value));
      const nod = Math.max(-0.4, Math.min(0.4, pitch.value));
      quat.fromAxisAngle([0, 0, 1], tilt, rotation);
      quat.rotateX(rotation, nod, rotation);
      quat.rotateY(rotation, body.yaw + turn.value, rotation);
      vec3.transformQuat([0, -TABLE, 0], rotation, lever);
      vec3.transformQuat([0, -1, 0], quat.conjugate(rotation), down);
      lowest(down, foot);
      const under = vec3.dot(foot, down);
      vec3.set(across.value + lever[0]!, TABLE + height + under, lever[2]!, centre);
      mat4.fromQuat(rotation, matrix);
      mat4.setTranslation(matrix, centre, matrix);
      vec3.transformMat4(foot, matrix, foot);
    },
  };
  body.step(1 / 240);
  return body;
}

export type Body = ReturnType<typeof createBody>;
