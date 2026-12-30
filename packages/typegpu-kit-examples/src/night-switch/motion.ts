// Everything that moves, on the GPU: the waves and what they throw into the air, the ball, the
// cyclist, the birds, clouds and stars, and the pointer among them

import { cameras, type Scope } from '@typegpu/kit';
import { d, std } from 'typegpu';
import { Corner, MOVE } from './builder.ts';
import { heightAt } from './land.ts';
import { SHOW, WAVES, WAVE_SPEED, type Mechanism } from './mechanism.ts';
import { CLICKED, type Cursor } from './cursor.ts';
import { BALL, CENTRE, RIDE, TRAVEL } from './switchgear.ts';

const State = d.struct({
  /** x of the stop it left, seconds since, 1 for night, and strength. Strength 0 for none. */
  waves: d.arrayOf(d.vec4f, WAVES),
  /** Unit vector from the ball's middle towards its shining side. */
  shine: d.vec3f,
  time: d.f32,
  /** The ball's middle, before the switch shudders. */
  ball: d.vec3f,
  /** The ball's turn in radians: 0 shows the sun, π the moon. */
  turn: d.f32,
  /** The switch's sideways shudder in world units. */
  shake: d.f32,
  /** Whether it is night where no wave has been. */
  settled: d.f32,
  /** How much of the sun still faces the land, 0 to 1. */
  day: d.f32,
  /**
   * 1 while a wave runs, when land it has yet to reach flares back to the full day or night it is
   * about to lose.
   */
  held: d.f32,
  /** Where the pointer's tip rests, how far it has come down to the ball, and its press. */
  rest: d.vec3f,
  reach: d.f32,
  press: d.f32,
});

/** What a wave left at a place: 1 for night, and the seconds since it passed. */
const Passed = d.struct({
  night: d.f32,
  since: d.f32,
  /** Seconds since the nearest wave's front passed, below 0 before, and whether it brings night. */
  near: d.f32,
  brings: d.f32,
});

/** A corner in the world. */
const Placed = d.struct({ position: d.vec3f, normal: d.vec3f });

/** Seconds a thing stays in the air. */
const FLIGHT = 0.5;

/** Seconds until land still ahead of the wave may lose the light, by when it is out of sight. */
const HOLDING = 2.8;
/** How far the lamp in the ball shines from before its middle, so the track's wall stays lit. */
export const AHEAD = 2.4;

/** The cyclist crosses the avenue twice a show, and meets the first wave until someone flips it. */
const RIDE_PACE = (Math.PI * 2) / SHOW.loop;
const RIDE_START = 1.42;
/** How far the cyclist rears up, in radians. */
const WHEELIE = 0.85;
/** How far before the switch the cyclist rides, and how large. */
export const RIDER = { z: 11, size: 1.35 };
/** The pointer's size for each unit it is away from the eye, which keeps it the same on screen. */
const POINTER_SIZE = 0.0105;
/** Units a wave runs before it speeds up over the hills, and how much each later one counts. */
const SPEEDUP = { from: 30, share: 0.55 };

/** Seconds the wave takes to reach the sky after the hills before it. */
export const SKY_LAG = 0.2;

export type Motion = ReturnType<typeof createMotion>;

/** How far a wave has to run to a place, from the end of the track the ball hit. */
const runTo = (place: d.v3f, from: number) => {
  'use gpu';
  const far = std.length(place - d.vec3f(from, CENTRE, RIDE));
  return std.min(far, SPEEDUP.from) + std.max(0, far - SPEEDUP.from) * SPEEDUP.share;
};

/**
 * Where the wave meets the sky: on an upright plane through the switch that faces the eye, so one
 * round front crosses the switch and the sky behind it.
 */
const beyond = (sky: d.v3f) => {
  'use gpu';
  const eye = cameras.current.$.position;
  const ahead = std.normalize(d.vec3f(-eye.x, 0, -eye.z));
  const along = std.dot(eye * -1, ahead) / std.max(std.dot(sky - eye, ahead), 0.1);
  return eye + (sky - eye) * along;
};

/** Turns `v` by `angle` in the plane of x and y. */
const tilted = (v: d.v3f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec3f(v.x * c - v.y * s, v.x * s + v.y * c, v.z);
};

const spun = (v: d.v3f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec3f(v.x * c + v.z * s, v.y, v.z * c - v.x * s);
};

export function createMotion(root: Scope) {
  const state = root.createUniform(State);

  /** Finds the newest wave that has passed a place, `later` seconds after it would. */
  const passed = (place: d.v3f, later: number) => {
    'use gpu';
    let night = state.$.settled;
    let since = d.f32(100);
    let near = d.f32(-100);
    let brings = d.f32(0);
    for (let i = 0; i < WAVES; i++) {
      const wave = state.$.waves[i];
      if (wave.w <= 0) {
        break;
      }
      const ago = wave.y - runTo(place, wave.x) / WAVE_SPEED - later;
      if (ago > 0) {
        night = wave.z;
        since = ago;
      }
      // A wave that has passed leaves nothing of the fronts before it
      if (ago > 0 || std.abs(ago) < std.abs(near)) {
        near = ago;
        brings = wave.z;
      }
    }
    return Passed({ night, since, near, brings });
  };

  /** Height of the swell the waves push through the ground. */
  const swell = (x: number, z: number) => {
    'use gpu';
    let height = d.f32(0);
    for (let i = 0; i < WAVES; i++) {
      const wave = state.$.waves[i];
      if (wave.w <= 0) {
        break;
      }
      const run = runTo(d.vec3f(x, 0, z), wave.x);
      const ahead = wave.y * WAVE_SPEED - run;
      const crest =
        std.exp(-ahead * ahead * 0.22) - 0.45 * std.exp(-(ahead - 4) * (ahead - 4) * 0.12);
      height += wave.w * crest * std.saturate(wave.y * 5) * std.exp(-run * 0.02);
    }
    return (
      height * 0.95 * std.smoothstep(4, 7.5, std.length(d.vec2f(std.max(std.abs(x) - 9.5, 0), z)))
    );
  };

  /** Where a thing standing at `pivot` is in its jump: height and tilt, each 0 to 1, and sway. */
  const jump = (pivot: d.v2f) => {
    'use gpu';
    let up = d.f32(0);
    let tilt = d.f32(0);
    let sway = d.f32(0);
    for (let i = 0; i < WAVES; i++) {
      const wave = state.$.waves[i];
      if (wave.w <= 0) {
        break;
      }
      const since = wave.y - runTo(d.vec3f(pivot.x, 1, pivot.y), wave.x) / WAVE_SPEED;
      if (since <= 0) {
        continue;
      }
      const first = since / FLIGHT;
      const second = (since - FLIGHT) / (FLIGHT * 0.5);
      if (first < 1) {
        up += 4 * first * (1 - first) * wave.w;
        tilt += std.sin(first * Math.PI) * wave.w;
      } else if (second < 1) {
        up += 4 * second * (1 - second) * 0.2 * wave.w;
        tilt -= std.sin(second * Math.PI) * 0.25 * wave.w;
      }
      sway += std.sin(since * 13) * std.exp(-since * 2.6) * wave.w;
    }
    return d.vec3f(up, tilt, sway);
  };

  /** Where the cyclist is: to and fro across the avenue, turning round behind the houses. */
  const rider = () => {
    'use gpu';
    return d.vec2f(std.sin(state.$.time * RIDE_PACE + RIDE_START) * 6.4, RIDER.z);
  };

  /** Moves a corner to where it is now. */
  const place = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    let position = d.vec3f(corner.position);
    let normal = d.vec3f(corner.normal);
    const pivot = corner.pivot;
    const time = state.$.time;

    if (corner.moves === MOVE.hop || corner.moves === MOVE.bend) {
      const thrown = jump(pivot);
      const foot = d.vec3f(pivot.x, heightAt(pivot.x, pivot.y), pivot.y);
      const angle = (corner.seed - 0.5) * 0.7 * thrown.y * corner.lift;
      let local = tilted(position - foot, angle);
      if (corner.moves === MOVE.bend) {
        const aside = std.sign(pivot.x) * thrown.z * 0.1;
        const breeze = std.sin(time * 1.3 + corner.seed * 20) * 0.012;
        local.x += (aside + breeze) * local.y * std.abs(local.y) * 0.6;
      }
      position = foot + local;
      position.y += swell(pivot.x, pivot.y) + thrown.x * corner.lift * 1.7;
      normal = tilted(normal, angle);
    } else if (corner.moves === MOVE.shake) {
      position.x += state.$.shake;
    } else if (corner.moves === MOVE.roll) {
      position = spun(position, state.$.turn) + state.$.ball;
      position.x += state.$.shake;
      normal = spun(normal, state.$.turn);
    } else if (corner.moves === MOVE.ride) {
      const x = rider().x;
      const facing = std.select(d.f32(-1), d.f32(1), std.cos(time * RIDE_PACE + RIDE_START) > 0);
      const thrown = jump(d.vec2f(x, pivot.y));
      // The wave lifts the front wheel, and it stays up a while
      const since = passed(d.vec3f(x, 1, pivot.y), d.f32(0)).since;
      const reared = std.smoothstep(0.06, 0.32, since) * (1 - std.smoothstep(1, 1.5, since));
      const hub = d.vec3f(-0.5 * facing, 0.36, 0);
      let local = d.vec3f(position.x * facing, position.y, 0);
      local = (hub + tilted(local - hub, reared * WHEELIE * facing)) * RIDER.size;
      position = d.vec3f(x, heightAt(x, pivot.y), pivot.y) + local;
      position.y += swell(x, pivot.y) + thrown.x * corner.lift;
    } else if (corner.moves === MOVE.fly) {
      const phase = time * 0.22 + corner.seed * 1.4;
      const flap = std.sin(time * 9 + corner.seed * 40);
      const heading = phase + Math.PI / 2;
      const wing = d.vec3f(position.x, std.abs(position.x) * flap * 0.75, position.z);
      const middle = d.vec3f(
        std.cos(phase) * 21 + std.sin(corner.seed * 37) * 3,
        13.6 + std.sin(phase * 2.3 + corner.seed * 9) * 1.2,
        std.sin(phase) * 9 - 9,
      );
      // By day only: they fold away as the wave climbs
      const sky = passed(middle, d.f32(0));
      const awake = std.mix(1 - sky.night, sky.night, 1 - std.saturate(sky.since * 3));
      position = middle + spun(wing, -heading) * awake;
    } else if (corner.moves === MOVE.twinkle) {
      const sky = passed(beyond(corner.face.xyz), SKY_LAG);
      const on = std.saturate(sky.since * 5 - corner.seed * 3);
      const pop = 1 + 1.2 * std.exp(-sky.since * 5);
      const shown = std.mix(1 - on, on * pop, sky.night);
      const twinkle = 0.86 + 0.14 * std.sin(time * 2.4 + corner.seed * 60);
      position = corner.face.xyz + position * shown * twinkle;
    } else if (corner.moves === MOVE.point) {
      // Straight over the picture, and first of all to this side of the switch
      const eye = cameras.current.$.position;
      const rest = state.$.rest - eye;
      const clicked = CLICKED - eye;
      const reach = state.$.reach;
      const heading = std.normalize(
        std.mix(std.normalize(rest), std.normalize(clicked), std.smoothstep(0, 1, reach)),
      );
      const nearer = std.smoothstep(0, 0.12, reach);
      const far = std.mix(std.length(rest), std.length(clicked), nearer);
      const tip = eye + heading * far;
      const sky = passed(beyond(tip), SKY_LAG);
      const on = std.saturate(sky.since * 5 - corner.seed * 3);
      const shown = std.mix(1 - std.saturate(sky.since * 6), on, sky.night);
      position = tip + position * (far * POINTER_SIZE * shown * (1 - 0.24 * state.$.press));
    } else if (corner.moves === MOVE.drift) {
      position.x += std.sin(time * 0.12 + corner.seed * 9) * 2.4;
      position.y += std.sin(time * 0.5 + corner.seed * 5) * 0.25;
    }
    return Placed({ position, normal });
  };

  const waves = Array.from({ length: WAVES }, () => d.vec4f());
  /** The light's place, which the shadow map reads. */
  const light = { position: [0, 0, 0] as [number, number, number], range: 110 };

  return {
    state,
    passed,
    rider,
    beyond,
    swell,
    place,
    light,
    /** Uploads where the mechanism is. */
    write(mechanism: Mechanism, cursor: Cursor, upright: number, time: number) {
      waves.forEach((row, i) => {
        const wave = mechanism.waves[i];
        row.x = wave?.from ? TRAVEL + BALL : -TRAVEL - BALL;
        row.y = wave?.age ?? 0;
        row.z = wave?.night ?? 0;
        row.w = wave?.strength ?? 0;
      });
      const last = mechanism.waves.at(-1);
      const x = (mechanism.place * 2 - 1) * TRAVEL;
      const turn = mechanism.place * Math.PI;
      const shine = [Math.sin(turn), 0, Math.cos(turn)] as const;
      light.position[0] = x;
      light.position[1] = CENTRE;
      light.position[2] = RIDE + AHEAD;
      const day = Math.min(1, Math.max(0, (shine[2] + 0.62) / 1.35));
      state.write({
        waves,
        shine: d.vec3f(...shine),
        time,
        ball: d.vec3f(x, CENTRE, RIDE),
        turn,
        shake: mechanism.shake * 0.5,
        settled: mechanism.settled,
        day: day * day * (3 - 2 * day),
        rest: d.vec3f(...cursor.rest(upright)),
        reach: cursor.reach,
        press: cursor.press,
        held: last ? Math.min(1, last.age * 8, Math.max(0, HOLDING - last.age)) : 0,
      });
    },
  };
}
