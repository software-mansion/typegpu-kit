// The balls as they look: glossy vinyl with two eyes that watch where they are about to land

import { cameras, materials, passes, shading } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { BODIES } from './palette.ts';
import { BALLS, Ball, type State } from './state.ts';

const AROUND = 112;
const DOWN = 88;
/** An eye: where it sits on a ball of radius 1, its own radius, and the pupil's half angle. */
const EYE = { x: 0.3, y: 0.36, z: 0.68, radius: 0.33, pupil: 0.62 };
/** How far a pupil turns from straight ahead, in radians. */
const TURN = 0.46;

const Vertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  /** The direction from the ball's middle, in its face's frame: right, up and ahead. */
  local: d.vec3f,
  ball: d.u32,
});

const Frame = d.struct({ right: d.vec3f, up: d.vec3f, ahead: d.vec3f });
/** A ball's outline along a ray from its middle: how far, which eye (0 none), and its normal. */
const Hit = d.struct({ normal: d.vec3f, far: d.f32, eye: d.i32 });

/** Turns `v` about the unit `axis`. */
const turned = (v: d.v3f, axis: d.v3f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const across = std.cross(axis, v) * std.sin(angle);
  return v * c + across + axis * (std.dot(axis, v) * (1 - c));
};

/** The ball with its two eyeballs, each a smaller sphere that rises out of it. */
const outline = (way: d.v3f) => {
  'use gpu';
  const hit = Hit({ normal: d.vec3f(way), far: 1, eye: 0 });
  for (const side of tgpu.unroll([-1, 1])) {
    const middle = d.vec3f(EYE.x * side, EYE.y, EYE.z);
    const along = std.dot(way, middle);
    const inside = along * along - std.dot(middle, middle) + EYE.radius * EYE.radius;
    if (inside > 0 && along > 0) {
      const far = along + std.sqrt(inside);
      if (far > hit.far) {
        hit.far = far;
        hit.eye = side;
        hit.normal = (way * far - middle) / EYE.radius;
      }
    }
  }
  return hit;
};

/** A direction or offset flattened as the ball is by an impact. */
const flattened = (v: d.v3f, squash: number) => {
  'use gpu';
  return v * d.vec3f(1 + squash * 0.5, 1 - squash, 1 + squash * 0.5);
};

export function createFaces(root: TgpuRoot, state: State) {
  const corners: number[] = [];
  for (let i = 0; i < DOWN; i++) {
    for (let k = 0; k < AROUND; k++) {
      const a = i * (AROUND + 1) + k;
      corners.push(a, a + 1, a + AROUND + 1, a + 1, a + AROUND + 2, a + AROUND + 1);
    }
  }
  const indices = root.createBuffer(d.arrayOf(d.u32, corners.length), corners).$usage('index');
  const balls = state.balls.buffer.as('readonly');
  const now = root.createUniform(d.f32);
  const eye = root.createUniform(d.vec4f);
  const bodies = tgpu.const(
    d.arrayOf(d.vec4f, BALLS),
    BODIES.slice(0, BALLS).map((body) => d.vec4f(body, 1)),
  );

  /** The way a ball faces: at the viewer, upright in the picture, turned by its somersault. */
  const frameOf = (ball: d.Infer<typeof Ball>) => {
    'use gpu';
    const way = eye.$.xyz - ball.position;
    // Seen from above, where the viewer stands says little, so the picture's own up decides
    const back = d.vec2f(std.sin(eye.$.w), std.cos(eye.$.w)) * (std.max(way.y, 0) * 0.8);
    const flat = std.normalize(way.xz + back + d.vec2f(0, 1e-4));
    // It turns towards what it looks at as far as its face still shows
    const seen = ball.gaze.xz - ball.position.xz;
    const across = flat.y * seen.x - flat.x * seen.y;
    const off = std.atan2(across, std.dot(flat, seen) + 1e-4);
    const near = std.smoothstep(0.5, 2, std.length(seen)) * std.smoothstep(3.1, 2.4, std.abs(off));
    const turn = std.clamp(off * 0.6, -0.75, 0.75) * near;
    const level = d.vec3f(
      flat.x * std.cos(turn) + flat.y * std.sin(turn),
      0,
      flat.y * std.cos(turn) - flat.x * std.sin(turn),
    );
    // One that looks at the viewer turns its whole face up
    const met =
      std.smoothstep(2, 0.5, std.distance(ball.gaze, eye.$.xyz)) * std.step(1.3, ball.wide);
    const lift = std.clamp(
      std.atan2(way.y, std.length(way.xz)) * std.mix(0.8, 0.96, met),
      0.1,
      std.mix(1.25, 1.45, met),
    );
    const right = std.normalize(std.cross(d.vec3f(0, 1, 0), level));
    const ahead = level * std.cos(lift) + d.vec3f(0, std.sin(lift), 0);
    let angle = d.f32(0);
    if (ball.flip.w > 0) {
      const t = std.saturate(ball.air / ball.flip.w);
      angle = std.smoothstep(0, 0.92, t) * 2 * Math.PI;
    }
    const axis = ball.flip.xyz;
    return Frame({
      right: turned(right, axis, angle),
      up: turned(std.cross(ahead, right), axis, angle),
      ahead: turned(ahead, axis, angle),
    });
  };

  let count: number = BALLS;
  const drawing = passes.drawing({
    label: 'balls',
    Vertex,
    indices,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const ball = Ball(balls.$[instanceIndex]);
      const around = (d.f32(vertexIndex % (AROUND + 1)) / AROUND) * 2 * Math.PI;
      // The poles lie along the face, and most rings go around the eyes
      const row = d.f32(std.intdiv(vertexIndex, AROUND + 1)) / DOWN;
      const down = row * (0.45 + 0.55 * row * row) * Math.PI;
      const local = d.vec3f(
        std.sin(down) * std.cos(around),
        std.sin(down) * std.sin(around),
        std.cos(down),
      );
      const frame = frameOf(ball);
      const hit = outline(local);
      const out = (frame.right * local.x + frame.up * local.y + frame.ahead * local.z) * hit.far;
      const world =
        ball.position + flattened(out, ball.squash) * (ball.radius * std.max(ball.size, 1e-3));
      return Vertex({ position: cameras.toClip(world), world, local, ball: instanceIndex });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const ball = Ball(balls.$[vertex.ball]);
      const frame = frameOf(ball);
      const local = std.normalize(vertex.local);
      const hit = outline(local);
      const facing = frame.right * hit.normal.x + frame.up * hit.normal.y;
      const normal = std.normalize(
        flattened(facing + frame.ahead * hit.normal.z, -ball.squash * 0.8),
      );
      const blur = std.max(std.length(std.fwidth(vertex.local)), 1e-4);
      const body = bodies.$[vertex.ball].xyz;
      let colour = d.vec3f(body);
      let rough = d.f32(0.16);
      let open = d.f32(1);

      if (hit.eye !== 0) {
        // The pupil turns to what the ball looks at, and a lid covers the top of the eye
        const way = std.normalize(ball.gaze - ball.position);
        const seen = d.vec3f(
          std.dot(way, frame.right),
          std.dot(way, frame.up),
          std.dot(way, frame.ahead),
        );
        const aside = std.length(seen.xy);
        const angle = std.min(std.atan2(aside, seen.z), TURN);
        const aim = d.vec3f((seen.xy / std.max(aside, 1e-4)) * std.sin(angle), std.cos(angle));
        const soft = (blur * 1.2) / EYE.radius;
        const spread = std.acos(std.clamp(std.dot(hit.normal, aim), -1, 1));
        const pupil = std.smoothstep(EYE.pupil + soft, EYE.pupil - soft, spread);
        const beat = std.fract(now.$ * 0.31 + d.f32(vertex.ball) * 0.37);
        // Never while the eyes are wide open
        const blink = std.smoothstep(0.03, 0, std.abs(beat - 0.5)) * std.step(ball.wide, 1.2);
        const lid = std.mix(std.mix(0.9, 1.5, std.saturate((ball.wide - 1) * 3)), -1.1, blink);
        const level = hit.normal.y + hit.normal.z * 0.12;
        const covered = std.smoothstep(lid - soft, lid + soft, level);
        // Shut, the lids meet in a dark line
        const lash = std.smoothstep(0.07 + soft, 0.07, std.abs(level + 0.3)) * blink;
        const inner = std.mix(d.vec3f(0.95), d.vec3f(0.012, 0.012, 0.02), pupil);
        // The seam where the eyeball leaves the ball is soft and a little dark
        const seam = std.smoothstep(0, blur * 1.5 + 0.01, hit.far - 1);
        colour = std.mix(body * 0.8, std.mix(inner, body * (0.92 - lash * 0.72), covered), seam);
        rough = std.mix(0.05, 0.16, covered);
        open = std.smoothstep(0, 0.2, hit.far - 1) * 0.4 + 0.6;
      }

      const vinyl = materials.glossy(colour, rough);
      // Down in the fabric, less of the room reaches it
      const sunk = std.saturate((-vertex.world.y + 0.1) * 0.9) * std.saturate(0.6 - normal.y);
      vinyl.occlusion = open * (1 - sunk * 0.6);
      const lit = shading.shade(vinyl, shading.pointAt(vertex.world, normal));
      return d.vec4f(std.min(lit, d.vec3f(2)), 1);
    },
    interpolate: { ball: 'flat' },
    draw(pass) {
      if (count > 0) pass.drawIndexed(corners.length, count);
    },
  });

  return {
    drawing,
    /** How many balls there are to draw. */
    set count(value: number) {
      count = value;
    },
    /** Seconds for the blinks, and where the viewer's eye is, with its yaw. */
    now,
    eye,
  };
}
