import { readback } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Duvet } from './duvet.ts';
import { ACROSS, ALONG, DISC, PARTICLES, PATCHES, WIDTH } from './layout.ts';
import { particleAt } from './quilt.ts';

/** Particles between the ones that tell how much of the sleeper is covered. */
const SPARSE = 4;
/** How many of them lie over the dial when the duvet does. */
const COVERS = 34;

/** What the CPU knows of the duvet, a frame or two late. */
const Sense = d.struct({
  /** Where the fabric the pointer holds is. */
  held: d.vec3f,
  /** The stroke that took it, or 0 when that stroke missed the duvet. */
  stroke: d.u32,
  /** The middle of each patch, and how much of the dial is covered, from 0 to 1. */
  snooze: d.vec3f,
  cover: d.f32,
  stop: d.vec3f,
  /** Metres between the duvet's sides, across its patches. */
  wide: d.f32,
  /** How many particles are behind the dial. */
  behind: d.f32,
});

const SNOOZE = particleAt(PATCHES.snooze.x, PATCHES.snooze.y);
const LEFT = particleAt(0, PATCHES.stop.y);
const RIGHT = particleAt(WIDTH, PATCHES.stop.y);
const STOP = particleAt(PATCHES.stop.x, PATCHES.stop.y);

/** Reads back where the duvet and its patches really are, for taps and for the fight. */
export function createSense(root: TgpuRoot, duvet: Duvet) {
  const report = root.createBuffer(Sense).$usage('storage');
  const reportOut = report.as('mutable');
  const telling = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const body = duvet.bodies.$[1];
      let over = d.f32(0);
      let behind = d.f32(0);
      for (let j = d.u32(0); j < ALONG; j += SPARSE) {
        for (let i = d.u32(0); i < ACROSS; i += SPARSE) {
          const off = duvet.points.$[j * ACROSS + i].xyz - body.middle.xyz;
          const high = std.dot(off, body.axis.xyz);
          const wide = std.length(off - body.axis.xyz * high);
          if (wide < DISC.radius * 0.85) {
            over += std.select(d.f32(0), d.f32(1), high > 0 && high < 0.5);
            behind += std.select(d.f32(0), d.f32(1), high < 0 && high > -0.5);
          }
        }
      }
      const particle = duvet.held.$.particle;
      const missed = particle >= PARTICLES;
      reportOut.$ = Sense({
        held: duvet.points.$[std.select(particle, 0, missed)].xyz,
        stroke: std.select(duvet.ray.$.stroke, 0, missed),
        snooze: duvet.points.$[SNOOZE].xyz,
        cover: std.saturate(over / COVERS),
        stop: duvet.points.$[STOP].xyz,
        wide: std.distance(duvet.points.$[LEFT].xyz, duvet.points.$[RIGHT].xyz),
        behind,
      });
    }),
  });
  // Asks for every frame
  const reader = readback.create(root, report, { hz: 1000 });

  return {
    /** The last report to arrive, if any. */
    get latest() {
      return reader.latest;
    },

    /** Records the report, after the duvet's last step. */
    prepare(pass: TgpuComputePass) {
      telling.with(pass).dispatchWorkgroups(1);
    },

    reader,
  };
}
