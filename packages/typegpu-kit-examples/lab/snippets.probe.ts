// The docs' new snippets, resolved: rows.mdx, lists.mdx and machines.mdx.
import { d, std } from 'typegpu';
import { it } from 'vitest';
import { lists, machines, rows, table } from '@typegpu/kit';
import { recordingRoot } from '@typegpu/kit/testing';

it('resolves', async () => {
  const { root } = recordingRoot();
  const Gait = machines.define('Gait', {
    events: ['startle'],
    states: {
      walking: { next: [{ to: 'bolting', on: 'startle' }] },
      grazing: { next: [{ to: 'walking', after: 4, rate: 1 / 3 }] },
      bolting: { next: [{ to: 'walking', after: 2 }] },
    },
  });
  const Horse = table.define('Horse', {
    device: { place: d.vec2f, pace: d.f32, gait: machines.Row, events: d.u32 },
  });
  const horses = table.create(root, Horse, { capacity: 8192 });
  const { device } = horses.gpu;
  const nextGait = machines.step(Gait, 1 / 60);
  const id = horses.add({ gait: machines.start(Gait.grazing, 7) });
  horses.fields.events.set(id, Gait.events.startle);
  await rows
    .each(root, horses.live(), (i) => {
      'use gpu';
      const horse = device.$[i];
      let wanted = d.f32(3);
      if (horse.gait.state === Gait.grazing) wanted = 0;
      if (horse.gait.state === Gait.bolting) wanted = 15.5;
      horse.pace = std.mix(horse.pace, wanted, 0.1);
      let events = horse.events;
      if (std.distance(horse.place, d.vec2f()) < 30) events |= Gait.events.startle;
      horse.events = 0;
      horse.gait = nextGait(i, horse.gait, events);
    })
    .initAsync();
  const byGait = lists.create(root, horses.live(), { groups: Gait.names.length });
  await rows
    .each(root, horses.live(), (i) => {
      'use gpu';
      const gait = nextGait(i, device.$[i].gait, 0);
      device.$[i].gait = machines.Row(gait);
      byGait.append(gait.state, i);
    })
    .initAsync();
  await rows
    .each(root, byGait.groups[Gait.bolting], (i) => {
      'use gpu';
      device.$[i].pace = 9;
    })
    .initAsync();
});
