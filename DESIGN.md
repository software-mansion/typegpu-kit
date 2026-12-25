# Quads: a value you make, not a drawing you configure

A quad is a small value a shader makes from a position and a size. Plain `'use gpu'` functions turn it, move it and measure it. `quads.each` draws one per row by spreading into `passes.drawing`, as `passes.fullScreen` already does. The module has no options object and no option.

## The API

```ts
// Make one, in world units
quads.facing(position, size); // turned to the camera
quads.along(position, right, up, size);
// or in points on the screen
quads.pinned(position, size); // at a point of the world
quads.anchored(at, size); // at a corner of the picture

// Change it. Each returns a Quad
quads.moved(quad, offset); // along its own sides: pivots, margins, tiles
quads.turned(quad, angle);
quads.fringed(quad); // a pixel past its sides, for edges that fade there. Last

// Use it in the vertex stage
quads.cornerOf(quad, vertexIndex); // offset from the middle, y up
quads.toClip(quad, local); // any point of its plane: a corner, a glyph, a label

// Colour it in the fragment stage, from plain numbers
quads.uvOf(local, size); // 0 to 1 from the top left
quads.coverage(local, size); // share of the pixel covered, exact below a pixel too
quads.distance(local, size, radius); // pixels to the rounded edge, positive inside

// One per row, spread into a drawing: Vertex, at, interpolate, primitive and draw
passes.drawing({
  ...quads.each(cards.live(), (row) => {
    'use gpu';
    return quads.fringed(quads.turned(quads.facing(position(row), CARD), turn(row)));
  }),
  blend: pipelines.blend.over,
  pixelOf: ({ local, size, row }) => {
    'use gpu';
    const picture = std.textureSample(layers.$, smooth.$, quads.uvOf(local, size), layer(row));
    return picture * std.saturate(quads.distance(local, size, 0.16) + 0.5);
  },
});
```

`Quad` is a `d.struct`: `origin`, `right` and `up` in clip space, `middle` and `size` in units, and `reach`, how far past its sides it draws. Its fields are the escape hatch: `quad.right *= -1` mirrors a sprite, `quad.reach = d.vec2f(0.3)` leaves room for a soft shadow. `Corner` is `{ position, local, size, row }`. `STRIP` is `{ vertexCount: 4 }`, the draw a list needs.

Name: `quads`. "Sprites" says pictures, and this also draws bars, panels, tiles and shadows.

## The seven programs

Programs 2 to 5 are files in `packages/typegpu-kit-examples/programs/`. Program 1 is the two examples, ported.

**1. Star map and platformer.** The stars keep their hand-written pipeline and lose their corner maths:

```ts
const quad = quads.facing(star.position, d.vec2f(reach * 2));
const local = quads.cornerOf(quad, vertex);
return { position: quads.toClip(quad, local), at: local / reach, color: star.color, lift };
```

The callout is `quads.each({ capacity: 1, alive: open }, …)` over a `pinned` quad, mirrored by the signs of its `right` and `up`. The coins are `quads.each(live.groups[0], …)` over an indirect list, with their old `cutout` and `pixelOf`.

**2. `cards-2d.ts`** (148 lines). One function says where a card is, and picture, shadow and caption all lie on it:

```ts
const cardOf = (row) => { 'use gpu'; return quads.turned(quads.facing(position(row), CARD), turn(row)); };
// shadow: const quad = quads.moved(cardOf(row), d.vec2f(0, -0.12)); quad.reach = d.vec2f(SOFT);
// caption, in text.create:
place: (_position, offset, glyph) => {
  'use gpu';
  return quads.toClip(cardOf(glyph.label), offset - d.vec2f(0, CARD.y / 2 + 0.2));
},
```

**3. `sprite-crowd.ts`** (137 lines). 10,000 walkers, culled and sorted by one kernel and `sorter.order`. The order is a `rows.Live`:

```ts
const backToFront: rows.Live = { capacity: COUNT, count: order.kept, slot };
...quads.each(backToFront, (row) => {
  'use gpu';
  const quad = quads.facing(d.vec3f(feet(row), 0), SIZE);
  quad.right *= std.sign(speed(row)); // mirrored on the way back
  return quads.moved(quad, d.vec2f(0, SIZE.y / 2)); // stands on its feet
}),
// The frame of the sheet: (uvOf(local, size) + vec2f(step, 0)) / vec2f(FRAMES, 1)
```

**4. `health-bars.ts`** (130 lines). Rendered at two sizes in `pictures/`.

```ts
quads.fringed(quads.moved(quads.pinned(head, BAR), d.vec2f(0, 8))); // over a unit
quads.moved(quads.anchored(d.vec2f(1, 0), BADGE), d.vec2f(-14, -14)); // top right, 14 in
```

`anchored(at, …)` puts the point `at` of the quad on the point `at` of the picture, so a margin is the only offset to write, and a resize writes nothing.

**5. `tree-cards.ts`** (140 lines). `quads.along(foot, acrossOf(row), UP, size)` with the drawing's own `cutout`, so trees write depth and cast shadows with `light.shadow.add(cards)`. `acrossOf` faces `cameras.current`, which is the sun in the shadow map, so shadows keep their width. `pixelOf` calls `shading.shade`. `alphaToCoverage` smooths the outline under MSAA.

**6. Tiles.** Either one quad for the whole map, whose pixels find their tile (in `sprite-crowd.ts`, the cheapest), or a quad per tile, moved from one quad:

```ts
const first = quads.along(origin, X, AWAY, d.vec2f(1));
return quads.moved(first, cell(row)); // whole units: neighbours share corners to the bit
```

**7. Without `passes`.** Also a GPU test, equal pixel for pixel to the drawing:

```ts
root.with(passes.viewport, region).createRenderPipeline({
  vertex: ({ $vertexIndex }) => {
    'use gpu';
    const quad = badgeOf();
    return { $position: quads.toClip(quad, quads.cornerOf(quad, $vertexIndex)) };
  },
  primitive: { topology: 'triangle-strip' }, …
```

## The questions of the brief

- **Shared edge between tiles.** `Quad` keeps `middle` apart from `origin`, so tiles moved from one quad compute equal corners from equal numbers. In 4,000 perspective views, 300 units from the origin, tiles placed one by one left a hole or a double pixel in 2,666 views. Moved tiles did in none.
- **Hard cut-out.** `passes.drawing`'s `cutout`. It writes depth and works in shadow passes. Nothing here.
- **Smaller than a pixel.** `coverage` clips the quad against the pixel along each axis: a 0.3 × 0.3 pixel quad adds 0.0901 where the truth is 0.09. A distance to the edge alone gives 0.35, so such quads flicker and shine. For rounded ones take the smaller of the two.
- **Edge on.** Coverage goes to 0. `fringed` limits its reach where a pixel would span the whole plane.
- **Behind the camera.** Corners are linear in clip space and never divided by `w`, so the rasteriser clips them. A ground quad running under the camera is tested.
- **Order of blended rows.** Row order. `sorter.order` sorts, as in program 3. Not here.

## Kept and dropped

From `sprites.ts`, `placements.ts` and `ink.ts` (public/sprites):

- Kept: points and world units, pixel distances positive inside, premultiplied colour, allocating nothing.
- Dropped `shape`: a distance is a line in `pixelOf`, from `@typegpu/sdf` or by hand.
- Dropped `blend: 'opaque'`: it bundled three facts (blend, cutout, depth) `passes.drawing` has already.
- Dropped `cell`: `(cell + uv) / cells` is shorter than its call.
- Dropped the `ink` and `placements` modules, `color`, `Seen` and the `alive`, `span`, `draw` and `camera` options.

From `quads.ts` (41c49ced2):

- Kept: the name, `rows.Live` or `lists.Draws` as the rows, the triangle strip and the maths of the rounded distance.
- Dropped `position`, `size`, `turn`, `radius`, `color`: five "value or function" options that all feed one function of the row. Here they are that function's body.
- Dropped `smooth: false`: leave `fringed` out.
- Dropped `place`: it needs a position and an offset apart, so a pivot, a mirror and a corner anchor would each need another option. They are now `moved` and a sign.
- Dropped the fixed vertex. The star map had to pass its `lift` through the colour's opacity. Here the author replaces `Vertex` and `at`, or calls `cornerOf` and `toClip`.
- Corrected the fringe. Both grew quads along their sides by a pixel measured per corner. A pixel's width across a side is what matters once the quad is sheared by perspective.

## Rejected

1. **`quads.drawing(live, { … })`, however short.** Each next program adds a field: a pivot, a flip, outputs, depth, `alphaToCoverage`, a varying. All of them are `passes.drawing`'s already or are arithmetic on the quad. It also draws and nothing else, so text could not lie on a card.
2. **`place(position, offset)` functions shared with `text`.** Most modular on paper, and corners at equal world points come out equal. But the fringe needs the plane's slopes, so it must call `place` three times per vertex, and turning or moving must happen before `place`, in the caller. A plane gives the slopes directly, and `toClip` turns any quad back into a `place` for text.

## Cost

172 lines without comments (`sprites`, `placements` and `ink` were 274 together, the later `quads.ts` 141 with its placements borrowed from `text`).

- **Per vertex:** `facing` or `along`, three matrix by vector products; `pinned` one; `anchored` none. `turned` a sine and cosine and four scaled additions. `moved` one addition. `fringed` about a dozen vector operations and two lengths. `each` adds one read of the table's live bits, or one of the list's slot. The quad is made again for each of its 4 vertices. What a program leaves out is not in its shader.
- **Per pixel:** `uvOf` a division and a clamp. `coverage` two derivatives, two lengths, two divisions. `distance` two derivatives, two or three lengths and one branch. No textures, no buffers. Between the stages: 2 interpolated numbers and 3 flat ones.

## Ran and reasoned

Ran, on this Mac's GPU through dawn.node: 10 GPU tests (area at six shapes, perspective, edge on, behind, tiles, table, list and sorted rows, resizes, a pipeline without `passes`), the pictures in `pictures/` (`edges-8x.png` enlarges the edges), the looks of the star map and the platformer against their old pictures, and first looks recorded for the four programs. All unit tests (1,131), type checks of the kit and the examples, lint, format, and the docs build with its link checks. The 4,000-view tile count was a one-off; the test keeps 40 views.

Only reasoned: the costs above, the smaller of `coverage` and `distance` for tiny rounded quads, bent projections (`cameras.bent()`, where a quad stays flat between its corners), reversed depth with `anchored`, React Native and Safari.

Sheets in `tests/pictures/` are from Kenney's CC0 packs Toon Characters, RTS Medieval and Foliage Pack.

## Risks

- **`fringed` and the fade are a pair the author keeps.** A fade without `fringed` loses the outer half pixel, `fringed` without a fade draws a pixel too large. An option would hide this and bring back `smooth`.
- **More lines for the plainest sprite.** Position, size and a texture take 12 lines where an options object takes 8.
- **A quad is a plane.** Bent, curled or waving cards need more vertices: a mesh.
- **Order of modifiers matters.** Mirror before `moved`, `fringed` last. It is said on each function, not enforced.
- **Names across the kit.** `text.Quad` is a laid out glyph and should become `text.Glyph`. `particles.QUAD` equals `quads.STRIP`; keep one. `text.facing(position, offset)` and `quads.facing(position, size)` read alike and take different second arguments. `quads.each` and `rows.each` both mean "for each row", but one gives parts of a drawing and the other a kernel.
- **`text.screen` takes pixels from the top left**, `anchored` a share of the picture and points. Text on an `anchored` quad avoids it, and `text.screen` may then go.
- **A sorted order draws its culled rows** as four empty vertices each, since `sorter.order` gives a count on the GPU but no indirect draw. A list has one.
- **A very long quad seen in perspective** gets its fringe from its far end, so its near end shades some empty pixels.
