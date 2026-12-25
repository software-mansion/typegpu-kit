# Radix sort (vendored)

Copied from TypeGPU's `packages/typegpu-algorithm/src` at `271d2310f`, the head of [TypeGPU #3629](https://github.com/software-mansion/TypeGPU/pull/3629), which uses subgroups on a root that has them. Edit only for compiler or platform compatibility, or for a performance change recorded below. `sorter.ts` publishes the radix sort; change the kit's API there, not here.

## Local differences

- `pipelines` on a sorter and a scan lists their pipelines, which `sorter.initAsync` hands to the kit's compiler.
- `radix/` takes `skip`, a key whose elements the first pass leaves out, so later passes read only the others. Their number follows the tiles' counts, where the scan sums it, and `kept` reads it.
- `radix/` takes `count`, a GPU function giving how many elements to sort from the front.
- With `skip` or `count`, workgroups past the last element a pass reads exit early: a count before it reads keys, a scatter before the eight rounds of ranking.
- `order` sorts `u32` keys by their low 16 bits into the indices they came from. The first scatter packs the index above the byte the second one needs, so neither pass has a payload.
- `radix/` binds a pass's `shift` with its keys, which leaves a bind group for a `count` that reads a buffer beside `values`. WebGPU guarantees four.
- The bitonic sort is left out, since nothing in the kit reaches it.
