#!/bin/sh
# Extracts the kit, the examples and the docs figures at a commit into packages/typegpu-kit-examples/.base,
# so both versions run in one process: sh packages/typegpu-kit-examples/tests/lab/base.sh 87a7528f2
set -e
top=$(git rev-parse --show-toplevel)
base=$top/packages/typegpu-kit-examples/.base
rm -rf "$base"
mkdir -p "$base/node_modules/@typegpu"
echo '*' > "$base/.gitignore"
cd "$top"
git archive "$1" packages/typegpu-kit packages/typegpu-kit-examples apps/typegpu-kit-docs/src/components/viz | tar -x -C "$base"
mv "$base/packages/typegpu-kit" "$base/kit"
mv "$base/packages/typegpu-kit-examples" "$base/examples"
mv "$base/apps/typegpu-kit-docs/src/components/viz" "$base/viz"
rm -rf "$base/packages" "$base/apps" "$base/examples/tests" "$base/kit/tests"
find "$base" -name 'tsconfig*.json' -delete
echo '{ "extends": "../../../tsconfig.base.json" }' > "$base/tsconfig.json"
ln -s "$top/packages/typegpu-kit/node_modules" "$base/kit/node_modules"
ln -s "$base/kit" "$base/node_modules/@typegpu/kit"
for package in "$top"/packages/typegpu-kit-examples/node_modules/@typegpu/*; do
  name=$(basename "$package")
  [ "$name" = kit ] || ln -s "$(readlink -f "$package")" "$base/node_modules/@typegpu/$name"
done
ln -s "$base/examples" "$base/node_modules/typegpu-kit-examples"
