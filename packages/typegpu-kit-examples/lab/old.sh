#!/bin/sh
# Unpacks the kit and examples as they were before lane `rows` into lab/old, for A/B in one process.
cd "$(dirname "$0")" && rm -rf old && mkdir -p old/node_modules/@typegpu
git -C ../../.. archive 87a7528f2 packages/typegpu-kit packages/typegpu-kit-examples tsconfig.base.json | tar -x -C old \
  --exclude '*.webp' --exclude '*/fonts/*' --exclude '*/api/*' --exclude '*/tests/*'
ln -s ../../packages/typegpu-kit old/node_modules/@typegpu/kit
