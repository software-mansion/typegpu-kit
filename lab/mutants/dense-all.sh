cd $ROOT; T=/Users/konradreczko/Projects/TypeGPU/kit-0.3-lab
for m in $(node -e "console.log([...new Set(JSON.parse(require('fs').readFileSync('$STUDY/dense.json')).map(m=>m.module))].join(' '))"); do
  for try in 1 2 3 4 5 6; do
    f=packages/typegpu-kit/src/$m.ts; [ -f $f ] || f=$f"x"; cp $f $STUDY/dense-saved
    $T/vt timeout 200 node $STUDY/dense-run.mjs $m; code=$?
    cmp -s $f $STUDY/dense-saved || cp $STUDY/dense-saved $f
    [ $code = 0 ] && break; echo "$m exit $code"; [ $code = 2 ] && break
  done
done
