#!/usr/bin/env bash
# Poll the X3 validation folder for new KiCad eval releases; for each new one: fetch + verify fc range from Turing
# (read-only), upload to the relayspec-x3dev volume, launch 8 shards on Modal. Prints one line per event.
cd /home/yashas/spec_decode || exit 1
P=rebuttal/runs/x3_eagle_lr_20261109
X=modal_setup/x3_dev
WANT="maps_lr1e-3 direct_lr3e-4 direct_lr3e-3"
done_list=""
while true; do
  left=0
  for a in $WANT; do
    case " $done_list " in *" $a "*) continue;; esac
    left=1
    r=$P/validation/eval_${a}_kicad_release.json
    [ -f "$r" ] || continue
    [ -f "$P/eval/$a/validation/kicad.json" ] || { echo "$a: release present but eval receipt missing, waiting"; continue; }
    python3 -c "import json,sys; r=json.load(open('$r')); sys.exit(0 if r.get('passed') and r.get('manual_audit') else 1)" || continue
    echo "$(date +%H:%M:%S) $a kicad release found; fetching fc"
    timeout 900 python3 $X/fetch_fc.py --jobs 2 --domain kicad 2>&1 | grep -E "^$a " || true
    m=$X/inputs/fc/${a}__kicad.json
    python3 -c "import json,sys; sys.exit(0 if json.load(open('$m')).get('ok') else 1)" 2>/dev/null || { echo "$a fc fetch NOT ok, will retry"; continue; }
    okup=1
    for e in json hdr fc; do
      timeout 600 modal volume put -f relayspec-x3dev $X/inputs/fc/${a}__kicad.$e /inputs/fc/${a}__kicad.$e >/dev/null 2>&1 || okup=0
    done
    [ $okup = 1 ] || { echo "$a upload failed, will retry"; continue; }
    nohup modal run --detach $X/x3_modal.py::launch --cells $a:kicad --sharded > $X/launch_${a}_kicad.log 2>&1 &
    sleep 20
    echo "$(date +%H:%M:%S) $a kicad launched: $(grep -oE 'launching [0-9]+' $X/launch_${a}_kicad.log)"
    done_list="$done_list $a"
  done
  [ $left = 1 ] || { echo "all kicad releases launched"; exit 0; }
  sleep 120
done
