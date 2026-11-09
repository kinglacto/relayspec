#!/bin/bash
# Parallel copy FROM Turing (read-only) of checkpoints 3..8 of ckpt_list.txt; then verify all 8 sha256.
cd "$(dirname "$0")"
PFX=/home/yashas.kotre/rebuttal_backup_20261006/
while read -r want path; do
  rel=${path#$PFX}; mkdir -p "ckpt/$(dirname "$rel")"
  scp -q -o BatchMode=yes "yashas.kotre@turing.iiit.ac.in:$path" "ckpt/$rel" &
done < <(tail -n +3 ckpt_list.txt)
wait
# file 2 is copied by the earlier sequential scp; wait for it
while pgrep -f "codealpaca_20260923_fivew/export/overrides.safetensors ckpt/" >/dev/null; do sleep 2; done
bad=0
while read -r want path; do
  rel=${path#$PFX}; got=$(sha256sum "ckpt/$rel" | cut -d' ' -f1)
  if [ "$got" = "$want" ]; then echo "OK $want $rel"; else echo "SHA MISMATCH $rel $got"; bad=1; fi
done < ckpt_list.txt
[ $bad = 0 ] && echo ALL_CKPT_OK
