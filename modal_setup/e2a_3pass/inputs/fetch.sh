#!/bin/bash
# Copy the 8 paper checkpoints FROM Turing (read-only) preserving the backup path layout, then verify sha256.
set -euo pipefail
cd "$(dirname "$0")"
PFX=/home/yashas.kotre/rebuttal_backup_20261006/
while read -r want path; do
  rel=${path#$PFX}; mkdir -p "ckpt/$(dirname "$rel")"
  scp -q -o BatchMode=yes "yashas.kotre@turing.iiit.ac.in:$path" "ckpt/$rel"
  got=$(sha256sum "ckpt/$rel" | cut -d' ' -f1)
  [ "$got" = "$want" ] && echo "OK $rel" || { echo "SHA MISMATCH $rel $got"; exit 1; }
done < ckpt_list.txt
echo ALL_CKPT_OK
