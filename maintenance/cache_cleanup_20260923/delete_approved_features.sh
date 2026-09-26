#!/usr/bin/env bash
set -euo pipefail

receipt_root="/home/yashas.kotre/spec_decode/maintenance/cache_cleanup_20260923"
mkdir -p "$receipt_root/inventories"

stamp="$(date --iso-8601=seconds)"
jobs_file="$receipt_root/active_jobs_before_delete.txt"
squeue -h -u yashas.kotre -o '%i|%T|%N|%j' > "$jobs_file"
if [[ -s "$jobs_file" ]]; then
  echo "Refusing cleanup because yashas.kotre has active Slurm jobs:" >&2
  cat "$jobs_file" >&2
  exit 2
fi

paths=(
  "/scratch/node08/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/collection/T1/eeb924fe7ad16dbf859f683eb9bdd083a5e52d5bbde40b097bd80f1886f71fcb/features"
  "/scratch/node08/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/collection/T2/3172dbd2676dbbd9266ae3fc405caa62976a7ff9f5ad3f09b70d8e1fc0281e14/features"
  "/scratch/node09/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/collection/T4/20038dd3d3a0ba2f3523fc9b8f5dc07d10887c5f978e8d9de518b0a80df30395/features"
  "/scratch/node08/yashas.kotre/spec_decode/experiments/dflash_matched_domain_20260922/collection/chat/ba89d45b88f8e0a89079c4b232a6d9c5c003a5e2890d01416267fd08cb626c5f/features"
  "/scratch/node08/yashas.kotre/spec_decode/experiments/dflash_matched_domain_20260922/collection/codealpaca/ea3d84edd8751b79185ba241d4aa2b3558f0b3b594e1f8ccfc0756136e635557/features"
  "/scratch/node08/yashas.kotre/spec_decode/experiments/dflash_matched_domain_20260922/seed_extension_collection/chat/f89e61e683702b9d5fdb0bc53d6638012e3e99793166b4bd44baa8b8b4f2dc84/features"
  "/scratch/node08/yashas.kotre/spec_decode/experiments/dflash_matched_domain_20260922/seed_extension_collection/codealpaca/52a3f777e705e8ef201177177f6ee9ef69d0c71034d03ee00b7a4af0d0ab41e2/features"
)

expected_bytes=(
  610205761536
  609484955648
  696312414208
  268986802176
  99377680384
  47605284864
  9677754368
)

expected_files=(
  55418
  55418
  55418
  32768
  32768
  5792
  3244
)

printf 'timestamp\tpath\tbytes\tfiles\trollouts_preserved\tinventory_sha256\n' > "$receipt_root/deleted_features.tsv"
df -B1 /scratch/node08 /scratch/node09 > "$receipt_root/df_before.txt"

for i in "${!paths[@]}"; do
  path="${paths[$i]}"
  expected_size="${expected_bytes[$i]}"
  expected_count="${expected_files[$i]}"

  case "$path" in
    /scratch/node08/yashas.kotre/spec_decode/*/features|/scratch/node09/yashas.kotre/spec_decode/*/features) ;;
    *) echo "Path is outside the cleanup allowlist shape: $path" >&2; exit 3 ;;
  esac
  [[ "$(basename "$path")" == "features" ]] || exit 3
  [[ -d "$path" && ! -L "$path" ]] || {
    echo "Expected a real directory: $path" >&2
    exit 4
  }
  [[ "$(readlink -f "$path")" == "$path" ]] || {
    echo "Unexpected canonical path for $path" >&2
    exit 4
  }

  actual_size="$(du -sx -B1 "$path" | awk '{print $1}')"
  actual_count="$(find "$path" -xdev -type f -printf '.' | wc -c)"
  [[ "$actual_size" == "$expected_size" ]] || {
    echo "Size changed for $path: expected $expected_size, found $actual_size" >&2
    exit 5
  }
  [[ "$actual_count" == "$expected_count" ]] || {
    echo "File count changed for $path: expected $expected_count, found $actual_count" >&2
    exit 5
  }

  parent="$(dirname "$path")"
  [[ -d "$parent/rollouts" ]] || {
    echo "Sibling rollouts directory is missing for $path" >&2
    exit 6
  }

  label="$(printf '%02d' "$((i + 1))")_$(basename "$(dirname "$(dirname "$path")")")_$(basename "$(dirname "$path")")"
  inventory="$receipt_root/inventories/${label}.tsv.gz"
  find "$path" -xdev -type f -printf '%s\t%T@\t%P\n' | LC_ALL=C sort | gzip -9 > "$inventory"
  inventory_hash="$(sha256sum "$inventory" | awk '{print $1}')"

  rm -rf --one-file-system -- "$path"
  [[ ! -e "$path" ]] || {
    echo "Deletion did not complete for $path" >&2
    exit 7
  }
  [[ -d "$parent/rollouts" ]] || {
    echo "Sibling rollouts disappeared for $path" >&2
    exit 8
  }

  printf '%s\t%s\t%s\t%s\tyes\t%s\n' \
    "$stamp" "$path" "$actual_size" "$actual_count" "$inventory_hash" \
    >> "$receipt_root/deleted_features.tsv"
done

df -B1 /scratch/node08 /scratch/node09 > "$receipt_root/df_after.txt"
(cd "$receipt_root" && sha256sum deleted_features.tsv > deleted_features.tsv.sha256)
date --iso-8601=seconds > "$receipt_root/completed_at.txt"
