#!/bin/bash
#SBATCH --job-name=wpkg-copy
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/weights_package/copy-%j.out
# CPU-only (no --gres). Reads sources, writes ONLY under DEST. Copies (never links), verifies sha256, then adds read ACLs
# for the two teammates on DEST only (parents are handled separately).
set -uo pipefail
WP=/home/yashas.kotre/spec_decode/rebuttal/logs/weights_package
DEST=/tmp/yashas.kotre/shared/relayspec_trained_weights_20261108
hostname; df -h /tmp | tail -1; date
flock $WP/.copy.lock nice -n 19 ionice -c3 python3 $WP/copy_job.py "$@"
rc=$?
echo "copy_job rc=$rc"
python3 /home/yashas.kotre/spec_decode/rebuttal/set_acl.py --users aryama.murthy,mukund.hebbar --read-tree $DEST
python3 /home/yashas.kotre/spec_decode/rebuttal/set_acl.py --show /tmp/yashas.kotre /tmp/yashas.kotre/shared $DEST $DEST/README.md $DEST/INDEX.csv
du -sh $DEST; find $DEST -type f | wc -l; date
exit $rc
