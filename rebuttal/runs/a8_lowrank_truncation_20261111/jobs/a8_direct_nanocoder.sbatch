#!/bin/bash
#SBATCH --job-name=a8-direct_nanocoder
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=90
#SBATCH --nice=1000
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.err
bash /home/yashas.kotre/spec_decode/rebuttal/a8/a8_session.sh a8 direct_nanocoder native_p0 full k512 k256 k128 k64 k32 k16 k8 native_p1
