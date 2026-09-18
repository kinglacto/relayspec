# Current Phase 2 execution policy — 2026-09-13

User authorized the full `phase2.md` study, including T4 and mandatory T1 EAGLE-3 standalone/concurrency baselines. Use node08 and node09, up to8 assistant GPUs total; monitor stable runs about every20minutes. Transformers for feature reconstruction, fitting and standalone/probes; vLLM for the explicitly requested T1 concurrency study at1/4/8/16/32 clients. The600GPU-hour cumulative budget still applies. Earlier rerun-only/no-training instructions below are historical, superseded for Phase2. All materially different paths still require the AGENTS.md preflight gate.

> Current backend policy (2026-09-13): Transformers for all standalone work and feature reconstruction; vLLM only for mixture-of-LoRAs and target-router/MoE serving. Historical backend descriptions below are provenance, not launch defaults.

# Current execution policy — Transformers evaluation only

Use nodes **node08 and node09**, up to **8 assistant GPUs concurrently** (four L40S per node). Transformers replaces vLLM for the current rerun. Reuse all18 existing AUF checkpoints; **no training**. Rerun AR/native baselines for all3active target LoRAs, then evaluate six architectures/domain on the same128prompts. BF16, defaultSDPA, greedy/nonthinking, original caps2048/8192/2048. Per latest user instruction: **no cross-method token-agreement checks and no output-length validity checks**. Continue recording output-token counts, timing and acceptance for the results. Poll approximately every10minutes; stay through completion and provide the final table. Supersedes older node/cap/precision/exact-agreement release restrictions for this rerun. Budget remains600GPU-hours.

# Active GPU policy — 2026-09-12

User authorizes up to **8 simultaneous GPUs total across assistant-launched work**, repo-wide. This supersedes older2/4GPU instructions below; independent user jobs are excluded. Scheduler availability may be lower. Current work is GSM8K Transformers AR/native only on node09.

# Turing HPC User Guide

Cleaned Markdown version of the IIIT-H Turing User Guide. MediaWiki navigation, scripts, styling, empty UI elements, and other HTML-only content have been removed. No external information has been added.

Source revision: 98  
Source page last edited: 29 May 2026

## Important source inconsistencies

- The overview says the cluster has **13 nodes**, while the hardware table lists compute nodes `node01` through `node14` in addition to the Turing/master node.
- One interactive-job example uses `module load cuda/12.6`, but `cuda/12.6` does not appear in the environment-module list on the source page.
- The `u22` partition table lists `MaxTime = 4:00:00`, while the QoS table lists longer wall times and the sample batch script requests `1-00:00:00`. The source does not explain this discrepancy.

---

## 1. Overview

The Turing cluster comprises thirteen nodes, each equipped with either dual AMD EPYC 9124 processors or dual Intel Xeon Gold 6326 processors, offering 64 virtual cores per node.

Each node provides 384 or 512 GB of high-speed memory (4800 MHz DDR5 ECC or 3200 MHz DDR4) and features four NVIDIA RTX 6000 or L40S GPUs.

The nodes are interconnected via a 10 Gigabit Ethernet network and include 14 TB of local scratch storage.

All compute nodes run Ubuntu 22.04 LTS. Job scheduling and resource management are handled by **SLURM**.

---

## 2. Applying for an Account

To request an account, email `hpc.admin@iiit.ac.in` from your institute email address.

Faculty-advisor approval is mandatory.

Include:

- Name
- Roll Number / Employee ID
- Research Center / Group
- Faculty Advisor Name

If you do not have an institute email address, for example as an intern, your faculty advisor must ask the IT Office at `help@iiit.ac.in` to create an LDAP entry.

The request should specify:

- Duration of required access
- Whether VPN access is needed

---

## 3. Accessing Turing

### 3.1 Logging In

Turing is accessible via SSH when connected to the IIIT LAN.

For off-campus access, use the IIIT VPN:

- https://vpn.iiit.ac.in/

Your user ID is your email address, with or without the domain name.

Your password is the same as your email password.

```bash
ssh -X email_id@turing.iiit.ac.in
```

### 3.2 Changing Password

Use the IIIT Password Reset Portal:

- https://passwordreset.iiit.ac.in/

If you do not remember your current password, contact:

```text
help@iiit.ac.in
```

### 3.3 Moving Files to and from Turing

#### Local machine -> Turing

Using `scp`:

```bash
scp -r local_directory email_id@turing.iiit.ac.in:
```

Using `rsync`:

```bash
rsync -avz local_directory email_id@turing.iiit.ac.in:
```

#### Turing -> local machine

Using `scp`:

```bash
scp -r email_id@turing.iiit.ac.in:remote_directory .
```

Using `rsync`:

```bash
rsync -avz email_id@turing.iiit.ac.in:remote_directory .
```

Both `scp` and `rsync` can transfer files locally or over a network.

If a transfer is interrupted, `rsync` can resume from where it left off when the command is run again.

---

## 4. Compute Hardware, Partitions, Accounts, and QoS

### 4.1 Nodes

| Node | CPU | RAM | GPU |
|---|---|---|---|
| Turing / Master | 2 x Intel Xeon Platinum 8360Y 2.40 GHz | 16 x 32 GB DDR4 3200 MHz | None |
| node01 | 2 x AMD EPYC 9124 3.0 GHz | 12 x 32 GB DDR4 4800 MHz | 4 x RTX 6000 48 GB |
| node02 | 2 x AMD EPYC 9124 3.0 GHz | 12 x 32 GB DDR4 4800 MHz | 4 x RTX 6000 48 GB |
| node03 | 2 x AMD EPYC 9124 3.0 GHz | 12 x 32 GB DDR4 4800 MHz | 4 x RTX 6000 48 GB |
| node04 | 2 x AMD EPYC 9124 3.0 GHz | 12 x 32 GB DDR4 4800 MHz | 4 x RTX 6000 48 GB |
| node05 | 2 x AMD EPYC 9124 3.0 GHz | 12 x 32 GB DDR4 4800 MHz | 4 x L40S 48 GB |
| node06 | 2 x Intel Xeon 6326 2.9 GHz | 16 x 32 GB DDR4 3200 MHz | 4 x L40S 48 GB |
| node07 | 2 x Intel Xeon 6326 2.9 GHz | 16 x 32 GB DDR4 3200 MHz | 4 x L40S 48 GB |
| node08 | 2 x Intel Xeon 6326 2.9 GHz | 16 x 32 GB DDR4 3200 MHz | 4 x L40S 48 GB |
| node09 | 2 x Intel Xeon 6326 2.9 GHz | 16 x 32 GB DDR4 3200 MHz | 4 x L40S 48 GB |
| node10 | 2 x AMD EPYC 7742 2.25 GHz | 16 x 64 GB DDR4 3200 MHz | 8 x A100 40 GB |
| node11 | 2 x Intel Xeon 6326 2.9 GHz | 16 x 32 GB DDR4 3200 MHz | 4 x L40S 48 GB |
| node12 | 2 x Intel Xeon 6326 2.9 GHz | 16 x 32 GB DDR4 3200 MHz | 4 x L40S 48 GB |
| node13 | 2 x Intel Xeon 6326 2.9 GHz | 16 x 32 GB DDR4 3200 MHz | 4 x L40S 48 GB |
| node14 | 2 x Intel Xeon 6326 2.9 GHz | 16 x 32 GB DDR4 3200 MHz | 4 x L40S 48 GB |

### 4.2 Partitions

| Partition | Nodes | DefMemPerCPU | MaxMemPerCPU | Gres | MaxTime |
|---|---|---:|---:|---|---|
| `u22` | `nodes[01-09,11-14]` | 2048 MB | 8000 MB | `gpu:4` | `4:00:00` |
| `u22` | `node10` | 2048 MB | 8000 MB | `gpu:8` | `4:00:00` |

### 4.3 SLURM Accounts

A SLURM account functions like a bank account for computing resources.

- Every user belongs to at least one account.
- Resources consumed by a job are charged to the account specified at submission time.
- Each user is assigned to a SLURM account named after their faculty advisor's email ID **without the domain name**.

### 4.4 QoS

QoS = Quality of Service.

| QoS | GrpTRES | GrpTRESMins | MaxWall | Priority |
|---|---|---|---|---:|
| `low` | `cpu=16, gres/gpu=1` | `cpu=691200, gres/gpu=43200` | `06:00:00` | 10 |
| `medium` | `cpu=64, gres/gpu=4` | Account Limits | `4-00:00:00` | 100 |
| `high` | `cpu=128, gres/gpu=8` | Account Limits | `7-00:00:00` | 200 |

---

## 5. Storage

The cluster currently provides two storage locations for user data:

- `/home`
- `/scratch`

A parallel file system, `/pfs`, is planned for the future.

### 5.1 `/home`

Your home directory is:

```text
/home/$USER
```

Properties:

- Mounted on all compute nodes.
- Stored on ZFS-based storage.
- Disk quota: **50 GB**.
- Intended for:
  - source code,
  - scripts,
  - essential data,
  - Python package installations.

#### Snapshots

Automated snapshots are available at:

```text
$HOME/.zfs/snapshot
```

Retention:

- 24 hourly snapshots
- 7 daily snapshots

Snapshot storage does not count toward the normal home disk quota, but significant data churn between snapshots can consume the allocated snapshot buffer.

Check snapshot usage with:

```bash
zfs list -t snapshot home/$USER
```

If you receive a `quota exceeded` error despite reported usage being below 50 GB, contact:

```text
hpc.admin@iiit.ac.in
```

Check disk-usage details using:

```bash
ncdu
```

### 5.2 `/scratch`

Each compute node has **14 TB of NVMe-based local scratch storage**.

Properties:

- Data is retained for up to **15 days**.
- Deletion is governed by file last-modification time.
- If scratch fills up, files not associated with active jobs may be removed even if they are less than 15 days old.
- Users are strongly encouraged to delete scratch data after jobs finish.
- Intended for temporary/intermediate computation data.
- Do **not** use scratch for long-term storage.

From the master node, compute-node scratch directories are mounted read-only as:

```text
/scratch/node01
/scratch/node02
...
```

### 5.3 `/pfs`

A parallel file system (PFS) is planned for the future.

It is intended to provide:

- High-performance scalable access for data-intensive workloads
- Shared workspace across compute nodes

---

## 6. Environment Modules

The source page lists the following available modules:

```text
dot
module-git
module-info
modules
null
u22/amber/24
u22/cmake/3.31.7
u22/cmake/4.0.1
u22/cuda/9.2
u22/cuda/11.7
u22/cuda/11.8
u22/cuda/12.4
u22/cuda/12.9
u22/cudnn/9.1.0-cuda-12
u22/cudnn/9.7.0-cuda-12.8
u22/ffmpeg/7.1.1
u22/fftw/3.3.10
u22/gflags/2.2.2
u22/go/1.23.5
u22/google-glog/0.7.1
u22/gromacs/2021.4-plumed2
u22/gromacs/2023-plumed
u22/gromacs/2023-plumed-v2
u22/gromacs/2023.1-plumed
u22/gromacs/2024.3-plumed
u22/gromacs/2025.1
u22/intel/compiler-intel-llvm/2025.1.1
u22/intel/compiler-rt/2025.1.1
u22/intel/compiler/2025.1.1
u22/intel/mkl/2025.1
u22/intel/tbb/2022.1
u22/intel/umf/0.10.0
u22/lammps/29AUG24
u22/leptonica/1.85.0
u22/matlab/R2024a
u22/namd/3.0.1-multicore-cuda
u22/nvhpc/25.3
u22/openmpi/4.0.1-cuda-9.2
u22/openmpi/5.0.6
u22/openmpi/5.0.6-cuda
u22/openmpi/5.0.7-cuda-12.4
u22/plumed/2.8.0
u22/plumed/2.9.0
u22/plumed/2.9.1
u22/plumed/2.9.3
u22/python/3.12.4
u22/quantum.espresso/7.4.1
u22/quantum.espresso/7.4.1-v2
u22/quantum.espresso/7.4.1-v3
u22/R/4.1.3
u22/R/4.5.0
u22/RASPA2/2.0.47
u22/rclone/1.69.1
u22/singularity-ce/4.2.2
u22/TensorRT/10.8.0.43
u22/tesseract/5.5.0
u22/use.own
u22/vasp/6.4.2
use.own
```

---

## 7. Interactive Job Submission

Interactive jobs give you a shell on a compute node inside a SLURM allocation.

Example request:

- 12 CPU cores
- `u22` partition
- account `xxx`
- 1 GPU

```bash
sinteractive -c 12 -p u22 -A xxx -g 1
```

Example output:

```text
salloc: Granted job allocation 141
user1@node03:~$
```

Once allocated, you are on the compute node and can run commands normally.

The source gives this example:

```bash
module load cuda/12.6
nvidia-smi
python your_script.py
```

> Source note: `cuda/12.6` is used in this example but is not present in the environment-module list above.

### Assigned GPUs

Your assigned GPU IDs are exposed via:

```bash
echo $CUDA_VISIBLE_DEVICES
```

The value lists the GPU index or indices that the job is allowed to see.

### Useful SLURM Commands

View your jobs:

```bash
squeue -u $USER
```

Show detailed information for a job:

```bash
scontrol show job <jobid>
```

Cancel a job:

```bash
scancel <jobid>
```

---

## 8. Batch Jobs

Batch jobs run non-interactively from a job script submitted with `sbatch`.

Submit a batch job:

```bash
sbatch jobscript.sh
```

Output and errors typically go to:

```text
slurm-<jobid>.out
```

unless overridden using:

```bash
#SBATCH --output=...
#SBATCH --error=...
```

### Sample Python Batch Script

```bash
#!/bin/bash

#SBATCH -A xxx
#SBATCH --qos=medium
#SBATCH -n 12
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=2048
#SBATCH --time=1-00:00:00
#SBATCH --mail-type=END

module load cuda/12.9

echo "Running on host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

python your_script.py
```

Replace:

- `xxx` with the appropriate SLURM account.
- `your_script.py` with the program to run.

> Source note: the sample requests `--time=1-00:00:00`, while the `u22` partition table on the same page lists `MaxTime = 4:00:00`.

---

## 9. SLURM Commands for Account Coordinators

This section is only relevant to designated SLURM account coordinators.

A coordinator manages access and resource utilization within assigned SLURM accounts.

Responsibilities listed in the source:

- Add or remove users from SLURM accounts.
- Allocate CPU and GPU minutes.
- Set maximum CPU and GPU limits for users.
- Cancel or hold jobs.
- Monitor and report resource usage.

### 9.1 Add / Remove Users from a SLURM Account

Add a user:

```bash
sacctmgr add user <user_name> account=<account_name>
```

Remove a user:

```bash
sacctmgr remove user <user_name> account=<account_name>
```

### 9.2 List Users Associated with a SLURM Account

```bash
sacctmgr list assoc account=<account_name> format=Account,User%20,GrpTRES%20,GrpTRESMins%30,QOS
```

### 9.3 Modify User Limits

Set a CPU-minute quota of 6000 minutes and GPU-minute quota of 600 minutes:

```bash
sacctmgr modify user where user=<user_name> account=<account_name> set GrpTRESMins=cpu=6000 GrpTRESMins=gres/gpu=600
```

Set the maximum number of jobs a user can run to 1:

```bash
sacctmgr modify user where account=<account_name> name=<user_name> set MaxJobs=1
```

Set a concurrent limit of 16 CPU cores and 1 GPU:

```bash
sacctmgr modify user <user_name> set MaxTRES=cpu=16 MaxTRES=gres/gpu=1
```

### 9.4 List Jobs

By user:

```bash
squeue -u <user_name>
```

By account:

```bash
squeue -A <account_name>
```

### 9.5 Cancel Jobs

By job ID:

```bash
scancel <jobid>
```

By user:

```bash
scancel -u <user_name>
```

All jobs for an account:

```bash
scancel -A <account_name>
```

### 9.6 List Accumulated TRES-Minutes for an Account

```bash
sshare -a -l -A <account_name> -n -o Account,User%20,GrpTRESRaw%110
```

### 9.7 Generate a Monthly Usage Report

Example from the source for October 2025:

```bash
sreport cluster AccountUtilizationByUser Account=<account_name> -T cpu,gres/gpu Start=10/01/25 End=11/01/25
```

---

## 10. Empty Sections in the Source

The source page contains headings for the following policies but provides no content under them:

- Account Policies
- Software Policies
- Security Policies
- Backup Policies

### Project source transfers with verified chunks

For current experiment source transfers, use `experiments/dflash_target_router_20260910/control.py:sync`, backed by `sync_support.py`. It hashes existing project files and uploads only changes in small verified chunks through `/home/yashas.kotre/spec_decode/transfer_staging/`, which is shared with compute nodes. The archive is then extracted into the study under `/tmp/yashas.kotre/spec_decode/` and temporary chunks are removed. Large two-hop SSH stdin transfers have stalled on the current connection; this path keeps transfers bounded without altering SSH or system network configuration. Read-only reference files already on the destination are reused. CPU access grants do not reserve GPUs; GPU launch reservations remain separately enforced by `turing_budget.json`.

## Current user node policy (2026-09-12)

Use **node12 only** for future assistant training, evaluation, validation and probe jobs until the user changes this policy. Do not launch new compute jobs on node06 or other nodes. Existing authorized node06-to-node12 input transfers may finish; source reads needed to complete migration remain limited to spec_decode. The existing assistant GPU cap is unchanged; node12 has four L40S GPUs, and scheduler/account limits still apply.

## Current node policy — supersedes node12-only (2026-09-12)

User explicitly requested moving required files and all current jobs to node06 after node12 scratch errors and a missing NVMe device. Use node06 for current training, evaluation and gates. Reuse existing node06 caches; preserve migrated checkpoints and recover failed output files through evaluation where raw source reads fail. No new node12 experiment runs or bulk backup. Assistant GPU cap remains unchanged; queue waits for scheduler availability.

## Current node policy — node09 (2026-09-12)

User authorized required file migration and replacement jobs on node09. Cancel older assistant jobs. Priority: optimized standalone AR/native for all three target LoRAs, then deployment and probes. Use shared pinned opsd environment and project-only node09 paths.

**One-time T2 generation exception (2026-09-13):** user authorized peak vLLM to generate the missing 4,096 base-Qwen3-4B responses, 4,096-token response cap, original saved nonthinking prompts, eight GPUs on nodes08/09. Transformers remains the default for feature extraction, training and standalone evaluation; existing vLLM deployment exception remains. Job33939 generates data only.
