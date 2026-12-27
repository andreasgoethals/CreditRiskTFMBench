#!/bin/bash -l
# ============================================================================
# run_all_experiments.sh -- chain every CreditRiskTFMBench experiment on the VSC
# ============================================================================
#
# Compatibility orchestrator for an already validated deployment. It submits
# jobs immediately. Check pending and running jobs and result identities
# before starting another campaign.
#
# Default behaviour (no arguments) -- run Experiments 1 to 3 in sequence,
# each waiting on the previous via SLURM ``--dependency=afterok``:
#
#     bash scripts/run_all_experiments.sh
#
# Run a subset (one or more experiment names). Order matters -- each
# experiment chains after the previous one in the list:
#
#     bash scripts/run_all_experiments.sh Experiment1
#     bash scripts/run_all_experiments.sh Experiment1 Experiment2
#     bash scripts/run_all_experiments.sh Experiment2 Experiment3
#
# Under the hood
# --------------
# For each requested experiment, the script invokes
# ``creditrisktfmbench experiment <NAME>`` which:
#   1. Reads the experiment's YAML configs.
#   2. Auto-preprocesses any dataset that is missing under data/processed.
#   3. Creates a unique run directory under scripts/<Experiment>/_generated/.
#   4. Generates scripts and plans without replacing earlier runs' files.
#   5. Submits every per-partition array via ``sbatch`` (with --dependency
#      pointing at the previous experiment's primary array IDs).
#   6. Prints a colon-separated dependency string of the primary array job IDs;
#      that string becomes the "previous job" for the next experiment. Rebuild
#      summaries after the arrays finish.
#
# Run the Experiment 0 preflight separately for each proposed method.
# See documentation/REPRODUCING.md.
# ============================================================================

set -euo pipefail

# ----------------------------------------------------------------------------
# Land in the repo root regardless of where the user invoked us from.
# ----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# VSC dependencies live in the immutable PROJECT image; Slurm RPCs run on host.
if [ -n "${VSC_DATA:-}" ] && [ "${TABPFN_VSC_PROFILE:-container}" != legacy ]; then
    creditrisktfmbench() { bash "${REPO_ROOT}/scripts/vsc.sh" "$@"; }
elif [[ -n ${VSC_DATA:-} ]]; then
    source "$REPO_ROOT/scripts/vsc_cache.sh"
    vsc_legacy_workspace
fi

# ----------------------------------------------------------------------------
# Make sure the `creditrisktfmbench` console script is on PATH.
#
# If you ran this in a fresh shell that hasn't activated the project venv,
# we set it up for you: on an HPC cluster we load the Python toolchain
# module (the venv's interpreter links against it), then activate the
# venv at the repo root. Override the module names by exporting
# TABPFN_CLUSTER_MODULE / TABPFN_PYTHON_MODULE before running. If the venv
# is already active (creditrisktfmbench found) we touch nothing.
# ----------------------------------------------------------------------------
if ! command -v creditrisktfmbench >/dev/null 2>&1; then
    if command -v module >/dev/null 2>&1; then
        # Plain `module purge` (NOT --force) keeps the sticky cluster module.
        module purge 2>/dev/null || true
        PYMOD="${TABPFN_PYTHON_MODULE:-Python/3.12.3-GCCcore-13.3.0}"
        # Try loading Python directly (works when a cluster module is active,
        # which is the norm on a login node). If it fails, the cluster module
        # was force-purged at some point -- restore the login cluster module
        # then retry.
        if ! module load "${PYMOD}" 2>/dev/null && [ -n "${TABPFN_CLUSTER_MODULE:-}" ]; then
            module load "${TABPFN_CLUSTER_MODULE}" && module load "${PYMOD}"
        fi
    fi
    if [ -f "${REPO_ROOT}/creditrisktfmbenchvenv/bin/activate" ]; then
        # shellcheck disable=SC1091
        source "${REPO_ROOT}/creditrisktfmbenchvenv/bin/activate"
    elif [ -f "${REPO_ROOT}/tabpfncreditvenv/bin/activate" ]; then
        source "${REPO_ROOT}/tabpfncreditvenv/bin/activate"
    fi
fi

if declare -F vsc_legacy_workspace >/dev/null; then
    vsc_job_caches route "$VSC_LEGACY_WORK"
    vsc_job_caches check "$VSC_LEGACY_WORK"
fi
if ! command -v creditrisktfmbench >/dev/null 2>&1 && command -v tabpfncredit >/dev/null 2>&1; then
    creditrisktfmbench() { tabpfncredit "$@"; }
fi
if ! command -v creditrisktfmbench >/dev/null 2>&1; then
    echo "ERROR: 'creditrisktfmbench' is not on PATH and could not be auto-activated." >&2
    echo "Activate your environment first, e.g.:" >&2
    echo "    source ${REPO_ROOT}/creditrisktfmbenchvenv/bin/activate" >&2
    echo "Prepare the runtime image and select the container profile for a new deployment." >&2
    exit 1
fi

# ----------------------------------------------------------------------------
# Default order: 1 -> 2 -> 3. Override by passing experiments as args.
# ----------------------------------------------------------------------------
if [ "$#" -eq 0 ]; then
    EXPERIMENTS=(Experiment1 Experiment2 Experiment3)
else
    EXPERIMENTS=("$@")
fi

# ----------------------------------------------------------------------------
# creditrisktfmbench's `experiment` command auto-detects "am I on VSC?" and runs
# sbatch when on VSC. Each invocation prints "Final job id (chain): A:B:C"
# so we can pull that out and pass to --after on the next call.
# ----------------------------------------------------------------------------
PREV_JOB=""
WITHOUT_JOB=()
for EXP in "${EXPERIMENTS[@]}"; do
    echo "============================================================"
    echo "  Submitting ${EXP}"
    if [ -n "${PREV_JOB}" ]; then
        echo "  Depends on previous experiment's primary arrays: ${PREV_JOB}"
    fi
    echo "============================================================"

    if [ -n "${PREV_JOB}" ]; then
        OUTPUT=$(creditrisktfmbench experiment "${EXP}" --after "${PREV_JOB}")
    else
        OUTPUT=$(creditrisktfmbench experiment "${EXP}")
    fi
    echo "${OUTPUT}"

    # Extract the final dependency string printed by the CLI.
    # Line looks like:  Final job id (chain): 123:456
    NEXT_JOB=$(echo "${OUTPUT}" | awk '/Final job id \(chain\):/ {print $NF}' | tail -n1)
    if [ -z "${NEXT_JOB}" ]; then
        echo "WARNING: could not extract a chain dependency ID for ${EXP};" \
             "later experiments in the chain will not block on it."
        PREV_JOB=""
        WITHOUT_JOB+=("${EXP}")
    else
        PREV_JOB="${NEXT_JOB}"
    fi
done

echo
if [ "${#WITHOUT_JOB[@]}" -gt 0 ]; then
    echo "No job ID was returned for: ${WITHOUT_JOB[*]}."
    echo "The container profile only freezes the curve campaigns of Experiments 2 and 3." \
         "Submit those with scripts/submit_curves.py."
else
    echo "All experiments submitted. Final chain dependency id(s): ${PREV_JOB:-<none>}"
fi
echo "Monitor with: squeue -u \$USER  or  sacct -j <jobid>"
