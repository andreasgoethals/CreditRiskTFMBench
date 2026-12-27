#!/bin/bash -l
set -euo pipefail

# Run on a CPU build node with local temporary space. Keep the paper image immutable.
base=$(realpath -e "$1")
base_sha=$2
pin=$3
destination=$(realpath -m "$4")
[[ $pin =~ ^[0-9a-f]{40}$ && $base_sha =~ ^[0-9a-f]{64}$ ]]
[[ -f $base && ! -e $destination && $(dirname "$base") == "$(dirname "$destination")" ]]
helper="$(dirname "$(realpath -e "${BASH_SOURCE[0]}")")/vsc_cache.sh"
# sbatch spools the submitted script separately from the checkout.
[[ -f $helper ]] || helper="${SLURM_SUBMIT_DIR:?}/scripts/vsc_cache.sh"
source "$helper"
root=$(vsc_scratch_root "${VSC_SCRATCH_NODE:?node-local build scratch required}")
case "$(stat -f -c %T "$root")" in 'ext2/ext3'|ext4|xfs) ;; *) exit 2 ;; esac
[[ $(df --output=avail -B1 "$root" | tail -1) -ge 62000000000 ]]
work=$(mktemp -d "$root/creditrisktfmbench-build-${SLURM_JOB_ID:?}.XXXXXXXX")
vsc_job_caches route "$work"
export APPTAINER_TMPDIR="$work/tmp" APPTAINER_CACHEDIR="$work/cache" TMPDIR="$work/tmp"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
cp -- "$base" "$work/base.sif"
printf '%s  %s\n' "$base_sha" "$work/base.sif" | sha256sum -c -
cat > "$work/runtime.def" <<DEF
Bootstrap: localimage
From: $work/base.sif

%labels
    CreditRiskTFMBench_TALENT_Revision $pin

%post
    /opt/venv/bin/python -m pip install --no-deps --force-reinstall --no-cache-dir "https://codeload.github.com/andreasgoethals/TALENT/tar.gz/$pin"
    /opt/venv/bin/python -m pip check
DEF
apptainer build --force --mksquashfs-args "-processors ${SLURM_CPUS_PER_TASK:?} -comp lz4" "$work/curves.sif" "$work/runtime.def"
apptainer inspect --labels "$work/curves.sif" | grep -Fx "CreditRiskTFMBench_TALENT_Revision: $pin"
check_image() {
    local image=$1
    shift
    apptainer exec --cleanenv --bind "$work:$work" --bind "$helper:$helper:ro" "$image" \
        /bin/bash "$helper" "$work" python "$@"
}
for release in base curves; do
    check_image "$work/$release.sif" -m pip freeze | grep -viE '^talent( @ |==)' > "$work/$release.txt"
done
cmp "$work/base.txt" "$work/curves.txt"
check_image "$work/curves.sif" - "$pin" <<'PY'
import importlib.metadata as md
import json
import sys
from TALENT.benchmark import iter_shuffled_fold_indices
from TALENT.model.method_registry import get_method_spec
assert json.loads(md.distribution("TALENT").read_text("direct_url.json"))["url"].endswith("/" + sys.argv[1])
assert all(len(val) == 0 and not set(train).intersection(test)
           for train, val, test in iter_shuffled_fold_indices(64, cv=5, val_fraction=0, seed=42))
for method in ("causilo", "kumo_tabular", "LogReg", "LinearRegression", "catboost"):
    assert get_method_spec(method).get_class().supports_train_only
print("Verified train-only adapters and splits")
PY
candidate="$destination.$SLURM_JOB_ID.partial"
[[ ! -e $candidate ]]
cp -- "$work/curves.sif" "$candidate"
digest=$(sha256sum "$work/curves.sif" | cut -d' ' -f1)
printf '%s  %s\n' "$digest" "$candidate" | sha256sum -c -
chmod 444 "$candidate"
ln "$candidate" "$destination"
unlink "$candidate"
printf '%s  %s\n' "$digest" "$destination" > "runtime-$SLURM_JOB_ID.sha256"
[[ "$work" == "$root"/creditrisktfmbench-build-"$SLURM_JOB_ID".* ]] && rm -rf -- "$work"
