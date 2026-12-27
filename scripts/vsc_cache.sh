#!/bin/bash
# Source on the host. Execute in the image so --cleanenv and the bind mounts
# are checked in the same process environment that will start Python.

vsc_scratch_root() {
    local root base protected
    [[ $1 == /* ]] || return 1
    root=$(readlink -e -- "$1") || return 1
    [[ -n $root && $root != / && -d $root && -w $root && -x $root ]] || return 1
    for base in "$HOME" "${VSC_HOME:-}" "${VSC_DATA:-}" "${TABPFN_STAGING_ROOT:-}"; do
        [[ -d $base ]] || continue
        protected=$(readlink -e -- "$base") || return 1
        [[ "$root/" != "$protected/"* ]] || return 1
    done
    printf '%s\n' "$root"
}

vsc_job_caches() {
    local mode=$1 work=$2 item key path probe
    [[ $work == /* && $work != / && -d $work && ! -L $work ]] || return 1
    if [[ $OSTYPE == linux* ]] &&
        [[ ! -O $work || $(stat -c %a -- "$work") != *00 || $(readlink -e -- "$work") != "$work" ]]; then
        echo "Job workspace must be private, owned and visible at its physical path: $work" >&2
        return 1
    fi
    # HF_HOME, TORCH_HOME and TabPFN point to separately staged weights.
    for item in CUDA_CACHE_PATH:nvidia TRITON_CACHE_DIR:triton TORCHINDUCTOR_CACHE_DIR:inductor \
                TORCH_EXTENSIONS_DIR:extensions XDG_CACHE_HOME:xdg PIP_CACHE_DIR:pip MPLCONFIGDIR:matplotlib; do
        key=${item%:*}
        path=$work/${item#*:}
        if [[ $mode == route ]]; then
            [[ -d $path ]] || mkdir -- "$path" || return 1
            [[ ! -L $path ]] || return 1
            export "$key=$path" "APPTAINERENV_$key=$path"
        else
            if [[ $mode != check || ${!key:-} != "$path" || ! -d $path || -L $path ]] ||
                ! probe=$(mktemp -- "$path/.write-test.XXXXXXXX"); then
                echo "Missing, remapped or unwritable job cache: $key (expected $path)" >&2
                return 1
            fi
            rm -- "$probe" || return 1
        fi
    done
}

# Legacy installations have no container workspace. Use a fresh cache even
# when Slurm reuses an array index or a launcher runs outside an allocation.
vsc_legacy_workspace() {
    local candidate root
    for candidate in "${VSC_SCRATCH_NODE:-}" "${VSC_SCRATCH:-}"; do
        root=$(vsc_scratch_root "$candidate") || continue
        if VSC_LEGACY_WORK=$(mktemp -d -- "$root/creditrisktfmbench-legacy-XXXXXXXX"); then
            readonly VSC_LEGACY_WORK
            echo "Legacy job cache: $VSC_LEGACY_WORK (retained on failure)"
            trap 'if [[ $? == 0 ]]; then rm -rf -- "$VSC_LEGACY_WORK"; fi' EXIT
            vsc_job_caches route "$VSC_LEGACY_WORK" || return 1
            return 0
        fi
    done
    echo "No usable scratch for job caches" >&2
    return 1
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    set -euo pipefail
    vsc_job_caches check "${1:?missing job workspace}"
    shift
    (( $# )) || exit 2
    exec "$@"
fi
