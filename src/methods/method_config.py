"""Benchmark policies and method sets built from TALENT's registry.

The registry supplies hardware, preprocessing and tuning requirements.
This module adds benchmark variants, training limits and fallback settings.
The method families used for reporting come from :mod:`src.methods.method_names`.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as _dataclass_replace
from typing import Any

from TALENT.model.method_registry import (
    METHOD_REGISTRY as TALENT_METHOD_REGISTRY,
)

# Re-export TALENT's enums so legacy `from src.methods.method_config import
# OutputType` keeps working.
from TALENT.model.method_registry import (
    Architecture,
    Hardware,
    OutputType,
)

# Canonical figure labels. Re-exported here so the standard
# display name for a registry key is discoverable next to the registry itself.
from src.methods.method_names import (
    FOUNDATION,
    METHOD_DISPLAY_NAMES,
    METHOD_VARIANTS,
    display_name,
    method_class,
)

MethodSet = set[str]


# ============================================================================
#  Wrapper-policy defaults
# ============================================================================

@dataclass(frozen=True)
class PreprocessingConfig:
    """Fallback policies for arguments that TALENT leaves unset.

    ``TALENT.build_args`` fills the encoding and imputation policies first, so
    its method-specific defaults take precedence. The values below only apply
    to an argument namespace in which a policy is still missing.
    """

    cat_policy_for_ohe_methods: str = "ohe"
    cat_policy_for_indices_methods: str = "indices"
    cat_policy_for_tabr_methods: str = "tabr_ohe"
    normalization_default: str = "standard"
    num_policy_default: str = "none"
    num_nan_policy_default: str = "median"
    cat_nan_policy_default: str = "new"


DEFAULTS = PreprocessingConfig()


# ============================================================================
#  Registry-derived sets (computed once at import time)
# ============================================================================

def derive_method_set(**predicate: Any) -> MethodSet:
    """Return the set of method names matching the given filter.

    Keys map directly onto :class:`MethodSpec` fields; values are compared
    with equality (or membership if the value is a tuple/list/set).

    Examples
    --------
    >>> "mlp" in derive_method_set(architecture=Architecture.DEEP)
    True
    """
    out: MethodSet = set()
    for spec in METHOD_REGISTRY.values():
        ok = True
        for key, value in predicate.items():
            field_value = getattr(spec, key, None)
            if isinstance(value, (tuple, list, set)):
                if field_value not in value:
                    ok = False
                    break
            else:
                if field_value != value:
                    ok = False
                    break
        if ok:
            out.add(spec.name)
    return out


# Older TALENT registries advertised tuning for these fixed methods. Keep
# the planner and runner consistent when loading those environments.
_HPO_UNSUPPORTED: MethodSet = {"NCM", "NaiveBayes"}
for _name in sorted(_HPO_UNSUPPORTED):
    _spec = TALENT_METHOD_REGISTRY.get(_name)
    if _spec is not None and _spec.supports_hpo:
        TALENT_METHOD_REGISTRY[_name] = _dataclass_replace(_spec, supports_hpo=False)

# Limit the cost of tuning TANGOS on large training folds. Applying the
# limit at fold construction preserves every held-out test observation.
_CAPACITY_ROW_CAPS: dict = {"tangos": 50_000}
for _name, _cap in sorted(_CAPACITY_ROW_CAPS.items()):
    _spec = TALENT_METHOD_REGISTRY.get(_name)
    if _spec is not None and _spec.train_row_limit != _cap:
        TALENT_METHOD_REGISTRY[_name] = _dataclass_replace(_spec, train_row_limit=_cap)

METHOD_REGISTRY = {
    **TALENT_METHOD_REGISTRY,
    **{name: _dataclass_replace(TALENT_METHOD_REGISTRY[variant.adapter], name=name)
       for name, variant in METHOD_VARIANTS.items() if variant.adapter in TALENT_METHOD_REGISTRY},
}

# Architecture / hardware partitions
DEEP_METHODS: MethodSet = derive_method_set(architecture=Architecture.DEEP)
CLASSICAL_METHODS: MethodSet = derive_method_set(architecture=Architecture.CLASSICAL)
GPU_METHODS: MethodSet = derive_method_set(hardware=Hardware.GPU)
CPU_METHODS: MethodSet = derive_method_set(hardware=Hardware.CPU)

# Output-type partitions
LOGIT_METHODS: MethodSet = derive_method_set(output_type=OutputType.LOGITS)
PROBABILITY_METHODS: MethodSet = derive_method_set(output_type=OutputType.PROBABILITIES)
CLASS_LABEL_METHODS: MethodSet = derive_method_set(output_type=OutputType.CLASS_LABELS)

# HPO support
NO_HPO_METHODS: MethodSet = derive_method_set(supports_hpo=False)
HPO_METHODS: MethodSet = derive_method_set(supports_hpo=True)

# Use the same family membership for fitting metadata, plot labels and tests.
FOUNDATION_METHODS: MethodSet = {name for name in METHOD_REGISTRY if method_class(name) == FOUNDATION}

# The TabPFN family, derived from the canonical name prefix.
TABPFN_VARIANTS: MethodSet = {n for n in METHOD_REGISTRY if n.startswith("tabpfn")}

# Preprocessing requirements -- queried from MethodSpec
REQUIRES_CAT_INDICES: MethodSet = {
    name for name, spec in METHOD_REGISTRY.items()
    if spec.cat_policy is not None and tuple(spec.cat_policy) == ("indices",)
}
REQUIRES_CAT_OHE: MethodSet = {
    name for name, spec in METHOD_REGISTRY.items()
    if spec.cat_policy is not None and tuple(spec.cat_policy) == ("ohe",)
}
REQUIRES_CAT_TABR_OHE: MethodSet = {
    name for name, spec in METHOD_REGISTRY.items()
    if spec.cat_policy is not None and tuple(spec.cat_policy) == ("tabr_ohe",)
}

# Both one-hot policies can exclude categorical indices.
FORBIDS_CAT_INDICES: MethodSet = {
    name for name, spec in METHOD_REGISTRY.items()
    if spec.cat_policy is not None and "indices" not in spec.cat_policy
}

REQUIRES_NO_NORMALIZATION: MethodSet = {
    name for name, spec in METHOD_REGISTRY.items() if spec.normalization == "none"
}
REQUIRES_STANDARD_NORMALIZATION: MethodSet = {
    name for name, spec in METHOD_REGISTRY.items() if spec.normalization == "standard"
}
REQUIRES_NO_NUM_ENCODING: MethodSet = {
    name for name, spec in METHOD_REGISTRY.items() if spec.num_policy == "none"
}

# Row-limit dictionaries: pulled directly from `MethodSpec.train_row_limit`.
METHOD_ROW_LIMITS: dict = {
    name: spec.train_row_limit
    for name, spec in METHOD_REGISTRY.items()
    if spec.train_row_limit is not None
}

# Training caps come from the registry. Keep evaluation caps independent so
# comparisons use identical held-out rows. Prefer batched inference for memory limits.
METHOD_TEST_VAL_LIMITS: dict[str, int] = {}


# ============================================================================
#  Args helpers
# ============================================================================

_MISSING_SENTINELS = {None, "", "none", "None", "NONE", "default"}


def _is_missing(value: Any) -> bool:
    """Return True iff the user did not specify a value."""
    try:
        return value in _MISSING_SENTINELS
    except TypeError:
        return False


def apply_preprocessing_policies(args: Any, method: str, user_specified: dict | None = None) -> None:
    """Fill in the policies still missing on ``args`` before calling TALENT.

    TALENT validates and enforces method preprocessing constraints itself
    (via :meth:`MethodSpec.validate_args`); this helper is reduced to
    *default-filling*. It does not raise on conflicts -- if the user set
    something incompatible, ``TALENT.build_args`` will raise a readable
    ``ValueError``.
    """
    user_specified = user_specified or {}
    spec = METHOD_REGISTRY[method]

    def _set_if_missing(attr: str, value: Any) -> None:
        if user_specified.get(attr, False):
            return
        current = getattr(args, attr, None)
        if _is_missing(current):
            setattr(args, attr, value)

    # cat_policy
    if spec.cat_policy is not None:
        _set_if_missing("cat_policy", spec.cat_policy[0])
    else:
        _set_if_missing("cat_policy", DEFAULTS.cat_policy_for_ohe_methods)

    # normalization
    if spec.normalization is not None:
        _set_if_missing("normalization", spec.normalization)
    else:
        _set_if_missing("normalization", DEFAULTS.normalization_default)

    # num_policy
    if spec.num_policy is not None:
        _set_if_missing("num_policy", spec.num_policy)
    else:
        _set_if_missing("num_policy", DEFAULTS.num_policy_default)

    # NaN policies -- not constrained by TALENT, wrapper picks safe defaults
    _set_if_missing("num_nan_policy", DEFAULTS.num_nan_policy_default)
    _set_if_missing("cat_nan_policy", DEFAULTS.cat_nan_policy_default)


def apply_method_row_limit(args: Any, method: str) -> int | None:
    """Return the training-set row limit for ``method`` (or None)."""
    return METHOD_ROW_LIMITS.get(method)


# ============================================================================
#  Validation
# ============================================================================

def _validate_registry_invariants() -> None:
    """Sanity-check the derived sets at import time."""
    assert DEEP_METHODS.isdisjoint(CLASSICAL_METHODS), (
        f"Method appears in both DEEP and CLASSICAL: "
        f"{DEEP_METHODS & CLASSICAL_METHODS}"
    )
    assert FOUNDATION_METHODS <= (DEEP_METHODS | CLASSICAL_METHODS), (
        "All foundation methods must be registered as deep or classical"
    )
    assert "tabpfn_v3" in TABPFN_VARIANTS, "TabPFN v3 missing from family"
    assert "tabicl_v2" in METHOD_REGISTRY, "TabICL v2 missing from registry"
    assert "tabpfn_v2_5" in METHOD_REGISTRY, "TabPFN v2.5 missing from registry"
    assert "tabdpt" in METHOD_REGISTRY, "TabDPT missing from registry"


_validate_registry_invariants()


__all__ = [
    "Architecture", "Hardware", "OutputType",
    "PreprocessingConfig", "DEFAULTS",
    "DEEP_METHODS", "CLASSICAL_METHODS",
    "GPU_METHODS", "CPU_METHODS",
    "LOGIT_METHODS", "PROBABILITY_METHODS", "CLASS_LABEL_METHODS",
    "NO_HPO_METHODS", "HPO_METHODS",
    "FOUNDATION_METHODS", "TABPFN_VARIANTS",
    "METHOD_DISPLAY_NAMES", "display_name",
    "REQUIRES_CAT_INDICES", "REQUIRES_CAT_OHE", "REQUIRES_CAT_TABR_OHE",
    "FORBIDS_CAT_INDICES",
    "REQUIRES_NO_NORMALIZATION", "REQUIRES_STANDARD_NORMALIZATION",
    "REQUIRES_NO_NUM_ENCODING",
    "METHOD_ROW_LIMITS", "METHOD_TEST_VAL_LIMITS",
    "derive_method_set",
    "apply_preprocessing_policies", "apply_method_row_limit",
    "_is_missing",
]
