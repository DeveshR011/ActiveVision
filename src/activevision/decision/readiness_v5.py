"""Strict input validation shared by v5 audits, fitting and evaluation."""

import numpy as np
from sklearn.model_selection import GroupKFold

from activevision.decision.model import STATE_COLUMNS, TARGET_COLUMN
from activevision.decision.ranking import engineer_transfer_features, TRANSFER_CATEGORICAL_FEATURES


def validate_candidates(table):
    required = {*STATE_COLUMNS, "action_kind", "action_key", "affordable"}
    if required - set(table):
        raise ValueError(f"missing candidate columns: {sorted(required - set(table))}")
    if table.empty or table[list(required)].isna().any().any():
        raise ValueError("empty candidates or missing state/action values")
    engineer_transfer_features(table)
    if table[list(TRANSFER_CATEGORICAL_FEATURES)].isna().any().any():
        raise ValueError("missing categorical feature values")
    for column in ("before_prob", "before_confidence", "view_fraction", "remaining_budget_fraction"):
        if not table[column].between(0, 1).all():
            raise ValueError(f"invalid bounded feature: {column}")
    if not table.affordable.map(lambda x: isinstance(x, (bool, np.bool_))).all():
        raise ValueError("affordable must contain actual booleans")
    if table.duplicated([*STATE_COLUMNS, "action_key"]).any():
        raise ValueError("duplicate state/action keys")
    for _, state in table.groupby(list(STATE_COLUMNS), sort=False):
        stop = state[state.action_kind == "STOP"]
        if len(stop) != 1 or not bool(stop.iloc[0].affordable):
            raise ValueError("each state needs exactly one affordable STOP")
    if (table.incremental_cost < 0).any():
        raise ValueError("negative action costs")
    if (table.compute_budget <= 0).any():
        raise ValueError("non-positive compute budget")
    if (table.affordable & (table.incremental_cost > table.compute_budget * table.remaining_budget_fraction)).any():
        raise ValueError("affordable flag exceeds remaining budget")


def validate_outcomes(table):
    validate_candidates(table)
    required = {"sample_id", TARGET_COLUMN, "harmful_probability"}
    if required - set(table) or table[list(required)].isna().any().any():
        raise ValueError("missing outcome or source columns")
    if table.sample_id.astype(str).str.strip().eq("").any():
        raise ValueError("blank source identity")
    if not np.isfinite(table[[TARGET_COLUMN, "harmful_probability"]].to_numpy(float)).all():
        raise ValueError("non-finite targets")
    if not table.harmful_probability.between(0, 1).all():
        raise ValueError("harm targets must be probabilities")
    if (table.loc[table.action_kind == "STOP", "harmful_probability"] != 0).any():
        raise ValueError("STOP harm must be zero")
    if table.groupby(list(STATE_COLUMNS)).sample_id.nunique().max() != 1:
        raise ValueError("state maps to multiple source images")


def audit_v5_table(table, *, hardware_profile="resident", outer_splits=3, inner_splits=3):
    validate_outcomes(table)
    if "protocol_split" not in table or not set(table.protocol_split) <= {"development", "calibration", "test"}:
        raise ValueError("invalid protocol splits")
    if table.groupby("sample_id").protocol_split.nunique().max() != 1:
        raise ValueError("source groups overlap protocol splits")
    for identity in ("source_sha256", "sample_path"):
        if identity in table and table.groupby(identity).protocol_split.nunique().max() > 1:
            raise ValueError(f"{identity} overlaps protocol splits")
    development = table[table.protocol_split == "development"]
    calibration = table[(table.protocol_split == "calibration") & (table.hardware_profile == hardware_profile)]
    groups = development.sample_id.nunique()
    if groups < outer_splits or groups - int(np.ceil(groups / outer_splits)) < inner_splits:
        raise ValueError("insufficient development source groups for nested folds")
    for train_index, _ in GroupKFold(outer_splits).split(development, groups=development.sample_id):
        if development.iloc[train_index].sample_id.nunique() < inner_splits:
            raise ValueError("insufficient source groups in an actual outer training fold")
    if calibration.sample_id.nunique() < 4:
        raise ValueError("insufficient calibration source groups")
    return {"rows": len(table), "development_sources": groups,
            "calibration_sources": calibration.sample_id.nunique(),
            "validation": "features_targets_states_splits_and_fold_sizes"}
