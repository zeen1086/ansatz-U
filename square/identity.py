"""Canonical numerical identities and checks shared by the public entry points."""
from hashlib import sha256
import json

import numpy as np

from .geometry import check


def digest(metadata, arrays):
    """Hash ordered arrays, including their dimensions, in portable byte order."""
    def pack(obj):
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

    h = sha256(pack(metadata))
    for label, raw in arrays:
        a = np.asarray(raw)
        check(a.dtype.kind in "fiu" and np.isfinite(a).all(), f"invalid array {label}")
        a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
        h.update(pack([label, a.shape, a.dtype.str]))
        h.update(memoryview(a).cast("B") if a.size else b"")
    return h.hexdigest()


def check_records(crystal_id, records, method, legacy):
    """Only pool declared compatible rows. Explicitly mark unlabelled archives."""
    keys = ("crystal_id", "model_id", "basis_id", "settings_id")
    if method == "force":
        keys += ("reference_id",)
    check(records, "empty result table")
    if legacy:
        check(not any(key in row for row in records for key in (*keys, "reference_identity")),
              "legacy mode is only for wholly unlabelled archives")
        return {"status": "legacy_unverified"}

    first = None
    for i, row in enumerate(records):
        ids = {k: row.get(k) for k in keys}
        check(all(isinstance(v, str) and v.strip() for v in ids.values()),
              f"missing result identity in row {i}")
        check(ids["crystal_id"] == crystal_id, f"wrong crystal in row {i}")
        check(first is None or first == ids, f"incompatible result identities in row {i}")
        if method == "dlm":
            check(row.get("reference_identity") == ids, f"incompatible DLM reference in row {i}")
        first = ids
    return {"status": "matching_declarations", **first}
