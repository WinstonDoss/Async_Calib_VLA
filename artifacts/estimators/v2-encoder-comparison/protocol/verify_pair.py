"""Verify alignment of both encoder caches on every pinned v2 episode."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

old = Path("../../../Async_Calib_VLA/artifacts/estimators/v2-multitask")
items = json.loads(Path("manifest.json").read_text())
assert len(items) == len({r["path"] for r in items}) == 10200
assert items == json.loads((old / "manifest.json").read_text())
totals = Counter()
for item in items:
    path = Path(item["path"])
    with np.load(old / "cache" / path) as resnet, np.load(Path("cache") / path) as siglip:
        assert set(resnet.files) == set(siglip.files)
        for field in set(siglip.files) - {"feat"}:
            assert np.array_equal(resnet[field], siglip[field]), (path, field)
        feats = siglip["feat"]
        assert feats.shape == (int(siglip["ix"].max()) + 1, 12288)
        assert feats.dtype == np.float16 and np.isfinite(feats).all(), path
        totals["delivered_frames"] += len(feats)
        totals["steps"] += len(siglip["ix"])
        totals[path.parts[0]] += 1
assert [totals[s] for s in ("train","dev","test")] == [6120,2040,2040]
print(json.dumps(dict(totals), indent=2))
