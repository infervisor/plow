"""Stable identity of a shape-specialized TPU kernel request."""
import hashlib
import json


def card_name(req):
    key = json.dumps({k: req.get(k) for k in ("kernel", "args", "params", "settings")}, sort_keys=True)
    return f"{req['kernel'].replace('.', '_')}_{hashlib.sha256(key.encode()).hexdigest()[:12]}"
