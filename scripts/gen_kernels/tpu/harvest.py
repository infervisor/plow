"""Harvest kernel cards: trace catalog kernels at static shapes into StableHLO functions an emitter can call.

usage: harvest.py <requests.json> <out dir>

requests.json: a list of
  {"kernel": "<function in kernels.py>" | "reference.<function in reference.py>",
   "args": [{"dtype": "<s8|u8|s32|f32|bf16|f8e4m3fn|f8e4m3b11fnuz>", "shape": [..]} | null, ..],   positional; null = omitted
   "params": {..},            static keyword arguments (e.g. {"tile": 64, "tr": true})
   "settings": {"a8": bool}}  module settings of kernels.py

Writes, per distinct request, `<out>/<card>.mlir`: the text of `func.func private @<card>(..)` (and any private
helpers, renamed under the card), with no debug locations and no module wrapper, so it can be placed inside any
module and called with `call @<card>(..)`. `<out>/catalog.json` lists each card's kernel, params, settings,
argument and result types, the text's sha256 and the jax / jaxlib versions it was traced with. A card is
shape-specialised: its name is the kernel plus a digest of the request.
"""
import hashlib
import json
import os
import re
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # tracing needs no device, and must not claim one

import jax
import jax.numpy as jnp
import jaxlib
from jax import export

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernels  # noqa: E402
import reference  # noqa: E402

DTYPE = {"s8": jnp.int8, "u8": jnp.uint8, "s32": jnp.int32, "u32": jnp.uint32, "f32": jnp.float32, "bf16": jnp.bfloat16,
         "f8e4m3fn": jnp.float8_e4m3fn, "f8e4m3b11fnuz": jnp.float8_e4m3b11fnuz}
NAME = {jnp.dtype(v).name: k for k, v in DTYPE.items()}
LOC = re.compile(r' loc\((?:"[^"]*"|#loc\d*|unknown)(?:\((?:"[^"]*"|#loc\d*)\))?\)')


def card_name(req):
    key = json.dumps({k: req.get(k) for k in ("kernel", "args", "params", "settings")}, sort_keys=True)
    return f"{req['kernel'].replace('.', '_')}_{hashlib.sha256(key.encode()).hexdigest()[:12]}"


def function_text(module, card):
    """The module's functions with `main` renamed to `card`, helpers prefixed, all private, no locations."""
    lines = [LOC.sub("", l) for l in module.splitlines() if not l.startswith("#loc")]
    start = next(i for i, l in enumerate(lines) if l.startswith("module "))
    end = max(i for i, l in enumerate(lines) if l == "}")
    text = "\n".join(lines[start + 1 : end]) + "\n"
    assert " loc(" not in text, "a debug location survived"
    for fn in sorted(set(re.findall(r"func\.func (?:public |private )?@([\w.$-]+)", text)), key=len, reverse=True):
        new = card if fn == "main" else f"{card}__{fn}"
        text = re.sub(rf"@{re.escape(fn)}(?![\w.$-])", f"@{new}", text)
    return text.replace("func.func public ", "func.func private ")


def harvest(req, device_kind="TPU v6 lite"):
    kernels.INTERPRET, kernels.ACT, reference.ACT = False, jnp.bfloat16, jnp.bfloat16
    kernels.A8 = bool((req.get("settings") or {}).get("a8", False))
    name = req["kernel"]  # `reference.<name>`: the plain statement of a piece, not a device kernel
    fn = getattr(reference, name[len("reference."):]) if name.startswith("reference.") else getattr(kernels, name)
    params, present = req.get("params") or {}, [a is not None for a in req["args"]]

    def traced(*given):
        it = iter(given)
        return fn(*[next(it) if p else None for p in present], **params)

    specs = [jax.ShapeDtypeStruct(tuple(a["shape"]), DTYPE[a["dtype"]]) for a in req["args"] if a is not None]
    try:
        dev = jax.sharding.AbstractDevice(device_kind=device_kind, num_cores=1, platform="tpu")
    except TypeError:  # jax 0.10: no platform field
        dev = jax.sharding.AbstractDevice(device_kind=device_kind, num_cores=1)
    with jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh((), (), abstract_device=dev)):
        exp = export.export(jax.jit(traced), platforms=["tpu"])(*specs)
    assert len(exp.module_kept_var_idx) == len(specs), "an argument was pruned: the card would not take it"
    card = card_name(req)
    text = function_text(exp.mlir_module(), card)
    return {"card": card, "kernel": req["kernel"], "params": params, "settings": req.get("settings") or {},
            "args": [a for a in req["args"] if a is not None],
            "arg_positions": [i for i, a in enumerate(req["args"]) if a is not None],
            "results": [{"dtype": NAME[jnp.dtype(a.dtype).name], "shape": list(a.shape)} for a in exp.out_avals],
            "sha256": hashlib.sha256(text.encode()).hexdigest(), "jax": jax.__version__, "jaxlib": jaxlib.__version__,
            "device_kind": device_kind}, text


def main(requests, out, device_kind=None):
    device_kind = device_kind or os.environ.get("TPU_KIND", "TPU v6 lite")
    os.makedirs(out, exist_ok=True)
    cards = {}
    with open(requests) as f:
        reqs = json.load(f)
    for req in reqs:
        if card_name(req) in cards:
            continue
        entry, text = harvest(req, device_kind=device_kind)
        with open(f"{out}/{entry['card']}.mlir", "w") as f:
            f.write(text)
        cards[entry["card"]] = entry
    with open(f"{out}/catalog.json", "w") as f:
        json.dump(sorted(cards.values(), key=lambda c: c["card"]), f, indent=1)
    print(f"{len(cards)} cards -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
