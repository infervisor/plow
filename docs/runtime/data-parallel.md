# Data-Parallel Runtime Serving

Crisp technical specification of multi-GPU Data-Parallel (`--dp`) serving in `plowrt`.

---

## 1. Overview & Architecture

* **Single Process / Multi-Device:** A single `plowrt serve` coordinator drives independent device worker engines across 2 to 8 GPUs.
* **Independent Execution:** Each DP rank manages its own VMM allocation, KV cache pools, and CUDAGraph/AQL dispatch queues.
* **NUMA Socket Affinity:** Workers are bound to the specific NUMA node and CPU cores local to their target GPU (`PLOW_DP_NUMA_PIN=1`).

---

## 2. Load Balancing Policies

* **Round-Robin:** Dispatches incoming sessions evenly across active DP ranks.
* **Least-Loaded:** Directs requests to the worker with the lowest active token count or highest Tier 2 memory headroom.
* **Sticky Routing:** Multi-turn sessions route to the rank holding the pre-existing cached KV context.

---

## 3. Serving Invocation

```bash
plowrt serve --recipe recipes/infervisor/<model>/<label>.toml --dp 8 --port 8100
```

---

## 4. Ranks Under Control-Plane Residency

A platform that decides what each GPU runs starts the server with nothing loaded and loads each
rank itself. CUDA only.

* **Start unloaded:** `--start-unloaded` (`PLOW_START_UNLOADED=1`) registers every managed model
  and `--dp` rank and loads none. Each is `unloaded`: a request does not load it, `/health`
  answers 200, and inference for a model with no loaded rank answers 503 without `retry-after`.
* **One rank at a time:** `POST /v1/models/load {"model": M, "device": D}` loads `M`'s rank on
  device `D` (`"rank": R` selects by rank); `POST /v1/models/unload` with the same fields drains
  and unloads it. The other ranks keep serving, and the router stops choosing a rank once it is
  down.
* **A model added while serving:** under `--start-unloaded`, `POST /v1/models/load
  {"model": M, "device": D}` for a model the server does not know registers it data-parallel
  (one rank per device group, all unloaded) and loads the rank on `D`; a later load of `M` on
  another device fills that rank. Single-device CUDA groups and TP1 bundles; the bundle
  comes from `"assets"`, a local bundle or a registry pull, as for any load. On a refusal nothing
  of the model is left. A registered data-parallel model stays registered for the life of the
  process (32 at most); its ranks can all be unloaded.
* **Status:** `GET /v1/models/status` lists each model's ranks under `dp` (device, residency,
  `serving`, `dead`, queue and slots), its `origin` (`startup` or `control`) and its `assets`
  directory.
* **Knobs per load:** `"knobs": {"PLOW_SPEC_RIDE": "2", "PLOW_DECODE_MAX_RUNG": "64"}` on a load
  runs that rank's engine under these engine-scoped knobs, over the command line and the bundle's
  defaults; the other ranks keep theirs. Absent keeps the rank's last knobs, `{}` returns it to
  the serve's. A process-wide or unknown knob is refused with 400, and new knobs for a resident
  rank with 409 (unload it first). Status lists each rank's `knobs`.
* **Sharing a GPU:** a load is refused with 409 when the rank does not fit beside what the
  device already holds; unload the other rank first, or pass `"evict": true`.
* **A dead rank** (`dead: true`, a fatal device fault) is not revived by a load: restart the
  process.

```bash
plowrt serve --model gemma-4-26b --dp 4 --start-unloaded --control-bind 10.0.0.5:9100 --api-key "$KEY"
curl -H "Authorization: Bearer $KEY" -d '{"model":"gemma-4-26b","device":0}' http://10.0.0.5:9100/v1/models/load
curl -H "Authorization: Bearer $KEY" -d '{"model":"gemma-4-31b","device":3}' http://10.0.0.5:9100/v1/models/load
```
