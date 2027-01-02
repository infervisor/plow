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

---

## 5. Trainium

One rank per chip, one process, one address: `NEURON_RT_VISIBLE_CORES=0-31 plowrt serve --dp 4 --assets
<bundle>` (eight cores per chip; a lease sets them). Rank `r` runs on the `r`-th visible chip; `--dp all` takes
every visible one. More ranks than visible chips are refused. Sessions, routing, metrics and status
are those of the GPU ranks.

* **Neighbouring chips only:** libnrt takes one run of cores per process. Ranks on both sides of a
  broken chip need two processes.
* **Engine threads** run on the CPU socket of their chip (`PLOW_DP_NUMA_PIN`). Not with
  `NEURON_RT_NUM_CORES`, where libnrt picks the chips.
* **Settings of libnrt** that plowrt makes unless the environment has them: `NEURON_LOGICAL_NC_CONFIG=1`, as
  the programs are compiled, `NEURON_RT_DISABLE_EXECUTION_BARRIER=1` and `NEURON_RT_EXEC_TIMEOUT=2`, seconds
  until a run counts as hung (no run of a packet so far takes 50 ms).
* **A fault on one chip** (out of bounds, a hang past `NEURON_RT_EXEC_TIMEOUT`) ends the requests on
  that rank with an error and marks it dead. The other ranks do not notice, and the router and the
  rank's sessions go to them. `/health` stays 200 and says `degraded: DP ranks dead: <model>#<rank>`,
  `plowrt_dp_rank_up` is 0 for that rank and `GET /v1/models/status` has `"dead": true`.
* **A request whose values become NaN** ends alone, with HTTP 500 and the code `non_finite_output`; its slot is cleaned
  before the next prompt. Prompts that shared a prefill run with it are computed again. Such requests are in
  `plowrt_nan_requests_total`. Eight in a row, with none between that ends well, count as a fault of the chip, and so
  does the first one if the packet has no store for kept prompts.
* **A dead rank needs a restart of the process**, and so of every rank. libnrt does not run anything
  on the chip again before `nrt_close`. Nothing restarts by itself while a rank lives:
  `--exit-on-engine-death` exits when the last one is dead.
* **A panic or a crash** ends every rank: the release profile aborts.
* **A start that hangs:** if a core fails while the cores of its chip connect, libnrt lets its peers wait for ever. 10 s
  after such a failure, or 30 minutes after it began, plowrt gives up the start with libnrt's error and exits 1. Only
  a new process can start again: after a load through the admin API the model counts as dead, for
  `--exit-on-engine-death`. The address that the cores connect to (`NEURON_RT_ROOT_COMM_ID`) is a port of
  127.0.0.1 that plowrt keeps as long as it lives. If you set it, take a port outside
  `net.ipv4.ip_local_port_range`, and another for each process.
* **Start:** the ranks load at the same time, but their cores meet one chip after the other (30 ms each):
  libnrt has one address for it per process, and two chips that used it at once waited for each other
  for ever. Measured with Gemma 4 26B FP8 (32.8 GB a chip, files in the page cache), chips of one socket,
  means of three starts:

  | ranks | port open | of that, engines loaded in |
  |---|---|---|
  | 1 | 23.2 s | 9.6 s |
  | 2 | 23.2 s | 10.3 s |
  | 4 | 25.5 s | 13.2 s |

  `nrt_init` takes 10 to 12 s of it, for any number of ranks.
  All 16 chips of a node: 42.1 s, engines loaded in 24.9 s, 146 GB of host memory (one start, older packet). Files that
  are not in the page cache take longer. The port opens last, so let a readiness probe wait for minutes.
* **As a service:** let the supervisor restart the process when it fails (systemd `Restart=on-failure`), with
  `--exit-on-engine-death`. A start can end with exit 1, see above, and the next one may be fine. A single dead rank
  does not end the process: watch `plowrt_dp_rank_up` and restart when it suits, which takes every rank down for the
  time of a start.
* **Never kill a server that works:** end it with SIGTERM and wait until it is gone. It drains for up to 30 s
  (`PLOW_DRAIN_TIMEOUT_MS`), so a supervisor must wait longer before it sends SIGKILL: in Kubernetes set
  `terminationGracePeriodSeconds` to 60 or more, its default is 30; the 90 s of systemd are enough. A chip whose server
  is killed under load may not start again (`HBM 0 scrub failed: timeout`, seen once) until the Neuron driver is loaded
  anew, which needs every chip idle. A second process on a chip is refused by the driver.
* Ranks are loaded at startup and stay loaded: no `--start-unloaded`, no load or unload of a rank.
