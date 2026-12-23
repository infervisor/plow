/-
# Plow.CLI.Dispatch — the one checkpoint table.

`plow_verify` dispatches only through `endpoints`. `ProofAudit` requires every id here to have
a soundness entry in `proof-manifest.json`, and every manifest entry to name an id here.
-/
import Lean.Data.Json
import Plow.CLI.Schema
import Plow.CLI.Checkpoints
import Plow.MediaGeometry
import Plow.KvRing
import Plow.KvTier
import Plow.MuxSched
import Plow.KvBudget
import Plow.SpeechFusion
import Plow.PageEnvelope
import Plow.PdlRoute

namespace Plow.CLI.Dispatch

open Lean (Json)
open Plow.CLI

/-- A versioned endpoint backed by `run : Json → Except String String`. -/
def versioned (id : String) (run : Json → Except String String) (p : Json) : IO Certificate :=
  return match run p with
  | .ok notes => ok id notes
  | .error reason => reject id reason

def endpoints : List (String × (Json → IO Certificate)) := [
  ("A", fun p => return Checkpoints.checkA p),
  ("B", fun p => return Checkpoints.checkB p),
  ("C", fun p => return Checkpoints.checkC p),
  ("D", Checkpoints.checkD),
  ("E", fun p => return Checkpoints.checkE p),
  ("F", Checkpoints.checkF),
  ("G", fun p => return Checkpoints.checkG p),
  ("K", fun p => return Checkpoints.checkK p),
  ("S", fun p => return Checkpoints.checkS p),
  ("P", fun p => return Checkpoints.checkP p),
  ("R", fun p => return Checkpoints.checkR p),
  ("L", fun p => return Checkpoints.checkL p),
  ("media_geometry.v1", versioned "media_geometry.v1" Plow.MediaGeometry.run),
  ("kv_ring.v1", versioned "kv_ring.v1" Plow.KvRing.runRing),
  ("vmm_trace.v1", versioned "vmm_trace.v1" Plow.KvRing.runTrace),
  ("speech_fusion.v1", versioned "speech_fusion.v1" Plow.SpeechFusion.run),
  ("page_envelope.v1", versioned "page_envelope.v1" Plow.PageEnvelope.run),
  ("kv_tier_trace.v1", versioned "kv_tier_trace.v1" Plow.KvTier.runTrace),
  ("mux_sched.v1", versioned "mux_sched.v1" Plow.MuxSched.runTrace),
  ("kv_budget.v1", versioned "kv_budget.v1" Plow.KvBudget.run),
  ("pdl_route.v1", versioned "pdl_route.v1" Plow.PdlRoute.run)
]

def endpointIds : List String := endpoints.map (·.1)

def run (cp : String) (payload : Json) : IO Certificate :=
  match endpoints.find? (·.1 == cp) with
  | some (_, check) => check payload
  | none => return { ok := false, checkpoint := cp,
                     notes := none, reason := some s!"unknown checkpoint '{cp}'" }

end Plow.CLI.Dispatch
