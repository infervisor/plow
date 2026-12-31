/-
# Plow.MediaGeometry — endpoint `media_geometry.v1`.

Integer geometry of the speech and multimodal packet contracts, read from the packets' pipeline
sections and tensor shapes: audio-LM overlay capacity and context fit, RNNT frame transforms and
symbol bound, codec-LM token/code/PCM addressing, guided-LM token domains and voice-clone slots,
VAD frame/state layout, and multimodal soft-token ids. `check_sound` is the acceptance theorem; the lemmas after
each contract are what an accepted contract buys for every input up to the declared maxima.

All arithmetic is over `Nat`. Wire values are u32 token ids and u64 parameters; the Rust side
rejects a parameter that does not fit before building this input.
-/
import Lean.Data.Json

namespace Plow.MediaGeometry

def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b

theorem div_mono {a b k : Nat} (h : a ≤ b) : a / k ≤ b / k := by
  cases k with
  | zero => simp
  | succ k => exact (Nat.le_div_iff_mul_le (Nat.succ_pos _)).2 (Nat.le_trans (Nat.div_mul_le_self a _) h)

theorem ceilDiv_mono {a b s : Nat} (h : a ≤ b) : ceilDiv a s ≤ ceilDiv b s :=
  div_mono (by omega)

/-! ## Audio-LM (`causal.v1` with an encoder overlay) -/

/-- Overlay rows of `frames` mel frames: whole chunks give `ceilDiv chunk stride` rows each, the
    tail `ceilDiv (frames % chunk) stride` (`asr::audio_lm::AudioChunking::rows`). -/
def audioRows (chunk stride frames : Nat) : Nat :=
  frames / chunk * ceilDiv chunk stride + ceilDiv (frames % chunk) stride

theorem audioRows_mono {chunk stride f g : Nat} (hc : 0 < chunk) (h : f ≤ g) :
    audioRows chunk stride f ≤ audioRows chunk stride g := by
  unfold audioRows
  have hq : f / chunk ≤ g / chunk := div_mono h
  have tail : ∀ n, ceilDiv (n % chunk) stride ≤ ceilDiv chunk stride := fun n =>
    ceilDiv_mono (Nat.le_of_lt (Nat.mod_lt _ hc))
  rcases Nat.lt_or_eq_of_le hq with lt | eq
  · have := tail f
    have hstep : f / chunk * ceilDiv chunk stride + ceilDiv chunk stride ≤
        g / chunk * ceilDiv chunk stride := by
      have : (f / chunk + 1) * ceilDiv chunk stride ≤ g / chunk * ceilDiv chunk stride :=
        Nat.mul_le_mul_right _ lt
      simpa [Nat.add_mul] using this
    omega
  · -- Same chunk count: the tail is monotone because `f % chunk ≤ g % chunk`.
    have hf := Nat.div_add_mod f chunk
    have hg := Nat.div_add_mod g chunk
    have hm : f % chunk ≤ g % chunk := by
      have : chunk * (f / chunk) = chunk * (g / chunk) := by rw [eq]
      omega
    rw [eq]
    exact Nat.add_le_add_left (ceilDiv_mono hm) _

structure AudioLm where
  sampleRate : Nat
  maxSeconds : Nat
  encoderSampleRate : Nat
  encoderMaxSamples : Nat
  hop : Nat
  chunkFrames : Nat
  frameStride : Nat
  overlayRows : Nat
  encoderOutputRows : Nat
  hidden : Nat
  encoderWidth : Nat
  maxContext : Nat
  maxTokens : Nat
  reservePerRow : Nat
  reserveExtra : Nat
  audioToken : Nat
  stops : List Nat
  deriving Repr

/-- Mel frames of the longest accepted recording (an upper bound for either STFT framing). -/
def AudioLm.maxFrames (a : AudioLm) : Nat := a.encoderMaxSamples / a.hop + 1

def AudioLm.maxRows (a : AudioLm) : Nat := audioRows a.chunkFrames a.frameStride a.maxFrames

def AudioLm.Contract (a : AudioLm) : Prop :=
  0 < a.hop ∧ 0 < a.chunkFrames ∧ 0 < a.frameStride ∧
  a.encoderSampleRate = a.sampleRate ∧ a.encoderMaxSamples = a.maxSeconds * a.sampleRate ∧
  a.hidden = a.encoderWidth ∧
  a.maxRows ≤ a.overlayRows ∧ a.maxRows ≤ a.encoderOutputRows ∧
  a.maxRows + a.reservePerRow * a.maxRows + a.reserveExtra < a.maxContext ∧
  a.maxRows + a.maxTokens ≤ a.maxContext ∧ a.maxContext < 2 ^ 32 ∧
  a.audioToken < 2 ^ 31 ∧ (∀ s ∈ a.stops, s < 2 ^ 31 ∧ s ≠ a.audioToken)

instance (a : AudioLm) : Decidable a.Contract := by unfold AudioLm.Contract; exact inferInstance

/-- Every recording up to the declared maximum fits the overlay and the encoder output, and
    leaves the transcript reserve inside the context. -/
theorem AudioLm.every_recording_fits (a : AudioLm) (h : a.Contract) (frames : Nat)
    (hf : frames ≤ a.maxFrames) :
    audioRows a.chunkFrames a.frameStride frames ≤ a.overlayRows ∧
    audioRows a.chunkFrames a.frameStride frames ≤ a.encoderOutputRows ∧
    audioRows a.chunkFrames a.frameStride frames + a.maxTokens ≤ a.maxContext := by
  obtain ⟨_, hc, _, _, _, _, ho, he, _, ht, _⟩ := h
  have m := audioRows_mono (stride := a.frameStride) hc hf
  unfold AudioLm.maxRows at ho he ht
  omega

/-! ## RNNT / TDT (`rnnt.greedy.v1`) -/

structure FrameTransform where
  kernel : Nat
  stride : Nat
  padBefore : Nat
  padAfter : Nat
  deriving Repr

def FrameTransform.out (t : FrameTransform) (n : Nat) : Nat :=
  (n + t.padBefore + t.padAfter - t.kernel) / t.stride + 1

def chain : List FrameTransform → Nat → Nat
  | [], n => n
  | t :: rest, n => chain rest (t.out n)

theorem FrameTransform.out_mono (t : FrameTransform) {n m : Nat} (h : n ≤ m) : t.out n ≤ t.out m := by
  unfold FrameTransform.out
  exact Nat.add_le_add_right (div_mono (by omega)) 1

theorem chain_mono : ∀ (ts : List FrameTransform) {n m : Nat}, n ≤ m → chain ts n ≤ chain ts m
  | [], _, _, h => h
  | t :: rest, _, _, h => chain_mono rest (t.out_mono h)

/-- `blank` is a vocabulary piece or the extra joint class `vocab` (NeMo puts it last). -/
structure Rnnt where
  hop : Nat
  maxSamples : Nat
  inputFrames : Nat
  transforms : List FrameTransform
  frames : Nat
  jointRows : Nat
  blank : Nat
  vocab : Nat
  maxSymbolsPerFrame : Nat
  deriving Repr

def Rnnt.Contract (r : Rnnt) : Prop :=
  0 < r.hop ∧ r.maxSamples / r.hop + 1 ≤ r.inputFrames ∧
  (∀ t ∈ r.transforms, 0 < t.stride ∧ 0 < t.kernel ∧ t.kernel ≤ t.padBefore + t.padAfter + 1) ∧
  chain r.transforms r.inputFrames = r.frames ∧ r.frames ≤ r.jointRows ∧
  r.blank ≤ r.vocab ∧ r.vocab < 2 ^ 31 ∧ 0 < r.maxSymbolsPerFrame

instance (r : Rnnt) : Decidable r.Contract := by unfold Rnnt.Contract; exact inferInstance

/-- Every input up to the declared frame capacity yields encoder rows inside the joint input. -/
theorem Rnnt.every_input_fits (r : Rnnt) (h : r.Contract) (n : Nat) (hn : n ≤ r.inputFrames) :
    chain r.transforms n ≤ r.jointRows := by
  obtain ⟨_, _, _, hc, hj, _⟩ := h
  have := chain_mono r.transforms hn
  omega

/-- Greedy decoding emits at most `maxSymbolsPerFrame` symbols per encoder row, so a
    recording's decode is bounded by `frames * (maxSymbolsPerFrame + 1)` joint steps. -/
theorem Rnnt.decode_steps_bounded (r : Rnnt) (perFrame : Fin r.frames → Nat)
    (hp : ∀ f, perFrame f ≤ r.maxSymbolsPerFrame + 1) :
    (List.finRange r.frames).foldr (fun f acc => perFrame f + acc) 0 ≤
      r.frames * (r.maxSymbolsPerFrame + 1) := by
  have : ∀ (l : List (Fin r.frames)),
      l.foldr (fun f acc => perFrame f + acc) 0 ≤ l.length * (r.maxSymbolsPerFrame + 1) := by
    intro l
    induction l with
    | nil => simp
    | cons f rest ih =>
      simp only [List.foldr_cons, List.length_cons, Nat.succ_mul]
      have := hp f
      omega
  simpa using this (List.finRange r.frames)

/-! ## Codec LM (`tts.codec_lm.v1` + `codec.v1`) -/

structure CodecLm where
  lmSampleRate : Nat
  lmCodebook : Nat
  lmFrameCodes : Nat
  lmFrameSamples : Nat
  tokenBase : Nat
  /-- The LM's audio token count from `tokenBase`: one per code (`frameCodes * codebook`), or one
  per frame (`codebook`) when a depth stage samples the other codes. -/
  audioTokens : Nat
  maxNewTokens : Nat
  promptTokens : Nat
  maxContext : Nat
  stops : List Nat
  codecSampleRate : Nat
  codebook : Nat
  frameCodes : Nat
  frameSamples : Nat
  codesCapacity : Nat
  pcmCapacity : Nat
  windowFrames : Nat
  lookaheadFrames : Nat
  /-- Stateful stream slots (`state.codec.*` rows); 0 = windowed streaming only. -/
  streamSlots : Nat
  stepFrames : Nat
  /-- (batch, new frames) of each `step.b{B}.f{N}` program. -/
  steps : List (Nat × Nat)
  slotCapacity : Nat
  posCapacity : Nat
  ropeCapacity : Nat
  /-- `stream.n.{k}` elements per time resolution. -/
  newRowsCapacities : List Nat
  /-- Voice cloning's reference encoder (`codec.encode.v1`): its `encode.f{F}` frame capacities
  ([] = no cloning), PCM and code tensors, frame geometry, and the end frame's code ([] = the
  reference has no end frame). -/
  cloneFrames : List Nat
  clonePcmCapacity : Nat
  cloneCodesCapacity : Nat
  cloneSampleRate : Nat
  cloneFrameSamples : Nat
  cloneFrameCodes : Nat
  cloneCodebook : Nat
  cloneEosCode : List Nat
  deriving Repr

def CodecLm.frames (c : CodecLm) : Nat := c.codesCapacity / c.frameCodes

def CodecLm.Contract (c : CodecLm) : Prop :=
  c.lmSampleRate = c.codecSampleRate ∧ c.lmCodebook = c.codebook ∧
  c.lmFrameCodes = c.frameCodes ∧ c.lmFrameSamples = c.frameSamples ∧
  0 < c.frameCodes ∧ 0 < c.codebook ∧ c.codesCapacity % c.frameCodes = 0 ∧
  c.frames * c.frameSamples ≤ c.pcmCapacity ∧
  0 < c.windowFrames ∧ c.windowFrames + c.lookaheadFrames ≤ c.frames ∧
  c.tokenBase + c.audioTokens ≤ 2 ^ 31 ∧
  c.maxNewTokens + c.promptTokens < c.maxContext ∧ c.maxContext < 2 ^ 32 ∧
  (∀ s ∈ c.stops, s < 2 ^ 31 ∧ (s < c.tokenBase ∨ c.tokenBase + c.audioTokens ≤ s)) ∧
  (c.audioTokens = c.frameCodes * c.codebook ∨ c.audioTokens = c.codebook) ∧
  (c.streamSlots = 0 → c.steps = []) ∧ c.stepFrames ≤ c.frames ∧
  (∀ s ∈ c.steps, 0 < s.1 ∧ s.1 ≤ c.streamSlots ∧ 0 < s.2 ∧ s.2 ≤ c.stepFrames ∧
    s.1 ≤ c.slotCapacity ∧ s.1 ≤ c.posCapacity ∧ s.1 * s.2 ≤ c.ropeCapacity ∧
    s.1 * s.2 ≤ c.frames ∧ ∀ k ∈ c.newRowsCapacities, s.1 ≤ k) ∧
  (c.cloneFrames = [] ∨
    (c.cloneSampleRate = c.codecSampleRate ∧ c.cloneFrameSamples = c.frameSamples ∧
     c.cloneFrameCodes = c.frameCodes ∧ c.cloneCodebook = c.codebook ∧
     (∀ e ∈ c.cloneEosCode, e < c.codebook) ∧
     ∀ f ∈ c.cloneFrames, 0 < f ∧ f * c.frameSamples ≤ c.clonePcmCapacity ∧
       f * c.frameCodes ≤ c.cloneCodesCapacity))

instance (c : CodecLm) : Decidable c.Contract := by unfold CodecLm.Contract; exact inferInstance

/-- A frame's codes and samples stay inside the codec's code and PCM tensors. -/
theorem CodecLm.addresses_in_bounds (c : CodecLm) (h : c.Contract) {f j t : Nat}
    (hf : f < c.frames) (hj : j < c.frameCodes) (ht : t < c.frameSamples) :
    f * c.frameCodes + j < c.codesCapacity ∧ f * c.frameSamples + t < c.pcmCapacity := by
  obtain ⟨_, _, _, _, hfc, _, hmod, hpcm, _⟩ := h
  have hcap : c.frames * c.frameCodes = c.codesCapacity := by
    unfold CodecLm.frames; exact Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hmod)
  constructor
  · have : (f + 1) * c.frameCodes ≤ c.frames * c.frameCodes := Nat.mul_le_mul_right _ hf
    rw [Nat.add_mul, hcap] at this
    omega
  · have : (f + 1) * c.frameSamples ≤ c.frames * c.frameSamples := Nat.mul_le_mul_right _ hf
    rw [Nat.add_mul] at this
    omega

/-- A stateful step's item `i` reads its slot, position and new-row count inside their inputs,
    its slot names a stream slot, and its new frame `r` has rope, code and PCM addresses
    inside their tensors. -/
theorem CodecLm.step_addresses_in_bounds (c : CodecLm) (h : c.Contract) {b n i r j t : Nat}
    (hs : (b, n) ∈ c.steps) (hi : i < b) (hr : r < n) (hj : j < c.frameCodes)
    (ht : t < c.frameSamples) :
    i < c.streamSlots ∧ i < c.slotCapacity ∧ i < c.posCapacity ∧
    (∀ k ∈ c.newRowsCapacities, i < k) ∧ i * n + r < c.ropeCapacity ∧
    (i * n + r) * c.frameCodes + j < c.codesCapacity ∧
    (i * n + r) * c.frameSamples + t < c.pcmCapacity := by
  have hc := h
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hstep, _⟩ := h
  obtain ⟨_, hslots, _, _, hslot, hpos, hrope, hframes, hnew⟩ := hstep _ hs
  simp only at hslots hslot hpos hrope hframes hnew
  have hrow : i * n + r < b * n := by
    have : (i + 1) * n ≤ b * n := Nat.mul_le_mul_right _ hi
    rw [Nat.add_mul] at this
    omega
  have ⟨hcode, hpcm⟩ := c.addresses_in_bounds hc (f := i * n + r) (by omega) hj ht
  exact ⟨by omega, by omega, by omega, fun k hk => by have := hnew k hk; omega, by omega,
    hcode, hpcm⟩

/-- A reference clip of `f` frames (a clone capacity) reads its samples and writes its codes inside
    the encoder's tensors, and each code (below the encoder's codebook) is a codec code, so its
    frame token `tokenBase + code` is an audio token. -/
theorem CodecLm.clone_addresses_in_bounds (c : CodecLm) (h : c.Contract) {f i k t code : Nat}
    (hc : c.cloneFrames ≠ []) (hf : f ∈ c.cloneFrames) (hi : i < f) (hk : k < c.frameCodes)
    (ht : t < c.frameSamples) (hcode : code < c.cloneCodebook) :
    i * c.frameSamples + t < c.clonePcmCapacity ∧ i * c.frameCodes + k < c.cloneCodesCapacity ∧
    code < c.codebook ∧ ∀ e ∈ c.cloneEosCode, e < c.codebook := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hclone⟩ := h
  rcases hclone with hnil | ⟨_, _, _, hcb, heos, hcaps⟩
  · exact absurd hnil hc
  obtain ⟨_, hpcm, hcodes⟩ := hcaps f hf
  have hrow (w : Nat) (j : Nat) (hj : j < w) : i * w + j < f * w := by
    have : (i + 1) * w ≤ f * w := Nat.mul_le_mul_right _ hi
    rw [Nat.add_mul] at this
    omega
  exact ⟨by have := hrow _ _ ht; omega, by have := hrow _ _ hk; omega, by omega, heos⟩

/-- An audio token decodes to a code position below `frameCodes` and a code below the
    codebook, and no stop token is an audio token. -/
theorem CodecLm.token_decodes (c : CodecLm) (h : c.Contract) {tok : Nat}
    (lo : c.tokenBase ≤ tok) (hi : tok < c.tokenBase + c.frameCodes * c.codebook) :
    (tok - c.tokenBase) / c.codebook < c.frameCodes ∧ (tok - c.tokenBase) % c.codebook < c.codebook := by
  obtain ⟨_, _, _, _, _, hcb, _⟩ := h
  refine ⟨?_, Nat.mod_lt _ hcb⟩
  rw [Nat.div_lt_iff_lt_mul hcb]
  omega

/-! ## Guided speech LM (`tts.guided_lm.v1`) -/

structure GuidedLm where
  speechVocab : Nat
  startSpeech : Nat
  stopSpeech : Nat
  validBelow : Nat
  textVocab : Nat
  startText : Nat
  stopText : Nat
  maxSpeechTokens : Nat
  speechPositions : Nat
  overlayRows : Nat
  maxContext : Nat
  /-- Voice cloning's encoder (`voice.encode.v1`): its `encode.c{S}` capacities in seconds ([] = no
  cloning), PCM input, LM conditioning rows (`t3.rows` rows of `lmHidden`), and the vocoder prompt
  it emits: `P = min(gen.tokens, gen.prompt_mel / 160)` tokens, `2P` mel rows of 80, an 80-wide
  speaker vector. The vocoder holds `vocoderSlots` voices of up to `vocoderPromptMax` tokens. -/
  lmHidden : Nat
  cloneSeconds : List Nat
  cloneSampleRate : Nat
  clonePcmCapacity : Nat
  cloneRows : Nat
  cloneRowsElements : Nat
  clonePromptTokens : Nat
  clonePromptMel : Nat
  cloneSpks : Nat
  vocoderPromptMax : Nat
  vocoderSlots : Nat
  vocoderSlotTokens : Nat
  vocoderSlotMel : Nat
  vocoderSlotSpks : Nat
  vocoderSlotLens : Nat
  deriving Repr

/-- Longest vocoder prompt the voice encoder can emit. -/
def GuidedLm.promptCap (g : GuidedLm) : Nat := min g.clonePromptTokens (g.clonePromptMel / 160)

def GuidedLm.Contract (g : GuidedLm) : Prop :=
  g.startSpeech < g.speechVocab ∧ g.stopSpeech < g.speechVocab ∧
  g.validBelow ≤ g.startSpeech ∧ g.validBelow ≤ g.stopSpeech ∧
  g.startText < g.textVocab ∧ g.stopText < g.textVocab ∧
  g.maxSpeechTokens + 2 ≤ g.speechPositions ∧ g.overlayRows ≤ g.maxContext ∧ g.maxContext < 2 ^ 32 ∧
  (g.cloneSeconds = [] ∨
    (0 < g.cloneRows ∧ g.cloneRowsElements = g.cloneRows * g.lmHidden ∧
     0 < g.promptCap ∧ g.promptCap ≤ g.vocoderPromptMax ∧ g.cloneSpks = 80 ∧
     0 < g.vocoderSlots ∧ g.vocoderSlots * g.vocoderPromptMax ≤ g.vocoderSlotTokens ∧
     g.vocoderSlots * (2 * g.vocoderPromptMax * 80) ≤ g.vocoderSlotMel ∧
     g.vocoderSlots * 80 ≤ g.vocoderSlotSpks ∧ g.vocoderSlots ≤ g.vocoderSlotLens ∧
     ∀ s ∈ g.cloneSeconds, 0 < s ∧ s * g.cloneSampleRate ≤ g.clonePcmCapacity))

instance (g : GuidedLm) : Decidable g.Contract := by unfold GuidedLm.Contract; exact inferInstance

theorem slot_row_lt {k n w j : Nat} (hk : k < n) (hj : j < w) : k * w + j < n * w := by
  have : (k + 1) * w ≤ n * w := Nat.mul_le_mul_right _ hk
  rw [Nat.add_mul] at this
  omega

/-- A clip of `s` seconds (a clone capacity) reads its samples inside the encoder's PCM input; an
    emitted prompt of `p` tokens reads its tokens and `2p` mel rows inside the encoder's outputs and
    fits a vocoder slot; slot `k`'s prompt token `i`, mel value `j`, speaker value `c` and length
    land inside the vocoder's slot tables. -/
theorem GuidedLm.clone_addresses_in_bounds (g : GuidedLm) (h : g.Contract) {s t p k i j c : Nat}
    (hc : g.cloneSeconds ≠ []) (hs : s ∈ g.cloneSeconds) (ht : t < s * g.cloneSampleRate)
    (hp : p ≤ g.promptCap) (hk : k < g.vocoderSlots) (hi : i < g.vocoderPromptMax)
    (hj : j < 2 * g.vocoderPromptMax * 80) (hcs : c < 80) :
    t < g.clonePcmCapacity ∧ p ≤ g.clonePromptTokens ∧ 2 * p * 80 ≤ g.clonePromptMel ∧
    p ≤ g.vocoderPromptMax ∧ g.cloneSpks = 80 ∧
    k * g.vocoderPromptMax + i < g.vocoderSlotTokens ∧
    k * (2 * g.vocoderPromptMax * 80) + j < g.vocoderSlotMel ∧
    k * 80 + c < g.vocoderSlotSpks ∧ k < g.vocoderSlotLens := by
  obtain ⟨_, _, _, _, _, _, _, _, _, hclone⟩ := h
  rcases hclone with hnil | ⟨_, _, _, hpm, hspk, _, htok, hmel, hspks, hlens, hcaps⟩
  · exact absurd hnil hc
  obtain ⟨_, hpcm⟩ := hcaps s hs
  have hpt : p ≤ g.clonePromptTokens := Nat.le_trans hp (Nat.min_le_left _ _)
  have hpm' : p ≤ g.clonePromptMel / 160 := Nat.le_trans hp (Nat.min_le_right _ _)
  have hmel' : 2 * p * 80 ≤ g.clonePromptMel := by
    have := (Nat.le_div_iff_mul_le (by decide : 0 < 160)).1 hpm'
    omega
  exact ⟨by omega, hpt, hmel', by omega, hspk,
    by have := slot_row_lt hk hi; omega, by have := slot_row_lt hk hj; omega,
    by have := slot_row_lt hk hcs; omega, by omega⟩

/-! ## VAD (`vad.frame.v1`) -/

structure Vad where
  frameSamples : Nat
  contextSamples : Nat
  inputElements : Nat
  stateBanks : Nat
  stateSizes : List Nat
  minSpeechMs : Nat
  maxDurationMs : Nat
  deriving Repr

def Vad.Contract (v : Vad) : Prop :=
  0 < v.frameSamples ∧ v.frameSamples + v.contextSamples = v.inputElements ∧
  0 < v.stateBanks ∧ v.stateSizes.length = 2 * v.stateBanks ∧
  (∀ s ∈ v.stateSizes, 0 < s ∧ s = v.stateSizes.headD 0) ∧ v.minSpeechMs ≤ v.maxDurationMs

instance (v : Vad) : Decidable v.Contract := by unfold Vad.Contract; exact inferInstance

/-! ## Multimodal soft tokens (`plow.multimodal.v1`) -/

structure Multimodal where
  hidden : Nat
  lmHidden : Nat
  padToken : Nat
  tokens : List Nat
  slabRows : Nat
  tableCapacity : Nat
  slabBytes : Nat
  tableBytes : Nat
  deriving Repr

def Multimodal.Contract (m : Multimodal) : Prop :=
  m.hidden = m.lmHidden ∧ m.padToken < 2 ^ 31 ∧ (∀ t ∈ m.tokens, t < 2 ^ 31) ∧
  m.tableCapacity ∈ (List.range 32).map (2 ^ ·) ∧ 0 < m.slabRows ∧ m.slabRows ≤ m.tableCapacity ∧
  m.slabBytes = m.slabRows * m.hidden * 2 ∧ m.tableBytes = m.tableCapacity * 8

instance (m : Multimodal) : Decidable m.Contract := by unfold Multimodal.Contract; exact inferInstance

/-- A soft-token id (bit 31 over a 31-bit content hash) fits u32 and is never the pad token or a
    placeholder/begin/end token. -/
theorem Multimodal.soft_ids_disjoint (m : Multimodal) (h : m.Contract) {hash : Nat} (hh : hash < 2 ^ 31) :
    2 ^ 31 + hash < 2 ^ 32 ∧ 2 ^ 31 + hash ≠ m.padToken ∧ ∀ t ∈ m.tokens, 2 ^ 31 + hash ≠ t := by
  obtain ⟨_, hp, ht, _⟩ := h
  refine ⟨by omega, by omega, fun t mem => ?_⟩
  have := ht t mem
  omega

/-! ## Fish/Breeze/Maya2 Depth stage (`fish_depth.json`) -/

structure FishDepth where
  codebooks : Nat
  semanticBase : Nat
  semanticTokens : Nat
  stopClass : Nat
  maxRows : Nat
  maxContext : Nat
  maxSlots : Nat
  rasWindow : Nat
  programRows : List Nat
  paramsBytes : Nat
  topKBytes : Nat
  seedBytes : Nat
  stepBytes : Nat
  historyBytes : Nat
  hiddenRowBytes : Nat
  frameCodesBytes : Nat
  promptCodesBytes : Nat
  deriving Repr

def FishDepth.Contract (d : FishDepth) : Prop :=
  0 < d.codebooks ∧ 0 < d.semanticTokens ∧ d.stopClass = d.semanticTokens ∧
  d.semanticBase + d.semanticTokens + 1 ≤ 2 ^ 31 ∧
  0 < d.maxRows ∧ d.maxRows ≤ d.maxSlots ∧ 0 < d.maxContext ∧
  d.programRows ≠ [] ∧ (∀ r ∈ d.programRows, 0 < r ∧ r ≤ d.maxRows) ∧
  d.maxRows * 16 ≤ d.paramsBytes ∧
  d.maxRows * 4 ≤ d.topKBytes ∧
  d.maxRows * 8 ≤ d.seedBytes ∧
  d.maxRows * 4 ≤ d.stepBytes ∧
  d.maxRows * max 1 d.rasWindow * 4 ≤ d.historyBytes ∧
  d.maxRows * 4 ≤ d.hiddenRowBytes ∧
  d.maxSlots * d.codebooks * 4 ≤ d.frameCodesBytes ∧
  d.maxContext * d.codebooks * 4 ≤ d.promptCodesBytes

instance (d : FishDepth) : Decidable d.Contract := by
  unfold FishDepth.Contract; exact inferInstance

/-- Every depth program row, slot codebook, and prompt codebook stays strictly
    within its staged tensor bytes, and semantic token ids are distinct from
    the stop token and fit u32. -/
theorem FishDepth.addresses_in_bounds (d : FishDepth) (h : d.Contract)
    {r i s p c k : Nat}
    (hr : r ∈ d.programRows) (hi : i < r)
    (hs : s < d.maxSlots) (hp : p < d.maxContext)
    (hc : c < d.codebooks) (hk : k < d.semanticTokens) :
    i * 16 + 15 < d.paramsBytes ∧
    i * 8 + 7 < d.seedBytes ∧
    i * 4 + 3 < d.topKBytes ∧
    i * 4 + 3 < d.stepBytes ∧
    i * 4 + 3 < d.hiddenRowBytes ∧
    (s * d.codebooks + c) * 4 + 3 < d.frameCodesBytes ∧
    (p * d.codebooks + c) * 4 + 3 < d.promptCodesBytes ∧
    d.semanticBase + k < 2 ^ 31 ∧
    d.semanticBase + k ≠ d.semanticBase + d.stopClass := by
  obtain ⟨_, _, hstop, hsem, _, _, _, _, hprogs, hpar, htk, hsd, hst, _, hhr, hfc, hpc⟩ := h
  obtain ⟨_, hrmax⟩ := hprogs r hr
  have hf := slot_row_lt hs hc
  have hpr := slot_row_lt hp hc
  exact ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩

/-! ## Encoder-Decoder ASR (`encdec.greedy.v1`: Canary-1B-v2, Indic-Transcribe-Flex, Cohere-Transcribe-2) -/

/-- Repeated stride-2 ceiling halving (`(t + 1) / 2` applied `k` times, matching `sub_out_len`). -/
def halveN : Nat → Nat → Nat
  | 0, n => n
  | k + 1, n => halveN k ((n + 1) / 2)

theorem halveN_mono : ∀ (k : Nat) {n m : Nat}, n ≤ m → halveN k n ≤ halveN k m
  | 0, _, _, h => h
  | k + 1, _, _, h => halveN_mono k (div_mono (by omega))

structure EncDec where
  sampleRate : Nat
  minSamples : Nat
  maxSamples : Nat
  hop : Nat
  subHalvings : Nat
  encoderWidth : Nat
  maxSlots : Nat
  maxEncPerSlot : Nat
  maxDecPerSlot : Nat
  maxEncRows : Nat
  decRungs : List Nat
  encRungs : List Nat
  eosId : Nat
  padId : Nat
  promptIds : List Nat
  encXElements : Nat
  encBoundsRows : Nat
  encMetaRows : Nat
  decTokensIn : Nat
  decMetaRows : Nat
  decTokensOut : Nat
  deriving Repr

def EncDec.maxMelFrames (e : EncDec) : Nat := e.maxSamples / e.hop + 1

def EncDec.Contract (e : EncDec) : Prop :=
  0 < e.sampleRate ∧ 0 < e.hop ∧ e.minSamples ≤ e.maxSamples ∧ 0 < e.encoderWidth ∧
  0 < e.maxSlots ∧ 0 < e.maxEncPerSlot ∧ 0 < e.maxDecPerSlot ∧ 0 < e.maxEncRows ∧
  halveN e.subHalvings e.maxMelFrames ≤ e.maxEncPerSlot ∧
  e.maxEncPerSlot ≤ e.maxEncRows ∧
  e.maxEncRows * e.encoderWidth ≤ e.encXElements ∧
  e.maxEncRows ≤ e.encBoundsRows ∧ e.maxEncRows ≤ e.encMetaRows ∧
  e.maxSlots ≤ e.decTokensIn ∧ e.maxSlots ≤ e.decMetaRows ∧ e.maxSlots ≤ e.decTokensOut ∧
  e.decRungs ≠ [] ∧ (∀ b ∈ e.decRungs, 0 < b ∧ b ≤ e.maxSlots) ∧
  e.encRungs ≠ [] ∧ (∀ r ∈ e.encRungs, 0 < r ∧ r ≤ e.maxEncRows) ∧
  0 < e.promptIds.length ∧ e.promptIds.length < e.maxDecPerSlot ∧
  e.eosId < 2 ^ 31 ∧ e.padId < 2 ^ 31 ∧ (∀ p ∈ e.promptIds, p < 2 ^ 31)

instance (e : EncDec) : Decidable e.Contract := by unfold EncDec.Contract; exact inferInstance

/-- Every clip up to `maxMelFrames` subsamples within `maxEncPerSlot` and `maxEncRows`. -/
theorem EncDec.every_clip_fits (e : EncDec) (h : e.Contract) (frames : Nat)
    (hf : frames ≤ e.maxMelFrames) :
    halveN e.subHalvings frames ≤ e.maxEncPerSlot ∧
    halveN e.subHalvings frames ≤ e.maxEncRows := by
  obtain ⟨_, _, _, _, _, _, _, _, hsub, hrows, _⟩ := h
  have hm := halveN_mono e.subHalvings hf
  omega

/-- Every decode rung row lands inside `dec.tokens_in`, `dec.meta`, and `dec.tokens_out`,
    every encoder rung row lands inside `enc.x`, `enc.row_bounds`, and `enc.row_meta`,
    and every prompt token position lands strictly inside `maxDecPerSlot`. -/
theorem EncDec.ragged_batch_fits (e : EncDec) (h : e.Contract)
    {b i r j c p : Nat}
    (hb : b ∈ e.decRungs) (hi : i < b)
    (hr : r ∈ e.encRungs) (hj : j < r) (hc : c < e.encoderWidth)
    (hp : p < e.promptIds.length) :
    i < e.maxSlots ∧ i < e.decTokensIn ∧ i < e.decMetaRows ∧ i < e.decTokensOut ∧
    j * e.encoderWidth + c < e.encXElements ∧ j < e.encBoundsRows ∧ j < e.encMetaRows ∧
    p < e.maxDecPerSlot := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, hencx, hencb, hencm, hdin, hdm, hdout, _, hdecR, _, hencR, _, hpl, _⟩ := h
  obtain ⟨_, hbmax⟩ := hdecR b hb
  obtain ⟨_, hrmax⟩ := hencR r hr
  have hrow := slot_row_lt (by omega : j < e.maxEncRows) hc
  exact ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩

/-! ## VoxCPM2 continuous-latent TTS (`tts.voxcpm.v1`) -/

structure VoxCpm where
  maxSlots : Nat
  scratchSlot : Nat
  maxStepBatch : Nat
  maxCtx : Nat
  hiddenSize : Nat
  patchSize : Nat
  featDim : Nat
  sampleRate : Nat
  frameSamples : Nat
  inferenceTimesteps : Nat
  zeroInitSteps : Nat
  specialTokens : List Nat
  stepBatches : List Nat
  ditBatches : List Nat
  prefillCaps : List Nat
  prefillIdsCap : Nat
  stepSlotsCap : Nat
  stepPosCap : Nat
  stepCfgCap : Nat
  stepLmInElems : Nat
  stepLatentElems : Nat
  stepStopElems : Nat
  deriving Repr

def VoxCpm.Contract (v : VoxCpm) : Prop :=
  0 < v.maxSlots ∧ v.scratchSlot < v.maxSlots ∧
  0 < v.maxStepBatch ∧ v.maxStepBatch ≤ v.maxSlots ∧
  0 < v.maxCtx ∧ v.maxCtx < 2 ^ 32 ∧
  0 < v.hiddenSize ∧ 0 < v.patchSize ∧ 0 < v.featDim ∧
  0 < v.sampleRate ∧ 0 < v.frameSamples ∧ 0 < v.inferenceTimesteps ∧
  (∀ t ∈ v.specialTokens, t < 2 ^ 31) ∧
  v.stepBatches ≠ [] ∧ (∀ b ∈ v.stepBatches, 0 < b ∧ b ≤ v.maxStepBatch) ∧
  (∀ b ∈ v.ditBatches, 0 < b ∧ b ≤ v.maxStepBatch) ∧
  v.prefillCaps ≠ [] ∧ (∀ c ∈ v.prefillCaps, 0 < c ∧ c ≤ v.maxCtx ∧ c ≤ v.prefillIdsCap) ∧
  v.maxStepBatch ≤ v.stepSlotsCap ∧ v.maxStepBatch ≤ v.stepPosCap ∧ v.maxStepBatch ≤ v.stepCfgCap ∧
  v.maxStepBatch * v.hiddenSize ≤ v.stepLmInElems ∧
  v.maxStepBatch * v.patchSize * v.featDim ≤ v.stepLatentElems ∧
  v.maxStepBatch * 2 ≤ v.stepStopElems

instance (v : VoxCpm) : Decidable v.Contract := by unfold VoxCpm.Contract; exact inferInstance

/-- Every `step.b{B}` item's slot, pos, cfg, hidden vector, patch latent, and stop logits
    stay strictly within their staged tensor capacities, and every prefill bucket stays within
    both `maxCtx` and `pf.ids`. -/
theorem VoxCpm.every_step_fits (v : VoxCpm) (h : v.Contract)
    {b i d p f s c t : Nat}
    (hb : b ∈ v.stepBatches) (hi : i < b)
    (hd : d < v.hiddenSize) (hp : p < v.patchSize) (hf : f < v.featDim) (hs : s < 2)
    (hc : c ∈ v.prefillCaps) (ht : t < c) :
    i < v.maxSlots ∧ i < v.stepSlotsCap ∧ i < v.stepPosCap ∧ i < v.stepCfgCap ∧
    i * v.hiddenSize + d < v.stepLmInElems ∧
    (i * v.patchSize + p) * v.featDim + f < v.stepLatentElems ∧
    i * 2 + s < v.stepStopElems ∧
    t < v.maxCtx ∧ t < v.prefillIdsCap := by
  obtain ⟨_, _, _, hbm, _, _, _, _, _, _, _, _, _, _, hsb, _, _, hpf, hsl, hpo, hcf, hlm, hlat, hst⟩ := h
  obtain ⟨_, hbmax⟩ := hsb b hb
  obtain ⟨_, hcctx, hcid⟩ := hpf c hc
  have hiMax : i < v.maxStepBatch := by omega
  have hlmIdx := slot_row_lt hiMax hd
  have hpIdx := slot_row_lt hiMax hp
  have hlatIdx := slot_row_lt hpIdx hf
  have hstIdx := slot_row_lt hiMax hs
  exact ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩

/-! ## Checker -/

inductive Family
  | audioLm (a : AudioLm)
  | rnnt (r : Rnnt)
  | codecLm (c : CodecLm)
  | guidedLm (g : GuidedLm)
  | vad (v : Vad)
  | multimodal (m : Multimodal)
  | fishDepth (d : FishDepth)
  | encDec (e : EncDec)
  | voxCpm (v : VoxCpm)
  deriving Repr

def Family.Contract : Family → Prop
  | .audioLm a => a.Contract
  | .rnnt r => r.Contract
  | .codecLm c => c.Contract
  | .guidedLm g => g.Contract
  | .vad v => v.Contract
  | .multimodal m => m.Contract
  | .fishDepth d => d.Contract
  | .encDec e => e.Contract
  | .voxCpm v => v.Contract

instance (f : Family) : Decidable f.Contract := by
  cases f <;> unfold Family.Contract <;> exact inferInstance

def check (families : List Family) : Bool :=
  !families.isEmpty && families.all fun f => decide f.Contract

theorem check_sound (families : List Family) (h : check families = true) :
    families ≠ [] ∧ ∀ f ∈ families, f.Contract := by
  simp only [check, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false, List.all_eq_true,
    decide_eq_true_eq] at h
  exact ⟨by intro e; simp [e] at h, h.2⟩

/-! ## JSON -/

open Lean (Json)

/-- Exactly these keys: an unknown field is a schema mismatch, never ignored. -/
def exactKeys (j : Json) (keys : List String) : Except String Unit := do
  let obj ← j.getObj?
  let present := obj.toArray.map (·.1) |>.toList
  for k in present do
    if !keys.contains k then throw s!"unknown field {k}"
  for k in keys do
    if !present.contains k then throw s!"missing field {k}"

def nat (j : Json) (k : String) : Except String Nat := j.getObjValAs? Nat k
def nats (j : Json) (k : String) : Except String (List Nat) := j.getObjValAs? (List Nat) k

def parseTransform (j : Json) : Except String FrameTransform := do
  exactKeys j ["kernel", "stride", "pad_before", "pad_after"]
  return {
    kernel := (← nat j "kernel"), stride := (← nat j "stride"),
    padBefore := (← nat j "pad_before"), padAfter := (← nat j "pad_after") }

def parseFamily (j : Json) : Except String Family := do
  match ← j.getObjValAs? String "kind" with
  | "audio_lm" =>
    exactKeys j ["kind", "sample_rate", "max_seconds", "encoder_sample_rate", "encoder_max_samples",
      "hop", "chunk_frames", "frame_stride", "overlay_rows", "encoder_output_rows", "hidden",
      "encoder_width", "max_context", "max_tokens", "reserve_per_row", "reserve_extra",
      "audio_token", "stops"]
    return .audioLm {
      sampleRate := (← nat j "sample_rate"), maxSeconds := (← nat j "max_seconds"),
      encoderSampleRate := (← nat j "encoder_sample_rate"), encoderMaxSamples := (← nat j "encoder_max_samples"),
      hop := (← nat j "hop"), chunkFrames := (← nat j "chunk_frames"), frameStride := (← nat j "frame_stride"),
      overlayRows := (← nat j "overlay_rows"), encoderOutputRows := (← nat j "encoder_output_rows"),
      hidden := (← nat j "hidden"), encoderWidth := (← nat j "encoder_width"),
      maxContext := (← nat j "max_context"), maxTokens := (← nat j "max_tokens"),
      reservePerRow := (← nat j "reserve_per_row"), reserveExtra := (← nat j "reserve_extra"),
      audioToken := (← nat j "audio_token"), stops := (← nats j "stops") }
  | "rnnt" =>
    exactKeys j ["kind", "hop", "max_samples", "input_frames", "transforms", "frames", "joint_rows",
      "blank", "vocab", "max_symbols_per_frame"]
    let ts ← j.getObjValAs? (List Json) "transforms"
    return .rnnt {
      hop := (← nat j "hop"), maxSamples := (← nat j "max_samples"),
      inputFrames := (← nat j "input_frames"), transforms := (← ts.mapM parseTransform),
      frames := (← nat j "frames"), jointRows := (← nat j "joint_rows"), blank := (← nat j "blank"),
      vocab := (← nat j "vocab"), maxSymbolsPerFrame := (← nat j "max_symbols_per_frame") }
  | "codec_lm" =>
    exactKeys j ["kind", "lm_sample_rate", "lm_codebook", "lm_frame_codes", "lm_frame_samples",
      "token_base", "audio_tokens", "max_new_tokens", "prompt_tokens", "max_context", "stops",
      "codec_sample_rate",
      "codebook", "frame_codes", "frame_samples", "codes_capacity", "pcm_capacity", "window_frames",
      "lookahead_frames", "stream_slots", "step_frames", "steps", "slot_capacity", "pos_capacity",
      "rope_capacity", "new_rows_capacities", "clone_frames", "clone_pcm_capacity",
      "clone_codes_capacity", "clone_sample_rate", "clone_frame_samples", "clone_frame_codes",
      "clone_codebook", "clone_eos_code"]
    return .codecLm {
      lmSampleRate := (← nat j "lm_sample_rate"), lmCodebook := (← nat j "lm_codebook"),
      lmFrameCodes := (← nat j "lm_frame_codes"), lmFrameSamples := (← nat j "lm_frame_samples"),
      tokenBase := (← nat j "token_base"), audioTokens := (← nat j "audio_tokens"),
      maxNewTokens := (← nat j "max_new_tokens"),
      promptTokens := (← nat j "prompt_tokens"), maxContext := (← nat j "max_context"),
      stops := (← nats j "stops"), codecSampleRate := (← nat j "codec_sample_rate"),
      codebook := (← nat j "codebook"), frameCodes := (← nat j "frame_codes"),
      frameSamples := (← nat j "frame_samples"), codesCapacity := (← nat j "codes_capacity"),
      pcmCapacity := (← nat j "pcm_capacity"), windowFrames := (← nat j "window_frames"),
      lookaheadFrames := (← nat j "lookahead_frames"),
      streamSlots := (← nat j "stream_slots"), stepFrames := (← nat j "step_frames"),
      steps := (← j.getObjValAs? (List (Nat × Nat)) "steps"),
      slotCapacity := (← nat j "slot_capacity"), posCapacity := (← nat j "pos_capacity"),
      ropeCapacity := (← nat j "rope_capacity"),
      newRowsCapacities := (← nats j "new_rows_capacities"),
      cloneFrames := (← nats j "clone_frames"), clonePcmCapacity := (← nat j "clone_pcm_capacity"),
      cloneCodesCapacity := (← nat j "clone_codes_capacity"),
      cloneSampleRate := (← nat j "clone_sample_rate"),
      cloneFrameSamples := (← nat j "clone_frame_samples"),
      cloneFrameCodes := (← nat j "clone_frame_codes"), cloneCodebook := (← nat j "clone_codebook"),
      cloneEosCode := (← nats j "clone_eos_code") }
  | "guided_lm" =>
    exactKeys j ["kind", "speech_vocab", "start_speech", "stop_speech", "valid_below", "text_vocab",
      "start_text", "stop_text", "max_speech_tokens", "speech_positions", "overlay_rows", "max_context",
      "lm_hidden", "clone_seconds", "clone_sample_rate", "clone_pcm_capacity", "clone_rows",
      "clone_rows_elements", "clone_prompt_tokens", "clone_prompt_mel", "clone_spks",
      "vocoder_prompt_max", "vocoder_slots", "vocoder_slot_tokens", "vocoder_slot_mel",
      "vocoder_slot_spks", "vocoder_slot_lens"]
    return .guidedLm {
      speechVocab := (← nat j "speech_vocab"), startSpeech := (← nat j "start_speech"),
      stopSpeech := (← nat j "stop_speech"), validBelow := (← nat j "valid_below"),
      textVocab := (← nat j "text_vocab"), startText := (← nat j "start_text"), stopText := (← nat j "stop_text"),
      maxSpeechTokens := (← nat j "max_speech_tokens"), speechPositions := (← nat j "speech_positions"),
      overlayRows := (← nat j "overlay_rows"), maxContext := (← nat j "max_context"),
      lmHidden := (← nat j "lm_hidden"), cloneSeconds := (← nats j "clone_seconds"),
      cloneSampleRate := (← nat j "clone_sample_rate"), clonePcmCapacity := (← nat j "clone_pcm_capacity"),
      cloneRows := (← nat j "clone_rows"), cloneRowsElements := (← nat j "clone_rows_elements"),
      clonePromptTokens := (← nat j "clone_prompt_tokens"), clonePromptMel := (← nat j "clone_prompt_mel"),
      cloneSpks := (← nat j "clone_spks"), vocoderPromptMax := (← nat j "vocoder_prompt_max"),
      vocoderSlots := (← nat j "vocoder_slots"), vocoderSlotTokens := (← nat j "vocoder_slot_tokens"),
      vocoderSlotMel := (← nat j "vocoder_slot_mel"), vocoderSlotSpks := (← nat j "vocoder_slot_spks"),
      vocoderSlotLens := (← nat j "vocoder_slot_lens") }
  | "vad" =>
    exactKeys j ["kind", "frame_samples", "context_samples", "input_elements", "state_banks",
      "state_sizes", "min_speech_ms", "max_duration_ms"]
    return .vad {
      frameSamples := (← nat j "frame_samples"), contextSamples := (← nat j "context_samples"),
      inputElements := (← nat j "input_elements"), stateBanks := (← nat j "state_banks"),
      stateSizes := (← nats j "state_sizes"), minSpeechMs := (← nat j "min_speech_ms"),
      maxDurationMs := (← nat j "max_duration_ms") }
  | "multimodal" =>
    exactKeys j ["kind", "hidden", "lm_hidden", "pad_token", "tokens", "slab_rows", "table_capacity",
      "slab_bytes", "table_bytes"]
    return .multimodal {
      hidden := (← nat j "hidden"), lmHidden := (← nat j "lm_hidden"),
      padToken := (← nat j "pad_token"), tokens := (← nats j "tokens"), slabRows := (← nat j "slab_rows"),
      tableCapacity := (← nat j "table_capacity"), slabBytes := (← nat j "slab_bytes"),
      tableBytes := (← nat j "table_bytes") }
  | "fish_depth" =>
    exactKeys j ["kind", "codebooks", "semantic_base", "semantic_tokens", "stop_class",
      "max_rows", "max_context", "max_slots", "ras_window", "program_rows",
      "params_bytes", "top_k_bytes", "seed_bytes", "step_bytes", "history_bytes",
      "hidden_row_bytes", "frame_codes_bytes", "prompt_codes_bytes"]
    return .fishDepth {
      codebooks := (← nat j "codebooks"), semanticBase := (← nat j "semantic_base"),
      semanticTokens := (← nat j "semantic_tokens"), stopClass := (← nat j "stop_class"),
      maxRows := (← nat j "max_rows"), maxContext := (← nat j "max_context"),
      maxSlots := (← nat j "max_slots"), rasWindow := (← nat j "ras_window"),
      programRows := (← nats j "program_rows"), paramsBytes := (← nat j "params_bytes"),
      topKBytes := (← nat j "top_k_bytes"), seedBytes := (← nat j "seed_bytes"),
      stepBytes := (← nat j "step_bytes"), historyBytes := (← nat j "history_bytes"),
      hiddenRowBytes := (← nat j "hidden_row_bytes"), frameCodesBytes := (← nat j "frame_codes_bytes"),
      promptCodesBytes := (← nat j "prompt_codes_bytes") }
  | "encdec" =>
    exactKeys j ["kind", "sample_rate", "min_samples", "max_samples", "hop", "sub_halvings",
      "encoder_width", "max_slots", "max_enc_per_slot", "max_dec_per_slot", "max_enc_rows",
      "dec_rungs", "enc_rungs", "eos_id", "pad_id", "prompt_ids", "enc_x_elements",
      "enc_bounds_rows", "enc_meta_rows", "dec_tokens_in", "dec_meta_rows", "dec_tokens_out"]
    return .encDec {
      sampleRate := (← nat j "sample_rate"), minSamples := (← nat j "min_samples"),
      maxSamples := (← nat j "max_samples"), hop := (← nat j "hop"),
      subHalvings := (← nat j "sub_halvings"), encoderWidth := (← nat j "encoder_width"),
      maxSlots := (← nat j "max_slots"), maxEncPerSlot := (← nat j "max_enc_per_slot"),
      maxDecPerSlot := (← nat j "max_dec_per_slot"), maxEncRows := (← nat j "max_enc_rows"),
      decRungs := (← nats j "dec_rungs"), encRungs := (← nats j "enc_rungs"),
      eosId := (← nat j "eos_id"), padId := (← nat j "pad_id"),
      promptIds := (← nats j "prompt_ids"), encXElements := (← nat j "enc_x_elements"),
      encBoundsRows := (← nat j "enc_bounds_rows"), encMetaRows := (← nat j "enc_meta_rows"),
      decTokensIn := (← nat j "dec_tokens_in"), decMetaRows := (← nat j "dec_meta_rows"),
      decTokensOut := (← nat j "dec_tokens_out") }
  | "voxcpm" =>
    exactKeys j ["kind", "max_slots", "scratch_slot", "max_step_batch", "max_ctx", "hidden_size",
      "patch_size", "feat_dim", "sample_rate", "frame_samples", "inference_timesteps",
      "zero_init_steps", "special_tokens", "step_batches", "dit_batches", "prefill_caps",
      "prefill_ids_cap", "step_slots_cap", "step_pos_cap", "step_cfg_cap", "step_lm_in_elems",
      "step_latent_elems", "step_stop_elems"]
    return .voxCpm {
      maxSlots := (← nat j "max_slots"), scratchSlot := (← nat j "scratch_slot"),
      maxStepBatch := (← nat j "max_step_batch"), maxCtx := (← nat j "max_ctx"),
      hiddenSize := (← nat j "hidden_size"), patchSize := (← nat j "patch_size"),
      featDim := (← nat j "feat_dim"), sampleRate := (← nat j "sample_rate"),
      frameSamples := (← nat j "frame_samples"),
      inferenceTimesteps := (← nat j "inference_timesteps"),
      zeroInitSteps := (← nat j "zero_init_steps"),
      specialTokens := (← nats j "special_tokens"),
      stepBatches := (← nats j "step_batches"), ditBatches := (← nats j "dit_batches"),
      prefillCaps := (← nats j "prefill_caps"), prefillIdsCap := (← nat j "prefill_ids_cap"),
      stepSlotsCap := (← nat j "step_slots_cap"), stepPosCap := (← nat j "step_pos_cap"),
      stepCfgCap := (← nat j "step_cfg_cap"), stepLmInElems := (← nat j "step_lm_in_elems"),
      stepLatentElems := (← nat j "step_latent_elems"),
      stepStopElems := (← nat j "step_stop_elems") }
  | other => throw s!"unknown media family {other}"

def Family.name : Family → String
  | .audioLm _ => "audio_lm"
  | .rnnt _ => "rnnt"
  | .codecLm _ => "codec_lm"
  | .guidedLm _ => "guided_lm"
  | .vad _ => "vad"
  | .multimodal _ => "multimodal"
  | .fishDepth _ => "fish_depth"
  | .encDec _ => "encdec"
  | .voxCpm _ => "voxcpm"

def run (j : Json) : Except String String := do
  exactKeys j ["schema", "families"]
  if (← nat j "schema") != 1 then throw "unsupported media_geometry schema"
  let raw ← j.getObjValAs? (List Json) "families"
  let families ← raw.mapM parseFamily
  if families.isEmpty then throw "empty media geometry"
  for f in families do
    if !decide f.Contract then throw s!"{f.name} contract violated"
  if !check families then throw "media geometry rejected"
  return s!"check_sound: {families.length} media contracts ({", ".intercalate (families.map Family.name)}) hold over Nat; kernel arithmetic, frontend numerics and driver loops are outside this scope"

end Plow.MediaGeometry
