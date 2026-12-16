//! Constrained decoding: a JSON schema compiled over the model's vocabulary (llguidance); each
//! step forbids, in the logits row, every token that would leave the grammar, before sampling.
//!
//! The grammar sees one id past the vocabulary as end-of-sequence. When it may end there, the
//! engine's own stop tokens stay allowed, so a finished value ends the request the usual way.

use std::sync::Arc;

use llguidance::{api::TopLevelGrammar, Matcher, ParserFactory};
use toktrie::{SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

/// A model's vocabulary as the grammar sees it; grammars compile against it.
pub struct GrammarEnv {
    factory: ParserFactory,
    eos: TokenId,
    /// The tokenizer's added tokens (call markers and the like), longest text first.
    added: Vec<(String, u32)>,
}

struct Env {
    trie: TokTrie,
}

impl TokenizerEnv for Env {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        self.trie.greedy_tokenize(s)
    }
}

fn special(name: &str) -> Vec<u8> {
    let mut w = Vec::with_capacity(1 + name.len());
    w.push(TokTrie::SPECIAL_TOKEN_MARKER);
    w.extend_from_slice(name.as_bytes());
    w
}

impl GrammarEnv {
    /// `pieces[id]`: the bytes id `id` decodes to, `None` for a special token. `vocab`: the
    /// logits row's width (ids past `pieces` are never allowed). `added`: the tokenizer's added
    /// tokens and their ids.
    pub fn new(
        pieces: Vec<Option<Vec<u8>>>,
        vocab: usize,
        mut added: Vec<(String, u32)>,
    ) -> Result<Self, String> {
        if pieces.len() > vocab {
            return Err(format!(
                "tokenizer has {} ids, the logits row {vocab}",
                pieces.len()
            ));
        }
        let mut words: Vec<Vec<u8>> = pieces
            .into_iter()
            .enumerate()
            .map(|(i, p)| p.unwrap_or_else(|| special(&format!("<[{i}]>"))))
            .collect();
        words.extend((words.len()..vocab).map(|i| special(&format!("<[{i}]>"))));
        let eos = vocab as TokenId;
        words.push(special("<|plow:eos|>"));
        let trie = TokTrie::from(&TokRxInfo::new(words.len() as u32, eos), &words);
        let env: TokEnv = Arc::new(Env { trie });
        let mut factory = ParserFactory::new_simple(&env).map_err(|e| e.to_string())?;
        factory.quiet();
        pool();
        added.retain(|(t, id)| !t.is_empty() && (*id as usize) < vocab);
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        Ok(Self {
            factory,
            eos,
            added,
        })
    }

    /// A guide for one request whose output must match `schema`.
    pub fn guide(&self, mut schema: serde_json::Value) -> Result<Guide, String> {
        bound_whitespace(&mut schema);
        self.start(TopLevelGrammar::from_json_schema(schema), &[])
    }

    /// A guide for one request whose output must match the Lark grammar `lark`, after `prefix`
    /// (tokens the prompt already wrote for the model, which the grammar's start covers).
    pub fn guide_lark(&self, lark: String, prefix: &[u32]) -> Result<Guide, String> {
        self.start(TopLevelGrammar::from_lark(lark), prefix)
    }

    fn start(&self, grammar: TopLevelGrammar, prefix: &[u32]) -> Result<Guide, String> {
        let parser = self
            .factory
            .create_parser(grammar)
            .map_err(|e| e.to_string())?;
        let mut matcher = Matcher::new(Ok(parser));
        matcher.consume_tokens(prefix).map_err(|e| e.to_string())?;
        let mask = matcher.compute_mask_or_eos().map_err(|e| e.to_string())?;
        Ok(Guide::new(matcher, mask, self.eos))
    }

    /// `text` as a Lark expression: each added token in it pinned to its id (`<[id]>`), so a
    /// marker the model writes as one token cannot be spelled out, the rest as literal text.
    pub fn lit(&self, text: &str) -> String {
        let mut out = String::new();
        let mut plain = String::new();
        let mut rest = text;
        while !rest.is_empty() {
            if let Some((t, id)) = self
                .added
                .iter()
                .find(|(t, _)| rest.starts_with(t.as_str()))
            {
                if !plain.is_empty() {
                    push_word(
                        &mut out,
                        &serde_json::Value::from(std::mem::take(&mut plain)).to_string(),
                    );
                }
                push_word(&mut out, &format!("<[{id}]>"));
                rest = &rest[t.len()..];
            } else {
                let c = rest.chars().next().expect("non-empty");
                plain.push(c);
                rest = &rest[c.len_utf8()..];
            }
        }
        if !plain.is_empty() {
            push_word(&mut out, &serde_json::Value::from(plain).to_string());
        }
        if out.is_empty() {
            out.push_str("\"\"");
        }
        out
    }

    /// Any token but those in `except` and the grammar's end, as a Lark expression.
    pub fn any_but(&self, except: &[u32]) -> String {
        let mut ids: Vec<String> = except.iter().map(u32::to_string).collect();
        ids.push(self.eos.to_string());
        format!("<[^{}]>", ids.join(","))
    }

    /// The id of the added token whose text is exactly `text`.
    pub fn added_id(&self, text: &str) -> Option<u32> {
        self.added
            .iter()
            .find(|(t, _)| t == text)
            .map(|&(_, id)| id)
    }
}

fn push_word(out: &mut String, w: &str) {
    if !out.is_empty() {
        out.push(' ');
    }
    out.push_str(w);
}

/// Whitespace between JSON tokens stays flexible (models pretty-print) but each run is bounded,
/// so the output always moves forward; a schema's own `x-guidance` options win.
pub fn bound_whitespace(schema: &mut serde_json::Value) {
    if let Some(o) = schema.as_object_mut() {
        o.entry("x-guidance").or_insert_with(
            || serde_json::json!({"whitespace_pattern": r"[\x20\x0A\x0D\x09]{1,24}"}),
        );
    }
}

/// One request's grammar state and the mask for its next token.
///
/// The next mask is computed on [`pool`] while the engine runs the step that needs it: advancing
/// hands the matcher to a worker, and masking takes it back (waiting only if it is still busy).
/// The lock is uncontended; it lets a caller holding the slot by `&` mask the row.
pub struct Guide {
    state: parking_lot::Mutex<State>,
    eos: TokenId,
}

struct State {
    /// `None` while a worker holds it.
    matcher: Option<Matcher>,
    mask: SimpleVob,
    pending: Option<std::sync::mpsc::Receiver<(Matcher, Result<SimpleVob, String>)>>,
}

impl State {
    fn settle(&mut self) -> Result<&mut Matcher, String> {
        if let Some(rx) = self.pending.take() {
            let (m, mask) = rx
                .recv()
                .map_err(|_| "the grammar worker exited".to_string())?;
            self.matcher = Some(m);
            self.mask = mask?;
        }
        self.matcher
            .as_mut()
            .ok_or_else(|| "the grammar is in an error state".into())
    }
}

/// Workers for the next masks: a few, so concurrent constrained requests overlap each other too.
fn pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(2, |n| n.get().clamp(2, 4));
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("plow-grammar-{i}"))
            .build()
            .expect("grammar worker pool")
    })
}

impl Clone for Guide {
    fn clone(&self) -> Self {
        let mut st = self.state.lock();
        let matcher = st.settle().ok().map(|m| m.deep_clone());
        Self {
            state: parking_lot::Mutex::new(State {
                matcher,
                mask: st.mask.clone(),
                pending: None,
            }),
            eos: self.eos,
        }
    }
}

impl std::fmt::Debug for Guide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Guide").finish_non_exhaustive()
    }
}

impl Guide {
    fn new(matcher: Matcher, mask: SimpleVob, eos: TokenId) -> Self {
        Self {
            state: parking_lot::Mutex::new(State {
                matcher: Some(matcher),
                mask,
                pending: None,
            }),
            eos,
        }
    }

    /// Forbid in `logits` every token the grammar does not allow next. `stop`: the engine's
    /// end-of-sequence ids, kept when the grammar may end here and forbidden otherwise.
    pub fn mask(&self, logits: &mut [f32], stop: &[u32]) -> Result<(), String> {
        let mut st = self.state.lock();
        st.settle()?;
        let mask = &st.mask;
        // A stop id the grammar does not end on is forbidden even where a token set allows it.
        let ends = mask.is_allowed(self.eos);
        let kept: smallvec::SmallVec<[(usize, f32); 4]> = stop
            .iter()
            .filter_map(|&s| logits.get(s as usize).map(|&l| (s as usize, l)))
            .map(|(i, l)| (i, if ends { l } else { f32::NEG_INFINITY }))
            .collect();
        for (&w, chunk) in mask.as_slice().iter().zip(logits.chunks_mut(32)) {
            match w {
                u32::MAX => {}
                0 => chunk.fill(f32::NEG_INFINITY),
                bits => {
                    // Branch-free so the row vectorizes: a JSON string allows most of every word.
                    for (b, l) in chunk.iter_mut().enumerate() {
                        *l = if (bits >> b) & 1 != 0 {
                            *l
                        } else {
                            f32::NEG_INFINITY
                        };
                    }
                }
            }
        }
        // Ids the tokenizer does not have (a padded embedding), and the grammar's own end id.
        if let Some(rest) = logits.get_mut(self.eos as usize..) {
            rest.fill(f32::NEG_INFINITY);
        }
        for (i, l) in kept {
            logits[i] = l;
        }
        Ok(())
    }

    /// Advance past `token`, the request's next output, and start computing the next mask. A
    /// stop id the grammar may end on is accepted without advancing.
    pub fn advance(&mut self, token: u32, stop: &[u32]) -> Result<(), String> {
        let st = self.state.get_mut();
        st.settle()?;
        if stop.contains(&token) && st.mask.is_allowed(self.eos) {
            return Ok(());
        }
        let mut m = st.matcher.take().expect("settled");
        if let Err(e) = m.consume_token(token) {
            return Err(e.to_string());
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        pool().spawn(move || {
            let mask = m.compute_mask_or_eos().map_err(|e| e.to_string());
            let _ = tx.send((m, mask));
        });
        st.pending = Some(rx);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Bytes as single tokens, some multi-byte words, then `specials` special ids.
    fn pieces(specials: usize) -> Vec<Option<Vec<u8>>> {
        let mut p: Vec<Option<Vec<u8>>> = (0..=255u8).map(|b| Some(vec![b])).collect();
        for w in [
            "{\"", "\":", "\": \"", "\"}", "intent", "cancel", "book", " \"", "\n  ", "true",
        ] {
            p.push(Some(w.as_bytes().to_vec()));
        }
        p.extend((0..specials).map(|_| None));
        p
    }

    /// Generate under `guide` from a model that prefers a pseudo-random token every step, and
    /// always prefers to stop: the output is what the grammar lets through.
    fn generate(env_vocab: usize, guide: &mut Guide, stop: u32, seed: u64) -> (Vec<u8>, bool) {
        let p = pieces(env_vocab - 266);
        let mut x = seed;
        let mut out = Vec::new();
        let mut logits = vec![0f32; env_vocab];
        for _ in 0..400 {
            for l in logits.iter_mut() {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *l = (x >> 40) as f32 / (1u64 << 24) as f32;
            }
            logits[stop as usize] = 10.0;
            guide.mask(&mut logits, &[stop]).unwrap();
            let tok = crate::text::sample::argmax(&logits);
            assert!(
                logits[tok as usize].is_finite(),
                "the mask forbade every token"
            );
            if tok == stop {
                guide.advance(tok, &[stop]).unwrap();
                return (out, true);
            }
            out.extend_from_slice(
                p[tok as usize]
                    .as_deref()
                    .expect("a special token got through"),
            );
            guide.advance(tok, &[stop]).unwrap();
        }
        (out, false)
    }

    #[test]
    fn every_output_matches_the_schema_and_ends_only_when_complete() {
        let vocab = 266 + 2 + 5;
        let mut p = pieces(2);
        p.truncate(266 + 2);
        let env = GrammarEnv::new(p, vocab, Vec::new()).unwrap();
        let stop = 266;
        let schemas = [
            json!({"type": "object", "required": ["intent"], "additionalProperties": false,
                   "properties": {"intent": {"enum": ["book", "cancel", "other"]}}}),
            json!({"type": "object", "required": ["ok", "n"], "additionalProperties": false,
                   "properties": {"ok": {"type": "boolean"},
                                  "n": {"type": "integer", "minimum": 0, "maximum": 99}}}),
            json!({"type": "object"}),
        ];
        for schema in schemas {
            for seed in 0..20 {
                let mut g = env.guide(schema.clone()).unwrap();
                let (out, ended) = generate(vocab, &mut g, stop, seed);
                let text = String::from_utf8(out).unwrap();
                if !ended {
                    // A free-form object can run long; it is never invalid so far.
                    assert_eq!(schema, json!({"type": "object"}), "{text}");
                    continue;
                }
                let v: serde_json::Value = serde_json::from_str(&text)
                    .unwrap_or_else(|e| panic!("{e}: {text:?} for {schema}"));
                crate::serve::tools::schema::validate(&schema, &v)
                    .unwrap_or_else(|e| panic!("{e}: {text:?}"));
            }
        }
    }

    #[test]
    fn stops_are_masked_until_the_value_is_complete_and_padding_always() {
        let vocab = 266 + 1 + 3;
        let mut p = pieces(1);
        p.truncate(267);
        let env = GrammarEnv::new(p, vocab, Vec::new()).unwrap();
        let (stop, pad) = (266u32, 268usize);
        let mut g = env
            .guide(json!({"type": "object", "required": ["intent"],
            "properties": {"intent": {"const": "book"}}, "additionalProperties": false}))
            .unwrap();
        let mut logits = vec![1f32; vocab];
        g.mask(&mut logits, &[stop]).unwrap();
        assert_eq!(logits[stop as usize], f32::NEG_INFINITY);
        assert_eq!(logits[pad], f32::NEG_INFINITY);
        assert_eq!(logits[b'x' as usize], f32::NEG_INFINITY);
        assert!(logits[b'{' as usize].is_finite());
        for b in br#"{"intent":"book"}"# {
            g.advance(*b as u32, &[stop]).unwrap();
        }
        let mut logits = vec![1f32; vocab];
        g.mask(&mut logits, &[stop]).unwrap();
        assert_eq!(logits[stop as usize], 1.0, "complete: the request may end");
        assert_eq!(logits[b'x' as usize], f32::NEG_INFINITY);
        assert!(g.clone().advance(b'x' as u32, &[stop]).is_err());
        g.advance(stop, &[stop]).unwrap();
    }

    #[test]
    fn whitespace_runs_are_bounded() {
        let vocab = 267;
        let env =
            GrammarEnv::new(pieces(1).into_iter().take(267).collect(), vocab, Vec::new()).unwrap();
        let mut g = env.guide(json!({"type": "object"})).unwrap();
        g.advance(b'{' as u32, &[266]).unwrap();
        let mut run = 0;
        loop {
            let mut logits = vec![0f32; vocab];
            g.mask(&mut logits, &[266]).unwrap();
            if !logits[b' ' as usize].is_finite() {
                break;
            }
            g.advance(b' ' as u32, &[266]).unwrap();
            run += 1;
            assert!(run <= 24, "unbounded whitespace");
        }
        assert_eq!(run, 24);
    }

    /// The per-token cost on the decode path: mask a Gemma-sized row for a JSON value in flight.
    #[test]
    fn masking_a_gemma_sized_row_is_cheap() {
        let vocab = 262_144;
        let mut p = pieces(0);
        let mut x = 7u64;
        while p.len() < vocab - 16 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let len = 2 + (x >> 60) as usize;
            p.push(Some(
                (0..len)
                    .map(|i| {
                        b"abcdefghijklmnopqrstuvwxyz _\"{}:,"
                            [(x.rotate_right((i * 5) as u32) % 33) as usize]
                    })
                    .collect(),
            ));
        }
        p.extend((0..16).map(|_| None));
        let t = std::time::Instant::now();
        let env = GrammarEnv::new(p, vocab, Vec::new()).unwrap();
        let build = t.elapsed();
        let mut g = env
            .guide(json!({"type": "object", "required": ["intent"],
                "properties": {"intent": {"type": "string"}}}))
            .unwrap();
        let mut logits = vec![0f32; vocab];
        pool().install(|| ());
        let z = std::time::Duration::ZERO;
        let (mut adv, mut msk, mut wait) = (z, z, z);
        let mut steps = 0u32;
        for b in br#"{"intent": "cancel my order"#.iter() {
            let t = std::time::Instant::now();
            g.advance(*b as u32, &[vocab as u32 - 1]).unwrap();
            adv += t.elapsed();
            // The engine's step (a busy decode thread): the next mask is computed meanwhile.
            let t = std::time::Instant::now();
            while t.elapsed() < std::time::Duration::from_millis(2) {
                std::hint::spin_loop();
            }
            let t = std::time::Instant::now();
            g.state.lock().settle().unwrap();
            wait += t.elapsed();
            let t = std::time::Instant::now();
            g.mask(&mut logits, &[vocab as u32 - 1]).unwrap();
            msk += t.elapsed();
            steps += 1;
        }
        let per: std::time::Duration = (adv + wait + msk) / steps;
        eprintln!(
            "vocabulary build {build:?}; decode-thread cost per token: advance {:?}, wait {:?}, mask {:?}",
            adv / steps,
            wait / steps,
            msk / steps
        );
        // Generous for a debug build on a shared CI box; release is far below.
        assert!(per < std::time::Duration::from_millis(20), "{per:?}");
    }
}
