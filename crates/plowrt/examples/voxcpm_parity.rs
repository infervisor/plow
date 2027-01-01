//! Numerical parity of a VoxCPM2 packet's fast paths against its plain ones:
//! `voxcpm_parity ASSETS_DIR VOICE.wav OTHER.wav` (48 kHz mono 16-bit clips of two speakers). Every
//! comparison is the cosine of the language models' output hidden states without their 32 largest
//! values (which swamp every other difference), and of the KV rows they wrote: all a stream carries
//! to its next step.
//!
//! * voice cache: a prompt whose reference prefix was copied from another request's slot, its text
//!   prefilled packed at that offset, against the whole prompt prefilled at once;
//! * token batching: every `step_tail_ride.b{B}.r{R}` against `step_tail.b{B}` for the live streams
//!   and against a packed prefill of its own for the joining text.
//!
//! The same prompt on two prefill rungs, and the same live streams on two step rungs, give the noise
//! floors (other kernels, same arithmetic: what a stream sees whenever the batch changes), and
//! another voice's prefix shows what a wrong cache entry looks like. Exits 1 when a path strays
//! further from its reference than `--slack` (default 1.25) times the noise floor does.

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("voxcpm_parity requires --features cuda");
}

#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    imp::run()
}

#[cfg(feature = "cuda")]
mod imp {
    use plowrt::exec::gpu::packet_exec::CudaPacketRuntime;
    use plowrt::exec::packet_runtime::{
        BoundPacketPipeline as Pipeline, PacketAsset, PacketRuntime, PacketTensor,
    };

    type Res<T> = Result<T, Box<dyn std::error::Error>>;

    /// xorshift64*: fixed inputs without a dependency.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
        /// Standard normal values as BF16 bytes.
        fn bf16(&mut self, n: usize) -> Vec<u8> {
            (0..n)
                .flat_map(|_| {
                    let (u, v) = (self.unit().max(1e-7), self.unit());
                    let x = (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos();
                    ((x.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect()
        }
    }

    /// Tokenized sentences, each closed by the audio-start token.
    fn text(i: usize) -> Vec<u32> {
        const LINES: [&[u32]; 5] = [
            &[
                1507, 6682, 10296, 1510, 11341, 59342, 1733, 4128, 18023, 1348, 3155, 4760, 3829,
                72,
            ],
            &[
                1417, 1571, 2111, 1449, 17462, 1615, 8788, 1377, 2042, 1348, 6068, 59342, 4128,
                5671, 1432, 1358, 2473, 72,
            ],
            &[
                6140, 5673, 1649, 29317, 1384, 2147, 18023, 3019, 1939, 2834, 3424, 72,
            ],
            &[1826, 1523, 1348, 11773, 59342, 10235, 2676, 1377, 5091, 72],
            &[
                59320, 1313, 1253, 1249, 63685, 63157, 59320, 63831, 1313, 1254, 1225, 59320,
                63565, 62990, 59342, 59320, 63669, 1313, 1254, 1228, 59320, 63622, 1313, 1254,
                1225, 63978, 59320, 1313, 1253, 1223, 63965, 63157, 62702, 15120, 8224, 59320,
                63565, 1313, 1254, 1218, 1313, 1253,
            ],
        ];
        let mut t = LINES[i % LINES.len()].to_vec();
        t.push(101);
        t
    }

    /// The reference encoder's BF16 latent patches of a 48 kHz clip (decimated to its 16 kHz).
    fn encode(dir: &str, wav: &str, patches: usize) -> Res<Vec<u8>> {
        let bytes = std::fs::read(wav)?;
        let data = bytes
            .windows(4)
            .position(|w| w == b"data")
            .ok_or("not a wav")?
            + 8;
        let pcm: Vec<f32> = bytes[data..]
            .chunks_exact(6)
            .map(|c| {
                let s = |i: usize| f32::from(i16::from_le_bytes([c[i], c[i + 1]]));
                (s(0) + s(2) + s(4)) / (3.0 * 32768.0)
            })
            .collect();
        let path = std::path::Path::new(dir).join("codec/audiovae.pkt");
        let mut rt = CudaPacketRuntime::load(&path, 0)?;
        let pipe = PacketAsset::load(&path)?.bind("voxcpm.audiovae.v1", &rt)?;
        let slots = pipe.parameter("stream.slots").unwrap_or(2) as u32;
        rt.configure_slot_caches(slots, slots - 1)?;
        rt.ensure_slot_mapped(0, slots)?;
        for k in 0..pipe.parameter("enc.scales")? {
            let rows = 4 * pipe.parameter(&format!("enc.n.{k}.rows_per_frame"))? as u32;
            rt.write_tensor_at(pipe.tensor(&format!("enc.n.{k}"))?, 0, &u32s(&[rows]))?;
        }
        let samples = 4 * pipe.parameter("enc.frame_samples")? as usize;
        let latent = pipe.tensor("enc.latent")?;
        let mut out = Vec::new();
        for (p, chunk) in pcm.chunks_exact(samples).take(patches).enumerate() {
            rt.write_tensor_at(pipe.tensor("enc.pcm")?, 0, &f32s(chunk))?;
            rt.write_tensor_at(pipe.tensor("enc.slot")?, 0, &u32s(&[0]))?;
            rt.write_tensor_at(pipe.tensor("enc.pos")?, 0, &u32s(&[p as u32]))?;
            rt.run(pipe.program("enc.f4")?)?;
            let mut f = vec![0; latent.bytes];
            rt.read_tensor_at(latent, 0, &mut f)?;
            // BF16, rounded to nearest as the server does.
            out.extend(f.chunks_exact(4).flat_map(|c| {
                let bits = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                (((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16).to_le_bytes()
            }));
        }
        Ok(out)
    }

    fn u32s(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// The cosine of two BF16 rows without the `drop` largest values of `a`.
    fn cosine(a: &[u8], b: &[u8], drop: usize) -> f64 {
        let f = |c: &[u8]| {
            f64::from(f32::from_bits(
                u32::from(u16::from_le_bytes([c[0], c[1]])) << 16,
            ))
        };
        let mut v: Vec<(f64, f64)> = a
            .chunks_exact(2)
            .map(f)
            .zip(b.chunks_exact(2).map(f))
            .collect();
        if drop > 0 {
            v.sort_by(|x, y| y.0.abs().total_cmp(&x.0.abs()));
            v.drain(..drop.min(v.len() / 2));
        }
        let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
        for (x, y) in v {
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
        ab / (aa * bb).sqrt()
    }

    struct Bench {
        rt: CudaPacketRuntime,
        pipe: Pipeline,
        hidden: usize,
        max_ctx: usize,
        slots: usize,
    }

    /// A request's text in a slot, from a position on.
    struct Text {
        slot: u32,
        at: u32,
        tokens: Vec<u32>,
    }

    type Hidden = (Vec<u8>, Vec<u8>);

    impl Bench {
        fn put(&mut self, name: &str, bytes: &[u8]) -> Res<()> {
            let t = self.pipe.tensor(name)?;
            Ok(self.rt.write_tensor_at(t, 0, bytes)?)
        }
        fn get(&self, name: &str, row: usize) -> Res<Vec<u8>> {
            let bytes = self.hidden * 2;
            let mut out = vec![0; bytes];
            self.rt
                .read_tensor_at(self.pipe.tensor(name)?, row * bytes, &mut out)?;
            Ok(out)
        }
        fn run(&mut self, role: &str) -> Res<()> {
            Ok(self.rt.run(self.pipe.program(role)?)?)
        }
        fn kv(&self) -> Vec<PacketTensor> {
            ["kv.base", "kv.res"]
                .iter()
                .flat_map(|stem| (0..).map_while(move |l| self.rt.tensor(&format!("{stem}.{l}"))))
                .collect()
        }
        /// K and V rows `[from, from + n)` of `slot`, every layer.
        fn kv_rows(&self, slot: u32, from: usize, n: usize) -> Res<Vec<u8>> {
            let mut out = Vec::new();
            for t in self.kv() {
                let half = t.bytes / self.slots / 2;
                let row = half / self.max_ctx;
                for k in 0..2 {
                    let mut rows = vec![0; n * row];
                    let at = slot as usize * 2 * half + k * half + from * row;
                    self.rt.read_tensor_at(t, at, &mut rows)?;
                    out.extend(rows);
                }
            }
            Ok(out)
        }
        fn copy_prefix(&mut self, from: u32, to: u32, rows: usize) -> Res<()> {
            for t in self.kv() {
                let half = t.bytes / self.slots / 2;
                for k in 0..2 {
                    let at = |slot: u32| slot as usize * 2 * half + k * half;
                    self.rt
                        .copy_tensor(t, at(from), t, at(to), rows * (half / self.max_ctx))?;
                }
            }
            Ok(())
        }

        /// A cloning prompt (`voice` = BF16 reference patches) on the whole-prompt prefill.
        fn whole(
            &mut self,
            rung: usize,
            slot: u32,
            voice: &[u8],
            patch: usize,
            text: &[u32],
        ) -> Res<Hidden> {
            let n = voice.len() / patch;
            let mut ids = vec![0u32; rung];
            let (mut tmask, mut amask) = (vec![0f32; rung], vec![0f32; rung]);
            let mut feat = vec![0u8; rung * patch];
            ids[0] = 103;
            ids[n + 1] = 104;
            ids[n + 2..n + 2 + text.len()].copy_from_slice(text);
            for r in 0..n + 2 + text.len() {
                let audio = (1..=n).contains(&r);
                tmask[r] = f32::from(!audio);
                amask[r] = f32::from(audio);
            }
            feat[patch..(n + 1) * patch].copy_from_slice(voice);
            self.put("pf.ids", &u32s(&ids))?;
            self.put("pf.tmask", &f32s(&tmask))?;
            self.put("pf.amask", &f32s(&amask))?;
            self.put("pf.feat", &feat)?;
            self.put("pf.slot", &u32s(&[slot]))?;
            self.put("pf.seq_len", &u32s(&[(n + 2 + text.len()) as u32]))?;
            self.run(&format!("prefill.t{rung}"))?;
            Ok((self.get("pf.out_lm", 0)?, self.get("pf.out_res", 0)?))
        }

        /// Row inputs of a packed pass: `live` rows `(slot, pos)` first, then every text.
        fn rows(&mut self, cap: usize, live: &[(u32, u32)], texts: &[Text]) -> Res<()> {
            let (mut ids, mut slot, mut pos) = (vec![0u32; cap], vec![0u32; cap], vec![0u32; cap]);
            let (mut tmask, mut amask) = (vec![0f32; cap], vec![0f32; cap]);
            for (r, &(s, p)) in live.iter().enumerate() {
                (slot[r], pos[r], amask[r]) = (s, p, 1.0);
            }
            let (mut at, mut last) = (live.len(), Vec::new());
            for t in texts {
                for (i, &id) in t.tokens.iter().enumerate() {
                    (ids[at], slot[at], pos[at], tmask[at]) = (id, t.slot, t.at + i as u32, 1.0);
                    at += 1;
                }
                last.push(at as u32 - 1);
            }
            self.put("pf.ids", &u32s(&ids))?;
            self.put("pf.tmask", &f32s(&tmask))?;
            self.put("pf.amask", &f32s(&amask))?;
            self.put("pf.tok_slot", &u32s(&slot))?;
            self.put("pf.tok_pos", &u32s(&pos))?;
            self.put("pf.seq_len", &u32s(&[at as u32]))?;
            self.put("pf.req_last", &u32s(&last))?;
            self.put("pf.n_reqs", &u32s(&[texts.len() as u32]))
        }
        fn joined(&self, n: usize) -> Res<Vec<Hidden>> {
            (0..n)
                .map(|r| {
                    Ok((
                        self.get("pf.packed_out_lm", r)?,
                        self.get("pf.packed_out_res", r)?,
                    ))
                })
                .collect()
        }
        fn packed(&mut self, rung: usize, texts: &[Text]) -> Res<Vec<Hidden>> {
            self.rows(rung, &[], texts)?;
            self.run(&format!("prefill_text.packed.t{rung}"))?;
            self.joined(texts.len())
        }
        fn live(&self, n: usize) -> Res<Vec<Hidden>> {
            (0..n)
                .map(|r| Ok((self.get("step.out_lm", r)?, self.get("step.out_res", r)?)))
                .collect()
        }
    }

    fn worst(a: &[Hidden], b: &[Hidden]) -> f64 {
        a.iter()
            .zip(b)
            .flat_map(|(a, b)| [cosine(&a.0, &b.0, 32), cosine(&a.1, &b.1, 32)])
            .fold(1.0, f64::min)
    }

    pub fn run() -> Res<()> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let slack: f64 = args
            .iter()
            .find_map(|a| a.strip_prefix("--slack="))
            .map_or(Ok(1.25), str::parse)?;
        let files: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
        let [dir, voice, other] = files[..] else {
            return Err("usage: voxcpm_parity ASSETS_DIR VOICE.wav OTHER.wav [--slack=X]".into());
        };
        let (voice, other) = (encode(dir, voice, 60)?, encode(dir, other, 60)?);
        let path = std::path::Path::new(dir).join("voxcpm2.pkt");
        let mut rt = CudaPacketRuntime::load(&path, 0)?;
        let pipe = PacketAsset::load(&path)?.bind_driver("tts.voxcpm.v1", &rt)?;
        let slots = pipe.parameter("voxcpm.max_slots")? as usize;
        let scratch = slots as u32 - 1;
        rt.configure_slot_caches(slots as u32, scratch)?;
        rt.ensure_slot_mapped(79, slots as u32)?;
        let hidden = pipe.tensor("pf.out_lm")?.bytes / 2;
        let max_ctx = pipe.parameter("voxcpm.max_ctx")? as usize;
        let patch = pipe.tensor("pf.feat")?.bytes / (pipe.tensor("pf.ids")?.bytes / 4);
        let mut b = Bench {
            rt,
            pipe,
            hidden,
            max_ctx,
            slots,
        };
        let mut rng = Rng(0x5EED);
        let mut bad = 0;
        let mut check = |name: String, cos: f64, floor: f64| {
            let ok = 1.0 - cos <= slack * (1.0 - floor);
            bad += usize::from(!ok);
            println!("{} {cos:.6} {name}", if ok { "ok  " } else { "FAIL" });
        };

        // Voice cache.
        let (first, text_b) = (text(0), text(4));
        let prefix = 60 + 2;
        let want = b.whole(128, 1, &voice, patch, &text_b)?;
        let rows = b.kv_rows(1, prefix, text_b.len())?;
        let again = b.whole(256, 2, &voice, patch, &text_b)?;
        let floor = worst(&[want.clone()], &[again]);
        let kv_floor = cosine(&rows, &b.kv_rows(2, prefix, text_b.len())?, 0);
        println!("noise floor (prefill.t128 / t256): hidden {floor:.6} text KV {kv_floor:.6}");
        b.whole(128, 3, &voice, patch, &first)?;
        b.copy_prefix(3, 4, prefix)?;
        let one = |slot| {
            [Text {
                slot,
                at: prefix as u32,
                tokens: text_b.clone(),
            }]
        };
        for rung in [64, 128, 192, 256, 384] {
            let got = b.packed(rung, &one(4))?;
            check(
                format!("voice cache, hidden states, packed t{rung}"),
                worst(&[want.clone()], &got),
                floor,
            );
            let kv = b.kv_rows(4, prefix, text_b.len())?;
            check(
                format!("voice cache, text KV, packed t{rung}"),
                cosine(&rows, &kv, 0),
                kv_floor,
            );
        }
        b.whole(128, 5, &other, patch, &first)?;
        b.copy_prefix(5, 6, prefix)?;
        let wrong = b.packed(128, &one(6))?;
        let kv = b.kv_rows(6, prefix, text_b.len())?;
        println!(
            "another voice's prefix: hidden {:.6} text KV {:.6} (must be far below)",
            worst(&[want], &wrong),
            cosine(&rows, &kv, 0)
        );

        // Token batching: streams 0..64 live after their own prefills, three requests join.
        let starts: Vec<Text> = (0..64)
            .map(|s| Text {
                slot: s,
                at: 0,
                tokens: text(s as usize % 4),
            })
            .collect();
        let mut state = Vec::new();
        for wave in starts.chunks(16) {
            let wave: Vec<Text> = wave
                .iter()
                .map(|t| Text {
                    slot: t.slot,
                    at: 0,
                    tokens: t.tokens.clone(),
                })
                .collect();
            state.extend(b.packed(256, &wave)?);
        }
        let z = rng.bf16(64 * patch / 2);
        let joiners = |base: u32, texts: &[Vec<u32>]| -> Vec<Text> {
            let texts = texts.iter().enumerate();
            texts
                .map(|(i, t)| Text {
                    slot: base + i as u32,
                    at: 0,
                    tokens: t.clone(),
                })
                .collect()
        };
        let texts = [text(3), text(1), text(0)];
        let alone = b.packed(64, &joiners(66, &texts))?;
        let again = b.packed(128, &joiners(70, &texts))?;
        let floor = worst(&alone, &again);
        println!("noise floor (packed t64 / t128): hidden {floor:.6}");
        let mut steps: Vec<usize> = b
            .pipe
            .programs()
            .filter_map(|(n, _)| n.strip_prefix("step_tail.b")?.parse().ok())
            .collect();
        steps.sort_unstable();
        let mut rides: Vec<(usize, usize)> = b
            .pipe
            .programs()
            .filter_map(|(n, _)| n.strip_prefix("step_tail_ride.b")?.split_once(".r"))
            .filter_map(|(b, r)| Some((b.parse().ok()?, r.parse().ok()?)))
            .collect();
        rides.sort_unstable();
        // What a live stream moves by when its step rung changes, worst over the ladder.
        let mut live_floor = 1.0f64;
        let mut results = Vec::new();
        for (batch, rows) in rides {
            let live: Vec<(u32, u32)> = starts[..batch]
                .iter()
                .map(|t| (t.slot, t.tokens.len() as u32))
                .collect();
            let row = |f: fn(&Hidden) -> &Vec<u8>| {
                state[..batch]
                    .iter()
                    .flat_map(|h| f(h).clone())
                    .collect::<Vec<u8>>()
            };
            b.put("step.lm_in", &row(|h| &h.0))?;
            b.put("step.res_in", &row(|h| &h.1))?;
            b.put("step.cond_in", &vec![0; batch * patch])?;
            b.put("step.z_in", &z[..batch * patch])?;
            b.put(
                "step.slots",
                &u32s(&live.iter().map(|l| l.0).collect::<Vec<_>>()),
            )?;
            b.put(
                "step.pos",
                &u32s(&live.iter().map(|l| l.1).collect::<Vec<_>>()),
            )?;
            b.put("step.cfg", &f32s(&vec![2.0; batch]))?;
            b.run(&format!("step_audio.b{batch}"))?;
            b.run(&format!("step_tail.b{batch}"))?;
            let want = b.live(batch)?;
            // The same streams on the next step rung (the widest: on the one below).
            let near = steps
                .iter()
                .copied()
                .find(|&s| s > batch)
                .unwrap_or(steps[steps.len() - 2]);
            let wide = &starts[..near.max(batch)];
            b.put(
                "step.slots",
                &u32s(&wide.iter().map(|t| t.slot).collect::<Vec<_>>()),
            )?;
            b.put(
                "step.pos",
                &u32s(
                    &wide
                        .iter()
                        .map(|t| t.tokens.len() as u32)
                        .collect::<Vec<_>>(),
                ),
            )?;
            b.run(&format!("step_tail.b{near}"))?;
            live_floor = live_floor.min(worst(&want, &b.live(near.min(batch))?));
            b.run(&format!("step_tail.b{batch}"))?;
            let last = live[batch - 1];
            let want_kv = b.kv_rows(last.0, last.1 as usize, 1)?;
            b.rows(rows, &live, &joiners(74, &texts))?;
            b.run(&format!("step_tail_ride.b{batch}.r{rows}"))?;
            let (got, join) = (b.live(batch)?, b.joined(texts.len())?);
            let got_kv = b.kv_rows(last.0, last.1 as usize, 1)?;
            let cos = [
                worst(&want, &got),
                cosine(&want_kv, &got_kv, 0),
                worst(&alone, &join),
            ];
            results.push((batch, rows, cos));
        }
        println!("noise floor (a live stream's step rung changes): hidden {live_floor:.6}");
        for (batch, rows, [live, kv, joining]) in results {
            check(
                format!("b{batch} r{rows}: live streams (KV {kv:.6})"),
                live,
                live_floor,
            );
            check(format!("b{batch} r{rows}: joining text"), joining, floor);
        }
        println!("{bad} beyond {slack} x the noise floor");
        std::process::exit(i32::from(bad > 0));
    }
}
