//! Host preprocessing of chat media: data-URL decoding, images to patches (aspect-preserving
//! resize to a patch budget), audio to log-mel frames. Each algorithm is parameterized by the
//! packet's multimodal contract (`plow_asset::multimodal`), never by a model name.

use base64::Engine as _;

/// A request-facing failure: becomes a 400 with this message.
pub type MediaResult<T> = std::result::Result<T, String>;

/// `data:<mime>;base64,<payload>` -> (mime, bytes).
pub fn data_url(url: &str) -> MediaResult<(String, Vec<u8>)> {
    let rest = url
        .strip_prefix("data:")
        .ok_or("only data: URLs are accepted for media")?;
    let (meta, payload) = rest.split_once(',').ok_or("malformed data URL")?;
    let mime = meta.split(';').next().unwrap_or("").to_ascii_lowercase();
    if !meta.split(';').any(|p| p.eq_ignore_ascii_case("base64")) {
        return Err("data URLs must be base64-encoded".into());
    }
    Ok((mime, base64_decode(payload)?))
}

pub fn base64_decode(payload: &str) -> MediaResult<Vec<u8>> {
    let decoder = if payload.len() % 4 == 0 {
        base64_simd::STANDARD
    } else {
        base64_simd::STANDARD_NO_PAD
    };
    if let Ok(bytes) = decoder.decode_to_vec(payload.as_bytes()) {
        return Ok(bytes);
    }
    let compact;
    let data = if payload.bytes().any(|b| b.is_ascii_whitespace()) {
        compact = payload
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .collect::<Vec<_>>();
        compact.as_slice()
    } else {
        payload.as_bytes()
    };
    let engine = if data.len() % 4 == 0 {
        &base64::engine::general_purpose::STANDARD
    } else {
        &base64::engine::general_purpose::STANDARD_NO_PAD
    };
    engine
        .decode(data)
        .map_err(|e| format!("invalid base64 media: {e}"))
}

/// An 8-bit RGB image, row-major `[height][width][3]`.
#[derive(Clone)]
pub struct Rgb {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl Rgb {
    pub(super) fn validate(&self) -> MediaResult<()> {
        let len = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|n| n.checked_mul(3));
        if self.data.is_empty() || len != Some(self.data.len()) {
            return Err("invalid source RGB buffer".into());
        }
        Ok(())
    }
}

/// Decode PNG / JPEG / WebP / GIF bytes to RGB (alpha dropped, as `convert("RGB")`).
pub fn decode_image(bytes: &[u8], max_pixels: u64) -> MediaResult<Rgb> {
    let rgb = decode_pixels(bytes, max_pixels)?.into_rgb8();
    Ok(Rgb {
        width: rgb.width(),
        height: rgb.height(),
        data: rgb.into_raw(),
    })
}

pub(in crate::serve) fn decode_pixels(
    bytes: &[u8],
    max_pixels: u64,
) -> MediaResult<image::DynamicImage> {
    use image::ImageDecoder;
    let mut decoder = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("unreadable image: {e}"))?
        .into_decoder()
        .map_err(|e| format!("unreadable image: {e}"))?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || u64::from(w) * u64::from(h) > max_pixels {
        return Err(format!(
            "image is {w}x{h}; at most {max_pixels} pixels are accepted"
        ));
    }
    let mut limits = image::Limits::default();
    limits
        .reserve(decoder.total_bytes())
        .map_err(|e| format!("unreadable image: {e}"))?;
    decoder
        .set_limits(limits)
        .map_err(|e| format!("unreadable image: {e}"))?;
    image::DynamicImage::from_decoder(decoder).map_err(|e| format!("unreadable image: {e}"))
}

/// Parameters of the `aspect_patches` processor (contract `image` modality).
#[derive(Clone, Debug)]
pub struct PatchParams {
    pub patch: u32,
    pub pool: u32,
    pub max_soft_tokens: u32,
    pub rescale: f32,
    pub normalize: bool,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// One image as encoder input: `[patches][patch*patch*3]` values in `(py, px, channel)` order,
/// row-major over the patch grid, and each patch's `(x, y)` grid position.
pub struct Patches {
    pub values: Vec<f32>,
    pub positions: Vec<[u32; 2]>,
    pub grid: (u32, u32),
    pub soft_tokens: u32,
}

/// The largest `pool*patch`-multiple size with at most `max_soft_tokens * pool^2` patches that
/// keeps the aspect ratio (Gemma-4's `get_aspect_ratio_preserving_size`, verbatim arithmetic,
/// except that its one-pool fallback for extreme aspect ratios is refused).
pub fn aspect_size(height: u32, width: u32, p: &PatchParams) -> MediaResult<(u32, u32)> {
    let max_patches = f64::from(p.max_soft_tokens * p.pool * p.pool);
    let target_px = max_patches * f64::from(p.patch * p.patch);
    let factor = (target_px / (f64::from(height) * f64::from(width))).sqrt();
    let side = f64::from(p.pool * p.patch);
    let th = ((factor * f64::from(height)) / side).floor() * side;
    let tw = ((factor * f64::from(width)) / side).floor() * side;
    // An axis floors to zero exactly when the aspect ratio exceeds 1:max_soft_tokens. The
    // processor then pads it to one pool, breaking the aspect ratio; for a tall image that makes
    // the separable resize's intermediate (`h * tw`) scale with the input height instead of
    // staying at `sqrt(input px * target px)`, so a 1x40M PNG would cost gigabytes. Refuse.
    if th == 0.0 || tw == 0.0 {
        return Err(format!(
            "image of {height}x{width} is too elongated; aspect ratios up to 1:{} are accepted",
            p.max_soft_tokens
        ));
    }
    if th * tw > target_px {
        return Err(format!(
            "image of {height}x{width} does not fit the patch budget"
        ));
    }
    Ok((th as u32, tw as u32))
}

pub fn image_patches(img: &Rgb, p: &PatchParams) -> MediaResult<Patches> {
    let (th, tw) = aspect_size(img.height, img.width, p)?;
    let resized = if (th, tw) == (img.height, img.width) {
        img.data.clone()
    } else {
        resize_bicubic(&img.data, img.width, img.height, tw, th)
    };
    let (ph, pw) = (th / p.patch, tw / p.patch);
    let ps = p.patch as usize;
    let n = (ph * pw) as usize;
    let per = ps * ps * 3;
    let mut values = vec![0f32; n * per];
    let mut positions = Vec::with_capacity(n);
    for r in 0..ph as usize {
        for c in 0..pw as usize {
            let k = r * pw as usize + c;
            positions.push([c as u32, r as u32]);
            let out = &mut values[k * per..(k + 1) * per];
            for py in 0..ps {
                for px in 0..ps {
                    let src = ((r * ps + py) * tw as usize + c * ps + px) * 3;
                    for ch in 0..3 {
                        let mut v = f32::from(resized[src + ch]) * p.rescale;
                        if p.normalize {
                            v = (v - p.mean[ch]) / p.std[ch];
                        }
                        out[(py * ps + px) * 3 + ch] = v;
                    }
                }
            }
        }
    }
    Ok(Patches {
        values,
        positions,
        grid: (ph, pw),
        soft_tokens: ph * pw / (p.pool * p.pool),
    })
}

#[derive(serde::Deserialize)]
pub struct MergedPatchProcessor {
    pub patch_size: u32,
    pub temporal_patch_size: u32,
    pub merge_size: u32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub rescale_factor: f32,
    #[serde(default)]
    pub torchvision_resize: bool,
}

impl MergedPatchProcessor {
    /// Still images repeat the same pixels over the patch projection's temporal axis.
    pub fn project_input(&self, rgb: &Rgb, width: u32, height: u32) -> MediaResult<Vec<f32>> {
        rgb.validate()?;
        let unit = self
            .patch_size
            .checked_mul(self.merge_size)
            .filter(|&n| n > 0)
            .ok_or("invalid merged patch shape")?;
        if width == 0
            || height == 0
            || !width.is_multiple_of(unit)
            || !height.is_multiple_of(unit)
            || self.temporal_patch_size == 0
            || !self.rescale_factor.is_finite()
            || self.image_mean.iter().any(|x| !x.is_finite())
            || self.image_std.iter().any(|x| !x.is_finite() || *x <= 0.0)
        {
            return Err("invalid reference image processor geometry or normalization".into());
        }
        let count = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .and_then(|n| n.checked_mul(self.temporal_patch_size as usize))
            .ok_or("reference image tensor overflow")?;
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(count)
            .map_err(|_| "reference image tensor exceeds available storage")?;
        let resized = bicubic(
            &rgb.data,
            rgb.width,
            rgb.height,
            width,
            height,
            self.torchvision_resize,
        );
        let normalized: [[f32; 256]; 3] = std::array::from_fn(|ch| {
            std::array::from_fn(|value| {
                super::encoder::round_bf16(
                    (value as f32 * self.rescale_factor - self.image_mean[ch]) / self.image_std[ch],
                )
            })
        });
        for row in (0..height).step_by(unit as usize) {
            for col in (0..width).step_by(unit as usize) {
                for dy in 0..self.merge_size {
                    for dx in 0..self.merge_size {
                        for (ch, values) in normalized.iter().enumerate() {
                            let begin = pixels.len();
                            for py in 0..self.patch_size {
                                for px in 0..self.patch_size {
                                    let y = row + dy * self.patch_size + py;
                                    let x = col + dx * self.patch_size + px;
                                    let value = resized
                                        [(y as usize * width as usize + x as usize) * 3 + ch];
                                    pixels.push(values[usize::from(value)]);
                                }
                            }
                            let end = pixels.len();
                            for _ in 1..self.temporal_patch_size {
                                pixels.extend_from_within(begin..end);
                            }
                        }
                    }
                }
            }
        }
        Ok(pixels)
    }
}

fn vae_pixels<const C: usize>(out: &[f32], w: u32, h: u32) -> MediaResult<Vec<u8>> {
    let n = w as usize * h as usize;
    if n.checked_mul(C) != Some(out.len()) || out.iter().any(|v| !v.is_finite()) {
        return Err(format!("VAE returned invalid {C}-channel image data"));
    }
    let planes: [&[f32]; C] = std::array::from_fn(|c| &out[c * n..(c + 1) * n]);
    let mut pixels = vec![0; out.len()];
    for (i, pixel) in pixels.as_chunks_mut::<C>().0.iter_mut().enumerate() {
        *pixel = std::array::from_fn(|c| {
            let value = (planes[c][i] * 0.5 + 0.5).clamp(0., 1.) * 255.;
            // At 2^23 the f32 spacing is one. The low byte is the ties-even integer.
            (value + 8_388_608.).to_bits() as u8
        });
    }
    Ok(pixels)
}

pub fn vae_rgb_output(out: &[f32], w: u32, h: u32) -> MediaResult<image::RgbImage> {
    image::RgbImage::from_raw(w, h, vae_pixels::<3>(out, w, h)?)
        .ok_or_else(|| "invalid RGB image geometry".into())
}

pub fn vae_rgba_output(out: &[f32], w: u32, h: u32) -> MediaResult<image::RgbaImage> {
    image::RgbaImage::from_raw(w, h, vae_pixels::<4>(out, w, h)?)
        .ok_or_else(|| "invalid RGBA image geometry".into())
}

#[derive(Default, Clone, Copy, PartialEq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReferenceResample {
    #[default]
    Bicubic,
    Lanczos,
}

impl ReferenceResample {
    pub(super) fn resize(self, rgb: &Rgb, width: u32, height: u32) -> Vec<u8> {
        let filter = match self {
            Self::Bicubic => resize_bicubic,
            Self::Lanczos => resize_lanczos,
        };
        filter(&rgb.data, rgb.width, rgb.height, width, height)
    }
}

pub fn vae_rgb_input(rgb: &Rgb, width: u32, height: u32) -> MediaResult<Vec<f32>> {
    vae_rgb_input_filtered(rgb, width, height, ReferenceResample::Bicubic)
}

pub(super) fn vae_rgb_input_filtered(
    rgb: &Rgb,
    width: u32,
    height: u32,
    resample: ReferenceResample,
) -> MediaResult<Vec<f32>> {
    rgb.validate()?;
    let count = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .filter(|&n| n > 0)
        .ok_or("invalid VAE image geometry")?;
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| "VAE image exceeds available storage")?;
    let resized;
    let data = if (width, height) == (rgb.width, rgb.height) {
        &rgb.data
    } else {
        resized = resample.resize(rgb, width, height);
        &resized
    };
    let normalized: [f32; 256] =
        std::array::from_fn(|value| super::encoder::round_bf16(value as f32 / 127.5 - 1.0));
    for channel in 0..3 {
        out.extend(
            data.chunks_exact(3)
                .map(|px| normalized[usize::from(px[channel])]),
        );
    }
    Ok(out)
}

/// Pillow's `Image.resize(BICUBIC)` on 8-bit RGB: separable, support scaled by the downscale
/// factor (antialias), 22-bit fixed-point coefficients, horizontal pass first.
pub fn resize_bicubic(src: &[u8], w: u32, h: u32, tw: u32, th: u32) -> Vec<u8> {
    bicubic(src, w, h, tw, th, false)
}

fn bicubic(src: &[u8], w: u32, h: u32, tw: u32, th: u32, torchvision: bool) -> Vec<u8> {
    fn cubic(x: f64) -> f64 {
        let a = -0.5;
        let x = x.abs();
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    }
    resize_filtered(src, w, h, tw, th, 2., cubic, torchvision)
}

pub(super) fn resize_lanczos(src: &[u8], w: u32, h: u32, tw: u32, th: u32) -> Vec<u8> {
    fn lanczos(x: f64) -> f64 {
        if x == 0. {
            return 1.;
        }
        if !(-3.0..3.0).contains(&x) {
            return 0.;
        }
        let a = x * std::f64::consts::PI;
        let b = a / 3.;
        (a.sin() / a) * (b.sin() / b)
    }
    resize_filtered(src, w, h, tw, th, 3., lanczos, false)
}

fn resize_filtered(
    src: &[u8],
    w: u32,
    h: u32,
    tw: u32,
    th: u32,
    radius: f64,
    filter: fn(f64) -> f64,
    torchvision: bool,
) -> Vec<u8> {
    if w == tw && h == th {
        return src.to_vec();
    }
    // (first input index, coefficients) per output index.
    let coeffs = |in_size: u32, out_size: u32| {
        let scale = f64::from(in_size) / f64::from(out_size);
        let filterscale = scale.max(1.0);
        let support = radius * filterscale;
        let weights: Vec<_> = (0..out_size)
            .map(|xx| {
                let center = (f64::from(xx) + 0.5) * scale;
                let ss = 1.0 / filterscale;
                let xmin = ((center - support + 0.5) as i64).max(0) as usize;
                let xmax = ((center + support + 0.5) as i64).min(i64::from(in_size)) as usize;
                let mut k: Vec<f64> = (xmin..xmax)
                    .map(|x| filter((x as f64 - center + 0.5) * ss))
                    .collect();
                let ww: f64 = k.iter().sum();
                if ww != 0.0 {
                    k.iter_mut().for_each(|v| *v /= ww);
                }
                (xmin, k)
            })
            .collect();
        let bits = if torchvision {
            let max = weights
                .iter()
                .flat_map(|(_, k)| k)
                .copied()
                .fold(0., f64::max);
            // Torchvision stores signed 16-bit coefficients at a common scale for each axis.
            (0..22)
                .find(|b| (max * f64::from(1u32 << (b + 1)) + 0.5) >= 32768.)
                .unwrap_or(22)
        } else {
            22
        };
        let scale = f64::from(1u32 << bits);
        let fixed = weights
            .into_iter()
            .map(|(offset, k)| {
                (
                    offset,
                    k.into_iter()
                        .map(|v| (v * scale).round() as i32)
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();
        (bits, fixed)
    };
    let clip8 = |v: i64, bits: u32| ((v + (1i64 << (bits - 1))) >> bits).clamp(0, 255) as u8;
    let (w, h, tw, th) = (w as usize, h as usize, tw as usize, th as usize);
    if tw == 0 || th == 0 {
        return Vec::new();
    }
    if w == 0 || h == 0 {
        return vec![0; th * tw * 3];
    }
    let horizontal;
    let mid = if tw != w {
        let (bits, columns) = coeffs(w as u32, tw as u32);
        let mut result = vec![0u8; h * tw * 3];
        for (input, output) in src.chunks_exact(w * 3).zip(result.chunks_exact_mut(tw * 3)) {
            for (pixel, (start, weights)) in output.chunks_exact_mut(3).zip(&columns) {
                let mut sum = [0i64; 3];
                let taps = &input[start * 3..(start + weights.len()) * 3];
                for (rgb, &weight) in taps.chunks_exact(3).zip(weights) {
                    for ch in 0..3 {
                        sum[ch] += i64::from(rgb[ch]) * i64::from(weight);
                    }
                }
                for ch in 0..3 {
                    pixel[ch] = clip8(sum[ch], bits);
                }
            }
        }
        if th == h {
            return result;
        }
        horizontal = result;
        &horizontal[..]
    } else {
        src
    };
    let (bits, rows) = coeffs(h as u32, th as u32);
    let stride = tw * 3;
    let mut out = vec![0u8; th * stride];
    const TILE_BYTES: usize = 512;
    for (row, (start, weights)) in out.chunks_exact_mut(stride).zip(&rows) {
        let taps = &mid[start * stride..(start + weights.len()) * stride];
        for (index, chunk) in row.chunks_mut(TILE_BYTES).enumerate() {
            let mut sums = [0i64; TILE_BYTES];
            let offset = index * TILE_BYTES;
            for (input, &weight) in taps.chunks_exact(stride).zip(weights) {
                let input = &input[offset..offset + chunk.len()];
                for (sum, &value) in sums.iter_mut().zip(input) {
                    *sum += i64::from(value) * i64::from(weight);
                }
            }
            for (pixel, &sum) in chunk.iter_mut().zip(&sums) {
                *pixel = clip8(sum, bits);
            }
        }
    }
    out
}

/// Decode a WAV (PCM 8/16/24/32-bit or float) to mono f32 in [-1, 1] and its sample rate.
pub fn decode_wav(bytes: &[u8]) -> MediaResult<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::new(std::io::Cursor::new(bytes))
        .map_err(|e| format!("unreadable WAV: {e}"))?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels.max(1));
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<Result<_, _>>()
            .map_err(|e| format!("unreadable WAV: {e}"))?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample.clamp(1, 32) - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<_, _>>()
                .map_err(|e| format!("unreadable WAV: {e}"))?
        }
    };
    let mono = interleaved
        .chunks(channels)
        .map(|c| c.iter().sum::<f32>() / c.len() as f32)
        .collect();
    Ok((mono, audio_rate(spec.sample_rate, "WAV")?))
}

/// Sample rates a clip may carry; containers accept 0 and other nonsense (hound 3.5 does), which
/// would make resampling divide by zero.
pub const AUDIO_RATES: std::ops::RangeInclusive<u32> = 8_000..=192_000;

fn audio_rate(rate: u32, format: &str) -> MediaResult<u32> {
    if AUDIO_RATES.contains(&rate) {
        Ok(rate)
    } else {
        Err(format!(
            "{format} audio sample rate {rate} Hz is outside {}..={} Hz",
            AUDIO_RATES.start(),
            AUDIO_RATES.end()
        ))
    }
}

/// The audio format a data URL's mime type names; empty (sniff the bytes) when it names none.
pub fn mime_audio_format(mime: &str) -> &'static str {
    match mime {
        "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => "wav",
        "audio/mpeg" | "audio/mp3" => "mp3",
        "audio/flac" | "audio/x-flac" => "flac",
        "audio/ogg" | "audio/vorbis" => "ogg",
        _ => "",
    }
}

/// Decode an audio clip to mono f32 samples and its rate. `format` is the request's label
/// (`input_audio.format`); empty sniffs the container. Compressed clips stop decoding past
/// `max_seconds`, so a small body cannot expand without bound.
pub fn decode_audio(bytes: &[u8], format: &str, max_seconds: f64) -> MediaResult<(Vec<f32>, u32)> {
    let format = match format {
        "" => match bytes {
            [b'R', b'I', b'F', b'F', ..] => "wav",
            [b'f', b'L', b'a', b'C', ..] => "flac",
            [b'O', b'g', b'g', b'S', ..] => "ogg",
            [b'I', b'D', b'3', ..] => "mp3",
            [0xFF, b, ..] if b & 0xE0 == 0xE0 => "mp3",
            _ => return Err("unrecognized audio data; send wav, mp3, flac or ogg (vorbis)".into()),
        },
        f => f,
    };
    match format {
        "wav" => decode_wav(bytes),
        "mp3" | "flac" | "ogg" => decode_compressed(bytes, format, max_seconds),
        other => Err(format!(
            "input_audio format {other:?} is not supported; send wav, mp3, flac or ogg (vorbis)"
        )),
    }
}

fn decode_compressed(bytes: &[u8], format: &str, max_seconds: f64) -> MediaResult<(Vec<f32>, u32)> {
    use symphonia::core::{
        audio::SampleBuffer, codecs::DecoderOptions, errors::Error, io::MediaSourceStream,
        probe::Hint,
    };
    let unreadable = |e: Error| format!("unreadable {format} audio: {e}");
    let mss = MediaSourceStream::new(
        Box::new(std::io::Cursor::new(bytes.to_vec())),
        Default::default(),
    );
    let mut hint = Hint::new();
    hint.with_extension(format);
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &Default::default(), &Default::default())
        .map_err(unreadable)?;
    let mut reader = probed.format;
    let track = reader
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != symphonia::core::codecs::CODEC_TYPE_NULL)
        .ok_or_else(|| {
            format!("{format} audio has no decodable track (ogg carries vorbis only, not opus)")
        })?;
    let (id, mut rate) = (track.id, track.codec_params.sample_rate.unwrap_or(0));
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| {
            format!(
                "{format} audio codec is not supported (ogg carries vorbis only, not opus): {e}"
            )
        })?;
    let mut mono: Vec<f32> = Vec::new();
    let mut buf: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match reader.next_packet() {
            Ok(p) => p,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(unreadable(e)),
        };
        if packet.track_id() != id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            // A corrupt frame is skipped, as players do; the rest of the clip still decodes.
            Err(Error::DecodeError(_)) => continue,
            Err(e) => return Err(unreadable(e)),
        };
        let spec = *decoded.spec();
        rate = audio_rate(spec.rate, format)?;
        let channels = spec.channels.count().max(1);
        let b = match &mut buf {
            Some(b) if b.capacity() >= decoded.capacity() * channels => b,
            _ => buf.insert(SampleBuffer::new(decoded.capacity() as u64, spec)),
        };
        b.copy_interleaved_ref(decoded);
        mono.extend(
            b.samples()
                .chunks(channels)
                .map(|c| c.iter().sum::<f32>() / channels as f32),
        );
        if mono.len() as f64 > max_seconds * f64::from(rate.max(1)) {
            return Err(format!("audio clip is longer than {max_seconds:.1} s"));
        }
    }
    if rate == 0 {
        return Err(format!("{format} audio has no sample rate"));
    }
    Ok((mono, rate))
}

/// Band-limited resampling (Kaiser-windowed sinc, 32 zero crossings).
pub fn resample(x: &[f32], from: u32, to: u32) -> MediaResult<Vec<f32>> {
    if from == to || x.is_empty() {
        return Ok(x.to_vec());
    }
    if from == 0 || to == 0 {
        return Err(format!("cannot resample {from} Hz to {to} Hz"));
    }
    let ratio = f64::from(to) / f64::from(from);
    // Within AUDIO_RATES the ratio is at most 24; anything larger means a bogus rate slipped by.
    if ratio > 1024.0 {
        return Err(format!("cannot resample {from} Hz to {to} Hz"));
    }
    let k = Kernel::new(ratio);
    let n_out = ((x.len() as f64) * ratio).round() as usize;
    // to / from = l / m: output i sits at input i * m / l, so its taps depend only on the phase
    // (i * m) % l. A filter per phase replaces each tap's Bessel and sine (a 4 s clip at 24 to
    // 44.1 kHz: ~0.5 s of CPU per tap, milliseconds per phase).
    let g = gcd(from, to);
    let (l, m) = (u64::from(to / g), u64::from(from / g));
    if l > 4096 {
        return Ok(resample_per_tap(x, ratio, &k, n_out));
    }
    let phases: Vec<(i64, Vec<f64>)> = (0..l)
        .map(|p| {
            let frac = p as f64 / l as f64;
            let lo = (frac - k.half).ceil() as i64;
            let hi = (frac + k.half).floor() as i64;
            (lo, (lo..=hi).map(|j| k.weight(frac - j as f64)).collect())
        })
        .collect();
    let out = (0..n_out as u64)
        .map(|i| {
            let (base, p) = ((i * m / l) as i64, (i * m % l) as usize);
            let (lo, w) = &phases[p];
            let mut acc = 0.0f64;
            for (t, &w) in w.iter().enumerate() {
                let j = base + lo + t as i64;
                if j >= 0 && (j as usize) < x.len() {
                    acc += f64::from(x[j as usize]) * w;
                }
            }
            acc as f32
        })
        .collect();
    Ok(out)
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// The Kaiser-windowed sinc of [`resample`].
struct Kernel {
    cutoff: f64,
    half: f64,
    beta: f64,
    norm: f64,
}

impl Kernel {
    fn new(ratio: f64) -> Self {
        let cutoff = ratio.min(1.0);
        let beta = 8.6f64;
        Kernel {
            cutoff,
            half: 32.0 / cutoff,
            beta,
            norm: Self::bessel_i0(beta),
        }
    }

    fn bessel_i0(v: f64) -> f64 {
        let (mut sum, mut term, mut k) = (1.0f64, 1.0f64, 1.0f64);
        while term > 1e-12 * sum {
            term *= (v / (2.0 * k)).powi(2);
            sum += term;
            k += 1.0;
        }
        sum
    }

    /// Tap weight at input distance `d`.
    fn weight(&self, d: f64) -> f64 {
        let arg = d * self.cutoff;
        let sinc = if arg.abs() < 1e-12 {
            1.0
        } else {
            (std::f64::consts::PI * arg).sin() / (std::f64::consts::PI * arg)
        };
        let r = d / self.half;
        let win = if r.abs() >= 1.0 {
            0.0
        } else {
            Self::bessel_i0(self.beta * (1.0 - r * r).sqrt()) / self.norm
        };
        sinc * win * self.cutoff
    }
}

fn resample_per_tap(x: &[f32], ratio: f64, k: &Kernel, n_out: usize) -> Vec<f32> {
    (0..n_out)
        .map(|i| {
            let t = i as f64 / ratio;
            let lo = ((t - k.half).ceil() as i64).max(0);
            let hi = ((t + k.half).floor() as i64).min(x.len() as i64 - 1);
            let mut acc = 0.0f64;
            for j in lo..=hi {
                acc += f64::from(x[j as usize]) * k.weight(t - j as f64);
            }
            acc as f32
        })
        .collect()
}

/// Parameters of the `semicausal_log_mel` processor (contract `audio` modality).
#[derive(Clone, Debug)]
pub struct MelParams {
    pub sample_rate: u32,
    pub frame_length: usize,
    pub hop_length: usize,
    pub fft_length: usize,
    pub mel_bins: usize,
    pub min_frequency: f64,
    pub max_frequency: f64,
    pub mel_floor: f64,
    pub pad_multiple: usize,
}

/// Log-mel frames `[frames][bins]` of one clip and how many frames carry audio.
pub struct Mel {
    pub values: Vec<f32>,
    pub frames: usize,
    pub valid_frames: usize,
}

fn hz_to_mel(f: f64) -> f64 {
    2595.0 * (1.0 + f / 700.0).log10()
}
fn mel_to_hz(m: f64) -> f64 {
    700.0 * (10f64.powf(m / 2595.0) - 1.0)
}

/// HTK triangular filters `[fft_bins][mel_bins]`, unnormalized (transformers `mel_filter_bank`).
pub fn mel_filters(p: &MelParams) -> Vec<f64> {
    let bins = p.fft_length / 2 + 1;
    let (lo, hi) = (hz_to_mel(p.min_frequency), hz_to_mel(p.max_frequency));
    let n = p.mel_bins;
    let filter_freqs: Vec<f64> = (0..n + 2)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n + 1) as f64))
        .collect();
    let nyquist = f64::from(p.sample_rate / 2);
    let fft_freqs: Vec<f64> = (0..bins)
        .map(|i| nyquist * i as f64 / (bins - 1) as f64)
        .collect();
    let mut out = vec![0f64; bins * n];
    for (b, &f) in fft_freqs.iter().enumerate() {
        for m in 0..n {
            let down = -(filter_freqs[m] - f) / (filter_freqs[m + 1] - filter_freqs[m]);
            let up = (filter_freqs[m + 2] - f) / (filter_freqs[m + 2] - filter_freqs[m + 1]);
            out[b * n + m] = down.min(up).max(0.0);
        }
    }
    out
}

/// Semicausal framing (`frame_length / 2` zeros ahead), periodic Hann window, |rfft|, HTK mel,
/// `ln(mel + floor)`; the clip is first padded to a multiple of `pad_multiple` samples, and a
/// frame is valid when its last sample is real audio.
pub fn log_mel(samples: &[f32], p: &MelParams) -> Mel {
    use rustfft::num_complex::Complex;
    let padded = samples.len().next_multiple_of(p.pad_multiple.max(1));
    let pad_left = p.frame_length / 2;
    let total = pad_left + padded;
    let size = p.frame_length + 1;
    let frames = if total >= size {
        (total - size) / p.hop_length + 1
    } else {
        0
    };
    let window: Vec<f64> = (0..p.frame_length)
        .map(|i| {
            // np.hanning(frame_length + 1)[:-1]
            let m = p.frame_length as f64;
            0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / m).cos()
        })
        .map(|w| f64::from(w as f32))
        .collect();
    let filters = mel_filters(p);
    let bins = p.fft_length / 2 + 1;
    // Each triangle is nonzero on one bin run; the sum over it equals the full-row sum bit for
    // bit (the skipped terms add +0 to a non-negative partial sum).
    let spans: Vec<(usize, usize)> = (0..p.mel_bins)
        .map(|m| {
            let nz = |b: &usize| filters[b * p.mel_bins + m] != 0.0;
            let lo = (0..bins).find(nz).unwrap_or(0);
            let hi = (0..bins).rev().find(nz).map_or(0, |b| b + 1);
            (lo, hi.max(lo))
        })
        .collect();
    let fft = rustfft::FftPlanner::<f64>::new().plan_fft_forward(p.fft_length);
    let sample = |i: usize| -> f64 {
        if i < pad_left || i - pad_left >= samples.len() {
            0.0
        } else {
            f64::from(samples[i - pad_left])
        }
    };
    let mut values = vec![0f32; frames * p.mel_bins];
    let mut buf = vec![Complex::new(0f64, 0f64); p.fft_length];
    let mut mag = vec![0f64; bins];
    let mut valid_frames = 0;
    for f in 0..frames {
        let start = f * p.hop_length;
        buf.iter_mut().for_each(|c| *c = Complex::new(0.0, 0.0));
        for i in 0..p.frame_length {
            // float32 frames * float32 window, as numpy does before the float64 FFT.
            buf[i] = Complex::new(
                f64::from((sample(start + i) as f32) * (window[i] as f32)),
                0.0,
            );
        }
        fft.process(&mut buf);
        for b in 0..bins {
            mag[b] = buf[b].norm();
        }
        for (m, &(lo, hi)) in spans.iter().enumerate() {
            let mut s = 0f64;
            for b in lo..hi {
                s += mag[b] * filters[b * p.mel_bins + m];
            }
            values[f * p.mel_bins + m] = (s + p.mel_floor).ln() as f32;
        }
        let end = start + size - 1;
        if end >= pad_left && end - pad_left < samples.len() {
            valid_frames += 1;
        }
    }
    Mel {
        values,
        frames,
        valid_frames,
    }
}

/// Raw-sample frames (encoder-free audio): `ceil(len / frame)` rows of `frame` samples, the last
/// zero-padded, every row valid. Carried as a `Mel` whose bins are the frame's samples.
pub fn waveform_frames(samples: &[f32], frame: usize) -> Mel {
    let frames = samples.len().div_ceil(frame);
    let mut values = samples.to_vec();
    values.resize(frames * frame, 0.0);
    Mel {
        values,
        frames,
        valid_frames: frames,
    }
}

/// Soft tokens of `valid_frames` after `subsample` (a power of two) halvings of stride-2 convs.
pub fn audio_tokens(valid_frames: usize, subsample: usize) -> usize {
    let mut t = valid_frames;
    let mut s = subsample;
    while s > 1 {
        t = t.div_ceil(2);
        s /= 2;
    }
    t
}

#[cfg(test)]
mod tests {
    #[test]
    fn media_base64_accepts_wrapped_and_unpadded_inputs_and_rejects_noncanonical_tails() {
        for payload in ["Zm8=", "Zm8", "Zm\r\n8=", " Zm8\t"] {
            assert_eq!(super::base64_decode(payload).unwrap(), b"fo");
        }
        for payload in ["Zm9=", "Zm9", "Zg=", "Zg===", "Z-==", "Zm\x0b8="] {
            assert!(super::base64_decode(payload).is_err(), "{payload:?}");
        }
    }

    #[test]
    fn vertical_resize_keeps_each_rgb_column_independent() {
        const WIDTH: usize = 173;
        let src: Vec<u8> = (0..WIDTH * 7 * 3)
            .map(|v| (v * 37 + v / 13) as u8)
            .collect();
        let all = super::resize_lanczos(&src, WIDTH as u32, 7, WIDTH as u32, 4);
        for x in 0..WIDTH {
            let column: Vec<_> = src
                .chunks_exact(3 * WIDTH)
                .flat_map(|row| row[3 * x..3 * x + 3].iter().copied())
                .collect();
            let expected = super::resize_lanczos(&column, 1, 7, 1, 4);
            for (row, pixel) in all.chunks_exact(3 * WIDTH).zip(expected.chunks_exact(3)) {
                assert_eq!(&row[3 * x..3 * x + 3], pixel);
            }
        }
    }

    #[test]
    fn edit_lanczos_matches_pillow_downscale() {
        let rgb: Vec<u8> = (0..7 * 5 * 3).map(|i| (i * 19 + 7) as u8).collect();
        assert_eq!(
            super::resize_lanczos(&rgb, 7, 5, 3, 2),
            [
                98, 112, 136, 118, 143, 142, 134, 153, 109, 139, 112, 130, 129, 104, 128, 107, 128,
                146
            ]
        );
    }

    use super::*;

    fn params() -> PatchParams {
        PatchParams {
            patch: 16,
            pool: 3,
            max_soft_tokens: 280,
            rescale: 1.0 / 255.0,
            normalize: false,
            mean: [0.0; 3],
            std: [1.0; 3],
        }
    }

    #[test]
    fn vae_pixels_round_every_gray_transition_and_reject_nonfinite_samples() {
        let mut samples = vec![f32::MIN, -1., 0., 1., f32::MAX];
        for gray in 0..255 {
            let middle = (gray as f32 + 0.5) / 255. * 2. - 1.;
            samples.extend([middle.next_down(), middle, middle.next_up()]);
        }
        let expected: Vec<_> = samples
            .iter()
            .map(|v| ((v * 0.5 + 0.5).clamp(0., 1.) * 255.).round_ties_even() as u8)
            .collect();
        assert_eq!(
            vae_pixels::<1>(&samples, samples.len() as u32, 1).unwrap(),
            expected
        );
        assert!(vae_pixels::<1>(&[f32::INFINITY], 1, 1).is_err());
        assert!(vae_pixels::<1>(&[f32::NAN], 1, 1).is_err());
    }

    #[test]
    fn aspect_sizes_match_the_processor() {
        // Measured with transformers' Gemma4ImageProcessor.
        assert_eq!(aspect_size(480, 640, &params()).unwrap(), (672, 912));
        assert_eq!(aspect_size(1024, 768, &params()).unwrap(), (912, 672));
        assert_eq!(aspect_size(100, 333, &params()).unwrap(), (432, 1440));
        assert_eq!(aspect_size(64, 64, &params()).unwrap(), (768, 768));
    }

    #[test]
    fn extreme_aspect_ratios_are_refused_and_the_rest_stay_cheap() {
        let p = params();
        // 1:280 is the last ratio with a non-zero axis; beyond it the processor's fallback would
        // make the horizontal pass of a 1x40M image allocate h * tw * 3 = 5.8 GB.
        assert_eq!(aspect_size(1, 280, &p).unwrap(), (48, 13440));
        assert_eq!(aspect_size(280, 1, &p).unwrap(), (13440, 48));
        for (h, w) in [
            (1, 281),
            (281, 1),
            (40_000_000, 1),
            (1, 40_000_000),
            (120_000, 300),
        ] {
            let err = aspect_size(h, w, &p).unwrap_err();
            assert!(err.contains("too elongated"), "{h}x{w}: {err}");
        }
        for (h, w) in [(100_000, 1), (1, 100_000)] {
            let img = Rgb {
                width: w,
                height: h,
                data: vec![7; (w * h * 3) as usize],
            };
            let t = std::time::Instant::now();
            assert!(image_patches(&img, &p)
                .err()
                .is_some_and(|e| e.contains("too elongated")));
            assert!(t.elapsed() < std::time::Duration::from_secs(1));
        }
        // Accepted shapes: the intermediate of the separable resize (`h * tw` pixels, horizontal
        // pass first) never exceeds sqrt(input px * target px), i.e. ~5.1 Mpx at 40 Mpx input.
        let target = f64::from(p.max_soft_tokens * p.pool * p.pool * p.patch * p.patch);
        for (h, w) in [
            (378, 105_000),
            (105_000, 378),
            (6324, 6324),
            (480, 640),
            (1, 280),
            (280, 1),
            (30_000, 1333),
        ] {
            let (_, tw) = aspect_size(h, w, &p).unwrap_or_else(|e| panic!("{h}x{w}: {e}"));
            let intermediate = f64::from(h) * f64::from(tw);
            let bound = (f64::from(h) * f64::from(w) * target).sqrt();
            assert!(
                intermediate <= bound * 1.001,
                "{h}x{w}: {intermediate} > {bound}"
            );
        }
    }

    #[test]
    fn identity_resize_and_patch_order() {
        let (w, h) = (96u32, 48u32);
        let data: Vec<u8> = (0..w * h * 3).map(|i| (i % 251) as u8).collect();
        assert_eq!(resize_bicubic(&data, w, h, w, h), data);
        let mut p = params();
        p.max_soft_tokens = 2; // 18 patches budget: 48x96 -> 3x6 patches of 16
        let pt = image_patches(
            &Rgb {
                width: w,
                height: h,
                data: data.clone(),
            },
            &p,
        )
        .unwrap();
        assert_eq!(pt.grid, (3, 6));
        assert_eq!(pt.soft_tokens, 2);
        // Patch (row 1, col 2), pixel (py 3, px 4), channel 1.
        let k = 6 + 2;
        let v = pt.values[k * 768 + (3 * 16 + 4) * 3 + 1];
        let src = ((16 + 3) * 96 + 32 + 4) * 3 + 1;
        assert!((v - f32::from(data[src]) / 255.0).abs() < 1e-7);
        assert_eq!(pt.positions[k], [2, 1]);
    }

    #[test]
    fn log_mel_matches_the_dense_filter_sum() {
        let p = MelParams {
            sample_rate: 16_000,
            frame_length: 320,
            hop_length: 160,
            fft_length: 512,
            mel_bins: 128,
            min_frequency: 0.0,
            max_frequency: 8000.0,
            mel_floor: 1e-3,
            pad_multiple: 128,
        };
        let x: Vec<f32> = (0..8_000u32)
            .map(|i| ((i.wrapping_mul(2_654_435_761) >> 8) as f32 / 16_777_216.0 - 0.5) * 0.3)
            .collect();
        let mel = log_mel(&x, &p);
        // Dense reference: the full [bins][mel] product.
        use rustfft::num_complex::Complex;
        let filters = mel_filters(&p);
        let bins = p.fft_length / 2 + 1;
        let fft = rustfft::FftPlanner::<f64>::new().plan_fft_forward(p.fft_length);
        let padded = x.len().next_multiple_of(p.pad_multiple);
        let total = p.frame_length / 2 + padded;
        let frames = (total - (p.frame_length + 1)) / p.hop_length + 1;
        assert_eq!(mel.frames, frames);
        for f in 0..frames {
            let mut buf = vec![Complex::new(0f64, 0f64); p.fft_length];
            for (i, c) in buf.iter_mut().enumerate().take(p.frame_length) {
                let j = (f * p.hop_length + i).checked_sub(p.frame_length / 2);
                let v = j.and_then(|j| x.get(j)).copied().unwrap_or(0.0);
                let w = 0.5
                    - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / p.frame_length as f64).cos();
                *c = Complex::new(f64::from(v * (w as f32)), 0.0);
            }
            fft.process(&mut buf);
            for m in 0..p.mel_bins {
                let s: f64 =
                    (0..bins).fold(0.0, |s, b| s + buf[b].norm() * filters[b * p.mel_bins + m]);
                let want = (s + p.mel_floor).ln() as f32;
                assert_eq!(
                    mel.values[f * p.mel_bins + m].to_bits(),
                    want.to_bits(),
                    "frame {f} mel {m}"
                );
            }
        }
    }

    #[test]
    fn audio_token_counts_follow_the_conv_lengths() {
        let p = MelParams {
            sample_rate: 16_000,
            frame_length: 320,
            hop_length: 160,
            fft_length: 512,
            mel_bins: 128,
            min_frequency: 0.0,
            max_frequency: 8000.0,
            mel_floor: 1e-3,
            pad_multiple: 128,
        };
        for n in [16_000usize, 23_456, 480_000] {
            let mel = log_mel(&vec![0.1f32; n], &p);
            // Processor: (n + 160 - 321) // 160 + 1 mel frames, two ceil-halvings.
            let frames = (n + 160 - 321) / 160 + 1;
            assert_eq!(mel.valid_frames, frames, "{n}");
            assert_eq!(audio_tokens(frames, 4), frames.div_ceil(2).div_ceil(2));
        }
    }

    fn fixture(name: &str) -> Vec<u8> {
        std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/audio")
                .join(name),
        )
        .unwrap()
    }

    /// 0.4 s of a 0.5-amplitude 440 Hz tone (libsndfile 1.2.2): RMS 0.354, 880 zero crossings/s.
    fn assert_tone(samples: &[f32], rate: u32, what: &str) {
        let seconds = samples.len() as f64 / f64::from(rate);
        assert!(
            (0.38..0.56).contains(&seconds),
            "{what}: {seconds} s (codec padding at most ~0.15 s)"
        );
        let rms = (samples.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>()
            / samples.len() as f64)
            .sqrt();
        assert!((0.25..0.40).contains(&rms), "{what}: rms {rms}");
        // Over the middle half: codec padding at the edges is near-silent noise.
        let mid = &samples[samples.len() / 4..samples.len() * 3 / 4];
        let crossings = mid
            .windows(2)
            .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
            .count() as f64
            * 2.0
            / seconds;
        assert!(
            (700.0..900.0).contains(&crossings),
            "{what}: {crossings} crossings/s"
        );
    }

    #[test]
    fn compressed_audio_decodes_by_label_and_by_sniffing() {
        for (file, format) in [
            ("tone.mp3", "mp3"),
            ("tone.flac", "flac"),
            ("tone.ogg", "ogg"),
        ] {
            let bytes = fixture(file);
            for label in [format, ""] {
                let (samples, rate) = decode_audio(&bytes, label, 30.0)
                    .unwrap_or_else(|e| panic!("{file} {label:?}: {e}"));
                assert_eq!(rate, 16_000, "{file}");
                assert_tone(&samples, rate, file);
            }
        }
        // Stereo 44.1 kHz is mixed to mono at its own rate; the request path resamples it.
        let (samples, rate) = decode_audio(&fixture("tone_stereo44k.mp3"), "mp3", 30.0).unwrap();
        assert_eq!(rate, 44_100);
        assert_tone(&samples, rate, "stereo mp3");
        assert_tone(
            &resample(&samples, rate, 16_000).unwrap(),
            16_000,
            "stereo mp3 at 16 kHz",
        );
    }

    #[test]
    fn zero_and_absurd_sample_rates_are_refused() {
        let mut wav = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::new(&mut wav, spec).unwrap();
        for _ in 0..4 {
            w.write_sample(1000i16).unwrap();
        }
        w.finalize().unwrap();
        let mut bytes = wav.into_inner();
        assert_eq!(decode_wav(&bytes).unwrap().1, 16_000);
        // fmt chunk: nSamplesPerSec at 24..28, nAvgBytesPerSec at 28..32 (hound checks they agree).
        bytes[24..32].fill(0);
        let err = decode_wav(&bytes).unwrap_err();
        assert!(err.contains("sample rate 0 Hz"), "{err}");
        bytes[24..28].copy_from_slice(&1_000_000u32.to_le_bytes());
        bytes[28..32].copy_from_slice(&2_000_000u32.to_le_bytes());
        assert!(decode_wav(&bytes)
            .unwrap_err()
            .contains("sample rate 1000000 Hz"));
        assert!(resample(&[0.5; 4], 0, 16_000).is_err());
        assert!(resample(&[0.5; 4], 16_000, 0).is_err());
        assert!(resample(&[0.5; 4], 1, 16_000).is_err());
        assert_eq!(resample(&[0.5; 4], 16_000, 16_000).unwrap().len(), 4);
    }

    #[test]
    fn polyphase_resample_matches_per_tap() {
        let x: Vec<f32> = (0..9000)
            .map(|i| {
                ((i as f32) * 0.37).sin() * 0.5 + ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 0.1
            })
            .collect();
        for (from, to) in [
            (24_000, 44_100),
            (44_100, 16_000),
            (48_000, 24_000),
            (16_000, 24_000),
        ] {
            let ratio = f64::from(to) / f64::from(from);
            let n_out = ((x.len() as f64) * ratio).round() as usize;
            let want = resample_per_tap(&x, ratio, &Kernel::new(ratio), n_out);
            let got = resample(&x, from, to).unwrap();
            assert_eq!(got.len(), want.len());
            let err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(err < 1e-6, "{from} -> {to}: {err}");
        }
    }

    #[test]
    fn unsupported_corrupt_and_long_audio_is_refused() {
        let mp3 = fixture("tone.mp3");
        assert!(decode_audio(&mp3, "opus", 30.0)
            .unwrap_err()
            .contains("send wav, mp3, flac or ogg"));
        assert!(decode_audio(b"not audio at all", "", 30.0)
            .unwrap_err()
            .contains("unrecognized audio"));
        assert!(decode_audio(b"not audio at all", "mp3", 30.0)
            .unwrap_err()
            .contains("unreadable mp3"));
        // A mislabelled clip decodes as what it is: the label is a hint, the container decides.
        assert_tone(
            &decode_audio(&mp3, "flac", 30.0).unwrap().0,
            16_000,
            "mp3 labelled flac",
        );
        assert!(decode_audio(&fixture("tone.flac"), "flac", 0.1)
            .unwrap_err()
            .contains("longer than 0.1 s"));
        assert_eq!(mime_audio_format("audio/mpeg"), "mp3");
        assert_eq!(mime_audio_format("audio/x-wav"), "wav");
        assert_eq!(mime_audio_format("application/octet-stream"), "");
    }
}

#[cfg(test)]
mod merged_processor_tests {
    use super::*;
    #[test]
    fn torchvision_bicubic_uses_signed_16_bit_weights_for_both_axes() {
        let up = [
            79, 87, 200, 143, 119, 152, 197, 194, 147, 95, 159, 32, 231, 136, 225,
        ];
        assert_eq!(
            bicubic(&up, 5, 1, 7, 1, true),
            [
                75, 85, 203, 111, 100, 173, 164, 140, 151, 197, 194, 147, 111, 171, 46, 148, 147,
                109, 239, 135, 236
            ]
        );
        let down = [
            66, 1, 224, 137, 66, 118, 33, 145, 110, 110, 229, 210, 145, 63, 69, 110, 105, 240, 80,
            196, 227,
        ];
        assert_eq!(
            bicubic(&down, 1, 7, 1, 5, true),
            [92, 16, 194, 78, 115, 110, 101, 195, 167, 133, 76, 142, 87, 172, 240]
        );
        assert_eq!(resize_bicubic(&up, 5, 1, 7, 1)[7], 141);
        assert_eq!(resize_bicubic(&down, 1, 7, 1, 5)[8], 166);
    }

    #[test]
    fn temporal_and_channel_order_agree_with_projection() {
        let rgb = Rgb {
            width: 2,
            height: 2,
            data: (1..=12).collect(),
        };
        let p = MergedPatchProcessor {
            patch_size: 1,
            merge_size: 2,
            temporal_patch_size: 2,
            image_mean: [0.; 3],
            image_std: [1.; 3],
            rescale_factor: 1.,
            torchvision_resize: false,
        };
        let out = p.project_input(&rgb, 2, 2).unwrap();
        assert_eq!(
            out,
            (1..=12).flat_map(|i| [i as f32; 2]).collect::<Vec<_>>()
        );
        assert!(p.project_input(&rgb, 1, 2).is_err());
        let bad = Rgb {
            width: 2,
            height: 2,
            data: vec![0],
        };
        assert!(vae_rgb_input(&bad, 2, 2).is_err());
    }

    #[test]
    fn vae_rgb_planes_preserve_every_normalized_byte() {
        let rgb = Rgb {
            width: 256,
            height: 1,
            data: (0..=u8::MAX)
                .flat_map(|v| [v, v.wrapping_add(31), u8::MAX - v])
                .collect(),
        };
        for width in [256, 97] {
            for filter in [ReferenceResample::Bicubic, ReferenceResample::Lanczos] {
                let bytes = filter.resize(&rgb, width, 1);
                let actual = vae_rgb_input_filtered(&rgb, width, 1, filter).unwrap();
                let mut expected = Vec::new();
                for channel in 0..3 {
                    expected.extend(bytes.chunks_exact(3).map(|pixel| {
                        super::super::encoder::round_bf16(f32::from(pixel[channel]) / 127.5 - 1.0)
                    }));
                }
                assert_eq!(actual, expected);
            }
        }
    }
}
