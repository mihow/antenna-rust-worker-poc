//! The three ONNX models of the pipeline, and where their files come from.
//!
//! Pre- and post-processing copy what the AMI Data Companion (ADC) does with
//! PyTorch and Ultralytics, so both services return the same boxes and labels for
//! the same image. See `trapdata/ml/models/localization.py` (YoloOBBObjectDetector)
//! and `trapdata/ml/models/classification.py` in RolnickLab/ami-data-companion.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{anyhow, bail, Context, Result};
use image::RgbImage;
use ndarray::{Array4, ArrayViewD, Axis};
use ort::session::Session;
use ort::value::TensorRef;
use sha2::{Digest, Sha256};

/// The public folder in the AMI model store that holds every file below. The worker
/// downloads missing files from here unless `--model-base-url` names another folder.
pub const DEFAULT_MODEL_BASE_URL: &str =
    "https://object-arbutus.alliancecan.ca/swift/v1/AUTH_3c987b8fc90743469d42899b1fdb48eb/ami-models/onnx";

/// A file the worker needs, with the SHA-256 it was published with.
pub struct ModelFile {
    pub file_name: &'static str,
    pub sha256: &'static str,
}

pub const ANYBUG_ONNX: ModelFile = ModelFile {
    file_name: "anybug_mixed_v2.onnx",
    sha256: "06ae3852f0cd1002036127ad184ea8ed6fdf2d0442c5d5b719aeb409879e512e",
};
pub const ORDER_ONNX: ModelFile = ModelFile {
    file_name: "insect_orders_2025.onnx",
    sha256: "007d238811b40a0f9f0269834bcd1e80b62178fde1a8b34e72fcc6d36301cad3",
};
pub const ORDER_LABELS: ModelFile = ModelFile {
    file_name: "insect_order_category_map.json",
    sha256: "c41eccd938ba9ff3d49eef3935433ac5ee34de19dc8d77760602ef0811b5e1b3",
};
pub const GLOBAL_ONNX: ModelFile = ModelFile {
    file_name: "global_moths_2024.onnx",
    sha256: "e120b4c637250359a4c63ad5bc8b4e58214a3b141d7fdf0d9d9ac09267fa64d6",
};
pub const GLOBAL_LABELS: ModelFile = ModelFile {
    file_name: "global_category_map_with_names_20240828.json",
    sha256: "ef2c0af0bba0718ef1fd64052515b167ee2b7b269121fe1db8a6f3edd0c2fad3",
};

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    let mut f = std::fs::File::open(path)?;
    std::io::copy(&mut f, &mut hasher)?;
    Ok(format!("{:x}", hasher.finalize()))
}

/// Return the local path of `file`, downloading it from `base_url` when it is missing.
///
/// A downloaded file must match the published SHA-256, or it is deleted and loading
/// fails, so a broken or tampered download never runs. A file already in the models
/// folder that differs is still loaded, with a warning, so a maintainer can test a
/// fresh export. The digest is reported in /info and client_info either way, so
/// results can be traced to exact weights.
pub async fn ensure_file(
    models_dir: &Path,
    base_url: Option<&str>,
    file: &ModelFile,
) -> Result<(PathBuf, String)> {
    let path = models_dir.join(file.file_name);
    if !path.exists() {
        let Some(base) = base_url else {
            bail!(
                "{} is missing from {} and downloading is turned off (--model-base-url is empty). \
                 Put the file there, or remove the empty --model-base-url to download it from the model store.",
                file.file_name,
                models_dir.display()
            );
        };
        let url = format!("{}/{}", base.trim_end_matches('/'), file.file_name);
        std::fs::create_dir_all(models_dir)?;
        let tmp = path.with_extension("part");
        let digest = match download(&url, &tmp).await {
            Ok(digest) => digest,
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                return Err(e.context(format!("Could not download {url}")));
            }
        };
        if !file.sha256.is_empty() && digest != file.sha256 {
            std::fs::remove_file(&tmp)?;
            bail!(
                "Downloaded {url} has SHA-256 {digest}, expected {}. The file was deleted.",
                file.sha256
            );
        }
        std::fs::rename(&tmp, &path)?;
        return Ok((path, digest));
    }
    let digest = sha256_file(&path)?;
    if !file.sha256.is_empty() && digest != file.sha256 {
        tracing::warn!(
            "{} has SHA-256 {digest}, expected {}. Results will not count as coming from the published model.",
            file.file_name,
            file.sha256
        );
    }
    Ok((path, digest))
}

/// Stream `url` into `dest` and return the SHA-256 of what was written.
async fn download(url: &str, dest: &Path) -> Result<String> {
    use std::io::Write;
    let mut response = reqwest::get(url).await?.error_for_status()?;
    let total = response.content_length();
    tracing::info!(
        "Downloading {url} ({})",
        total.map_or("size unknown".to_string(), |n| format!(
            "{:.0} MB",
            n as f64 / 1e6
        ))
    );
    let mut out = std::io::BufWriter::new(std::fs::File::create(dest)?);
    let mut hasher = Sha256::new();
    let mut written: u64 = 0;
    let mut next_log: u64 = 50_000_000;
    while let Some(chunk) = response.chunk().await? {
        out.write_all(&chunk)?;
        hasher.update(&chunk);
        written += chunk.len() as u64;
        if written >= next_log {
            tracing::info!("  {:.0} MB so far", written as f64 / 1e6);
            next_log += 50_000_000;
        }
    }
    out.flush()?;
    if let Some(n) = total {
        if n != written {
            bail!("expected {n} bytes, got {written}");
        }
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn environment(use_gpu: bool) -> Result<&'static ort::environment::Environment> {
    static ENV: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    #[allow(unused_mut)]
    let mut providers = Vec::new();
    if use_gpu {
        #[cfg(feature = "cuda")]
        providers.push(ort::ep::CUDA::default().build());
        // The default NeuralNetwork format fails on the detector's variable input size
        // ("Error in building plan"); the ML Program format runs all three models.
        #[cfg(feature = "coreml")]
        providers.push(
            ort::ep::CoreML::default()
                .with_model_format(ort::ep::coreml::ModelFormat::MLProgram)
                .build(),
        );
        if providers.is_empty() {
            tracing::warn!(
                "--gpu given, but this build has no GPU execution provider; running on CPU"
            );
        }
    }
    providers.push(ort::ep::CPU::default().with_arena_allocator(false).build());
    let env = ort::init().with_execution_providers(providers).build()?;
    Ok(ENV.get_or_init(|| env))
}

fn load_session(path: &Path, use_gpu: bool) -> Result<Session> {
    let builder = Session::builder(environment(use_gpu)?)?;
    // ort's default device policy registers CoreML on macOS even without --gpu, which
    // made "CPU" runs on Apple silicon several times slower. Keep CPU runs on the CPU.
    let builder = if use_gpu {
        builder
    } else {
        builder
            .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
            .map_err(|e| anyhow!("{e}"))?
    };
    builder
        // Images come in many sizes, so the detector's input shape changes from call to
        // call. Memory patterns and the CPU arena both keep buffers sized for the largest
        // shape seen; without them resident memory was 0.9 GB lower and no slower.
        .with_memory_pattern(false)
        .map_err(|e| anyhow!("{e}"))?
        .commit_from_file(path)
        .with_context(|| format!("loading {}", path.display()))
}

/// Read an ADC category map, `{"label": index, ...}`, into labels ordered by index.
pub fn load_labels(path: &Path) -> Result<Vec<String>> {
    let map: BTreeMap<String, usize> = serde_json::from_reader(std::fs::File::open(path)?)?;
    let mut labels = vec![String::new(); map.len()];
    for (label, index) in map {
        *labels
            .get_mut(index)
            .ok_or_else(|| anyhow!("index {index} out of range in {}", path.display()))? = label;
    }
    Ok(labels)
}

/// Python's round(): halves go to the even integer.
fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

// ---------------------------------------------------------------------------
// Detector
// ---------------------------------------------------------------------------

/// A straight box in source-image pixels. Antenna's detection schema has no score
/// field, so the detector's confidence is only used for ordering and NMS.
#[derive(Debug, Clone, Copy)]
pub struct PixelBox {
    pub x1: u32,
    pub y1: u32,
    pub x2: u32,
    pub y2: u32,
}

/// AnyBug Mixed v2, a single-class YOLO26s oriented-box detector.
pub struct YoloObbDetector {
    session: Mutex<Session>,
    pub imgsz: u32,
    pub conf_threshold: f32,
    pub iou_threshold: f32,
    pub max_det: usize,
}

const STRIDE: u32 = 32;
const MAX_NMS: usize = 30_000;

impl YoloObbDetector {
    pub fn load(path: &Path, use_gpu: bool) -> Result<Self> {
        Ok(Self {
            session: Mutex::new(load_session(path, use_gpu)?),
            // The values of AnyBugObjectDetector_YOLO26s_Mixed_v2 in ADC.
            imgsz: 1600,
            conf_threshold: 0.25,
            iou_threshold: 0.7,
            max_det: 500,
        })
    }

    pub fn detect(&self, image: &RgbImage) -> Result<Vec<PixelBox>> {
        let (w0, h0) = image.dimensions();
        let lb = Letterbox::new(w0, h0, self.imgsz);
        let input = lb.apply(image);
        let mut session = self.session.lock().unwrap();
        let outputs = session.run(ort::inputs!["images" => TensorRef::from_array_view(&input)?])?;
        let raw: ArrayViewD<f32> = outputs[0].try_extract_array::<f32>()?;
        // (1, 4 + classes + 1, anchors): cx, cy, w, h, class scores, angle.
        let raw = raw.index_axis(Axis(0), 0);
        let channels = raw.shape()[0];
        if channels != 6 {
            bail!("expected 6 output channels from a one-class OBB model, got {channels}");
        }
        let mut cands: Vec<[f32; 6]> = (0..raw.shape()[1])
            .filter_map(|a| {
                let score = raw[[4, a]];
                (score > self.conf_threshold).then(|| {
                    [
                        raw[[0, a]],
                        raw[[1, a]],
                        raw[[2, a]],
                        raw[[3, a]],
                        score,
                        raw[[5, a]],
                    ]
                })
            })
            .collect();
        drop(outputs);
        drop(session);

        cands.sort_by(|a, b| b[4].total_cmp(&a[4]));
        cands.truncate(MAX_NMS);
        let keep = fast_nms_probiou(&cands, self.iou_threshold);

        let mut boxes = Vec::new();
        for i in keep.into_iter().take(self.max_det) {
            let [cx, cy, w, h, _score, angle] = cands[i];
            // Undo the letterbox, then take the straight envelope of the rotated box.
            let cx = (cx as f64 - lb.left as f64) / lb.gain;
            let cy = (cy as f64 - lb.top as f64) / lb.gain;
            let (w, h, t) = (w as f64 / lb.gain, h as f64 / lb.gain, angle as f64);
            let ex = (w / 2.0 * t.cos()).abs() + (h / 2.0 * t.sin()).abs();
            let ey = (w / 2.0 * t.sin()).abs() + (h / 2.0 * t.cos()).abs();
            // ADC rounds to whole pixels so a stored detection matches on re-runs. See antenna#1614.
            let clamp = |v: f64, max: u32| round_half_even(v).clamp(0.0, max as f64) as u32;
            let (x1, x2) = (clamp(cx - ex, w0), clamp(cx + ex, w0));
            let (y1, y2) = (clamp(cy - ey, h0), clamp(cy + ey, h0));
            if x2 <= x1 || y2 <= y1 {
                tracing::warn!(
                    "Skipping detection with no area after clamping: {x1},{y1},{x2},{y2}"
                );
                continue;
            }
            boxes.push(PixelBox { x1, y1, x2, y2 });
        }
        Ok(boxes)
    }
}

/// Ultralytics' LetterBox with auto=True: scale to fit `imgsz`, then pad each side
/// to the next multiple of the stride with grey 114.
struct Letterbox {
    gain: f64,
    new_w: u32,
    new_h: u32,
    left: u32,
    top: u32,
    out_w: u32,
    out_h: u32,
}

impl Letterbox {
    fn new(w0: u32, h0: u32, imgsz: u32) -> Self {
        let gain = (imgsz as f64 / h0 as f64).min(imgsz as f64 / w0 as f64);
        let new_w = (round_half_even(w0 as f64 * gain) as u32).max(1);
        let new_h = (round_half_even(h0 as f64 * gain) as u32).max(1);
        let dw = ((imgsz - new_w) % STRIDE) as f64 / 2.0;
        let dh = ((imgsz - new_h) % STRIDE) as f64 / 2.0;
        let (left, right) = (
            round_half_even(dw - 0.1) as u32,
            round_half_even(dw + 0.1) as u32,
        );
        let (top, bottom) = (
            round_half_even(dh - 0.1) as u32,
            round_half_even(dh + 0.1) as u32,
        );
        Self {
            gain,
            new_w,
            new_h,
            left,
            top,
            out_w: new_w + left + right,
            out_h: new_h + top + bottom,
        }
    }

    fn apply(&self, image: &RgbImage) -> Array4<f32> {
        let resized = resize_bilinear_no_antialias(image, self.new_w, self.new_h);
        let mut t = Array4::<f32>::from_elem(
            (1, 3, self.out_h as usize, self.out_w as usize),
            114.0 / 255.0,
        );
        for (x, y, p) in resized.enumerate_pixels() {
            let (ox, oy) = ((x + self.left) as usize, (y + self.top) as usize);
            for c in 0..3 {
                t[[0, c, oy, ox]] = p[c] as f32 / 255.0;
            }
        }
        t
    }
}

/// OpenCV's INTER_LINEAR for 8-bit images, which Ultralytics uses to letterbox:
/// half-pixel centres, no antialiasing, and OpenCV's 11-bit fixed-point weights.
/// Float bilinear (or the `image` crate's antialiasing filters) moves about a third
/// of the AnyBug boxes by a pixel; this matches cv2.resize on ~99.6% of pixels.
fn resize_bilinear_no_antialias(src: &RgbImage, w: u32, h: u32) -> RgbImage {
    let (sw, sh) = src.dimensions();
    if (sw, sh) == (w, h) {
        return src.clone();
    }
    const SCALE: f32 = 2048.0;
    // (first index, second index, weight of first, weight of second), computed in f32 as OpenCV does.
    let taps = |len_dst: u32, len_src: u32| -> Vec<(usize, usize, i64, i64)> {
        let scale = len_src as f32 / len_dst as f32;
        (0..len_dst)
            .map(|d| {
                let f = (d as f32 + 0.5) * scale - 0.5;
                let mut i0 = f.floor() as i64;
                let mut fr = f - i0 as f32;
                if i0 < 0 {
                    i0 = 0;
                    fr = 0.0;
                }
                if i0 >= len_src as i64 - 1 {
                    i0 = len_src as i64 - 1;
                    fr = 0.0;
                }
                let i1 = (i0 + 1).min(len_src as i64 - 1);
                (
                    i0 as usize,
                    i1 as usize,
                    ((1.0 - fr) * SCALE).round_ties_even() as i64,
                    (fr * SCALE).round_ties_even() as i64,
                )
            })
            .collect()
    };
    let (xs, ys) = (taps(w, sw), taps(h, sh));
    let raw = src.as_raw();
    let row_stride = sw as usize * 3;
    // Horizontal pass of one source row into fixed-point sums.
    let hpass = |y: usize| -> Vec<i64> {
        let row = &raw[y * row_stride..(y + 1) * row_stride];
        let mut out = Vec::with_capacity(w as usize * 3);
        for &(x0, x1, a0, a1) in &xs {
            for c in 0..3 {
                out.push(row[x0 * 3 + c] as i64 * a0 + row[x1 * 3 + c] as i64 * a1);
            }
        }
        out
    };
    let mut out = RgbImage::new(w, h);
    let buf: &mut [u8] = &mut out;
    let mut cache: Option<(usize, Vec<i64>)> = None;
    for (dy, &(y0, y1, b0, b1)) in ys.iter().enumerate() {
        let s0 = match cache.take() {
            Some((y, v)) if y == y0 => v,
            _ => hpass(y0),
        };
        let s1 = hpass(y1);
        let dst = &mut buf[dy * w as usize * 3..(dy + 1) * w as usize * 3];
        for i in 0..dst.len() {
            // OpenCV's SIMD vertical pass: ((b0*(S0>>4))>>16 + (b1*(S1>>4))>>16 + 2) >> 2.
            let v = (((b0 * (s0[i] >> 4)) >> 16) + ((b1 * (s1[i] >> 4)) >> 16) + 2) >> 2;
            dst[i] = v.clamp(0, 255) as u8;
        }
        cache = Some((y1, s1));
    }
    out
}

/// Ultralytics' TorchNMS.fast_nms with batch_probiou: a box is dropped when any
/// higher-scoring box, kept or not, overlaps it by more than the threshold.
/// `cands` must be sorted by descending score. Returns kept indices in that order.
fn fast_nms_probiou(cands: &[[f32; 6]], iou_threshold: f32) -> Vec<usize> {
    let cov: Vec<(f64, f64, f64)> = cands
        .iter()
        .map(|c| covariance(c[2] as f64, c[3] as f64, c[5] as f64))
        .collect();
    (0..cands.len())
        .filter(|&j| {
            (0..j).all(|i| probiou(&cands[i], cov[i], &cands[j], cov[j]) <= iou_threshold as f64)
        })
        .collect()
}

fn covariance(w: f64, h: f64, r: f64) -> (f64, f64, f64) {
    let (a, b) = (w * w / 12.0, h * h / 12.0);
    let (cos, sin) = (r.cos(), r.sin());
    (
        a * cos * cos + b * sin * sin,
        a * sin * sin + b * cos * cos,
        (a - b) * cos * sin,
    )
}

fn probiou(b1: &[f32; 6], c1: (f64, f64, f64), b2: &[f32; 6], c2: (f64, f64, f64)) -> f64 {
    const EPS: f64 = 1e-7;
    let (x1, y1, x2, y2) = (b1[0] as f64, b1[1] as f64, b2[0] as f64, b2[1] as f64);
    let (a1, bb1, cc1) = c1;
    let (a2, bb2, cc2) = c2;
    let (a, b, c) = (a1 + a2, bb1 + bb2, cc1 + cc2);
    let det = a * b - c * c;
    let t1 = (a * (y1 - y2).powi(2) + b * (x1 - x2).powi(2)) / (det + EPS) * 0.25;
    let t2 = (c * (x2 - x1) * (y1 - y2)) / (det + EPS) * 0.5;
    let t3 = ((det
        / (4.0 * ((a1 * bb1 - cc1 * cc1).max(0.0) * (a2 * bb2 - cc2 * cc2).max(0.0)).sqrt()
            + EPS))
        + EPS)
        .ln()
        * 0.5;
    let bd = (t1 + t2 + t3).clamp(EPS, 80.0);
    let hd = (1.0 - (-bd).exp() + EPS).sqrt();
    1.0 - hd
}

// ---------------------------------------------------------------------------
// Classifiers
// ---------------------------------------------------------------------------

/// Softmax scores and raw logits for one crop, in the model's class order.
pub struct Prediction {
    pub scores: Vec<f32>,
    pub logits: Vec<f32>,
}

impl Prediction {
    pub fn top(&self) -> usize {
        self.scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }
}

/// An image classifier that stretches each crop to a square and applies ImageNet
/// normalisation, like ADC's ConvNeXt order classifier and ResNet-50 species classifiers.
pub struct Classifier {
    session: Mutex<Session>,
    pub input_size: u32,
    pub labels: Vec<String>,
}

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const CHUNK: usize = 32;

impl Classifier {
    pub fn load(path: &Path, labels: Vec<String>, input_size: u32, use_gpu: bool) -> Result<Self> {
        Ok(Self {
            session: Mutex::new(load_session(path, use_gpu)?),
            input_size,
            labels,
        })
    }

    pub fn classify(&self, crops: &[RgbImage]) -> Result<Vec<Prediction>> {
        let s = self.input_size;
        let mut out = Vec::with_capacity(crops.len());
        for chunk in crops.chunks(CHUNK) {
            let mut batch = Array4::<f32>::zeros((chunk.len(), 3, s as usize, s as usize));
            for (n, crop) in chunk.iter().enumerate() {
                let resized = resize_antialiased_f32(crop, s as usize, s as usize);
                for c in 0..3 {
                    for y in 0..s as usize {
                        for x in 0..s as usize {
                            batch[[n, c, y, x]] =
                                (resized[c][y * s as usize + x] - MEAN[c]) / STD[c];
                        }
                    }
                }
            }
            let mut session = self.session.lock().unwrap();
            let outputs =
                session.run(ort::inputs!["images" => TensorRef::from_array_view(&batch)?])?;
            let logits = outputs[0].try_extract_array::<f32>()?;
            for row in logits.outer_iter() {
                let logits: Vec<f32> = row.iter().copied().collect();
                out.push(Prediction {
                    scores: softmax(&logits),
                    logits,
                });
            }
        }
        if out.iter().any(|p| p.scores.len() != self.labels.len()) {
            bail!(
                "model returned a different number of classes than its category map ({})",
                self.labels.len()
            );
        }
        Ok(out)
    }
}

/// Bilinear resize with antialiasing, in f32 without rounding back to 8 bits: the
/// algorithm of torchvision's Resize(antialias=True) (and PIL's BILINEAR), which ADC
/// applies to crops. Returns one plane per channel, values 0..1.
fn resize_antialiased_f32(src: &RgbImage, w: usize, h: usize) -> [Vec<f32>; 3] {
    fn coeffs(in_len: usize, out_len: usize) -> Vec<(usize, Vec<f32>)> {
        let scale = in_len as f64 / out_len as f64;
        let support = scale.max(1.0);
        let ss = 1.0 / support;
        (0..out_len)
            .map(|i| {
                let center = (i as f64 + 0.5) * scale;
                let xmin = ((center - support + 0.5).floor().max(0.0)) as usize;
                let xmax = ((center + support + 0.5).floor() as usize).min(in_len);
                let mut ws: Vec<f64> = (xmin..xmax)
                    .map(|j| (1.0 - ((j as f64 - center + 0.5) * ss).abs()).max(0.0))
                    .collect();
                let total: f64 = ws.iter().sum();
                if total > 0.0 {
                    ws.iter_mut().for_each(|v| *v /= total);
                }
                (xmin, ws.into_iter().map(|v| v as f32).collect())
            })
            .collect()
    }
    let (sw, sh) = (src.width() as usize, src.height() as usize);
    let (cx, cy) = (coeffs(sw, w), coeffs(sh, h));
    let raw = src.as_raw();
    std::array::from_fn(|c| {
        // Horizontal, then vertical, like torchvision's separable implementation.
        let mut tmp = vec![0f32; w * sh];
        for y in 0..sh {
            for (x, (x0, ws)) in cx.iter().enumerate() {
                tmp[y * w + x] = ws
                    .iter()
                    .enumerate()
                    .map(|(k, wt)| raw[(y * sw + x0 + k) * 3 + c] as f32 / 255.0 * wt)
                    .sum();
            }
        }
        let mut out = vec![0f32; w * h];
        for (y, (y0, ws)) in cy.iter().enumerate() {
            for x in 0..w {
                out[y * w + x] = ws
                    .iter()
                    .enumerate()
                    .map(|(k, wt)| tmp[(y0 + k) * w + x] * wt)
                    .sum();
            }
        }
        out
    })
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = x.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.into_iter().map(|v| v / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_rounding() {
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(3.5), 4.0);
        assert_eq!(round_half_even(2.4), 2.0);
    }

    #[test]
    fn letterbox_pads_to_stride() {
        // 4096 x 2160 (a common trap camera size) → 1600 x 844, padded to 864.
        let lb = Letterbox::new(4096, 2160, 1600);
        assert_eq!((lb.new_w, lb.new_h), (1600, 844));
        assert_eq!((lb.out_w, lb.out_h), (1600, 864));
        assert_eq!(lb.top, 10);
    }

    #[test]
    fn identical_boxes_suppress_each_other() {
        let b = [100.0, 100.0, 40.0, 20.0, 0.9, 0.3];
        let mut b2 = b;
        b2[4] = 0.8;
        let far = [500.0, 500.0, 40.0, 20.0, 0.7, 0.3];
        assert_eq!(fast_nms_probiou(&[b, b2, far], 0.7), vec![0, 2]);
    }

    /// A download is kept only when its SHA-256 matches the pinned digest; a mismatch
    /// fails loading and leaves nothing behind in the models folder.
    #[tokio::test]
    async fn downloads_are_verified_against_the_pinned_digest() {
        let app = axum::Router::new().route("/m.json", axum::routing::get(|| async { "{}" }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let dir = std::env::temp_dir().join(format!("antenna-worker-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        const BAD: ModelFile = ModelFile {
            file_name: "m.json",
            sha256: "00",
        };
        let err = ensure_file(&dir, Some(&base), &BAD).await.unwrap_err();
        assert!(err.to_string().contains("expected 00"), "{err}");
        assert!(!dir.join("m.json").exists() && !dir.join("m.part").exists());

        // SHA-256 of "{}".
        const GOOD: ModelFile = ModelFile {
            file_name: "m.json",
            sha256: "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        };
        let (path, _) = ensure_file(&dir, Some(&base), &GOOD).await.unwrap();
        assert_eq!(std::fs::read_to_string(path).unwrap(), "{}");

        // With downloading turned off, a missing file is an error that says how to fix it.
        let err = ensure_file(&dir.join("empty"), None, &GOOD)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("downloading is turned off"),
            "{err}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
