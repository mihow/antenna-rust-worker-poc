# Antenna Rust worker

A single-binary processing service for Antenna, built on ONNX Runtime. It offers one
pipeline, `anybug_mixed_v2_global_moths_2024`, with the same stages, algorithm keys and
result format as the AMI Data Companion (ADC) pipeline of that name:

1. **AnyBug Mixed v2.0 Detector** (`anybug_mixed_v2_detector`): YOLO26s oriented boxes at
   1600 px, turned into straight boxes the way ADC does it.
2. **Insect Order Classifier** (`insect_order_classifier`): 16 orders. Detections that
   are not Lepidoptera are returned with their order, marked non-terminal.
3. **Global Species Classifier - Aug 2024** (`global_species_classifier_aug_2024`):
   29,176 species, run on the Lepidoptera only, terminal.

No Python or PyTorch is needed at run time.

## Try it locally

```bash
cargo build --release
./target/release/antenna-worker serve --models-dir ./models
# open http://127.0.0.1:2000 and drop in some trap images
```

The page uploads the images into a small in-memory job queue that answers the same job
API Antenna does (`GET /api/v2/jobs/`, `POST /api/v2/jobs/{id}/tasks/`,
`POST /api/v2/jobs/{id}/result/`). The worker drains that queue over HTTP with the same
code it uses against a real Antenna, so the page tests the whole pull contract, not just
the models. Boxes are orange for Lepidoptera (labelled to species) and blue for other
orders. "raw results" shows the exact JSON the worker posted.

![The local test page](docs/local-page.jpg)

## Commands

| Command | What it does |
|---|---|
| `serve` | v1 push API (`/info`, `/livez`, `/readyz`, `/process`), the local test page and its job queue, and a worker that drains that queue. `--no-local-worker` leaves the queue for another worker. |
| `worker --api-url URL --api-key KEY` | Pull mode against a real Antenna. Sends `Authorization: Api-Key KEY` (or `--token` for `Token ...`). |
| `run IMAGE...` | Run the pipeline on files and print the detections as JSON. |

Common options: `--models-dir` (default `./models`), `--model-base-url` (download missing
files from that folder URL), `--gpu` (use the CUDA or CoreML provider compiled in with
`--features cuda` or `--features coreml`).

`client_info` on every task and result call carries the hostname, version, platform and
the SHA-256 of each loaded ONNX file, so Antenna can tell which weights made a result.

## Models

The worker reads five files from `--models-dir`:

| File | Source |
|---|---|
| `anybug_mixed_v2.onnx` | exported from ADC's `anybug/detection/Anybug-Mixed-v2-0.pt` |
| `insect_orders_2025.onnx` | exported from `insect_orders/convnext_tiny_in22k_worder0.5_wbinary0.5_run2_checkpoint.pt` |
| `insect_order_category_map.json` | ADC model store, unchanged |
| `global_moths_2024.onnx` | exported from `moths/classification/global_resnet50_20240828_b06d3b3a.pth` |
| `global_category_map_with_names_20240828.json` | ADC model store, unchanged |

The ONNX files are not hosted yet. Make them once with `scripts/export_onnx.py` (it
prints the SHA-256 of each file; `src/models.rs` pins the digests of the published
export, and a different file loads with a warning).

## Parity with ADC

Measured on 5 production captures (4096×2160, 4032×3024 and 9152×6944) against a script
that follows ADC's code (Ultralytics `.pt` predict, then timm models on tensor crops):

- Detections: the same number on every image (314 in total), each matched one to one.
- Boxes: 170 of 314 (54%) identical to the pixel, including all 9 on the iPhone image;
  the rest differ by one pixel. The ONNX model itself matches PyTorch to 1e-4 on the same
  input tensor; the gap is the letterbox resize, which copies OpenCV's fixed-point
  `INTER_LINEAR` but still differs from `cv2.resize` on ~0.5% of pixels.
- Labels: on the 170 identical boxes, all 170 order labels and all 46 species labels are
  identical. Over all detections, 296 of 314 order labels (94%) and 71 of 77 species
  labels (92%) agree; the disagreements are crops shifted by that one pixel.

## Speed and memory

Measured December 2026 in a 4-core cloud container, CPU only: the real ADC API
(`uvicorn trapdata.api.api:app`, `AMI_PIPELINES=anybug_mixed_v2_global_moths_2024`) and
this worker's `serve`, each sent the same 25 images one `/process` request at a time
(the 5 production captures above plus ADC's 20 test images).

| | ADC (PyTorch) | Rust worker (ONNX Runtime) |
|---|---|---|
| Time per pass of 25 images | 59-62 s | 15-20 s |
| Median per image | 2.1-2.2 s | 0.5-0.6 s |
| Detections per pass | 532 | 532 |
| Resident memory after loading | 1,266 MB | 645 MB |
| Resident memory under load | 1,472 MB, flat over 4 passes | 834 MB, flat over 10 passes (250 images) |

GPU builds are not measured yet. The ONNX Runtime CPU arena is turned off on purpose:
with it, memory sat at 1.77 GB and was no faster.

## Platforms

Pre-built ONNX Runtime libraries are downloaded at build time (by the `ort` crate) for:
Linux x86_64 and aarch64 (CPU, or CUDA 13 + TensorRT with `--features cuda`), macOS on
Apple silicon (CPU and CoreML), and Windows x86_64 and arm64 (CPU and DirectML; CUDA 13
on x86_64). The list is `ort-sys`'s download table for ONNX Runtime 1.31. Intel Macs have no pre-built library and would need
ONNX Runtime built from source. Only the Linux x86_64 build has been run so far; the
workflow in `.github/workflows/build.rust-worker.yml` builds and tests Linux x86_64 and
aarch64, macOS arm64 with CoreML, and Windows x86_64 on each change.

## Where planned features fit

Not built yet. The design write-up is in the research doc (sections 10 and 11); these are
the places in this code each one touches.

- **Results written to signed object-store URLs.** If a task carries an upload URL, the
  worker PUTs the full result there and posts only `{reply_subject, url}` to Antenna.
  That change is confined to `worker::iterate`, where each `PipelineTaskResult` is built.
- **Returned vectors.** Export each classifier with a second output (the pooled features
  before the last layer) in `scripts/export_onnx.py`; `Classifier::classify` already
  holds the session output and would return the features beside the logits. Vectors are
  large, so they belong in the uploaded object rather than inline JSON.
- **Species lists for class masking.** The list (inline or a URL, cached by ETag) maps to
  class indices through the category map; `Classifier::classify` sets the logits of
  excluded classes to minus infinity before the softmax. Results should say which list
  was applied, so masked and unmasked runs are not mixed up.

Things ADC does that this worker does not do yet: reuse detections sent in a
`/process` request, `config` parameters, registering pipelines with a project
(`POST /projects/{id}/pipelines/`), and other pipelines.

## Licence

GPL-3.0-or-later (see `LICENSE`). The AnyBug weights are AGPL-3.0, as their checkpoint
metadata states, and are distributed separately; GPLv3 section 13 allows the two to be
used together.

See `docs/trust-and-signing.md` for how results from volunteer machines could be trusted.
