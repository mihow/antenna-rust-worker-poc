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

Download the binary for your platform from the
[latest release](https://github.com/mihow/antenna-rust-worker-poc/releases/latest), then:

```bash
./antenna-worker serve
# open http://127.0.0.1:2000 and drop in some trap images
```

The first run downloads the models (about 485 MB) into `./models` and checks each file
against the SHA-256 in the [model catalog](#model-catalog). Later runs start from the local copies.
To build from source instead, run `cargo build --release` and use
`./target/release/antenna-worker`.

The page uploads the images into a small in-memory job queue that answers the same job
API Antenna does (`GET /api/v2/jobs/`, `POST /api/v2/jobs/{id}/tasks/`,
`POST /api/v2/jobs/{id}/result/`). The worker drains that queue over HTTP with the same
code it uses against a real Antenna, so the page tests the whole pull contract, not just
the models. Boxes are orange for Lepidoptera (labelled to species) and blue for other
orders. "raw results" shows the exact JSON the worker posted.

![The local test page](docs/local-page.jpg)

Guides:

- [Trying the pipeline with the local test page](docs/local-test-client.md)
- [Pulling jobs from Antenna](docs/antenna-worker.md): tokens, registration, starting a
  job, running the worker as a service

## Commands

| Command | What it does |
|---|---|
| `serve` | v1 push API (`/info`, `/livez`, `/readyz`, `/process`), the local test page and its job queue, and a worker that drains that queue. `--no-local-worker` leaves the queue for another worker. |
| `worker --api-url URL --token TOKEN` | Pull mode against a real Antenna. `--register-project-id ID` registers the pipeline with a project first. |
| `register --api-url URL --token TOKEN --project ID` | Register the pipeline with Antenna projects, then exit. |
| `models` | List the models in the catalog and whether this app can run each one. |
| `run IMAGE...` | Run the pipeline on files and print the detections as JSON. |

Common options: `--models-dir` (default `./models`), `--catalog` (a URL or JSON file to use
as the [model catalog](#model-catalog)), `--model-base-url` (one folder URL to download
missing model files from, instead of the addresses in the catalog; an empty value,
`--model-base-url ""`, turns downloading off), `--gpu` (use the CUDA or CoreML provider compiled in with
`--features cuda` or `--features coreml`).

`client_info` on every task and result call carries the hostname, version, platform and
the SHA-256 of each loaded ONNX file, so Antenna can tell which weights made a result.

## Model catalog

The app takes its models from the leps.ai model catalog, the same `model-catalog.json` the
Lepsnap phone apps use. Each entry lists its builds by platform. This app uses the
`desktop` build and runs the `onnx` runtime; it takes the download address, SHA-256 and
input size from the entry. The pipeline uses three entries: `anybug-mixed-v2`,
`insect-orders-2025` and `global-moths-resnet50`.

The catalog comes from the first of these that has all three:

1. `--catalog` (or `LEPS_MODEL_CATALOG`), a URL or a file. If it cannot be used, the
   program stops.
2. `https://api.leps.ai/v1/models`. **Not live yet**, so today every run logs "Not using
   the model catalog at ..." and goes on to the next step.
3. The copy saved as `model-catalog.json` in the models folder the last time leps.ai
   answered, so the app also works offline.
4. The copy built into the binary, `assets/model-catalog.json`.

A catalog with a lower `catalogVersion` than the built-in copy is not used, unless you
name it with `--catalog`. To refresh the built-in copy from the shared file:

```bash
jq '.assets |= map(select(.platforms.desktop))' path/to/shared/model-catalog.json > assets/model-catalog.json
```

A new catalog can point these entries at new weights. Antenna still sees the same
algorithm keys, so check the SHA-256 in `client_info` to know which weights made a result.
The app does not run classifiers that need padded crops or that output a softmax; it
refuses such an entry instead of giving wrong names.

## Models

The worker reads five files from `--models-dir`:

| File | Source |
|---|---|
| `anybug_mixed_v2.onnx` | exported from ADC's `anybug/detection/Anybug-Mixed-v2-0.pt` |
| `insect_orders_2025.onnx` | exported from `insect_orders/convnext_tiny_in22k_worder0.5_wbinary0.5_run2_checkpoint.pt` |
| `insect_order_category_map.json` | ADC model store, unchanged |
| `global_moths_2024.onnx` | exported from `moths/classification/global_resnet50_20240828_b06d3b3a.pth` |
| `global_category_map_with_names_20240828.json` | ADC model store, unchanged |

All five files are published in the AMI model store, at
`https://object-arbutus.alliancecan.ca/swift/v1/AUTH_3c987b8fc90743469d42899b1fdb48eb/ami-models/onnx/`
(with a `SHA256SUMS` file). The catalog gives the SHA-256 of each file. A downloaded
file that does not match is deleted and the worker stops with an error. A file that you
put in the models folder yourself and that does not match is loaded with a warning, so
you can test a fresh export made with `scripts/export_onnx.py`. The digests are reported
in `/info` and `client_info` either way.

The AnyBug detector weights are by Digital Naturalism Laboratories and are licensed
AGPL-3.0 (model card: https://doi.org/10.5281/zenodo.23929656). The insect order and
global moth classifiers are AMI / Mila models, re-exported to ONNX from the checkpoints
ADC uses.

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

The ONNX Runtime CPU arena is turned off on purpose: with it, memory sat at 1.77 GB and
was no faster.

### Across machines and backends

Measured December 2026 with the same 7 trap images on each machine (550 detections per
pass, 149 of which reach the species classifier), one `/process` request at a time, 3
passes. "Median" and "pass" are steady-state values after the first pass.

| Machine | Backend | Model load | Median per image | Pass of 7 images | Resident memory, after load → after passes |
|---|---|---|---|---|---|
| Intel Core i9-10850K (10 cores), 94 GB RAM, Ubuntu 24.04 | CPU | 3.1 s | 0.43-0.51 s | 9.3-11 s | 650 → 830 MB |
| Same, NVIDIA RTX 3090 | CUDA 13 | 2.9 s | 0.11 s | 2.9 s | 500 → 1,700 MB |
| Apple M3 Pro (11 cores), 18 GB RAM, macOS 27 | CPU | 1.7 s | 0.47 s | 10.5 s | 1,100 → 1,150-1,730 MB |
| Same | CoreML (ML Program) | 7.2 s | 0.62-0.71 s | 7 s | 1,780 → 2,950-3,850 MB |

Time by stage in the last pass (7 images): detector and classifiers took 2.9 s and 6.8 s
on the Linux CPU, 1.0 s and 0.7 s with CUDA, 2.2 s and 7.3 s on the M3 Pro CPU, and 3.1 s
and 3.2 s with CoreML. CoreML halves classifier time but slows the detector. With CUDA
the GPU stayed below 20% busy, so image download and decoding limit throughput there.

Agreement with the Linux CPU run, matching boxes by IoU above 0.5:

| Backend | Identical boxes | Same top order label | Same top species label | Largest top-score difference (order / species) |
|---|---|---|---|---|
| CUDA | 99.6% | 100% | 100% | 0.0013 / 0.015 |
| M3 Pro CPU | 99.8% | 100% | 100% | 0.000005 / 0.000013 |
| M3 Pro CoreML | 99.8% | 100% | 100% | 0.000005 / 0.000061 |

An Intel Mac (Core i7-6700K, 4 cores, 32 GB RAM, AMD Radeon RX 580, macOS 26) ran the
worker with ONNX Runtime 1.32 built from source and gave the same 550 detections per
pass. Its timings are left out: the machine was fully loaded by other work during the
test (load average above 500), so they would not be fair. The CoreML provider on that
machine is not tested yet.

The CUDA run used the CUDA 13 build of ONNX Runtime 1.32 from the `onnxruntime-gpu`
Python wheel, loaded with `--features cuda,dynamic` and `ORT_DYLIB_PATH`, with the CUDA
13 and cuDNN 9 libraries from the `nvidia-*` wheels on `LD_LIBRARY_PATH`.

## Platforms

Pre-built ONNX Runtime libraries are downloaded at build time (by the `ort` crate) for:
Linux x86_64 and aarch64 (CPU, or CUDA 13 + TensorRT with `--features cuda`), macOS on
Apple silicon (CPU and CoreML), and Windows x86_64 and arm64 (CPU and DirectML; CUDA 13
on x86_64). The list is `ort-sys`'s download table for ONNX Runtime 1.31. Intel Macs have no pre-built library: build ONNX Runtime from source
(`./build.sh --config Release --build_shared_lib --use_coreml` in an ONNX Runtime 1.32
checkout; with CMake 4 add `--cmake_extra_defines CMAKE_POLICY_VERSION_MINIMUM=3.5`,
about 75 minutes on 4 cores), then build this worker with `--features dynamic,coreml` and
set `ORT_DYLIB_PATH` to the resulting `libonnxruntime.dylib`. The
workflow in `.github/workflows/build.yml` builds and tests Linux x86_64 and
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
