# Trusting results from volunteer machines

Research notes, December 2026. Nothing here is implemented yet except the model digests
the worker already reports in `client_info`.

## What was asked

- Processing services authenticate with Antenna.
- A service posts results only to its own projects, unless it runs one of the official
  models; then other projects can use its results too.
- Trust is keyed on the algorithm's identity (a UUID per algorithm).
- Bonus: a signature showing a result came from an unmodified official model.

## The core: authorisation in Antenna (no cryptography needed)

This is the part to build first, and it is ordinary server-side permission work:

1. **Every worker authenticates with a processing-service API key** (`Api-Key <key>`,
   already supported by the pull API). The key belongs to one `ProcessingService`, which
   belongs to one or more projects.
2. **Antenna, not the worker, decides where results go.** Tasks are only handed out for
   jobs the key's service may serve, and `POST /jobs/{id}/result/` already ties a result
   to a job, and so to a project. A worker cannot choose another project.
3. **Official algorithms get a flag** on `Algorithm` (and a UUID, as ADC's `get_key()`
   docstring already plans). A job in project B may only be served by a service from
   project A when every algorithm in the pipeline is official and the service reports
   the official digests for them.
4. **Reuse across projects** (project B using detections A already made) then only
   accepts results whose algorithm is official and whose reporting service passed the
   checks below.

## Knowing which weights ran

The worker sends the SHA-256 of each ONNX file in `client_info.model_sha256`. Antenna
can store the published digest per algorithm and refuse, or mark untrusted, results from
a worker whose digests differ. This is honest-mistake protection (stale or re-exported
weights), not security: a modified worker can report any digest it likes.

## Making cheating detectable: spot-check re-runs (recommended)

The only approach that works on ordinary volunteer hardware today is the one volunteer
computing has used for twenty years: recompute a sample and compare.

- BOINC validates volunteer results by sending the same job to more than one host, and
  lowers replication for hosts with a good record ("adaptive replication").
  ([BOINC job replication](https://github.com/BOINC/boinc/wiki/Job-replication),
  [BOINC paper](https://arxiv.org/pdf/1903.01699))
- For this pipeline the check is cheap. Results carry the box and the full logits for
  each crop, and this branch shows that the same crop gives the same labels on the Rust
  and Python paths. A trusted lab worker can re-classify a random few percent of crops
  (128 px each, milliseconds) and compare the top label and logits within a tolerance.
  Re-running the detector costs one image and checks that boxes were not dropped or
  invented.
- Start each new worker at a high check rate and lower it as it agrees; a mismatch
  marks the worker's recent results untrusted and alerts an admin.

Determinism matters for this: different CPUs, GPUs and ONNX Runtime versions give
slightly different floats, so the comparison must use a tolerance (same top label,
logits within ~1e-3, boxes within a pixel or two), never byte equality.

## Signatures: what they can and cannot prove

| Approach | Proves | Works on volunteer PCs? | Verdict |
|---|---|---|---|
| Sign release binaries and ONNX files (Sigstore/cosign, GitHub artifact attestations with SLSA provenance) | The files we published came from our CI | Yes (verification only) | Do it: cheap, lets users check downloads. Does not prove what ran. ([GitHub artifact attestations](https://docs.github.com/en/actions/concepts/security/artifact-attestations), [attest-build-provenance](https://github.com/actions/attest-build-provenance)) |
| A signing key embedded in the official binary | Nothing reliable: anyone can extract the key from a binary they run | Yes | Don't: gives a false sense of security |
| Per-worker keys (worker signs results with its own key, registered with Antenna) | Which registered worker sent a result; stops tampering in transit and replay | Yes | Useful for accountability and audit, combine with spot checks. The API key over HTTPS already gives most of this. |
| Hardware attestation (TPM measured boot, Apple App Attest, Intel TDX / AMD SEV-SNP VMs, NVIDIA GPU confidential computing) | An unmodified binary ran in an attested environment | Mostly no: needs specific server hardware or OS integration | Possible later for cloud workers, not volunteers |
| Zero-knowledge proofs of inference (zkML: EZKL and newer systems) | This exact model produced this output, verifiable by anyone | No, as far as we can tell: current systems still report proving times far above inference time for models this size (not measured here; see [zkComposer](https://arxiv.org/abs/2607.08095), [JSTprove](https://arxiv.org/html/2510.21024v1)) | Watch, not build |
| Optimistic verification (accept results, allow challenges, re-run on dispute) | Same as spot checks, framed as a protocol ([opp/ai](https://arxiv.org/pdf/2402.15006)) | Yes | This is spot-checking with a name; no blockchain needed |

## Suggested order

1. Project-scoped API keys for processing services; results only land in the job's
   project (mostly there already).
2. Algorithm UUID and an "official" flag; store published ONNX digests; record
   `client_info` (including digests) on each result batch.
3. Spot-check service: re-run a sample of each worker's crops on a trusted worker,
   per-worker trust score, adaptive rate.
4. Cross-project reuse gated on official algorithm + trusted worker.
5. Signed releases (cosign or GitHub attestations) for the binary and ONNX files.
6. Optional per-worker result signing, if an audit trail beyond API keys is wanted.
