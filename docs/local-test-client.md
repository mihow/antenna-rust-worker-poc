# Trying the pipeline with the local test page

The worker binary has a small web page built in. You drop trap images on it, and the
worker runs the full pipeline (detector, order classifier, species classifier) on them
and draws the results. Nothing is sent anywhere except the model download on the
first run.

## Start it

1. Download the binary for your platform from the
   [releases page](https://github.com/mihow/antenna-rust-worker-poc/releases/latest).
2. On macOS, remove the download quarantine flag first:
   `xattr -d com.apple.quarantine antenna-worker-macos-arm64`.
3. Make it executable and start the server:

   ```bash
   chmod +x antenna-worker-linux-x86_64
   ./antenna-worker-linux-x86_64 serve
   ```

4. Open http://127.0.0.1:2000 in a browser.

On the first run the worker downloads the five model files (about 485 MB) into
`./models`, next to where you started it, and checks each one against the SHA-256
in the [model catalog](../README.md#model-catalog). The status in the page header says "loading models…" until they are ready,
then "models loaded". Later runs use the local copies and start in a few seconds.

Useful options:

| Option | What it does |
|---|---|
| `--port 2001` | Listen on another port (default 2000, or the `PORT` variable). |
| `--host 0.0.0.0` | Accept connections from other machines. The default, `127.0.0.1`, accepts only this machine. |
| `--models-dir PATH` | Keep the models somewhere else (default `./models`). |
| `--catalog PATH_OR_URL` | Use this model catalog instead of the leps.ai one. |
| `--model-base-url ""` | Never download; fail if a model file is missing. |
| `--gpu` | Use the GPU: CUDA with the Linux CUDA build, CoreML on macOS. |

## Use the page

1. Drop images on the box, or click "choose files". JPEG, PNG, TIFF and WebP work.
2. Click **Process**.
3. Each image appears as a card when it is done, newest first.

On each card:

- **Orange boxes** are moths and butterflies (Lepidoptera). The label is the species
  from the Global Species Classifier.
- **Blue boxes** are other insects. The label is the insect order.
- **The percentage** is the classifier's score for that label. Hover over a box to see
  the label and, for a moth, the order classifier's Lepidoptera score too.
- The line under the image name gives the number of detections, how many are
  Lepidoptera, and the time the image took.

The line above the cards links to **raw results**: the exact JSON the worker posted
for each image, in the same format Antenna receives. `/info` in the header shows the
pipeline description, its algorithms and the SHA-256 of each model file.

## How the page works

The page does not call the models directly. It uploads the images into a small
in-memory job queue that answers the same job API as Antenna
(`GET /api/v2/jobs/`, `POST /api/v2/jobs/{id}/tasks/`, `POST /api/v2/jobs/{id}/result/`).
A worker inside the same process pulls tasks from that queue over HTTP, with the same
code it uses against a real Antenna. So a working page also tests the pull contract,
not only the models.

To test a separate worker against the page, start the server without its own worker
and point a second process at it:

```bash
./antenna-worker serve --no-local-worker
# in another terminal; the local queue accepts any token
./antenna-worker worker --api-url http://127.0.0.1:2000 --token local
```

## Without a browser

`run` processes files and prints the results as JSON:

```bash
./antenna-worker run image1.jpg image2.jpg > results.json
```

The server also offers the v1 push API that Antenna uses for synchronous processing
services: `/info`, `/livez`, `/readyz` and `/process`.

## Troubleshooting

| What you see | What to do |
|---|---|
| "loading models…" does not change | Look at the terminal. The first run prints download progress every 50 MB. `curl http://127.0.0.1:2000/readyz` answers 200 when the models are loaded. |
| `Address already in use` | Another program uses port 2000. Start with `--port 2001`. |
| macOS says the app "cannot be opened" or is "damaged" | Run `xattr -d com.apple.quarantine` on the binary, or right-click it in Finder and choose Open once. |
| `Downloaded ... has SHA-256 ..., expected ...` | The download was damaged or the store changed. The bad file is deleted; run again. If it repeats, report it. |
| `... is missing from models and downloading is turned off` | You passed `--model-base-url ""`. Copy the model files into the models folder, or remove that option. |
| `GLIBC_2.38 not found` (Linux) | The Linux binaries need Ubuntu 24.04, Debian 13 or newer. Build from source on older systems. |
| A card shows "Failed to open image" | The file is not an image the decoder knows, or it is damaged. |
