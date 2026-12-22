# Pulling jobs from Antenna

In worker mode the binary connects to an Antenna server, registers its pipeline with
one or more projects, and then processes images for that pipeline's jobs. It needs no
open port: it only makes outgoing HTTPS requests, so it can run behind a firewall or on
a laptop. This is the same "async API" contract that the AMI Data Companion (ADC) worker
uses, and the two can serve the same jobs side by side.

The steps below were tested against a local Antenna development stack. Replace
`https://antenna.example.org` with your Antenna server.

## 1. Get an auth token

The worker signs every request with a user's auth token (`Authorization: Token ...`).
Use an account that is a member of the projects the worker should serve.

```bash
curl -s -X POST https://antenna.example.org/api/v2/auth/token/login/ \
  -H 'Content-Type: application/json' \
  -d '{"email": "you@example.org", "password": "..."}'
# {"auth_token": "..."}
```

Keep the token in an environment file, not on the command line:

```bash
# antenna-worker.env
ANTENNA_API_URL=https://antenna.example.org
ANTENNA_API_AUTH_TOKEN=<the auth_token value>
```

`--api-key` (sent as `Api-Key ...`) is reserved for per-service API keys. Antenna does
not issue those yet, so use a token.

## 2. Register the pipeline with a project

Registration tells a project that this processing service offers the pipeline
`anybug_mixed_v2_global_moths_2024`, so the project can start jobs with it. It sends
the same request as ADC's `ami worker register`:
`POST /api/v2/projects/{id}/pipelines/` with the service name and the pipeline
description from `/info`.

```bash
set -a && source antenna-worker.env && set +a
./antenna-worker register --project 12
# Registered anybug_mixed_v2_global_moths_2024 as "Antenna Rust Worker (my-host)" with project 12 ...
```

- Repeat `--project` for more projects.
- The service name defaults to "Antenna Rust Worker". Change it with `--service-name`
  or `ANTENNA_SERVICE_NAME`. The host name is added in brackets, as ADC does, so each
  machine shows up as its own processing service.
- Registering again is safe. Antenna reuses the pipeline and service with the same names.
- A refused request stops the command with Antenna's answer, for example
  `Registering with project 12 failed (404 Not Found): {"detail":"Not found."}` when
  the project does not exist or the account cannot see it.

The model files must be present (or downloadable), because the pipeline description
includes the SHA-256 of each model.

`worker --register-project-id 12` registers before it starts polling, so one command
does both.

## 3. Start a job in Antenna

A job is sent to pull workers like this one when its dispatch mode is **async_api**.
Antenna picks that mode for new jobs in projects that have the
`async_pipeline_workers` feature flag on; other projects send jobs to push (v1 API)
services instead.

In the Antenna web app, open the project, go to **Jobs**, create a job, choose the
pipeline "Global Species Classifier with AnyBug Mixed v2 Detector" and a capture
collection, and start it. On a development stack you can also start one from the
command line:

```bash
docker compose exec django python manage.py test_ml_job_e2e \
  --project 12 --collection 34 \
  --pipeline anybug_mixed_v2_global_moths_2024 --dispatch-mode async_api
```

That command waits and prints the job's progress, with the number of captures,
detections and classifications saved at the end.

## 4. Run the worker

```bash
set -a && source antenna-worker.env && set +a
./antenna-worker worker --register-project-id 12
```

The worker loads the models (downloading them on the first run), then repeats:

1. `GET /api/v2/jobs/?pipeline__slug__in=anybug_mixed_v2_global_moths_2024&ids_only=1&incomplete_only=1&dispatch_mode=async_api`
   lists the jobs that need this pipeline. This call is also the worker's heartbeat.
2. `POST /api/v2/jobs/{id}/tasks/` reserves up to `--batch-size` images.
3. The worker downloads each image, runs the pipeline and
   `POST /api/v2/jobs/{id}/result/` sends the results back.
4. When there was nothing to do, it waits `--poll-interval` seconds.

A typical log line: `Job 3532: processed 10 task(s), results_queued=10`.
Press Ctrl+C to stop.

| Option | Variable | Default | Meaning |
|---|---|---|---|
| `--api-url` | `ANTENNA_API_URL` | (required) | Antenna's base URL, without `/api/v2`. |
| `--token` | `ANTENNA_API_AUTH_TOKEN` | | User auth token. |
| `--register-project-id` | | | Register with this project first. Repeat for more. |
| `--service-name` | `ANTENNA_SERVICE_NAME` | Antenna Rust Worker | Name shown in Antenna. |
| `--batch-size` | `WORKER_BATCH_SIZE` | 4 | Images reserved per request. |
| `--poll-interval` | `WORKER_POLL_INTERVAL_SECONDS` | 5 | Seconds to wait when no work was found. |
| `--models-dir` | `AMI_MODELS_DIR` | `./models` | Where the model files are. |
| `--catalog` | `LEPS_MODEL_CATALOG` | leps.ai, then the built-in copy | Model catalog to use, a URL or a JSON file. See [Model catalog](../README.md#model-catalog). |
| `--model-base-url` | `AMI_MODEL_BASE_URL` | the addresses in the catalog | One folder URL to download missing models from. Empty turns downloading off. |
| `--gpu` | `AMI_USE_GPU` | off | Use CUDA (Linux CUDA build) or CoreML (macOS). |

### Task leases

When the worker reserves images, Antenna holds them for this worker for a fixed time
(the server's `NATS_TASK_TTR` setting, 300 seconds by default). If no result arrives
in that time, Antenna gives the images to the next worker that asks. Pick a batch
size that the machine finishes well within that time. On a laptop CPU the pipeline
takes about half a second to a few seconds per image, plus the image download.

### What the worker reports

Every reservation and result request carries `client_info`:

```json
{
  "hostname": "my-host",
  "software": "antenna-worker-rs",
  "version": "0.1.1",
  "platform": "linux-x86_64",
  "model_sha256": {
    "anybug_mixed_v2_detector": "06ae3852...",
    "insect_order_classifier": "007d2388...",
    "global_species_classifier_aug_2024": "e120b4c6..."
  }
}
```

Antenna can use it to tell which machine and which exact weights made a result.

## Running it as a service

### Linux (systemd)

```ini
# /etc/systemd/system/antenna-worker.service
[Unit]
Description=Antenna Rust worker
After=network-online.target
Wants=network-online.target

[Service]
User=antenna-worker
WorkingDirectory=/opt/antenna-worker
EnvironmentFile=/opt/antenna-worker/antenna-worker.env
ExecStart=/opt/antenna-worker/antenna-worker worker --register-project-id 12
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now antenna-worker
journalctl -u antenna-worker -f
```

The models download into `/opt/antenna-worker/models` on the first start.

### macOS (launchd)

launchd does not read environment files, so put the variables in the plist.

```xml
<!-- ~/Library/LaunchAgents/org.example.antenna-worker.plist -->
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>org.example.antenna-worker</string>
  <key>WorkingDirectory</key><string>/Users/you/antenna-worker</string>
  <key>ProgramArguments</key>
  <array>
    <string>/Users/you/antenna-worker/antenna-worker-macos-arm64</string>
    <string>worker</string>
    <string>--register-project-id</string><string>12</string>
    <string>--gpu</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>ANTENNA_API_URL</key><string>https://antenna.example.org</string>
    <key>ANTENNA_API_AUTH_TOKEN</key><string>...</string>
  </dict>
  <key>KeepAlive</key><true/>
  <key>StandardErrorPath</key><string>/Users/you/antenna-worker/worker.log</string>
</dict>
</plist>
```

```bash
chmod 600 ~/Library/LaunchAgents/org.example.antenna-worker.plist
launchctl load ~/Library/LaunchAgents/org.example.antenna-worker.plist
tail -f ~/antenna-worker/worker.log
```

## Logs

The worker logs to standard error. Set `RUST_LOG` to change the detail, for example
`RUST_LOG=debug` or `RUST_LOG=info,antenna_worker::pipeline=warn` to hide the
per-image lines.

## Limitations

- One pipeline only: `anybug_mixed_v2_global_moths_2024`.
- Images are processed one at a time within a batch.
- A failed poll is logged and retried at the next interval; there is no back-off yet.
- Results are posted to Antenna in the request body. Writing them to signed
  object-store URLs is planned, not built.
- Only user tokens work today; per-service API keys need Antenna support first.
