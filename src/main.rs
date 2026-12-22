// Antenna Rust worker: a single-binary processing service for Antenna.
// Copyright (C) 2026 Rolnick Lab and contributors
//
// This program is free software: you can redistribute it and/or modify it under the
// terms of the GNU General Public License as published by the Free Software Foundation,
// either version 3 of the License, or (at your option) any later version. See LICENSE.

mod catalog;
mod models;
mod pipeline;
mod schemas;
mod server;
mod worker;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{bail, Result};
use clap::{Args, Parser, Subcommand};
use tokio::sync::OnceCell;

use catalog::Catalog;
use models::Downloads;
use pipeline::Pipeline;

#[derive(Parser)]
#[command(
    version,
    about = "Antenna processing service: AnyBug detector + insect order filter + global moth classifier"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args, Clone)]
struct ModelArgs {
    /// Folder holding the ONNX files and category maps.
    #[arg(long, env = "AMI_MODELS_DIR", default_value = "models")]
    models_dir: PathBuf,
    /// Model catalog to use: a URL or a JSON file. Defaults to the leps.ai catalog the
    /// Lepsnap apps use, then the copy from the last run, then the built-in copy.
    #[arg(long, env = "LEPS_MODEL_CATALOG")]
    catalog: Option<String>,
    /// Folder URL to download missing model files from, instead of the addresses in the
    /// catalog. Pass an empty value (--model-base-url "") to never download, which also
    /// skips asking leps.ai for the catalog.
    #[arg(long, env = "AMI_MODEL_BASE_URL")]
    model_base_url: Option<String>,
    /// Use the GPU execution provider compiled in (build with --features cuda or coreml).
    #[arg(long, env = "AMI_USE_GPU")]
    gpu: bool,
}

impl ModelArgs {
    fn downloads(&self) -> Downloads {
        Downloads::from_base_url(self.model_base_url.as_deref())
    }

    async fn load_catalog(&self) -> Result<Catalog> {
        let offline = self.downloads() == Downloads::Off;
        Catalog::load(self.catalog.as_deref(), &self.models_dir, offline).await
    }
}

/// How to reach Antenna, and who this worker is there.
#[derive(Args, Clone)]
struct AntennaArgs {
    /// Antenna's base URL, without /api/v2, e.g. https://antenna.example.org
    #[arg(long, env = "ANTENNA_API_URL")]
    api_url: String,
    /// A processing-service API key, sent as "Api-Key <key>".
    #[arg(long, env = "ANTENNA_API_KEY")]
    api_key: Option<String>,
    /// A user auth token, sent as "Token <token>".
    #[arg(long, env = "ANTENNA_API_AUTH_TOKEN")]
    token: Option<String>,
    /// Processing service name shown in Antenna. The host name is added in brackets.
    #[arg(
        long,
        env = "ANTENNA_SERVICE_NAME",
        default_value = "Antenna Rust Worker"
    )]
    service_name: String,
}

impl AntennaArgs {
    fn auth_header(&self) -> Result<String> {
        Ok(match (&self.api_key, &self.token) {
            (Some(k), _) => format!("Api-Key {k}"),
            (None, Some(t)) => format!("Token {t}"),
            (None, None) => bail!("give --api-key or --token"),
        })
    }
}

#[derive(Subcommand)]
enum Command {
    /// Serve the v1 API (/info, /process) and the local test page, with a worker
    /// that drains the page's built-in job queue through the Antenna job API.
    Serve {
        #[command(flatten)]
        models: ModelArgs,
        #[arg(long, env = "PORT", default_value_t = 2000)]
        port: u16,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Don't start the in-process worker; another worker can poll this server instead.
        #[arg(long)]
        no_local_worker: bool,
    },
    /// Pull tasks from an Antenna instance and post results back.
    Worker {
        #[command(flatten)]
        models: ModelArgs,
        #[command(flatten)]
        antenna: AntennaArgs,
        /// Register the pipeline with this project before polling. Repeat for more projects.
        #[arg(long = "register-project-id", value_name = "ID")]
        register_project_ids: Vec<u64>,
        #[arg(long, env = "WORKER_BATCH_SIZE", default_value_t = 4)]
        batch_size: usize,
        #[arg(long, env = "WORKER_POLL_INTERVAL_SECONDS", default_value_t = 5.0)]
        poll_interval: f64,
    },
    /// Register the pipeline with Antenna projects, then exit.
    Register {
        #[command(flatten)]
        models: ModelArgs,
        #[command(flatten)]
        antenna: AntennaArgs,
        /// Project to register with. Repeat for more projects.
        #[arg(long = "project", value_name = "ID", required = true)]
        project_ids: Vec<u64>,
    },
    /// List the models in the catalog and whether this app can run them.
    Models {
        #[command(flatten)]
        models: ModelArgs,
    },
    /// Run the pipeline on local image files and print the results as JSON.
    Run {
        #[command(flatten)]
        models: ModelArgs,
        images: Vec<PathBuf>,
    },
}

async fn load(m: &ModelArgs) -> Result<Arc<Pipeline>> {
    let specs = m.load_catalog().await?.pipeline_models()?;
    Ok(Arc::new(
        Pipeline::load(&specs, &m.models_dir, &m.downloads(), m.gpu).await?,
    ))
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                // The TLS verifier logs its own error for each refused connection; the
                // caller already reports it, and a failed catalog request is not an error.
                .unwrap_or_else(|_| "info,ort=warn,rustls_platform_verifier=off".into()),
        )
        .with_writer(std::io::stderr)
        .init();

    match Cli::parse().command {
        Command::Serve {
            models,
            port,
            host,
            no_local_worker,
        } => {
            let self_url = format!("http://127.0.0.1:{port}");
            let state = server::AppState {
                pipeline: Arc::new(OnceCell::new()),
                queue: Arc::new(Mutex::new(Default::default())),
                http: reqwest::Client::new(),
                self_url: self_url.clone(),
            };
            let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await?;
            tracing::info!(
                "Listening on http://{host}:{port} (open it in a browser to try the pipeline)"
            );
            let cell = state.pipeline.clone();
            tokio::spawn(async move {
                match load(&models).await {
                    Ok(p) => {
                        let _ = cell.set(p.clone());
                        tracing::info!("Models loaded; /readyz is green");
                        if !no_local_worker {
                            let cfg = worker::WorkerConfig {
                                api_url: self_url,
                                auth_header: "Token local".into(),
                                batch_size: 1,
                                poll_interval: Duration::from_millis(500),
                            };
                            if let Err(e) = worker::run(cfg, p).await {
                                tracing::error!("Local worker stopped: {e:#}");
                            }
                        }
                    }
                    Err(e) => tracing::error!("Failed to load models: {e:#}"),
                }
            });
            axum::serve(listener, server::router(state))
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                })
                .await?;
        }
        Command::Worker {
            models,
            antenna,
            register_project_ids,
            batch_size,
            poll_interval,
        } => {
            let auth_header = antenna.auth_header()?;
            let pipeline = load(&models).await?;
            if !register_project_ids.is_empty() {
                worker::register(
                    &antenna.api_url,
                    &auth_header,
                    &worker::full_service_name(&antenna.service_name),
                    &register_project_ids,
                    &pipeline,
                )
                .await?;
            }
            let cfg = worker::WorkerConfig {
                api_url: antenna.api_url,
                auth_header,
                batch_size,
                poll_interval: Duration::from_secs_f64(poll_interval),
            };
            worker::run(cfg, pipeline).await?;
        }
        Command::Register {
            models,
            antenna,
            project_ids,
        } => {
            let auth_header = antenna.auth_header()?;
            let pipeline = load(&models).await?;
            worker::register(
                &antenna.api_url,
                &auth_header,
                &worker::full_service_name(&antenna.service_name),
                &project_ids,
                &pipeline,
            )
            .await?;
        }
        Command::Models { models } => {
            for asset in models.load_catalog().await?.assets {
                println!(
                    "{:<12} {:<40} {:<26} {}",
                    asset.kind,
                    asset.id,
                    asset.unavailable_reason().unwrap_or("available"),
                    asset.display_name
                );
            }
        }
        Command::Run { models, images } => {
            let pipeline = load(&models).await?;
            let mut out = Vec::new();
            for path in images {
                let id = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let (p, path2) = (pipeline.clone(), path.clone());
                let detections = tokio::task::spawn_blocking(move || -> Result<_> {
                    let img = image::open(&path2)?.to_rgb8();
                    p.run(&id, &img)
                })
                .await??;
                out.push(serde_json::json!({"image": path, "detections": detections}));
            }
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
    }
    Ok(())
}
