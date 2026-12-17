//! The pull worker: poll Antenna for jobs, reserve tasks, run the pipeline, post results.
//!
//! Same calls as processing_services/minimal/worker and ADC's worker:
//!   GET  /api/v2/jobs/?pipeline__slug__in=..&ids_only=1&incomplete_only=1&dispatch_mode=async_api
//!   POST /api/v2/jobs/{id}/tasks/   {batch_size, client_info}
//!   POST /api/v2/jobs/{id}/result/  {results: [{reply_subject, result}], client_info}
//! The list call doubles as the worker's heartbeat. Each task's reply_subject is
//! echoed back verbatim, or Antenna never acknowledges the task.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::pipeline::{Pipeline, PIPELINE_SLUG};
use crate::schemas::*;

pub struct WorkerConfig {
    pub api_url: String,
    pub auth_header: String,
    pub batch_size: usize,
    pub poll_interval: Duration,
}

pub fn client_info(pipeline: &Pipeline) -> Value {
    json!({
        "hostname": hostname::get().ok().and_then(|h| h.into_string().ok()),
        "software": "antenna-worker-rs",
        "version": env!("CARGO_PKG_VERSION"),
        "platform": format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        "model_sha256": {
            "anybug_mixed_v2_detector": pipeline.digests.detector,
            "insect_order_classifier": pipeline.digests.order,
            "global_species_classifier_aug_2024": pipeline.digests.species,
        },
    })
}

pub async fn fetch_image(http: &reqwest::Client, url: &str) -> Result<image::RgbImage> {
    let bytes = http
        .get(url)
        .send()
        .await?
        .error_for_status()?
        .bytes()
        .await?;
    let img = tokio::task::spawn_blocking(move || image::load_from_memory(&bytes)).await??;
    Ok(img.to_rgb8())
}

/// Fetch, decode and run one image, timing the whole thing like ADC does.
pub async fn process_image(
    http: &reqwest::Client,
    pipeline: &Arc<Pipeline>,
    image_id: &str,
    url: &str,
) -> std::result::Result<PipelineResultsResponse, String> {
    let start = Instant::now();
    let image = fetch_image(http, url)
        .await
        .map_err(|e| format!("Failed to open image: {e:#}"))?;
    let (p, id) = (pipeline.clone(), image_id.to_owned());
    let detections = tokio::task::spawn_blocking(move || p.run(&id, &image))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("Pipeline run failed: {e:#}"))?;
    Ok(PipelineResultsResponse {
        pipeline: PIPELINE_SLUG.into(),
        total_time: start.elapsed().as_secs_f64(),
        algorithms: Default::default(),
        source_images: vec![SourceImageResponse {
            id: image_id.into(),
            url: url.into(),
        }],
        detections,
        errors: None,
    })
}

pub async fn run(cfg: WorkerConfig, pipeline: Arc<Pipeline>) -> Result<()> {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::AUTHORIZATION,
        cfg.auth_header.parse().context("bad auth header")?,
    );
    let http = reqwest::Client::builder()
        .default_headers(headers)
        .timeout(Duration::from_secs(60))
        .build()?;
    let api = cfg.api_url.trim_end_matches('/').to_owned();
    let info = client_info(&pipeline);
    tracing::info!("Polling {api} for {PIPELINE_SLUG} jobs");

    loop {
        let did_work = tokio::select! {
            r = iterate(&http, &api, &cfg, &pipeline, &info) => r.unwrap_or_else(|e| {
                tracing::warn!("Poll iteration failed: {e:#}");
                false
            }),
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("Shutting down");
                return Ok(());
            }
        };
        if !did_work {
            tokio::time::sleep(cfg.poll_interval).await;
        }
    }
}

async fn iterate(
    http: &reqwest::Client,
    api: &str,
    cfg: &WorkerConfig,
    pipeline: &Arc<Pipeline>,
    info: &Value,
) -> Result<bool> {
    let jobs: JobsListResponse = http
        .get(format!("{api}/api/v2/jobs/"))
        .query(&[
            ("pipeline__slug__in", PIPELINE_SLUG),
            ("ids_only", "1"),
            ("incomplete_only", "1"),
            ("dispatch_mode", "async_api"),
        ])
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    let mut did_work = false;
    for job in jobs.results {
        if job.pipeline_slug != PIPELINE_SLUG {
            tracing::warn!(
                "Job {} is for pipeline {}, which this worker does not offer",
                job.id,
                job.pipeline_slug
            );
            continue;
        }
        let resp = http
            .post(format!("{api}/api/v2/jobs/{}/tasks/", job.id))
            .json(&json!({"batch_size": cfg.batch_size, "client_info": info}))
            .send()
            .await?;
        if resp.status() == reqwest::StatusCode::SERVICE_UNAVAILABLE {
            tracing::info!("Task queue temporarily unavailable for job {}", job.id);
            continue;
        }
        let tasks: TasksResponse = resp.error_for_status()?.json().await?;
        if tasks.tasks.is_empty() {
            continue;
        }
        did_work = true;
        let mut results = Vec::with_capacity(tasks.tasks.len());
        for task in &tasks.tasks {
            let body = match process_image(http, pipeline, &task.image_id, &task.image_url).await {
                Ok(r) => TaskResultBody::Ok(Box::new(r)),
                Err(error) => {
                    tracing::warn!("Task error (image_id={}): {error}", task.image_id);
                    TaskResultBody::Err(PipelineResultsError {
                        error,
                        image_id: Some(task.image_id.clone()),
                    })
                }
            };
            results.push(PipelineTaskResult {
                reply_subject: task.reply_subject.clone().unwrap_or_default(),
                result: body,
            });
        }
        let ack: Value = http
            .post(format!("{api}/api/v2/jobs/{}/result/", job.id))
            .json(&json!({"results": results, "client_info": info}))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        tracing::info!(
            "Job {}: processed {} task(s), results_queued={}",
            job.id,
            tasks.tasks.len(),
            ack["results_queued"]
        );
    }
    Ok(did_work)
}
