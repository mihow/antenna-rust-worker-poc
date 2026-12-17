//! HTTP server: the v1 processing-service API, plus a local stand-in for Antenna.
//!
//! v1 API, as Antenna calls it in push mode:   GET /info, /livez, /readyz; POST /process
//!
//! Local mode, for trying the worker without an Antenna stack: the browser page at `/`
//! uploads images into an in-memory job, and this server answers the same three
//! job-queue calls Antenna does (`/api/v2/jobs/...`). The worker then drains that
//! queue over HTTP with exactly the code it uses against a real Antenna.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::OnceCell;

use crate::pipeline::{Pipeline, PIPELINE_SLUG};
use crate::schemas::*;
use crate::worker;

/// Antenna's NATS lease (NATS_TASK_TTR): an unanswered task goes back on the queue after this.
const LEASE: Duration = Duration::from_secs(300);

#[derive(Clone)]
pub struct AppState {
    pub pipeline: Arc<OnceCell<Arc<Pipeline>>>,
    pub queue: Arc<Mutex<LocalQueue>>,
    pub http: reqwest::Client,
    /// Base URL the worker uses to fetch uploaded images, e.g. http://127.0.0.1:2000
    pub self_url: String,
}

#[derive(Default)]
pub struct LocalQueue {
    next_job: i64,
    next_image: u64,
    jobs: HashMap<i64, LocalJob>,
    images: HashMap<String, (String, Bytes)>,
}

struct LocalJob {
    tasks: Vec<LocalTask>,
}

struct LocalTask {
    image_id: String,
    name: String,
    leased_until: Option<Instant>,
    result: Option<Value>,
}

impl LocalJob {
    fn available(&self, now: Instant) -> impl Iterator<Item = usize> + '_ {
        self.tasks
            .iter()
            .enumerate()
            .filter(move |(_, t)| t.result.is_none() && t.leased_until.is_none_or(|u| u < now))
            .map(|(i, _)| i)
    }
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/info", get(info))
        .route("/livez", get(|| async { Json(json!({"status": true})) }))
        .route("/readyz", get(readyz))
        .route("/process", post(process))
        .route("/api/v2/jobs/", get(list_jobs))
        .route("/api/v2/jobs/{id}/tasks/", post(reserve_tasks))
        .route("/api/v2/jobs/{id}/result/", post(submit_results))
        .route("/local/jobs", post(create_local_job))
        .route("/local/jobs/{id}", get(local_job_status))
        .route("/local/images/{id}", get(local_image))
        .layer(DefaultBodyLimit::max(1 << 30))
        .with_state(state)
}

fn not_ready() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({"status": [], "detail": "models are still loading"})),
    )
        .into_response()
}

async fn index() -> Html<&'static str> {
    Html(include_str!("../static/index.html"))
}

pub fn service_info(p: &Pipeline) -> ProcessingServiceInfoResponse {
    let config = p.config();
    ProcessingServiceInfoResponse {
        name: "Antenna Rust Worker".into(),
        description: Some(
            "Single-binary processing service on ONNX Runtime: AnyBug detector, insect order filter and global moth classifier."
                .into(),
        ),
        algorithms: config.algorithms.clone(),
        pipelines: vec![config],
    }
}

async fn info(State(s): State<AppState>) -> Response {
    match s.pipeline.get() {
        Some(p) => Json(service_info(p)).into_response(),
        None => not_ready(),
    }
}

async fn readyz(State(s): State<AppState>) -> Response {
    match s.pipeline.get() {
        Some(_) => Json(json!({"status": [PIPELINE_SLUG]})).into_response(),
        None => not_ready(),
    }
}

async fn process(State(s): State<AppState>, Json(req): Json<PipelineRequest>) -> Response {
    let Some(p) = s.pipeline.get() else {
        return not_ready();
    };
    if req.pipeline != PIPELINE_SLUG {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"detail": format!("unknown pipeline {:?}", req.pipeline)})),
        )
            .into_response();
    }
    let start = Instant::now();
    let mut detections = Vec::new();
    let mut errors = Vec::new();
    for img in &req.source_images {
        match worker::process_image(&s.http, p, &img.id, &img.url).await {
            Ok(r) => detections.extend(r.detections),
            Err(e) => errors.push(json!({"image_id": img.id, "error": e})),
        }
    }
    Json(PipelineResultsResponse {
        pipeline: PIPELINE_SLUG.into(),
        total_time: start.elapsed().as_secs_f64(),
        algorithms: Default::default(),
        source_images: req
            .source_images
            .iter()
            .map(|i| SourceImageResponse {
                id: i.id.clone(),
                url: i.url.clone(),
            })
            .collect(),
        detections,
        errors: (!errors.is_empty()).then_some(Value::Array(errors)),
    })
    .into_response()
}

// ---------------------------------------------------------------------------
// Local stand-in for Antenna's job-queue API
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct JobsQuery {
    #[serde(rename = "pipeline__slug__in")]
    pipeline_slugs: Option<String>,
}

async fn list_jobs(
    State(s): State<AppState>,
    Query(q): Query<JobsQuery>,
) -> Json<JobsListResponse> {
    let wanted = q.pipeline_slugs.unwrap_or_default();
    let now = Instant::now();
    let queue = s.queue.lock().unwrap();
    let results = if wanted.split(',').any(|w| w == PIPELINE_SLUG) {
        let mut ids: Vec<i64> = queue
            .jobs
            .iter()
            .filter(|(_, j)| j.available(now).next().is_some())
            .map(|(id, _)| *id)
            .collect();
        ids.sort();
        ids.into_iter()
            .map(|id| JobListItem {
                id,
                pipeline_slug: PIPELINE_SLUG.into(),
            })
            .collect()
    } else {
        vec![]
    };
    Json(JobsListResponse { results })
}

#[derive(Deserialize)]
struct ReserveBody {
    batch_size: usize,
}

async fn reserve_tasks(
    State(s): State<AppState>,
    Path(id): Path<i64>,
    Json(body): Json<ReserveBody>,
) -> Response {
    let now = Instant::now();
    let mut queue = s.queue.lock().unwrap();
    let Some(job) = queue.jobs.get_mut(&id) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let picked: Vec<usize> = job.available(now).take(body.batch_size.max(1)).collect();
    let tasks = picked
        .into_iter()
        .map(|i| {
            let t = &mut job.tasks[i];
            t.leased_until = Some(now + LEASE);
            PipelineProcessingTask {
                id: format!("{id}-{i}"),
                image_id: t.image_id.clone(),
                image_url: format!("{}/local/images/{}", s.self_url, t.image_id),
                reply_subject: Some(format!("local.job.{id}.task.{i}")),
            }
        })
        .collect();
    Json(TasksResponse { tasks }).into_response()
}

#[derive(Deserialize)]
struct ResultsBody {
    results: Vec<PipelineTaskResult>,
}

async fn submit_results(
    State(s): State<AppState>,
    Path(id): Path<i64>,
    Json(body): Json<ResultsBody>,
) -> Response {
    let mut queue = s.queue.lock().unwrap();
    let Some(job) = queue.jobs.get_mut(&id) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let mut queued = 0;
    for r in body.results {
        // Like Antenna, a result is matched to its task only through the echoed reply_subject.
        let idx = r
            .reply_subject
            .rsplit('.')
            .next()
            .and_then(|i| i.parse::<usize>().ok());
        match idx.and_then(|i| job.tasks.get_mut(i)) {
            Some(task) => {
                task.result = Some(serde_json::to_value(&r.result).unwrap_or(Value::Null));
                queued += 1;
            }
            None => tracing::warn!("Result with unknown reply_subject {:?}", r.reply_subject),
        }
    }
    Json(json!({"status": "accepted", "job_id": id, "results_queued": queued})).into_response()
}

async fn create_local_job(State(s): State<AppState>, mut form: Multipart) -> Response {
    let mut files = Vec::new();
    loop {
        match form.next_field().await {
            Ok(Some(field)) => {
                let name = field.file_name().unwrap_or("image").to_owned();
                let ctype = field
                    .content_type()
                    .unwrap_or("application/octet-stream")
                    .to_owned();
                match field.bytes().await {
                    Ok(b) if !b.is_empty() => files.push((name, ctype, b)),
                    Ok(_) => {}
                    Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
                }
            }
            Ok(None) => break,
            Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        }
    }
    if files.is_empty() {
        return (StatusCode::BAD_REQUEST, "no images uploaded").into_response();
    }
    let mut queue = s.queue.lock().unwrap();
    queue.next_job += 1;
    let job_id = queue.next_job;
    let mut tasks = Vec::new();
    for (name, ctype, bytes) in files {
        queue.next_image += 1;
        let image_id = format!("local-{}", queue.next_image);
        queue.images.insert(image_id.clone(), (ctype, bytes));
        tasks.push(LocalTask {
            image_id,
            name,
            leased_until: None,
            result: None,
        });
    }
    queue.jobs.insert(job_id, LocalJob { tasks });
    Json(json!({"job_id": job_id})).into_response()
}

#[derive(Deserialize)]
struct StatusQuery {
    #[serde(default)]
    full: bool,
}

/// Replace each classification's full score and logit arrays (29,176 values for the
/// species model) with the top score, so the page stays light. `?full=true` skips this.
fn slim(mut result: Value) -> Value {
    if let Some(dets) = result.get_mut("detections").and_then(Value::as_array_mut) {
        for det in dets {
            if let Some(cls) = det.get_mut("classifications").and_then(Value::as_array_mut) {
                for c in cls {
                    let top = c["scores"]
                        .as_array()
                        .map(|v| v.iter().filter_map(Value::as_f64).fold(0.0, f64::max));
                    if let Some(obj) = c.as_object_mut() {
                        obj.remove("scores");
                        obj.remove("logits");
                        obj.insert("score".into(), json!(top));
                    }
                }
            }
        }
    }
    result
}

async fn local_job_status(
    State(s): State<AppState>,
    Path(id): Path<i64>,
    Query(q): Query<StatusQuery>,
) -> Response {
    let queue = s.queue.lock().unwrap();
    let Some(job) = queue.jobs.get(&id) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let now = Instant::now();
    let tasks: Vec<Value> = job
        .tasks
        .iter()
        .map(|t| {
            let state = match (&t.result, t.leased_until) {
                (Some(_), _) => "done",
                (None, Some(u)) if u >= now => "processing",
                _ => "queued",
            };
            json!({"image_id": t.image_id, "name": t.name, "url": format!("/local/images/{}", t.image_id), "state": state,
                   "result": t.result.clone().map(|r| if q.full { r } else { slim(r) })})
        })
        .collect();
    Json(json!({"job_id": id, "pipeline": PIPELINE_SLUG, "tasks": tasks})).into_response()
}

async fn local_image(State(s): State<AppState>, Path(id): Path<String>) -> Response {
    let queue = s.queue.lock().unwrap();
    match queue.images.get(&id) {
        Some((ctype, bytes)) => {
            ([(header::CONTENT_TYPE, ctype.clone())], bytes.clone()).into_response()
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}
