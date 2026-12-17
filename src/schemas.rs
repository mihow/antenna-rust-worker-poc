//! Wire types for the Antenna processing-service contract.
//!
//! Field-for-field mirror of `ami/ml/schemas.py`. Both the v1 push API (`POST /process`)
//! and the v2 pull API (`/jobs/{id}/tasks/`, `/jobs/{id}/result/`) use these.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BoundingBox {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlgorithmReference {
    pub name: String,
    pub key: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationResponse {
    pub classification: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<String>>,
    pub scores: Vec<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logits: Option<Vec<f32>>,
    pub inference_time: Option<f64>,
    pub algorithm: AlgorithmReference,
    pub terminal: bool,
    /// Naive local time, as Antenna runs with USE_TZ = False.
    pub timestamp: chrono::NaiveDateTime,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionResponse {
    pub source_image_id: String,
    pub bbox: Option<BoundingBox>,
    pub inference_time: Option<f64>,
    pub algorithm: AlgorithmReference,
    pub timestamp: chrono::NaiveDateTime,
    pub crop_image_url: Option<String>,
    pub classifications: Vec<ClassificationResponse>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceImageRequest {
    pub id: String,
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceImageResponse {
    pub id: String,
    pub url: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PipelineRequest {
    pub pipeline: String,
    pub source_images: Vec<SourceImageRequest>,
    /// Accepted for contract parity; existing detections are not reused yet.
    #[allow(dead_code)]
    #[serde(default)]
    pub detections: Option<Vec<Value>>,
    #[allow(dead_code)]
    #[serde(default)]
    pub config: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineResultsResponse {
    pub pipeline: String,
    pub total_time: f64,
    #[serde(default)]
    pub algorithms: serde_json::Map<String, Value>,
    pub source_images: Vec<SourceImageResponse>,
    pub detections: Vec<DetectionResponse>,
    #[serde(default)]
    pub errors: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineResultsError {
    pub error: String,
    pub image_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TaskResultBody {
    Ok(Box<PipelineResultsResponse>),
    Err(PipelineResultsError),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineTaskResult {
    pub reply_subject: String,
    pub result: TaskResultBody,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineProcessingTask {
    pub id: String,
    pub image_id: String,
    pub image_url: String,
    pub reply_subject: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobListItem {
    pub id: i64,
    pub pipeline_slug: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct JobsListResponse {
    #[serde(default)]
    pub results: Vec<JobListItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TasksResponse {
    #[serde(default)]
    pub tasks: Vec<PipelineProcessingTask>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlgorithmCategoryMapResponse {
    pub data: Vec<Value>,
    pub labels: Vec<String>,
    pub version: Option<String>,
    pub description: Option<String>,
    pub uri: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlgorithmConfigResponse {
    pub name: String,
    pub key: String,
    pub description: Option<String>,
    pub task_type: Option<String>,
    pub version: i32,
    pub version_name: Option<String>,
    pub uri: Option<String>,
    pub category_map: Option<AlgorithmCategoryMapResponse>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineConfigResponse {
    pub name: String,
    pub slug: String,
    pub version: i32,
    pub description: Option<String>,
    pub algorithms: Vec<AlgorithmConfigResponse>,
    pub stages: Vec<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessingServiceInfoResponse {
    pub name: String,
    pub description: Option<String>,
    pub pipelines: Vec<PipelineConfigResponse>,
    pub algorithms: Vec<AlgorithmConfigResponse>,
}
