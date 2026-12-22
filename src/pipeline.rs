//! The one pipeline this worker offers: `anybug_mixed_v2_global_moths_2024`.
//!
//! Same stages, algorithm keys and routing as ADC's `_anybug_species_pipeline`
//! (trapdata/api/pipelines.py): detect any arthropod, classify each detection to
//! one of 16 orders, return non-Lepidoptera with their order (non-terminal), and
//! classify Lepidoptera to species (terminal).

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use image::RgbImage;
use serde_json::json;

use crate::catalog::PipelineModels;
use crate::models::{self, Classifier, Downloads, Prediction, YoloObbDetector};
use crate::schemas::*;

pub const PIPELINE_SLUG: &str = "anybug_mixed_v2_global_moths_2024";
const PASS_LABEL: &str = "Lepidoptera";

const MODEL_STORE: &str = "https://object-arbutus.alliancecan.ca/swift/v1/AUTH_3c987b8fc90743469d42899b1fdb48eb/ami-models/";

pub struct ModelDigests {
    pub detector: String,
    pub order: String,
    pub species: String,
}

pub struct Pipeline {
    detector: YoloObbDetector,
    order: Classifier,
    species: Classifier,
    pub digests: ModelDigests,
}

fn detector_ref() -> AlgorithmReference {
    AlgorithmReference {
        name: "AnyBug Mixed v2.0 Detector".into(),
        key: "anybug_mixed_v2_detector".into(),
    }
}
fn order_ref() -> AlgorithmReference {
    AlgorithmReference {
        name: "Insect Order Classifier".into(),
        key: "insect_order_classifier".into(),
    }
}
fn species_ref() -> AlgorithmReference {
    AlgorithmReference {
        name: "Global Species Classifier - Aug 2024".into(),
        key: "global_species_classifier_aug_2024".into(),
    }
}

fn now() -> chrono::NaiveDateTime {
    chrono::Local::now().naive_local()
}

impl Pipeline {
    pub async fn load(
        specs: &PipelineModels,
        models_dir: &Path,
        downloads: &Downloads,
        use_gpu: bool,
    ) -> Result<Self> {
        let get = |file| models::ensure_file(models_dir, downloads, file);
        let (det_path, det_sha) = get(&specs.detector.file).await?;
        let (ord_path, ord_sha) = get(&specs.order.file).await?;
        let (ord_labels, _) = get(specs.order.labels_file()?).await?;
        let (sp_path, sp_sha) = get(&specs.species.file).await?;
        let (sp_labels, _) = get(specs.species.labels_file()?).await?;
        let (det_size, ord_size, sp_size) = (
            specs.detector.input_size,
            specs.order.input_size,
            specs.species.input_size,
        );
        tokio::task::spawn_blocking(move || {
            Ok(Self {
                detector: YoloObbDetector::load(&det_path, det_size, use_gpu)?,
                order: Classifier::load(
                    &ord_path,
                    models::load_labels(&ord_labels)?,
                    ord_size,
                    use_gpu,
                )?,
                species: Classifier::load(
                    &sp_path,
                    models::load_labels(&sp_labels)?,
                    sp_size,
                    use_gpu,
                )?,
                digests: ModelDigests {
                    detector: det_sha,
                    order: ord_sha,
                    species: sp_sha,
                },
            })
        })
        .await?
    }

    /// Run every stage on one decoded image and return the detections to report.
    pub fn run(&self, image_id: &str, image: &RgbImage) -> Result<Vec<DetectionResponse>> {
        let t = Instant::now();
        let boxes = self.detector.detect(image)?;
        let det_time = t.elapsed().as_secs_f64();
        let per_det = if boxes.is_empty() {
            det_time
        } else {
            det_time / boxes.len() as f64
        };
        tracing::info!(
            "{PIPELINE_SLUG}: found {} detections in {:.2}s",
            boxes.len(),
            det_time
        );

        let crops: Vec<RgbImage> = boxes
            .iter()
            .map(|b| {
                image::imageops::crop_imm(image, b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1).to_image()
            })
            .collect();
        let mut detections: Vec<DetectionResponse> = boxes
            .iter()
            .map(|b| DetectionResponse {
                source_image_id: image_id.to_owned(),
                bbox: Some(BoundingBox {
                    x1: b.x1 as f64,
                    y1: b.y1 as f64,
                    x2: b.x2 as f64,
                    y2: b.y2 as f64,
                }),
                inference_time: Some(per_det),
                algorithm: detector_ref(),
                timestamp: now(),
                crop_image_url: None,
                classifications: vec![],
            })
            .collect();

        // Stage 2: order filter.
        let t = Instant::now();
        let orders = self.order.classify(&crops)?;
        let per = t.elapsed().as_secs_f64() / crops.len().max(1) as f64;
        let mut passed = Vec::new();
        for (i, p) in orders.into_iter().enumerate() {
            let label = self.order.labels[p.top()].clone();
            detections[i].classifications.push(classification(
                label.clone(),
                p,
                per,
                order_ref(),
                false,
            ));
            if label == PASS_LABEL {
                passed.push(i);
            }
        }
        tracing::info!(
            "{PIPELINE_SLUG}: {} of {} detections passed the filter [{PASS_LABEL}]",
            passed.len(),
            crops.len()
        );

        // Stage 3: terminal species classifier, on the Lepidoptera only.
        if !passed.is_empty() {
            let t = Instant::now();
            let lep_crops: Vec<RgbImage> = passed.iter().map(|&i| crops[i].clone()).collect();
            let species = self.species.classify(&lep_crops)?;
            let per = t.elapsed().as_secs_f64() / lep_crops.len() as f64;
            for (&i, p) in passed.iter().zip(species) {
                let label = self.species.labels[p.top()].clone();
                detections[i].classifications.push(classification(
                    label,
                    p,
                    per,
                    species_ref(),
                    true,
                ));
            }
        }
        Ok(detections)
    }

    pub fn config(&self) -> PipelineConfigResponse {
        PipelineConfigResponse {
            name: "Global Species Classifier - Aug 2024 with AnyBug Mixed v2 Detector".into(),
            slug: PIPELINE_SLUG.into(),
            version: 1,
            description: Some(
                "Finds any insect with the AnyBug Mixed v2 detector, then classifies each detection to one of \
                 16 insect orders. Moths and butterflies (Lepidoptera) are identified to species with the \
                 Global Species Classifier - Aug 2024; other insects are returned with their order."
                    .into(),
            ),
            algorithms: vec![
                algorithm_config(
                    detector_ref(),
                    "localization",
                    "Finds every arthropod in a photo as one class, 'creature'. Anybug-Mixed-v2-0 is a YOLO26s \
                     oriented-box model, trained at 1600 px on light-trap sheets, sticky cards, trays and close-up \
                     nature photos by Digital Naturalism Laboratories and collaborators.",
                    Some("https://doi.org/10.5281/zenodo.23929656".into()),
                    &self.digests.detector,
                    &["creature".to_string()],
                    "SPECIES",
                    None,
                ),
                algorithm_config(
                    order_ref(),
                    "classification",
                    "ConvNeXt-T based insect order classifier for 16 classes trained by Mila in January 2025",
                    Some(format!("{MODEL_STORE}insect_orders/convnext_tiny_in22k_worder0.5_wbinary0.5_run2_checkpoint.pt")),
                    &self.digests.order,
                    &self.order.labels,
                    "ORDER",
                    Some(format!("{MODEL_STORE}insect_orders/insect_order_category_map.json")),
                ),
                algorithm_config(
                    species_ref(),
                    "classification",
                    "Trained on August 28th, 2024 for 29,176 species. \
                     https://wandb.ai/moth-ai/global-moth-classifier/runs/h0cuqrbc/overview",
                    Some(format!("{MODEL_STORE}moths/classification/global_resnet50_20240828_b06d3b3a.pth")),
                    &self.digests.species,
                    &self.species.labels,
                    "SPECIES",
                    Some(format!("{MODEL_STORE}moths/classification/global_category_map_with_names_20240828.json")),
                ),
            ],
            stages: vec![],
        }
    }
}

fn classification(
    label: String,
    p: Prediction,
    secs: f64,
    algorithm: AlgorithmReference,
    terminal: bool,
) -> ClassificationResponse {
    ClassificationResponse {
        classification: label,
        labels: None,
        scores: p.scores,
        logits: Some(p.logits),
        inference_time: Some(secs),
        algorithm,
        terminal,
        timestamp: now(),
    }
}

#[allow(clippy::too_many_arguments)]
fn algorithm_config(
    r: AlgorithmReference,
    task_type: &str,
    description: &str,
    uri: Option<String>,
    onnx_sha256: &str,
    labels: &[String],
    rank: &str,
    labels_uri: Option<String>,
) -> AlgorithmConfigResponse {
    AlgorithmConfigResponse {
        name: r.name,
        key: r.key,
        description: Some(format!("{description} (ONNX SHA-256 {onnx_sha256})")),
        task_type: Some(task_type.into()),
        version: 1,
        // Antenna matches algorithms on key and version only, so these stay equal to ADC's.
        // The ONNX digest goes in the description, so /info shows which weights are loaded.
        version_name: None,
        uri,
        category_map: Some(AlgorithmCategoryMapResponse {
            data: labels
                .iter()
                .enumerate()
                .map(|(i, l)| json!({"index": i, "label": l, "taxon_rank": rank}))
                .collect(),
            labels: labels.to_vec(),
            version: None,
            description: None,
            uri: labels_uri,
        }),
    }
}
