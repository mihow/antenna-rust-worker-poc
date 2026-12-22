//! The leps.ai model catalog: which models exist, and where their files are.
//!
//! This is the same `model-catalog.json` the Lepsnap phone apps read. Each asset lists
//! its builds by platform; this app uses the `desktop` build and runs the `onnx`
//! runtime. An asset is available here only when both match, which is the rule the
//! phone apps apply for `ios` and `android`.
//!
//! The catalog comes from the first of these that has every model the pipeline needs:
//!   1. the file or URL given with `--catalog` (an error there stops the program)
//!   2. leps.ai, `GET /v1/models`
//!   3. the copy saved in the models folder the last time leps.ai answered
//!   4. the copy built into the binary
//!
//! A catalog older than the built-in copy is passed over, except the one from `--catalog`.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;

pub const DEFAULT_CATALOG_URL: &str = "https://api.leps.ai/v1/models";

/// The entries of the shared catalog that have a `desktop` build. The README says how to
/// refresh it.
const BUNDLED: &str = include_str!("../assets/model-catalog.json");

/// The name of the saved copy in the models folder.
const SAVED_NAME: &str = "model-catalog.json";

const PLATFORM: &str = "desktop";
const RUNTIME: &str = "onnx";

/// The catalog assets the pipeline is made of.
pub const DETECTOR_ID: &str = "anybug-mixed-v2";
pub const ORDER_ID: &str = "insect-orders-2025";
pub const SPECIES_ID: &str = "global-moths-resnet50";

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Catalog {
    pub catalog_version: u32,
    pub assets: Vec<Asset>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Asset {
    /// `classifier`, `localizer`, `taxonomyDB`, or a type newer than this build.
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(rename = "assetID")]
    pub id: String,
    #[serde(rename = "displayName")]
    pub display_name: String,
    /// Missing before catalog version 11, which had no desktop builds.
    #[serde(default)]
    pub platforms: BTreeMap<String, Build>,
    #[serde(default)]
    pub metadata: Metadata,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Build {
    pub runtime: String,
    #[serde(flatten)]
    pub file: FileRef,
    /// The class names, for a classifier.
    pub category_map: Option<FileRef>,
}

/// A download as the catalog writes it. The fields are optional because another
/// platform's build may leave them out.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct FileRef {
    #[serde(rename = "downloadURL")]
    pub url: Option<String>,
    pub checksum: Option<String>,
}

/// The parts of `metadata` that decide how to run a model.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Metadata {
    pub input_size: Option<u32>,
    pub output_is_softmax: Option<bool>,
    pub preprocessing: Option<Preprocessing>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Preprocessing {
    pub resize_mode: Option<String>,
}

/// A file to download, checked and safe to save under `file_name`.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelFile {
    pub file_name: String,
    pub url: String,
    pub sha256: String,
}

/// One model the pipeline can load.
#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub input_size: u32,
    pub file: ModelFile,
    pub category_map: Option<ModelFile>,
}

/// The three models of the pipeline, resolved from one catalog.
#[derive(Debug, Clone)]
pub struct PipelineModels {
    pub detector: ModelSpec,
    pub order: ModelSpec,
    pub species: ModelSpec,
}

impl ModelSpec {
    /// The class names file. Every classifier spec has one; the detector's does not.
    pub fn labels_file(&self) -> Result<&ModelFile> {
        self.category_map
            .as_ref()
            .ok_or_else(|| anyhow!("{} has no category map", self.file.file_name))
    }
}

impl Asset {
    /// Why this app cannot run the asset, or `None` when it can.
    pub fn unavailable_reason(&self) -> Option<&'static str> {
        match self.platforms.get(PLATFORM) {
            None => Some("no desktop version yet"),
            Some(b) if b.runtime != RUNTIME => Some("needs a newer version of this app"),
            Some(_) => None,
        }
    }

    fn spec(&self) -> Result<ModelSpec> {
        if let Some(reason) = self.unavailable_reason() {
            bail!("{reason}");
        }
        let build = &self.platforms[PLATFORM];
        let is_classifier = self.kind == "classifier";
        // The classifier code stretches each crop to a square and applies softmax itself.
        // Running a model that expects something else would give wrong names, not an error.
        if is_classifier {
            if self.metadata.output_is_softmax == Some(true) {
                bail!("its output is already a softmax, which this app does not support yet");
            }
            let resize = self.metadata.preprocessing.as_ref();
            if let Some(mode) = resize.and_then(|p| p.resize_mode.as_deref()) {
                if mode != "stretch" {
                    bail!("resize mode {mode:?} is not supported yet");
                }
            }
        }
        let category_map = match &build.category_map {
            Some(f) => Some(f.resolve().context("category map")?),
            None if is_classifier => bail!("the catalog gives no category map"),
            None => None,
        };
        Ok(ModelSpec {
            input_size: self
                .metadata
                .input_size
                .filter(|s| *s > 0)
                .ok_or_else(|| anyhow!("the catalog gives no input size"))?,
            file: build.file.resolve()?,
            category_map,
        })
    }
}

impl FileRef {
    fn resolve(&self) -> Result<ModelFile> {
        let url = self
            .url
            .as_deref()
            .ok_or_else(|| anyhow!("the catalog gives no download URL"))?;
        let path = url.split(['?', '#']).next().unwrap_or_default();
        let name = path.rsplit('/').next().unwrap_or_default();
        // The name becomes a path in the models folder, so a catalog must not be able to
        // point outside it.
        let safe = !name.is_empty()
            && !name.starts_with('.')
            && name != SAVED_NAME
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
        if !safe {
            bail!("{url} does not end in a plain file name");
        }
        let sha256 = self
            .checksum
            .as_deref()
            .and_then(|c| c.strip_prefix("sha256:"))
            .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or_else(|| anyhow!("the catalog gives no SHA-256 checksum for {name}"))?;
        Ok(ModelFile {
            file_name: name.to_owned(),
            url: url.to_owned(),
            sha256: sha256.to_ascii_lowercase(),
        })
    }
}

impl Catalog {
    pub fn parse(json: &str) -> Result<Self> {
        serde_json::from_str(json).context("not a model catalog")
    }

    pub fn bundled() -> Self {
        Self::parse(BUNDLED).expect("the built-in catalog is checked by a test")
    }

    fn spec(&self, kind: &str, id: &str) -> Result<ModelSpec> {
        self.assets
            .iter()
            .find(|a| a.kind == kind && a.id == id)
            .ok_or_else(|| anyhow!("it is not in the catalog"))
            .and_then(Asset::spec)
            .with_context(|| format!("model {id} cannot be used"))
    }

    pub fn pipeline_models(&self) -> Result<PipelineModels> {
        Ok(PipelineModels {
            detector: self.spec("localizer", DETECTOR_ID)?,
            order: self.spec("classifier", ORDER_ID)?,
            species: self.spec("classifier", SPECIES_ID)?,
        })
    }

    fn parse_usable(json: &str) -> Result<Self> {
        let catalog = Self::parse(json)?;
        catalog.pipeline_models()?;
        Ok(catalog)
    }

    /// Parse a catalog and accept it only if it can replace the built-in one.
    fn parse_update(json: &str, bundled: &Self) -> Result<Self> {
        let catalog = Self::parse_usable(json)?;
        if catalog.catalog_version < bundled.catalog_version {
            bail!(
                "version {} is older than the built-in version {}",
                catalog.catalog_version,
                bundled.catalog_version
            );
        }
        Ok(catalog)
    }

    /// Find the catalog to use, as the module comment describes. `offline` skips leps.ai.
    pub async fn load(source: Option<&str>, models_dir: &Path, offline: bool) -> Result<Self> {
        match source {
            Some(source) => Self::load_from(source).await,
            None => {
                let url = (!offline).then_some(DEFAULT_CATALOG_URL);
                Ok(Self::load_default(url, models_dir).await)
            }
        }
    }

    async fn load_from(source: &str) -> Result<Self> {
        let json = if source.starts_with("https://") || source.starts_with("http://") {
            fetch(source).await
        } else {
            std::fs::read_to_string(source).map_err(Into::into)
        };
        let catalog = json
            .and_then(|j| Self::parse_usable(&j))
            .with_context(|| format!("Could not use the model catalog {source}"))?;
        tracing::info!("Model catalog {} from {source}", catalog.catalog_version);
        Ok(catalog)
    }

    async fn load_default(url: Option<&str>, models_dir: &Path) -> Self {
        let bundled = Self::bundled();
        let saved_path = models_dir.join(SAVED_NAME);
        if let Some(url) = url {
            let served = match fetch(url).await {
                Ok(json) => Self::parse_update(&json, &bundled).map(|c| (c, json)),
                Err(e) => Err(e),
            };
            match served {
                Ok((catalog, json)) => {
                    if let Err(e) = save(&saved_path, &json) {
                        tracing::warn!("Could not save the model catalog for offline use: {e:#}");
                    }
                    tracing::info!("Model catalog {} from {url}", catalog.catalog_version);
                    return catalog;
                }
                Err(e) => tracing::info!("Not using the model catalog at {url}: {e:#}"),
            }
        }
        if let Ok(json) = std::fs::read_to_string(&saved_path) {
            match Self::parse_update(&json, &bundled) {
                Ok(catalog) => {
                    tracing::info!(
                        "Model catalog {} from the last run",
                        catalog.catalog_version
                    );
                    return catalog;
                }
                Err(e) => tracing::info!("Not using {}: {e:#}", saved_path.display()),
            }
        }
        tracing::info!("Model catalog {} (built in)", bundled.catalog_version);
        bundled
    }
}

async fn fetch(url: &str) -> Result<String> {
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(15))
        .build()?;
    let response = http.get(url).send().await?.error_for_status()?;
    Ok(response.text().await?)
}

/// Write through a temporary file, so a crash cannot leave half a catalog behind.
fn save(path: &Path, json: &str) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("part");
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The built-in catalog with one text replaced.
    fn edited(from: &str, to: &str) -> String {
        assert!(BUNDLED.contains(from), "{from}");
        BUNDLED.replace(from, to)
    }

    fn version_line() -> String {
        format!("\"catalogVersion\": {}", Catalog::bundled().catalog_version)
    }

    async fn serve(body: String) -> String {
        let app =
            axum::Router::new().route("/v1/models", axum::routing::get(|| async move { body }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1/models", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        url
    }

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("catalog-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// The input sizes and digests are the ones the parity measurements were made with.
    #[test]
    fn the_built_in_catalog_has_the_measured_models() {
        let m = Catalog::bundled().pipeline_models().unwrap();
        assert_eq!(m.detector.input_size, 1600);
        assert_eq!(m.order.input_size, 128);
        assert_eq!(m.species.input_size, 128);
        assert_eq!(m.species.file.file_name, "global_moths_2024.onnx");
        assert!(m.detector.file.sha256.starts_with("06ae3852"));
        assert!(m.order.file.sha256.starts_with("007d2388"));
        assert!(m.species.file.sha256.starts_with("e120b4c6"));
        assert!(m.detector.category_map.is_none());
        assert!(m.order.category_map.unwrap().sha256.starts_with("c41eccd9"));
        assert!(m
            .species
            .category_map
            .unwrap()
            .sha256
            .starts_with("ef2c0af0"));
    }

    #[test]
    fn availability_follows_the_shared_rule() {
        let c = Catalog::parse(
            r#"{"catalogVersion": 11, "assets": [
              {"type":"classifier","assetID":"a","displayName":"A","platforms":{"ios":{"runtime":"coreml"}}},
              {"type":"classifier","assetID":"b","displayName":"B","platforms":{"desktop":{"runtime":"future"}}},
              {"type":"classifier","assetID":"c","displayName":"C","platforms":{"desktop":{"runtime":"onnx"}}},
              {"type":"new-kind","assetID":"d","displayName":"D","downloadURL":"https://x/d.zip"}]}"#,
        )
        .unwrap();
        let reasons: Vec<_> = c.assets.iter().map(Asset::unavailable_reason).collect();
        assert_eq!(
            reasons,
            [
                Some("no desktop version yet"),
                Some("needs a newer version of this app"),
                None,
                Some("no desktop version yet")
            ]
        );
    }

    #[test]
    fn unsafe_or_unsupported_entries_are_refused() {
        let refuse = |json: String, why: &str| {
            let err = format!("{:#}", Catalog::parse_usable(&json).unwrap_err());
            assert!(err.contains(why), "{err}");
        };
        let name = "/global_moths_2024.onnx";
        refuse(edited(name, "/.."), "plain file name");
        refuse(edited(name, "/..\\\\evil.onnx"), "plain file name");
        refuse(edited(name, "/model-catalog.json"), "plain file name");
        refuse(edited("sha256:e120b4c6", "md5:e120b4c6"), "no SHA-256");
        refuse(
            edited("\"inputSize\": 128", "\"inputSize\": 0"),
            "input size",
        );
        refuse(
            edited(
                "\"inputSize\": 128",
                "\"inputSize\": 128, \"outputIsSoftmax\": true",
            ),
            "softmax",
        );
        refuse(
            edited(
                "\"inputSize\": 128",
                "\"inputSize\": 128, \"preprocessing\": {\"resizeMode\": \"padSquareBottomRight\"}",
            ),
            "resize mode",
        );
        refuse(
            edited(
                "\"assetID\": \"global-moths-resnet50\"",
                "\"assetID\": \"x\"",
            ),
            "not in the catalog",
        );
    }

    #[tokio::test]
    async fn a_served_catalog_wins_and_is_kept_for_offline_runs() {
        let dir = temp_dir("served");
        let url = serve(edited(&version_line(), "\"catalogVersion\": 9000")).await;
        let served = Catalog::load_default(Some(&url), &dir).await;
        assert_eq!(served.catalog_version, 9000);
        let offline = Catalog::load_default(None, &dir).await;
        assert_eq!(offline.catalog_version, 9000);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn an_old_or_broken_answer_falls_back_to_the_built_in_catalog() {
        let dir = temp_dir("fallback");
        let bundled = Catalog::bundled().catalog_version;
        for body in [
            edited(&version_line(), "\"catalogVersion\": 1"),
            r#"{"catalogVersion": 9000, "assets": []}"#.to_string(),
            "<html>".to_string(),
        ] {
            let url = serve(body).await;
            let c = Catalog::load_default(Some(&url), &dir).await;
            assert_eq!(c.catalog_version, bundled);
        }
        let c = Catalog::load_default(Some("http://127.0.0.1:1/v1/models"), &dir).await;
        assert_eq!(c.catalog_version, bundled);
        assert!(!dir.join(SAVED_NAME).exists());
    }

    /// A catalog the user names is used as it is, or stops the program.
    #[tokio::test]
    async fn an_explicit_catalog_is_used_or_fails() {
        let dir = temp_dir("explicit");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("mine.json");
        std::fs::write(&file, edited(&version_line(), "\"catalogVersion\": 1")).unwrap();
        let c = Catalog::load(file.to_str(), &dir, true).await.unwrap();
        assert_eq!(c.catalog_version, 1);
        let missing = dir.join("missing.json");
        assert!(Catalog::load(missing.to_str(), &dir, true).await.is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
