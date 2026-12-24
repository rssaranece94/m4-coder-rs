mod config;

use std::{future::Future, path::Path, pin::Pin};

pub use config::Config;
use hanashi::chat::EncodingConfig;
use kiban::{fs::asyn as fs, rt::MakeSendFuture};
use shoji::{
    traits::Registry as RegistryTrait,
    types::{
        basic::Value,
        model::{Model, ModelAccessibility, ModelSource, ModelSpecialization},
    },
};
use uzu_engine::engine::{ModelType, ollama_manifest_model_type, resolve_model_type};

use crate::registry::RegistryError;

pub struct Registry {
    config: Config,
}

impl Registry {
    pub(crate) async fn model_at_path(
        path: &Path,
        backend_identifier: String,
        backend_version: String,
    ) -> Result<Model, RegistryError> {
        let registry =
            Self::new(Config::new(backend_identifier, backend_version, path.to_string_lossy().into_owned())).await?;
        registry.model(Path::new(&registry.config.path)).await
    }

    pub async fn new(mut config: Config) -> Result<Self, RegistryError> {
        config.path = fs::canonicalize(&config.path)
            .await
            .map_err(|error| RegistryError::UnableToGetModels {
                message: format!("Unable to open local model path {}: {error}", config.path),
            })?
            .to_string_lossy()
            .into_owned();
        Ok(Self {
            config,
        })
    }
}

impl RegistryTrait for Registry {
    type Error = RegistryError;

    fn identifier(&self) -> String {
        "local".to_string()
    }

    fn models(&self) -> Pin<Box<dyn Future<Output = Result<Vec<Model>, RegistryError>> + Send + '_>> {
        Box::pin(MakeSendFuture::new(async {
            let path = Path::new(&self.config.path);
            if fs::is_file(path).await || fs::is_file(path.join("config.json")).await {
                return Ok(vec![self.model(path).await?]);
            }

            let entries = fs::read_dir(path).await.map_err(|error| RegistryError::UnableToGetModels {
                message: error.to_string(),
            })?;

            let mut models = Vec::new();
            for path in entries {
                if !fs::is_dir_no_follow(&path).await {
                    continue;
                }
                match self.model(&path).await {
                    Ok(model) => models.push(model),
                    Err(error) => {
                        tracing::warn!(?error, path = %path.display(), "skipping invalid local model");
                    },
                }
            }

            Ok(models)
        }))
    }
}

impl Registry {
    async fn model(
        &self,
        path: &Path,
    ) -> Result<Model, RegistryError> {
        let name = path.file_name().and_then(|name| name.to_str()).ok_or_else(|| RegistryError::UnableToGetModels {
            message: format!("Invalid local model path: {}", path.display()),
        })?;
        let specialization = resolve_model_type(path)
            .await
            .map(|model_type| match model_type {
                ModelType::LanguageModel {
                    supports_vision,
                } => ModelSpecialization::Chat {
                    supports_vision,
                },
                ModelType::Classifier => ModelSpecialization::Classification {},
                ModelType::Decision => ModelSpecialization::Decision {},
            })
            .map_err(|error| RegistryError::UnableToGetModels {
                message: format!("Unable to resolve specialization for {}: {error}", path.display()),
            })?;
        Ok(Model::external(
            name.to_string(),
            self.identifier(),
            "Local".to_string(),
            self.config.backend_identifier.clone(),
            self.config.backend_identifier.clone(),
            self.config.backend_version.clone(),
            vec![specialization],
            ModelAccessibility::OnDevice {
                source: ModelSource::Filesystem {
                    path: path.to_string_lossy().to_string(),
                },
            },
            load_encoding(path).await,
        ))
    }
}

async fn load_encoding(model_path: &Path) -> Option<Value> {
    if fs::is_file(model_path).await {
        let model_type = ollama_manifest_model_type(model_path).ok()?;
        let name = ollama_encoding_name(&model_type)?;
        let value = Value::from(serde_json::json!({
            "type": "hanashi",
            "name": name,
        }));
        return EncodingConfig::select(&[value]);
    }
    let Ok(text) = fs::read_to_string(model_path.join("encoding.json")).await else {
        return None;
    };
    let parsed = serde_json::from_str::<serde_json::Value>(&text);
    let encodings: Vec<Value> = match parsed {
        Ok(serde_json::Value::Array(entries)) => entries.into_iter().map(Value::from).collect(),
        Ok(entry) => vec![Value::from(entry)],
        Err(error) => {
            tracing::warn!(?error, path = %model_path.display(), "ignoring invalid encoding.json");
            vec![]
        },
    };
    EncodingConfig::select(&encodings)
}

/// The bundled hanashi encoding for an ollama manifest's `model_type`.
fn ollama_encoding_name(model_type: &str) -> Option<&'static str> {
    if model_type.starts_with("qwen4") {
        Some("qwen4")
    } else if model_type.starts_with("lfm3") {
        Some("lfm3")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use hanashi::chat::hanashi::config::HanashiConfig;

    use super::ollama_encoding_name;

    /// Regression: LFM3 was mapped to LFM2.5's encoding, whose token ids belong to LFM2's vocabulary.
    /// In LFM3's tokenizer they are newline runs: every prompt began with nine newlines instead of
    /// `<|startoftext|>`, and a three-newline token stopped generation.
    #[test]
    fn lfm3_uses_its_own_encoding() {
        assert_eq!(ollama_encoding_name("lfm3"), Some("lfm3"));
        let tokens = HanashiConfig::Lfm3.resolve().unwrap().tokens;
        assert_eq!(tokens.bos_token_id, Some(124_894), "<|startoftext|>");
        assert_eq!(tokens.eos_token_id, Some(124_900), "<|im_end|>");
        assert_eq!(tokens.stop_token_ids, vec![124_900]);
    }

    #[test]
    fn other_model_types_keep_their_mapping() {
        assert_eq!(ollama_encoding_name("qwen4_moe"), Some("qwen4"));
        assert_eq!(ollama_encoding_name("llama"), None);
    }
}
