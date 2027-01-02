use uzu_engine_macros::uzu_config;

use crate::{encodable_block::sampling::SamplingMethod, utils::strict_serde::Unsupported};

#[uzu_config]
pub struct GenerationConfig {
    pub stop_token_ids: Box<[u64]>,
    pub temperature: Option<f32>,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub banned_tokens: Option<Unsupported>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub suffix_repetition_length: Option<u32>,
}

impl GenerationConfig {
    pub fn default_sampling_method(&self) -> SamplingMethod {
        if self.temperature.is_some_and(|temperature| temperature <= 0.0) {
            return SamplingMethod::Greedy {
                temperature: None,
                top_k: self.top_k,
                top_p: self.top_p,
                min_p: self.min_p,
                repetition_penalty: self.repetition_penalty,
                suffix_repetition_length: self.suffix_repetition_length,
                presence_penalty: self.presence_penalty,
                frequency_penalty: self.frequency_penalty,
            };
        }
        SamplingMethod::Stochastic {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            suffix_repetition_length: self.suffix_repetition_length,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
        }
    }
}

#[cfg(test)]
mod tests {
    use uzu_engine_macros::uzu_test;

    use super::GenerationConfig;
    use crate::encodable_block::sampling::SamplingMethod;

    fn config_with_temp(temperature: Option<f32>) -> GenerationConfig {
        GenerationConfig {
            stop_token_ids: Box::new([124900]),
            temperature,
            top_k: None,
            top_p: Some(0.95),
            min_p: None,
            banned_tokens: None,
            repetition_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            suffix_repetition_length: None,
        }
    }

    #[uzu_test]
    fn zero_temperature_defaults_to_greedy() {
        assert!(matches!(
            config_with_temp(Some(0.0)).default_sampling_method(),
            SamplingMethod::Greedy { temperature: None, top_p: Some(0.95), .. }
        ));
    }

    #[uzu_test]
    fn positive_temperature_defaults_to_stochastic() {
        assert!(matches!(
            config_with_temp(Some(0.7)).default_sampling_method(),
            SamplingMethod::Stochastic { temperature: Some(0.7), top_p: Some(0.95), .. }
        ));
    }
}
