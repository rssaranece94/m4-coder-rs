//! MLP block encodable.

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{Backend, CommandBuffer, CommandBufferEncoding},
    config::{
        activation::{AnyActivation, silu::SiLU},
        mlp::dense_mlp::DenseMLPConfig,
    },
    data_type::DataType,
    encodable_block::{
        linear::{InputRhtParameters, Linear, LinearBlockError, Mxfp8LinearPart},
        mlp::{Mlp, MlpEncodeError, gate_act_mul::MlpGateActMulEncodable},
    },
    safetensors::ParameterTree,
};

pub struct DenseMlp<B: Backend> {
    up: Box<dyn Linear<B>>,
    gate: MlpGateActMulEncodable<B>,
    down: Box<dyn Linear<B>>,
    model_dim: u32,
    hidden_dim: u32,
    data_type: DataType,
}

#[derive(Debug, Error)]
pub enum DenseMlpNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
}

impl<B: Backend> DenseMlp<B> {
    pub async fn new(
        model_dimension: u32,
        hidden_dimension: u32,
        data_type: DataType,
        config: &DenseMLPConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<(Self, Option<InputRhtParameters<B>>), DenseMlpNewError<B>> {
        if config.up_soft_cap.is_some() {
            todo!("dense MLP up projection soft cap");
        }
        if matches!(
            config.activation,
            AnyActivation::SiLU(SiLU {
                soft_cap: Some(_),
                ..
            })
        ) {
            todo!("soft-capped SiLU activation");
        }
        let (up, input_hadamard_factors) = <dyn Linear<B>>::new_with_input_rht(
            model_dimension,
            2 * hidden_dimension,
            data_type,
            config.has_up_biases,
            &parameter_tree.subtree("up_projection"),
            context,
        )
        .await?;

        let (down, down_input_preparation) = <dyn Linear<B>>::new_for_fused_input(
            hidden_dimension,
            model_dimension,
            data_type,
            config.has_down_biases,
            &parameter_tree.subtree("down_projection"),
            context,
        )
        .await?;

        let gate = MlpGateActMulEncodable::new(
            hidden_dimension,
            data_type,
            config.activation.clone(),
            config.gate_clipping,
            config.up_clipping,
            down_input_preparation,
            context,
        )
        .map_err(DenseMlpNewError::Backend)?;

        Ok((
            Self {
                up,
                gate,
                down,
                model_dim: model_dimension,
                hidden_dim: hidden_dimension,
                data_type,
            },
            input_hadamard_factors,
        ))
    }

    pub(super) fn mxfp8_b1_parts(
        &self,
    ) -> Option<(u32, u32, Mxfp8LinearPart<'_, B>, Mxfp8LinearPart<'_, B>, Mxfp8LinearPart<'_, B>)> {
        if self.data_type != DataType::BF16
            || !self.gate.is_plain_silu()
            || !self.model_dim.is_multiple_of(32)
            || !self.hidden_dim.is_multiple_of(32)
            || self.hidden_dim > 2048
        {
            return None;
        }
        let [up_part, gate_part] = self.up.mxfp8_two_parts()?;
        let down_part = self.down.mxfp8_single_part()?;
        if up_part.input_dim != self.model_dim
            || up_part.output_dim != self.hidden_dim
            || gate_part.input_dim != self.model_dim
            || gate_part.output_dim != self.hidden_dim
            || down_part.input_dim != self.hidden_dim
            || down_part.output_dim != self.model_dim
        {
            return None;
        }
        Some((self.model_dim, self.hidden_dim, up_part, gate_part, down_part))
    }
}

impl<B: Backend> Mlp<B> for DenseMlp<B> {
    fn encode(
        &self,
        input: B::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, MlpEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("mlp (dense)");

        let fused_up = self.up.encode(input, batch_dim, command_buffer)?;
        let act_format = self.down.select_activation_format(batch_dim, None, command_buffer.context());
        let down_input = self
            .gate
            .encode_for_linear(&fused_up, batch_dim, act_format, command_buffer)
            .map_err(MlpEncodeError::Backend)?;
        let output = self.down.encode_input(down_input, batch_dim, command_buffer)?;

        Ok(output)
    }
}
