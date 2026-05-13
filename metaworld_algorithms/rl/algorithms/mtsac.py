"""Inspired by https://github.com/kevinzakka/robopianist-rl/blob/main/sac.py"""

import dataclasses
from functools import partial
from typing import Literal, Self, override

import flax.linen as nn
import gymnasium as gym
import jax
import jax.flatten_util as flatten_util
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import optax
from flax import struct, traverse_util
from flax.core import FrozenDict
from jaxtyping import Array, Float, PRNGKeyArray, PyTree

try:
    from metaworld.env_dict import ALL_V3_ENVIRONMENTS
except ImportError:
    ALL_V3_ENVIRONMENTS = {}

from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    QValueFunctionConfig,
)
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.rl import AlgorithmConfig, OffPolicyTrainingConfig
from metaworld_algorithms.optim.pcgrad import PCGradState
from metaworld_algorithms.rl.buffers import (
    AbstractReplayBuffer,
    MultiTaskReplayBuffer,
    ReplayBuffer,
)
from metaworld_algorithms.rl.networks import (
    ContinuousActionPolicy,
    Ensemble,
    QValueFunction,
    TaskDropoutContinuousActionPolicy,
    TaskDropoutQValueFunction,
)
from metaworld_algorithms.types import (
    Action,
    LogDict,
    Observation,
    ReplayBufferSamples,
)

from .base import OffPolicyAlgorithm
from .utils import TrainState

CriticScaleMethod = Literal[
    "none",
    "adv_std",
    "adv_abs_mean",
    "hard_q_gap_std",
    "td_std",
    "xtd_std",
    "xtd_cv",
    "target_zscore",
    "popart_style",
    "ema_unitgrad",
    "shared_ema_unitgrad",
    "per_task_clip",
]

AdvExplorationMode = Literal["none", "alpha", "noise", "alpha_noise"]
ResetTarget = Literal["none", "critic", "actor", "full", "rl"]
ResetMode = Literal["reinit", "rewind"]
UnlearningMode = Literal[
    "none",
    "q_min",
    "actor_grad_ascent",
    "actor_critic_grad_ascent",
]
CriticUAMConflictMode = Literal["cosine_gate", "projection"]
CriticUAMUpdateMode = Literal["uam", "simple_ascent"]
CriticUAMScope = Literal["head", "top_layers", "full"]
WithinTaskQGapUncertaintyMode = Literal["none", "td_error", "expectile_td_error"]
WithinTaskTDWeightSource = Literal["td_error", "xtd_predictor"]
XTDMode = Literal["abs", "signed", "pos"]
XTDTaskBalanceMode = Literal[
    "none",
    "ema_prediction",
    "inverse_ema_prediction",
    "one_sided_inverse_ema_prediction",
    "gated_inverse_ema_prediction",
    "ema_target_gap",
]
XTDHardReplayMode = Literal[
    "deficit_tail",
    "quadrant",
    "quadrant_rescue",
    "regime",
    "undertraining",
]
XTDIntraSamplingMode = Literal[
    "none",
    "high_xtd",
    "positive_xtd",
    "topk_xtd",
    "low_positive_high_xtd",
]
XTDActivityScoreMode = Literal[
    "positive_ratio",
    "dispersion",
    "peak_revisit",
    "weighted",
]
XTDDeadScoreMode = Literal[
    "product",
    "low_return",
    "low_delta_return",
    "low_activity",
    "low_return_low_activity",
    "low_delta_low_activity",
    "low_return_low_delta",
]
TaskDropoutLocation = Literal["input", "hidden"]
RolloutBiasUnlearningMode = Literal["ascent", "noise_control"]
RolloutBiasUnlearningScope = Literal["head", "top_layers", "full"]
RolloutBiasUnlearningTargetMode = Literal["xtd_cv", "q_gradient"]
StallResetMetricSource = Literal["success", "hybrid_success_xtd_gap", "xtd_gap", "progress_cv"]

METAWORLD_CLASS_TO_TASK_NAME = {
    env_cls.__name__: task_name for task_name, env_cls in ALL_V3_ENVIRONMENTS.items()
}


class MultiTaskTemperature(nn.Module):
    num_tasks: int
    initial_temperature: float = 1.0

    def setup(self):
        self.log_alpha = self.param(
            "log_alpha",
            init_fn=lambda _: jnp.full(
                (self.num_tasks,), jnp.log(self.initial_temperature)
            ),
        )

    def __call__(
        self, task_ids: Float[Array, "... num_tasks"]
    ) -> Float[Array, "... 1"]:
        return jnp.exp(task_ids @ self.log_alpha.reshape(-1, 1))


class CriticTrainState(TrainState):
    target_params: FrozenDict | None = None


@jax.jit
def _sample_action(
    actor: TrainState, observation: Observation, key: PRNGKeyArray
) -> tuple[Float[Array, "... action_dim"], PRNGKeyArray]:
    key, action_key = jax.random.split(key)
    dist = actor.apply_fn(actor.params, observation)
    action = dist.sample(seed=action_key)
    return action, key


@jax.jit
def _sample_action_with_rollout_bias_unlearning(
    actor: TrainState,
    observation: Observation,
    key: PRNGKeyArray,
    actor_delta: PyTree,
    stalled_task_mask: Float[Array, " num_tasks"],
) -> tuple[Float[Array, "... action_dim"], PRNGKeyArray]:
    key, clean_action_key, perturbed_action_key = jax.random.split(key, 3)
    clean_dist = actor.apply_fn(actor.params, observation)
    clean_action = clean_dist.sample(seed=clean_action_key)

    rollout_params = jax.tree.map(lambda param, delta: param + delta, actor.params, actor_delta)
    perturbed_dist = actor.apply_fn(rollout_params, observation)
    perturbed_action = perturbed_dist.sample(seed=perturbed_action_key)

    task_ids = observation[..., -stalled_task_mask.shape[0] :]
    use_perturbed = task_ids @ stalled_task_mask.reshape(-1, 1)
    action = jnp.where(use_perturbed > 0.5, perturbed_action, clean_action)
    return action, key


@jax.jit
def _sample_action_with_rollout_target_noise(
    actor: TrainState,
    observation: Observation,
    key: PRNGKeyArray,
    target_task_mask: Float[Array, " num_tasks"],
    noise_scale: float,
    noise_clip: float,
) -> tuple[Float[Array, "... action_dim"], PRNGKeyArray]:
    key, action_key, noise_key = jax.random.split(key, 3)
    dist = actor.apply_fn(actor.params, observation)
    action = dist.sample(seed=action_key)
    task_ids = observation[..., -target_task_mask.shape[0] :]
    use_noise = task_ids @ target_task_mask.reshape(-1, 1)
    noise = jax.random.normal(noise_key, shape=action.shape) * noise_scale
    noise = jnp.clip(noise, -noise_clip, noise_clip)
    clip_bound = 1.0 - jnp.finfo(action.dtype).eps
    action = jnp.clip(action + use_noise * noise, -clip_bound, clip_bound)
    return action, key


@jax.jit
def _sample_action_with_task_noise(
    actor: TrainState,
    observation: Observation,
    key: PRNGKeyArray,
    task_multipliers: Float[Array, " num_tasks"],
    noise_scale: float,
    noise_clip: float,
) -> tuple[Float[Array, "... action_dim"], PRNGKeyArray]:
    key, action_key, noise_key = jax.random.split(key, 3)
    task_ids = observation[..., -task_multipliers.shape[0] :]
    batch_multipliers = task_ids @ task_multipliers.reshape(-1, 1)

    dist = actor.apply_fn(actor.params, observation)
    action = dist.sample(seed=action_key)

    per_sample_noise_scale = jnp.clip(
        jnp.maximum(batch_multipliers - 1.0, 0.0) * noise_scale,
        a_min=0.0,
        a_max=noise_clip,
    )
    noise = jax.random.normal(noise_key, shape=action.shape) * per_sample_noise_scale
    clip_bound = 1.0 - jnp.finfo(action.dtype).eps
    action = jnp.clip(action + noise, -clip_bound, clip_bound)
    return action, key


@jax.jit
def _sample_action_with_progress_noise(
    actor: TrainState,
    observation: Observation,
    key: PRNGKeyArray,
    task_noise_scales: Float[Array, " num_tasks"],
) -> tuple[Float[Array, "... action_dim"], PRNGKeyArray]:
    key, action_key, noise_key = jax.random.split(key, 3)
    task_ids = observation[..., -task_noise_scales.shape[0] :]
    per_sample_noise_scale = task_ids @ task_noise_scales.reshape(-1, 1)
    dist = actor.apply_fn(actor.params, observation)
    action = dist.sample(seed=action_key)
    noise = jax.random.normal(noise_key, shape=action.shape) * per_sample_noise_scale
    clip_bound = 1.0 - jnp.finfo(action.dtype).eps
    action = jnp.clip(action + noise, -clip_bound, clip_bound)
    return action, key


@jax.jit
def _eval_action(
    actor: TrainState, observation: Observation
) -> Float[Array, "... action_dim"]:
    return actor.apply_fn(actor.params, observation).mode()


@jax.jit
def _sample_dual_action(
    actor: TrainState,
    bc_actor: TrainState,
    observation: Observation,
    bc_policy_task_mask: Float[Array, " num_tasks"],
    key: PRNGKeyArray,
) -> tuple[
    Float[Array, "... action_dim"],
    PRNGKeyArray,
    Float[Array, "... 1"],
]:
    key, rl_key, bc_key = jax.random.split(key, 3)
    task_ids = observation[..., -bc_policy_task_mask.shape[0] :]
    use_bc_actor = task_ids @ bc_policy_task_mask.reshape(-1, 1)
    rl_action = actor.apply_fn(actor.params, observation).sample(seed=rl_key)
    bc_action = bc_actor.apply_fn(bc_actor.params, observation).sample(seed=bc_key)
    action = jnp.where(use_bc_actor > 0.5, bc_action, rl_action)
    return action, key, use_bc_actor


@jax.jit
def _eval_dual_action(
    actor: TrainState,
    bc_actor: TrainState,
    observation: Observation,
    bc_policy_task_mask: Float[Array, " num_tasks"],
) -> tuple[Float[Array, "... action_dim"], Float[Array, "... 1"]]:
    task_ids = observation[..., -bc_policy_task_mask.shape[0] :]
    use_bc_actor = task_ids @ bc_policy_task_mask.reshape(-1, 1)
    rl_action = actor.apply_fn(actor.params, observation).mode()
    bc_action = bc_actor.apply_fn(bc_actor.params, observation).mode()
    action = jnp.where(use_bc_actor > 0.5, bc_action, rl_action)
    return action, use_bc_actor


def extract_task_weights(
    alpha_params: FrozenDict, task_ids: Float[np.ndarray, "... num_tasks"]
) -> Float[Array, "... 1"]:
    log_alpha: jax.Array
    task_weights: jax.Array

    log_alpha = alpha_params["params"]["log_alpha"]  # pyright: ignore [reportAssignmentType]
    task_weights = jax.nn.softmax(-log_alpha)
    task_weights = task_ids @ task_weights.reshape(-1, 1)  # pyright: ignore [reportAssignmentType]
    task_weights *= log_alpha.shape[0]
    return task_weights


def _resolve_eval_task_name(
    task_name: str, available_task_names: set[str]
) -> tuple[str, bool, bool]:
    if task_name in available_task_names:
        return task_name, False, True

    alias = METAWORLD_CLASS_TO_TASK_NAME.get(task_name)
    if alias is not None and alias in available_task_names:
        return alias, True, True

    return task_name, False, False


@dataclasses.dataclass(frozen=True)
class MTSACConfig(AlgorithmConfig):
    actor_config: ContinuousActionPolicyConfig = ContinuousActionPolicyConfig()
    critic_config: QValueFunctionConfig = QValueFunctionConfig()
    temperature_optimizer_config: OptimizerConfig = OptimizerConfig(max_grad_norm=None)
    initial_temperature: float = 1.0
    num_critics: int = 2
    tau: float = 0.005
    use_task_weights: bool = False
    max_q_value: float | None = 5000
    critic_scale_method: CriticScaleMethod = "none"
    critic_scale_ema_tau: float = 0.99
    critic_scale_min: float = 0.25
    critic_scale_max: float = 4.0
    critic_scale_warmup_steps: int = 5_000
    critic_scale_epsilon: float = 1e-4
    critic_scale_gini_strength_enabled: bool = False
    critic_scale_gini_strength_bias: float = 0.5
    critic_scale_gini_strength_slope: float = 1.5
    critic_scale_gini_strength_min: float = 0.5
    critic_scale_gini_strength_max: float = 2.0
    critic_target_ema_tau: float = 0.99
    critic_target_min_std: float = 1e-2
    critic_target_max_std: float = 1e3
    critic_grad_ema_tau: float = 0.99
    critic_grad_epsilon: float = 1e-6
    critic_grad_clip_multiplier: float = 1.0
    adv_exploration_mode: AdvExplorationMode = "none"
    adv_exploration_beta: float = 1.0
    adv_exploration_min_multiplier: float = 0.5
    adv_exploration_max_multiplier: float = 2.0
    adv_exploration_noise_scale: float = 0.1
    adv_exploration_noise_clip: float = 0.15
    offpolicy_improve_alpha_enabled: bool = False
    offpolicy_improve_noise_enabled: bool = False
    offpolicy_improve_actor_weight_enabled: bool = False
    offpolicy_improve_beta: float = 1.0
    offpolicy_improve_min_multiplier: float = 0.5
    offpolicy_improve_max_multiplier: float = 3.0
    offpolicy_improve_noise_scale: float = 0.1
    offpolicy_improve_noise_clip: float = 0.15
    offpolicy_improve_ema_tau: float = 0.99
    trap_rescue_alpha_enabled: bool = False
    trap_rescue_noise_enabled: bool = False
    trap_rescue_actor_weight_enabled: bool = False
    trap_rescue_beta: float = 1.0
    trap_rescue_min_multiplier: float = 0.5
    trap_rescue_max_multiplier: float = 3.0
    trap_rescue_noise_scale: float = 0.1
    trap_rescue_noise_clip: float = 0.15
    replay_rescue_enabled: bool = False
    replay_rescue_batch_size: int = 1024
    replay_rescue_interval: int = 500
    replay_rescue_top_quantile: float = 0.2
    replay_rescue_task_count: int = 1
    replay_rescue_beta: float = 1.5
    replay_rescue_min_multiplier: float = 1.0
    replay_rescue_max_multiplier: float = 6.0
    state_adv_weighting_enabled: bool = False
    state_adv_weight_beta: float = 2.0
    state_adv_weight_min: float = 0.5
    state_adv_weight_max: float = 2.0
    critic_gini_balancing_enabled: bool = False
    critic_gini_beta: float = 1.0
    critic_gini_min_weight: float = 0.5
    critic_gini_max_weight: float = 2.0
    critic_gini_share_ema_tau: float = 0.99
    critic_gini_epsilon: float = 1e-6
    adv_std_probe_enabled: bool = False
    within_task_td_weighting_enabled: bool = False
    within_task_q_gap_weighting_enabled: bool = False
    within_task_td_weight_beta: float = 1.0
    within_task_td_weight_max: float = 3.0
    within_task_td_weight_epsilon: float = 1e-6
    within_task_td_weight_source: WithinTaskTDWeightSource = "td_error"
    within_task_td_weight_task_boost_enabled: bool = False
    xtd_predictor_enabled: bool = False
    xtd_predictor_mode: XTDMode = "abs"
    xtd_predictor_expectile: float = 0.75
    xtd_predictor_ema_tau: float = 0.99
    xtd_predictor_epsilon: float = 1e-6
    xtd_predictor_warmup_steps: int = 0
    xtd_probe_enabled: bool = False
    xtd_probe_batch_size: int = 4_000
    rollout_bias_unlearning_enabled: bool = False
    rollout_bias_unlearning_mode: RolloutBiasUnlearningMode = "ascent"
    rollout_bias_unlearning_eta: float = 0.01
    rollout_bias_unlearning_scope: RolloutBiasUnlearningScope = "head"
    rollout_bias_unlearning_stalled_task_indices: tuple[int, ...] = ()
    rollout_bias_unlearning_target_task_count: int = 2
    rollout_bias_unlearning_cv_quantile: float = 0.4
    rollout_bias_unlearning_tail_quantile: float = 0.4
    rollout_bias_unlearning_min_source_tasks: int = 1
    rollout_bias_unlearning_warmup_steps: int = 20_000
    rollout_bias_unlearning_epsilon: float = 1e-8
    rollout_bias_unlearning_noise_scale: float = 0.05
    rollout_bias_unlearning_noise_clip: float = 0.15
    rollout_bias_unlearning_target_mode: RolloutBiasUnlearningTargetMode = "xtd_cv"
    xtd_task_balance_mode: XTDTaskBalanceMode = "none"
    xtd_task_balance_beta: float = 0.5
    xtd_task_balance_min: float = 0.5
    xtd_task_balance_max: float = 2.0
    xtd_dispersion_weighting_enabled: bool = False
    xtd_dispersion_sampling_enabled: bool = False
    xtd_dispersion_xtd_mix: float = 0.7
    xtd_dispersion_floor_ratio: float = 0.25
    xtd_dispersion_beta: float = 1.0
    xtd_dispersion_min: float = 0.5
    xtd_dispersion_max: float = 2.0
    xtd_dispersion_sampling_mix: float = 0.3
    xtd_dispersion_transition_sampling_enabled: bool = False
    xtd_dispersion_transition_candidate_size: int = 256
    xtd_dispersion_transition_beta: float = 1.0
    xtd_dispersion_transition_max_weight: float = 4.0
    xtd_hard_replay_enabled: bool = False
    xtd_hard_replay_mode: XTDHardReplayMode = "deficit_tail"
    xtd_hard_replay_candidate_size: int = 256
    xtd_hard_replay_mix: float = 0.3
    xtd_hard_replay_deficit_alpha: float = 0.5
    xtd_hard_replay_tail_threshold: float = 1.0
    xtd_quadrant_rescue_strength: float = 0.75
    xtd_intra_sampling_mode: XTDIntraSamplingMode = "none"
    xtd_intra_sampling_candidate_size: int = 256
    xtd_intra_sampling_mix: float = 0.3
    xtd_intra_sampling_beta: float = 1.0
    xtd_intra_sampling_top_quantile: float = 0.1
    xtd_intra_sampling_positive_threshold: float = 0.0
    xtd_intra_sampling_low_positive_ratio_threshold: float = 0.05
    xtd_activity_score_mode: XTDActivityScoreMode = "positive_ratio"
    xtd_activity_top_quantile: float = 0.1
    xtd_activity_epsilon: float = 1e-6
    xtd_dead_score_mode: XTDDeadScoreMode = "product"
    xtd_performance_delta_kappa: float = 0.5
    xtd_recovery_enabled: bool = False
    xtd_recovery_lambda_max: float = 0.05
    xtd_recovery_action_beta: float = 0.1
    task_dropout_enabled: bool = False
    task_dropout_actor_enabled: bool = True
    task_dropout_critic_enabled: bool = True
    task_dropout_actor_base_rate: float = 0.1
    task_dropout_critic_base_rate: float = 0.1
    task_dropout_max_rate: float = 0.5
    task_dropout_location: TaskDropoutLocation = "input"
    task_dropout_warmup_steps: int = 0
    task_dropout_ramp_steps: int = 1
    within_task_q_gap_weight_warmup_steps: int = 0
    within_task_q_gap_weight_uncertainty_mode: WithinTaskQGapUncertaintyMode = "none"
    within_task_q_gap_weight_expectile: float = 0.75
    within_task_q_gap_weight_expectile_excess_scale: float = 0.25
    within_task_q_gap_weight_expectile_iters: int = 8
    within_task_q_gap_weight_top_percentile: float = 1.0
    adaptive_task_sampling_enabled: bool = False
    adaptive_task_sampling_warmup_steps: int = int(1e6)
    adaptive_task_return_ema_tau: float = 0.9
    adaptive_task_progress_ema_tau: float = 0.9
    adaptive_task_useful_ema_tau: float = 0.99
    adaptive_task_return_beta: float = 1.0
    adaptive_task_progress_beta: float = 0.5
    adaptive_task_weight_min: float = 0.5
    adaptive_task_weight_max: float = 4.0
    adaptive_task_useful_epsilon: float = 0.05
    adaptive_task_sampling_score_max: float = 8.0
    stalled_task_micro_signal_protection_enabled: bool = False
    stalled_task_protection_warmup_steps: int = int(1e6)
    stalled_task_return_deficit_threshold: float = 0.0
    stalled_task_progress_stagnation_threshold: float = 0.0
    stalled_task_useful_fraction_threshold: float = 0.05
    trajectory_return_sampling_enabled: bool = False
    trajectory_return_sampling_warmup_steps: int = 0
    trajectory_return_weight_beta: float = 1.0
    trajectory_return_min_score: float = 1e-2
    trajectory_return_candidate_size: int = 8192
    trajectory_return_adaptive_mix_enabled: bool = False
    dual_actor_enabled: bool = False
    success_buffer_size: int = int(2e5)
    bc_batch_size: int = 1024
    bc_loss_weight: float = 1.0
    lambda_bc: float = 1.0
    use_success_only_bc: bool = True
    bc_min_success_samples: int = 5_000
    bc_route_requires_ready: bool = True
    manual_bc_task_indices: tuple[int, ...] = ()
    learned_threshold: float = 0.95
    learned_patience: int = 2
    learned_success_ema_tau: float = 0.9
    internal_learned_partition_enabled: bool = False
    internal_learned_td_ratio_threshold: float = 0.75
    internal_learned_improve_ratio_threshold: float = 0.75
    learned_status_update_interval_evals: int = 1
    solved_success_threshold: float = 0.8
    unsolved_success_threshold: float = 0.6
    solved_eval_passes_required: int = 2
    solved_lock_enabled: bool = False
    solved_critic_weight: float = 0.0
    offload_online_replay: bool = True
    unlearning_mode: UnlearningMode = "none"
    unlearning_weight: float = 0.01
    unlearning_batch_size: int = 1024
    critic_uam_enabled: bool = False
    critic_uam_batch_size: int = 1024
    critic_uam_interval: int = 1_000
    critic_uam_rho_q: float = 0.02
    critic_uam_beta_l: float = 0.01
    critic_uam_conflict_mode: CriticUAMConflictMode = "cosine_gate"
    critic_uam_conflict_threshold: float = 0.0
    critic_uam_update_mode: CriticUAMUpdateMode = "uam"
    critic_uam_sample_level: bool = False
    critic_uam_scope: CriticUAMScope = "top_layers"
    critic_uam_eps: float = 1e-6
    critic_uam_delta_clip: float = 0.02
    critic_uam_harm_norm_ema_tau: float = 0.99
    reset_on_new_solved: bool = False
    dynamic_reset_target: ResetTarget = "none"
    dynamic_reset_mode: ResetMode = "reinit"
    stall_reset_enabled: bool = False
    stall_reset_patience_evals: int = 5
    stall_reset_min_delta: float = 0.01
    stall_reset_target_task: str = "pick-place-v3"
    stall_reset_cooldown_evals: int = 1
    stall_reset_metric_source: StallResetMetricSource = "success"
    stall_reset_xtd_gap_beta: float = 0.25
    stall_reset_cv_threshold: float = 0.5
    progress_noise_enabled: bool = False
    progress_noise_sigma: float = 0.1
    progress_noise_beta: float = 2.0
    progress_noise_std_min: float = 1e-4
    progress_alpha_enabled: bool = False
    progress_alpha_max: float = 1.0
    progress_alpha_beta: float = 5.0
    progress_alpha_cv_threshold: float = 0.3
    # Task-state driven sampling + exploration
    # level   = (return_ema - return_worst) / return_range  (self-history normalized)
    # progress = progress_ema / return_range                 (scale-invariant)
    # support  = xtd_std_ema / xtd_mean_ema  (CV, proxy for learnable signal)
    task_state_enabled: bool = False
    task_state_sampling_beta: float = 2.0
    task_state_grad_damping_enabled: bool = False
    task_state_grad_damping_power: float = 2.0
    task_state_grad_damping_min_weight: float = 0.2
    task_state_progress_std_threshold: float = 0.01
    task_state_progress_std_gamma: float = 50.0
    task_state_exploration_enabled: bool = False   # alpha floor for stuck tasks
    task_state_exploration_alpha_max: float = 1.0  # max alpha when fully stuck
    task_state_exploration_beta: float = 5.0       # sharpness of level/progress gates
    task_state_exploration_progress_threshold: float = 0.02  # |progress_norm| below this = stagnant
    single_task_focus_enabled: bool = False
    single_task_focus_task_idx: int = 2
    single_task_focus_task_name: str = "pick-place-v3"
    single_task_focus_switch_step: int = int(2e6)
    single_task_focus_from_start: bool = False
    single_task_focus_keep_online_replay: bool = False
    single_task_focus_clear_replay_on_switch: bool = False
    single_task_focus_switch_reset_target: ResetTarget = "none"
    single_task_focus_switch_reset_mode: ResetMode = "reinit"
    reset_target: ResetTarget = "none"
    reset_mode: ResetMode = "reinit"
    reset_steps: tuple[int, ...] = ()
    late_reset_target: ResetTarget = "none"
    late_reset_mode: ResetMode = "reinit"
    late_reset_steps: tuple[int, ...] = ()


class MTSAC(OffPolicyAlgorithm[MTSACConfig]):
    actor: TrainState
    bc_actor: TrainState
    critic: CriticTrainState
    alpha: TrainState
    xtd_predictor: TrainState
    key: PRNGKeyArray
    gamma: float = struct.field(pytree_node=False)
    tau: float = struct.field(pytree_node=False)
    target_entropy: float = struct.field(pytree_node=False)
    use_task_weights: bool = struct.field(pytree_node=False)
    split_actor_losses: bool = struct.field(pytree_node=False)
    split_critic_losses: bool = struct.field(pytree_node=False)
    num_critics: int = struct.field(pytree_node=False)
    max_q_value: float | None = struct.field(pytree_node=False)
    critic_scale_method: CriticScaleMethod = struct.field(pytree_node=False)
    dual_actor_enabled: bool = struct.field(pytree_node=False)
    success_buffer_size: int = struct.field(pytree_node=False)
    bc_batch_size: int = struct.field(pytree_node=False)
    bc_loss_weight: float = struct.field(pytree_node=False)
    lambda_bc: float = struct.field(pytree_node=False)
    use_success_only_bc: bool = struct.field(pytree_node=False)
    bc_min_success_samples: int = struct.field(pytree_node=False)
    bc_route_requires_ready: bool = struct.field(pytree_node=False)
    manual_bc_task_indices: tuple[int, ...] = struct.field(pytree_node=False)
    learned_threshold: float = struct.field(pytree_node=False)
    learned_patience: int = struct.field(pytree_node=False)
    learned_success_ema_tau: float = struct.field(pytree_node=False)
    internal_learned_partition_enabled: bool = struct.field(pytree_node=False)
    internal_learned_td_ratio_threshold: float = struct.field(pytree_node=False)
    internal_learned_improve_ratio_threshold: float = struct.field(pytree_node=False)
    learned_status_update_interval_evals: int = struct.field(pytree_node=False)
    solved_success_threshold: float = struct.field(pytree_node=False)
    unsolved_success_threshold: float = struct.field(pytree_node=False)
    solved_eval_passes_required: int = struct.field(pytree_node=False)
    solved_lock_enabled: bool = struct.field(pytree_node=False)
    solved_critic_weight: float = struct.field(pytree_node=False)
    offload_online_replay: bool = struct.field(pytree_node=False)
    unlearning_mode: UnlearningMode = struct.field(pytree_node=False)
    unlearning_weight: float = struct.field(pytree_node=False)
    unlearning_batch_size: int = struct.field(pytree_node=False)
    critic_uam_enabled: bool = struct.field(pytree_node=False)
    critic_uam_batch_size: int = struct.field(pytree_node=False)
    critic_uam_interval: int = struct.field(pytree_node=False)
    critic_uam_rho_q: float = struct.field(pytree_node=False)
    critic_uam_beta_l: float = struct.field(pytree_node=False)
    critic_uam_conflict_mode: CriticUAMConflictMode = struct.field(
        pytree_node=False
    )
    critic_uam_conflict_threshold: float = struct.field(pytree_node=False)
    critic_uam_update_mode: CriticUAMUpdateMode = struct.field(pytree_node=False)
    critic_uam_sample_level: bool = struct.field(pytree_node=False)
    critic_uam_scope: CriticUAMScope = struct.field(pytree_node=False)
    critic_uam_eps: float = struct.field(pytree_node=False)
    critic_uam_delta_clip: float = struct.field(pytree_node=False)
    critic_uam_harm_norm_ema_tau: float = struct.field(pytree_node=False)
    reset_on_new_solved: bool = struct.field(pytree_node=False)
    dynamic_reset_target: ResetTarget = struct.field(pytree_node=False)
    dynamic_reset_mode: ResetMode = struct.field(pytree_node=False)
    stall_reset_enabled: bool = struct.field(pytree_node=False)
    stall_reset_patience_evals: int = struct.field(pytree_node=False)
    stall_reset_min_delta: float = struct.field(pytree_node=False)
    stall_reset_target_task: str = struct.field(pytree_node=False)
    stall_reset_cooldown_evals: int = struct.field(pytree_node=False)
    stall_reset_metric_source: StallResetMetricSource = struct.field(pytree_node=False)
    stall_reset_xtd_gap_beta: float = struct.field(pytree_node=False)
    stall_reset_cv_threshold: float = struct.field(pytree_node=False)
    progress_noise_enabled: bool = struct.field(pytree_node=False)
    progress_noise_sigma: float = struct.field(pytree_node=False)
    progress_noise_beta: float = struct.field(pytree_node=False)
    progress_noise_std_min: float = struct.field(pytree_node=False)
    progress_alpha_enabled: bool = struct.field(pytree_node=False)
    progress_alpha_max: float = struct.field(pytree_node=False)
    progress_alpha_beta: float = struct.field(pytree_node=False)
    progress_alpha_cv_threshold: float = struct.field(pytree_node=False)
    task_state_enabled: bool = struct.field(pytree_node=False)
    task_state_sampling_beta: float = struct.field(pytree_node=False)
    task_state_grad_damping_enabled: bool = struct.field(pytree_node=False)
    task_state_grad_damping_power: float = struct.field(pytree_node=False)
    task_state_grad_damping_min_weight: float = struct.field(pytree_node=False)
    task_state_progress_std_threshold: float = struct.field(pytree_node=False)
    task_state_progress_std_gamma: float = struct.field(pytree_node=False)
    task_state_exploration_enabled: bool = struct.field(pytree_node=False)
    task_state_exploration_alpha_max: float = struct.field(pytree_node=False)
    task_state_exploration_beta: float = struct.field(pytree_node=False)
    task_state_exploration_progress_threshold: float = struct.field(pytree_node=False)
    train_return_worst_by_task: Float[Array, " num_tasks"]  # self-history min return
    single_task_focus_enabled: bool = struct.field(pytree_node=False)
    single_task_focus_task_idx: int = struct.field(pytree_node=False)
    single_task_focus_task_name: str = struct.field(pytree_node=False)
    single_task_focus_switch_step: int = struct.field(pytree_node=False)
    single_task_focus_from_start: bool = struct.field(pytree_node=False)
    single_task_focus_keep_online_replay: bool = struct.field(pytree_node=False)
    single_task_focus_clear_replay_on_switch: bool = struct.field(pytree_node=False)
    single_task_focus_switch_reset_target: ResetTarget = struct.field(pytree_node=False)
    single_task_focus_switch_reset_mode: ResetMode = struct.field(pytree_node=False)
    reset_target: ResetTarget = struct.field(pytree_node=False)
    reset_mode: ResetMode = struct.field(pytree_node=False)
    reset_steps: tuple[int, ...] = struct.field(pytree_node=False)
    late_reset_target: ResetTarget = struct.field(pytree_node=False)
    late_reset_mode: ResetMode = struct.field(pytree_node=False)
    late_reset_steps: tuple[int, ...] = struct.field(pytree_node=False)
    applied_reset_steps: tuple[int, ...] = struct.field(pytree_node=False)
    applied_late_reset_steps: tuple[int, ...] = struct.field(pytree_node=False)
    actor_config: ContinuousActionPolicyConfig = struct.field(pytree_node=False)
    critic_config: QValueFunctionConfig = struct.field(pytree_node=False)
    temperature_optimizer_config: OptimizerConfig = struct.field(pytree_node=False)
    initial_temperature: float = struct.field(pytree_node=False)
    observation_shape: tuple[int, ...] = struct.field(pytree_node=False)
    action_shape: tuple[int, ...] = struct.field(pytree_node=False)
    initialization_seed: int = struct.field(pytree_node=False)
    critic_scale_ema_tau: float = struct.field(pytree_node=False)
    critic_scale_min: float = struct.field(pytree_node=False)
    critic_scale_max: float = struct.field(pytree_node=False)
    critic_scale_warmup_steps: int = struct.field(pytree_node=False)
    critic_scale_epsilon: float = struct.field(pytree_node=False)
    critic_scale_gini_strength_enabled: bool = struct.field(pytree_node=False)
    critic_scale_gini_strength_bias: float = struct.field(pytree_node=False)
    critic_scale_gini_strength_slope: float = struct.field(pytree_node=False)
    critic_scale_gini_strength_min: float = struct.field(pytree_node=False)
    critic_scale_gini_strength_max: float = struct.field(pytree_node=False)
    critic_target_ema_tau: float = struct.field(pytree_node=False)
    critic_target_min_std: float = struct.field(pytree_node=False)
    critic_target_max_std: float = struct.field(pytree_node=False)
    critic_grad_ema_tau: float = struct.field(pytree_node=False)
    critic_grad_epsilon: float = struct.field(pytree_node=False)
    critic_grad_clip_multiplier: float = struct.field(pytree_node=False)
    adv_exploration_mode: AdvExplorationMode = struct.field(pytree_node=False)
    adv_exploration_beta: float = struct.field(pytree_node=False)
    adv_exploration_min_multiplier: float = struct.field(pytree_node=False)
    adv_exploration_max_multiplier: float = struct.field(pytree_node=False)
    adv_exploration_noise_scale: float = struct.field(pytree_node=False)
    adv_exploration_noise_clip: float = struct.field(pytree_node=False)
    offpolicy_improve_alpha_enabled: bool = struct.field(pytree_node=False)
    offpolicy_improve_noise_enabled: bool = struct.field(pytree_node=False)
    offpolicy_improve_actor_weight_enabled: bool = struct.field(pytree_node=False)
    offpolicy_improve_beta: float = struct.field(pytree_node=False)
    offpolicy_improve_min_multiplier: float = struct.field(pytree_node=False)
    offpolicy_improve_max_multiplier: float = struct.field(pytree_node=False)
    offpolicy_improve_noise_scale: float = struct.field(pytree_node=False)
    offpolicy_improve_noise_clip: float = struct.field(pytree_node=False)
    offpolicy_improve_ema_tau: float = struct.field(pytree_node=False)
    trap_rescue_alpha_enabled: bool = struct.field(pytree_node=False)
    trap_rescue_noise_enabled: bool = struct.field(pytree_node=False)
    trap_rescue_actor_weight_enabled: bool = struct.field(pytree_node=False)
    trap_rescue_beta: float = struct.field(pytree_node=False)
    trap_rescue_min_multiplier: float = struct.field(pytree_node=False)
    trap_rescue_max_multiplier: float = struct.field(pytree_node=False)
    trap_rescue_noise_scale: float = struct.field(pytree_node=False)
    trap_rescue_noise_clip: float = struct.field(pytree_node=False)
    replay_rescue_enabled: bool = struct.field(pytree_node=False)
    replay_rescue_batch_size: int = struct.field(pytree_node=False)
    replay_rescue_interval: int = struct.field(pytree_node=False)
    replay_rescue_top_quantile: float = struct.field(pytree_node=False)
    replay_rescue_task_count: int = struct.field(pytree_node=False)
    replay_rescue_beta: float = struct.field(pytree_node=False)
    replay_rescue_min_multiplier: float = struct.field(pytree_node=False)
    replay_rescue_max_multiplier: float = struct.field(pytree_node=False)
    state_adv_weighting_enabled: bool = struct.field(pytree_node=False)
    state_adv_weight_beta: float = struct.field(pytree_node=False)
    state_adv_weight_min: float = struct.field(pytree_node=False)
    state_adv_weight_max: float = struct.field(pytree_node=False)
    critic_gini_balancing_enabled: bool = struct.field(pytree_node=False)
    critic_gini_beta: float = struct.field(pytree_node=False)
    critic_gini_min_weight: float = struct.field(pytree_node=False)
    critic_gini_max_weight: float = struct.field(pytree_node=False)
    critic_gini_share_ema_tau: float = struct.field(pytree_node=False)
    critic_gini_epsilon: float = struct.field(pytree_node=False)
    adv_std_probe_enabled: bool = struct.field(pytree_node=False)
    within_task_td_weighting_enabled: bool = struct.field(pytree_node=False)
    within_task_q_gap_weighting_enabled: bool = struct.field(pytree_node=False)
    within_task_td_weight_beta: float = struct.field(pytree_node=False)
    within_task_td_weight_max: float = struct.field(pytree_node=False)
    within_task_td_weight_epsilon: float = struct.field(pytree_node=False)
    within_task_td_weight_source: WithinTaskTDWeightSource = struct.field(
        pytree_node=False
    )
    within_task_td_weight_task_boost_enabled: bool = struct.field(pytree_node=False)
    xtd_predictor_enabled: bool = struct.field(pytree_node=False)
    xtd_predictor_mode: XTDMode = struct.field(pytree_node=False)
    xtd_predictor_expectile: float = struct.field(pytree_node=False)
    xtd_predictor_ema_tau: float = struct.field(pytree_node=False)
    xtd_predictor_epsilon: float = struct.field(pytree_node=False)
    xtd_predictor_warmup_steps: int = struct.field(pytree_node=False)
    xtd_probe_enabled: bool = struct.field(pytree_node=False)
    xtd_probe_batch_size: int = struct.field(pytree_node=False)
    rollout_bias_unlearning_enabled: bool = struct.field(pytree_node=False)
    rollout_bias_unlearning_mode: RolloutBiasUnlearningMode = struct.field(
        pytree_node=False
    )
    rollout_bias_unlearning_eta: float = struct.field(pytree_node=False)
    rollout_bias_unlearning_scope: RolloutBiasUnlearningScope = struct.field(
        pytree_node=False
    )
    rollout_bias_unlearning_stalled_task_indices: tuple[int, ...] = struct.field(
        pytree_node=False
    )
    rollout_bias_unlearning_target_task_count: int = struct.field(pytree_node=False)
    rollout_bias_unlearning_cv_quantile: float = struct.field(pytree_node=False)
    rollout_bias_unlearning_tail_quantile: float = struct.field(pytree_node=False)
    rollout_bias_unlearning_min_source_tasks: int = struct.field(pytree_node=False)
    rollout_bias_unlearning_warmup_steps: int = struct.field(pytree_node=False)
    rollout_bias_unlearning_epsilon: float = struct.field(pytree_node=False)
    rollout_bias_unlearning_noise_scale: float = struct.field(pytree_node=False)
    rollout_bias_unlearning_noise_clip: float = struct.field(pytree_node=False)
    rollout_bias_unlearning_target_mode: RolloutBiasUnlearningTargetMode = struct.field(
        pytree_node=False
    )
    xtd_task_balance_mode: XTDTaskBalanceMode = struct.field(pytree_node=False)
    xtd_task_balance_beta: float = struct.field(pytree_node=False)
    xtd_task_balance_min: float = struct.field(pytree_node=False)
    xtd_task_balance_max: float = struct.field(pytree_node=False)
    xtd_dispersion_weighting_enabled: bool = struct.field(pytree_node=False)
    xtd_dispersion_sampling_enabled: bool = struct.field(pytree_node=False)
    xtd_dispersion_xtd_mix: float = struct.field(pytree_node=False)
    xtd_dispersion_floor_ratio: float = struct.field(pytree_node=False)
    xtd_dispersion_beta: float = struct.field(pytree_node=False)
    xtd_dispersion_min: float = struct.field(pytree_node=False)
    xtd_dispersion_max: float = struct.field(pytree_node=False)
    xtd_dispersion_sampling_mix: float = struct.field(pytree_node=False)
    xtd_dispersion_transition_sampling_enabled: bool = struct.field(pytree_node=False)
    xtd_dispersion_transition_candidate_size: int = struct.field(pytree_node=False)
    xtd_dispersion_transition_beta: float = struct.field(pytree_node=False)
    xtd_dispersion_transition_max_weight: float = struct.field(pytree_node=False)
    xtd_hard_replay_enabled: bool = struct.field(pytree_node=False)
    xtd_hard_replay_mode: XTDHardReplayMode = struct.field(pytree_node=False)
    xtd_hard_replay_candidate_size: int = struct.field(pytree_node=False)
    xtd_hard_replay_mix: float = struct.field(pytree_node=False)
    xtd_hard_replay_deficit_alpha: float = struct.field(pytree_node=False)
    xtd_hard_replay_tail_threshold: float = struct.field(pytree_node=False)
    xtd_quadrant_rescue_strength: float = struct.field(pytree_node=False)
    xtd_intra_sampling_mode: XTDIntraSamplingMode = struct.field(pytree_node=False)
    xtd_intra_sampling_candidate_size: int = struct.field(pytree_node=False)
    xtd_intra_sampling_mix: float = struct.field(pytree_node=False)
    xtd_intra_sampling_beta: float = struct.field(pytree_node=False)
    xtd_intra_sampling_top_quantile: float = struct.field(pytree_node=False)
    xtd_intra_sampling_positive_threshold: float = struct.field(pytree_node=False)
    xtd_intra_sampling_low_positive_ratio_threshold: float = struct.field(
        pytree_node=False
    )
    xtd_activity_score_mode: XTDActivityScoreMode = struct.field(pytree_node=False)
    xtd_activity_top_quantile: float = struct.field(pytree_node=False)
    xtd_activity_epsilon: float = struct.field(pytree_node=False)
    xtd_dead_score_mode: XTDDeadScoreMode = struct.field(pytree_node=False)
    xtd_performance_delta_kappa: float = struct.field(pytree_node=False)
    xtd_recovery_enabled: bool = struct.field(pytree_node=False)
    xtd_recovery_lambda_max: float = struct.field(pytree_node=False)
    xtd_recovery_action_beta: float = struct.field(pytree_node=False)
    task_dropout_enabled: bool = struct.field(pytree_node=False)
    task_dropout_actor_enabled: bool = struct.field(pytree_node=False)
    task_dropout_critic_enabled: bool = struct.field(pytree_node=False)
    task_dropout_actor_base_rate: float = struct.field(pytree_node=False)
    task_dropout_critic_base_rate: float = struct.field(pytree_node=False)
    task_dropout_max_rate: float = struct.field(pytree_node=False)
    task_dropout_location: TaskDropoutLocation = struct.field(pytree_node=False)
    task_dropout_warmup_steps: int = struct.field(pytree_node=False)
    task_dropout_ramp_steps: int = struct.field(pytree_node=False)
    within_task_q_gap_weight_warmup_steps: int = struct.field(pytree_node=False)
    within_task_q_gap_weight_uncertainty_mode: WithinTaskQGapUncertaintyMode = (
        struct.field(pytree_node=False)
    )
    within_task_q_gap_weight_expectile: float = struct.field(pytree_node=False)
    within_task_q_gap_weight_expectile_excess_scale: float = struct.field(
        pytree_node=False
    )
    within_task_q_gap_weight_expectile_iters: int = struct.field(pytree_node=False)
    within_task_q_gap_weight_top_percentile: float = struct.field(pytree_node=False)
    adaptive_task_sampling_enabled: bool = struct.field(pytree_node=False)
    adaptive_task_sampling_warmup_steps: int = struct.field(pytree_node=False)
    adaptive_task_return_ema_tau: float = struct.field(pytree_node=False)
    adaptive_task_progress_ema_tau: float = struct.field(pytree_node=False)
    adaptive_task_useful_ema_tau: float = struct.field(pytree_node=False)
    adaptive_task_return_beta: float = struct.field(pytree_node=False)
    adaptive_task_progress_beta: float = struct.field(pytree_node=False)
    adaptive_task_weight_min: float = struct.field(pytree_node=False)
    adaptive_task_weight_max: float = struct.field(pytree_node=False)
    adaptive_task_useful_epsilon: float = struct.field(pytree_node=False)
    adaptive_task_sampling_score_max: float = struct.field(pytree_node=False)
    stalled_task_micro_signal_protection_enabled: bool = struct.field(
        pytree_node=False
    )
    stalled_task_protection_warmup_steps: int = struct.field(pytree_node=False)
    stalled_task_return_deficit_threshold: float = struct.field(pytree_node=False)
    stalled_task_progress_stagnation_threshold: float = struct.field(
        pytree_node=False
    )
    stalled_task_useful_fraction_threshold: float = struct.field(pytree_node=False)
    trajectory_return_sampling_enabled: bool = struct.field(pytree_node=False)
    trajectory_return_sampling_warmup_steps: int = struct.field(pytree_node=False)
    trajectory_return_weight_beta: float = struct.field(pytree_node=False)
    trajectory_return_min_score: float = struct.field(pytree_node=False)
    trajectory_return_candidate_size: int = struct.field(pytree_node=False)
    trajectory_return_adaptive_mix_enabled: bool = struct.field(pytree_node=False)
    critic_scale_ema: Float[Array, " num_tasks"]
    critic_task_share_ema: Float[Array, " num_tasks"]
    critic_target_mean_ema: Float[Array, " num_tasks"]
    critic_target_sq_mean_ema: Float[Array, " num_tasks"]
    critic_grad_norm_ema: Float[Array, " num_tasks"]
    xtd_predictor_ema_by_task: Float[Array, " num_tasks"]
    xtd_predictor_std_ema_by_task: Float[Array, " num_tasks"]
    xtd_signal_separation_ema_by_task: Float[Array, " num_tasks"]
    xtd_tail_mass_ema_by_task: Float[Array, " num_tasks"]
    xtd_ema_target_gap_by_task: Float[Array, " num_tasks"]
    xtd_peak_by_task: Float[Array, " num_tasks"]
    xtd_positive_ratio_ema_by_task: Float[Array, " num_tasks"]
    xtd_dispersion_ema_by_task: Float[Array, " num_tasks"]
    xtd_peak_revisit_ema_by_task: Float[Array, " num_tasks"]
    xtd_activity_score_by_task: Float[Array, " num_tasks"]
    xtd_dead_score_by_task: Float[Array, " num_tasks"]
    xtd_performance_score_by_task: Float[Array, " num_tasks"]
    td_error_mean_ema_by_task: Float[Array, " num_tasks"]
    td_error_std_ema_by_task: Float[Array, " num_tasks"]
    rollout_unlearning_actor_delta: PyTree
    rollout_unlearning_stalled_task_mask: Float[Array, " num_tasks"]
    rollout_unlearning_source_task_mask: Float[Array, " num_tasks"]
    rollout_unlearning_active: Float[Array, ""]
    actor_q_gradient_norm_ema_by_task: Float[Array, " num_tasks"]
    train_return_ema_by_task: Float[Array, " num_tasks"]
    train_progress_ema_by_task: Float[Array, " num_tasks"]
    train_progress_sq_ema_by_task: Float[Array, " num_tasks"]
    train_return_best_by_task: Float[Array, " num_tasks"]
    adaptive_task_weight_by_task: Float[Array, " num_tasks"]
    stalled_task_protected_mask: Float[Array, " num_tasks"]
    adaptive_useful_fraction_ema_by_task: Float[Array, " num_tasks"]
    offpolicy_improve_ema: Float[Array, " num_tasks"]
    success_ema_by_task: Float[Array, " num_tasks"]
    solved_task_mask: Float[Array, " num_tasks"]
    success_count_by_task: Float[Array, " num_tasks"]
    solved_eval_pass_count: Float[Array, " num_tasks"]
    learned_status_eval_count: Float[Array, ""]
    critic_uam_harm_norm_ema: Float[Array, ""]
    dynamic_reset_count: Float[Array, ""]
    stall_best_metric: Float[Array, ""]
    stall_no_improve_evals: Float[Array, ""]
    stall_cooldown_evals_left: Float[Array, ""]
    single_task_focus_active: Float[Array, ""]
    single_task_focus_switch_applied: Float[Array, ""]
    adaptive_task_sampling_active: Float[Array, ""]
    stalled_task_micro_signal_protection_active: Float[Array, ""]

    @override
    @staticmethod
    def initialize(
        config: MTSACConfig, env_config: EnvConfig, seed: int = 1
    ) -> "MTSAC":
        assert isinstance(env_config.action_space, gym.spaces.Box), (
            "Non-box spaces currently not supported."
        )
        assert isinstance(env_config.observation_space, gym.spaces.Box), (
            "Non-box spaces currently not supported."
        )

        master_key = jax.random.PRNGKey(seed)
        (
            algorithm_key,
            actor_init_key,
            bc_actor_init_key,
            critic_init_key,
            alpha_init_key,
            xtd_predictor_init_key,
        ) = jax.random.split(master_key, 6)

        use_hidden_actor_dropout = (
            config.task_dropout_enabled
            and config.task_dropout_location == "hidden"
            and config.task_dropout_actor_enabled
        )
        use_hidden_critic_dropout = (
            config.task_dropout_enabled
            and config.task_dropout_location == "hidden"
            and config.task_dropout_critic_enabled
        )
        actor_cls = (
            TaskDropoutContinuousActionPolicy
            if use_hidden_actor_dropout
            else ContinuousActionPolicy
        )
        actor_net = actor_cls(
            int(np.prod(env_config.action_space.shape)), config=config.actor_config
        )
        bc_actor_net = ContinuousActionPolicy(
            int(np.prod(env_config.action_space.shape)), config=config.actor_config
        )
        dummy_obs = jnp.array(
            [env_config.observation_space.sample() for _ in range(config.num_tasks)]
        )
        actor = TrainState.create(
            apply_fn=actor_net.apply,
            params=actor_net.init(actor_init_key, dummy_obs),
            tx=config.actor_config.network_config.optimizer.spawn(),
        )
        bc_actor = TrainState.create(
            apply_fn=bc_actor_net.apply,
            params=bc_actor_net.init(bc_actor_init_key, dummy_obs),
            tx=config.actor_config.network_config.optimizer.spawn(),
        )

        critic_cls = partial(
            TaskDropoutQValueFunction if use_hidden_critic_dropout else QValueFunction,
            config=config.critic_config,
        )
        critic_net = Ensemble(critic_cls, num=config.num_critics)
        dummy_action = jnp.array(
            [env_config.action_space.sample() for _ in range(config.num_tasks)]
        )
        critic_init_params = critic_net.init(critic_init_key, dummy_obs, dummy_action)
        critic = CriticTrainState.create(
            apply_fn=critic_net.apply,
            params=critic_init_params,
            target_params=critic_init_params,
            tx=config.critic_config.network_config.optimizer.spawn(),
        )

        alpha_net = MultiTaskTemperature(config.num_tasks, config.initial_temperature)
        dummy_task_ids = jnp.array(
            [np.ones((config.num_tasks,)) for _ in range(config.num_tasks)]
        )
        alpha = TrainState.create(
            apply_fn=alpha_net.apply,
            params=alpha_net.init(alpha_init_key, dummy_task_ids),
            tx=config.temperature_optimizer_config.spawn(),
        )

        xtd_predictor = TrainState.create(
            apply_fn=QValueFunction(config=config.critic_config).apply,
            params=QValueFunction(config=config.critic_config).init(
                xtd_predictor_init_key,
                dummy_obs,
                dummy_action,
            ),
            tx=config.critic_config.network_config.optimizer.spawn(),
        )

        target_entropy = -np.prod(env_config.action_space.shape).item()
        manual_bc_task_indices = tuple(
            sorted({int(task_idx) for task_idx in config.manual_bc_task_indices})
        )
        invalid_manual_bc_task_indices = [
            task_idx
            for task_idx in manual_bc_task_indices
            if task_idx < 0 or task_idx >= config.num_tasks
        ]
        if invalid_manual_bc_task_indices:
            raise ValueError(
                "manual_bc_task_indices must lie in "
                f"[0, {config.num_tasks - 1}], got {invalid_manual_bc_task_indices}."
            )

        return MTSAC(
            num_tasks=config.num_tasks,
            actor=actor,
            bc_actor=bc_actor,
            critic=critic,
            alpha=alpha,
            xtd_predictor=xtd_predictor,
            key=algorithm_key,
            gamma=config.gamma,
            tau=config.tau,
            target_entropy=target_entropy,
            use_task_weights=config.use_task_weights,
            num_critics=config.num_critics,
            split_actor_losses=config.actor_config.network_config.optimizer.requires_split_task_losses,
            split_critic_losses=config.critic_config.network_config.optimizer.requires_split_task_losses,
            max_q_value=config.max_q_value,
            critic_scale_method=config.critic_scale_method,
            dual_actor_enabled=config.dual_actor_enabled,
            success_buffer_size=config.success_buffer_size,
            bc_batch_size=config.bc_batch_size,
            bc_loss_weight=config.bc_loss_weight,
            lambda_bc=config.lambda_bc,
            use_success_only_bc=config.use_success_only_bc,
            bc_min_success_samples=config.bc_min_success_samples,
            bc_route_requires_ready=config.bc_route_requires_ready,
            manual_bc_task_indices=manual_bc_task_indices,
            learned_threshold=config.learned_threshold,
            learned_patience=config.learned_patience,
            learned_success_ema_tau=config.learned_success_ema_tau,
            internal_learned_partition_enabled=config.internal_learned_partition_enabled,
            internal_learned_td_ratio_threshold=config.internal_learned_td_ratio_threshold,
            internal_learned_improve_ratio_threshold=config.internal_learned_improve_ratio_threshold,
            learned_status_update_interval_evals=config.learned_status_update_interval_evals,
            solved_success_threshold=config.solved_success_threshold,
            unsolved_success_threshold=config.unsolved_success_threshold,
            solved_eval_passes_required=config.solved_eval_passes_required,
            solved_lock_enabled=config.solved_lock_enabled,
            solved_critic_weight=config.solved_critic_weight,
            offload_online_replay=config.offload_online_replay,
            unlearning_mode=config.unlearning_mode,
            unlearning_weight=config.unlearning_weight,
            unlearning_batch_size=config.unlearning_batch_size,
            critic_uam_enabled=config.critic_uam_enabled,
            critic_uam_batch_size=config.critic_uam_batch_size,
            critic_uam_interval=config.critic_uam_interval,
            critic_uam_rho_q=config.critic_uam_rho_q,
            critic_uam_beta_l=config.critic_uam_beta_l,
            critic_uam_conflict_mode=config.critic_uam_conflict_mode,
            critic_uam_conflict_threshold=config.critic_uam_conflict_threshold,
            critic_uam_update_mode=config.critic_uam_update_mode,
            critic_uam_sample_level=config.critic_uam_sample_level,
            critic_uam_scope=config.critic_uam_scope,
            critic_uam_eps=config.critic_uam_eps,
            critic_uam_delta_clip=config.critic_uam_delta_clip,
            critic_uam_harm_norm_ema_tau=config.critic_uam_harm_norm_ema_tau,
            reset_on_new_solved=config.reset_on_new_solved,
            dynamic_reset_target=config.dynamic_reset_target,
            dynamic_reset_mode=config.dynamic_reset_mode,
            stall_reset_enabled=config.stall_reset_enabled,
            stall_reset_patience_evals=config.stall_reset_patience_evals,
            stall_reset_min_delta=config.stall_reset_min_delta,
            stall_reset_target_task=config.stall_reset_target_task,
            stall_reset_cooldown_evals=config.stall_reset_cooldown_evals,
            stall_reset_metric_source=config.stall_reset_metric_source,
            stall_reset_xtd_gap_beta=config.stall_reset_xtd_gap_beta,
            stall_reset_cv_threshold=config.stall_reset_cv_threshold,
            progress_noise_enabled=config.progress_noise_enabled,
            progress_noise_sigma=config.progress_noise_sigma,
            progress_noise_beta=config.progress_noise_beta,
            progress_noise_std_min=config.progress_noise_std_min,
            progress_alpha_enabled=config.progress_alpha_enabled,
            progress_alpha_max=config.progress_alpha_max,
            progress_alpha_beta=config.progress_alpha_beta,
            progress_alpha_cv_threshold=config.progress_alpha_cv_threshold,
            task_state_enabled=config.task_state_enabled,
            task_state_sampling_beta=config.task_state_sampling_beta,
            task_state_grad_damping_enabled=config.task_state_grad_damping_enabled,
            task_state_grad_damping_power=config.task_state_grad_damping_power,
            task_state_grad_damping_min_weight=config.task_state_grad_damping_min_weight,
            task_state_progress_std_threshold=config.task_state_progress_std_threshold,
            task_state_progress_std_gamma=config.task_state_progress_std_gamma,
            task_state_exploration_enabled=config.task_state_exploration_enabled,
            task_state_exploration_alpha_max=config.task_state_exploration_alpha_max,
            task_state_exploration_beta=config.task_state_exploration_beta,
            task_state_exploration_progress_threshold=config.task_state_exploration_progress_threshold,
            train_return_worst_by_task=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            single_task_focus_enabled=config.single_task_focus_enabled,
            single_task_focus_task_idx=config.single_task_focus_task_idx,
            single_task_focus_task_name=config.single_task_focus_task_name,
            single_task_focus_switch_step=config.single_task_focus_switch_step,
            single_task_focus_from_start=config.single_task_focus_from_start,
            single_task_focus_keep_online_replay=config.single_task_focus_keep_online_replay,
            single_task_focus_clear_replay_on_switch=config.single_task_focus_clear_replay_on_switch,
            single_task_focus_switch_reset_target=config.single_task_focus_switch_reset_target,
            single_task_focus_switch_reset_mode=config.single_task_focus_switch_reset_mode,
            reset_target=config.reset_target,
            reset_mode=config.reset_mode,
            reset_steps=tuple(sorted(set(config.reset_steps))),
            late_reset_target=config.late_reset_target,
            late_reset_mode=config.late_reset_mode,
            late_reset_steps=tuple(sorted(set(config.late_reset_steps))),
            applied_reset_steps=(),
            applied_late_reset_steps=(),
            actor_config=config.actor_config,
            critic_config=config.critic_config,
            temperature_optimizer_config=config.temperature_optimizer_config,
            initial_temperature=config.initial_temperature,
            observation_shape=tuple(env_config.observation_space.shape),
            action_shape=tuple(env_config.action_space.shape),
            initialization_seed=seed,
            critic_scale_ema_tau=config.critic_scale_ema_tau,
            critic_scale_min=config.critic_scale_min,
            critic_scale_max=config.critic_scale_max,
            critic_scale_warmup_steps=config.critic_scale_warmup_steps,
            critic_scale_epsilon=config.critic_scale_epsilon,
            critic_scale_gini_strength_enabled=config.critic_scale_gini_strength_enabled,
            critic_scale_gini_strength_bias=config.critic_scale_gini_strength_bias,
            critic_scale_gini_strength_slope=config.critic_scale_gini_strength_slope,
            critic_scale_gini_strength_min=config.critic_scale_gini_strength_min,
            critic_scale_gini_strength_max=config.critic_scale_gini_strength_max,
            critic_target_ema_tau=config.critic_target_ema_tau,
            critic_target_min_std=config.critic_target_min_std,
            critic_target_max_std=config.critic_target_max_std,
            critic_grad_ema_tau=config.critic_grad_ema_tau,
            critic_grad_epsilon=config.critic_grad_epsilon,
            critic_grad_clip_multiplier=config.critic_grad_clip_multiplier,
            adv_exploration_mode=config.adv_exploration_mode,
            adv_exploration_beta=config.adv_exploration_beta,
            adv_exploration_min_multiplier=config.adv_exploration_min_multiplier,
            adv_exploration_max_multiplier=config.adv_exploration_max_multiplier,
            adv_exploration_noise_scale=config.adv_exploration_noise_scale,
            adv_exploration_noise_clip=config.adv_exploration_noise_clip,
            offpolicy_improve_alpha_enabled=config.offpolicy_improve_alpha_enabled,
            offpolicy_improve_noise_enabled=config.offpolicy_improve_noise_enabled,
            offpolicy_improve_actor_weight_enabled=config.offpolicy_improve_actor_weight_enabled,
            offpolicy_improve_beta=config.offpolicy_improve_beta,
            offpolicy_improve_min_multiplier=config.offpolicy_improve_min_multiplier,
            offpolicy_improve_max_multiplier=config.offpolicy_improve_max_multiplier,
            offpolicy_improve_noise_scale=config.offpolicy_improve_noise_scale,
            offpolicy_improve_noise_clip=config.offpolicy_improve_noise_clip,
            offpolicy_improve_ema_tau=config.offpolicy_improve_ema_tau,
            trap_rescue_alpha_enabled=config.trap_rescue_alpha_enabled,
            trap_rescue_noise_enabled=config.trap_rescue_noise_enabled,
            trap_rescue_actor_weight_enabled=config.trap_rescue_actor_weight_enabled,
            trap_rescue_beta=config.trap_rescue_beta,
            trap_rescue_min_multiplier=config.trap_rescue_min_multiplier,
            trap_rescue_max_multiplier=config.trap_rescue_max_multiplier,
            trap_rescue_noise_scale=config.trap_rescue_noise_scale,
            trap_rescue_noise_clip=config.trap_rescue_noise_clip,
            replay_rescue_enabled=config.replay_rescue_enabled,
            replay_rescue_batch_size=config.replay_rescue_batch_size,
            replay_rescue_interval=config.replay_rescue_interval,
            replay_rescue_top_quantile=config.replay_rescue_top_quantile,
            replay_rescue_task_count=config.replay_rescue_task_count,
            replay_rescue_beta=config.replay_rescue_beta,
            replay_rescue_min_multiplier=config.replay_rescue_min_multiplier,
            replay_rescue_max_multiplier=config.replay_rescue_max_multiplier,
            state_adv_weighting_enabled=config.state_adv_weighting_enabled,
            state_adv_weight_beta=config.state_adv_weight_beta,
            state_adv_weight_min=config.state_adv_weight_min,
            state_adv_weight_max=config.state_adv_weight_max,
            critic_gini_balancing_enabled=config.critic_gini_balancing_enabled,
            critic_gini_beta=config.critic_gini_beta,
            critic_gini_min_weight=config.critic_gini_min_weight,
            critic_gini_max_weight=config.critic_gini_max_weight,
            critic_gini_share_ema_tau=config.critic_gini_share_ema_tau,
            critic_gini_epsilon=config.critic_gini_epsilon,
            adv_std_probe_enabled=config.adv_std_probe_enabled,
            within_task_td_weighting_enabled=config.within_task_td_weighting_enabled,
            within_task_q_gap_weighting_enabled=config.within_task_q_gap_weighting_enabled,
            within_task_td_weight_beta=config.within_task_td_weight_beta,
            within_task_td_weight_max=config.within_task_td_weight_max,
            within_task_td_weight_epsilon=config.within_task_td_weight_epsilon,
            within_task_td_weight_source=config.within_task_td_weight_source,
            within_task_td_weight_task_boost_enabled=config.within_task_td_weight_task_boost_enabled,
            xtd_predictor_enabled=config.xtd_predictor_enabled,
            xtd_predictor_mode=config.xtd_predictor_mode,
            xtd_predictor_expectile=config.xtd_predictor_expectile,
            xtd_predictor_ema_tau=config.xtd_predictor_ema_tau,
            xtd_predictor_epsilon=config.xtd_predictor_epsilon,
            xtd_predictor_warmup_steps=config.xtd_predictor_warmup_steps,
            xtd_probe_enabled=config.xtd_probe_enabled,
            xtd_probe_batch_size=config.xtd_probe_batch_size,
            rollout_bias_unlearning_enabled=config.rollout_bias_unlearning_enabled,
            rollout_bias_unlearning_mode=config.rollout_bias_unlearning_mode,
            rollout_bias_unlearning_eta=config.rollout_bias_unlearning_eta,
            rollout_bias_unlearning_scope=config.rollout_bias_unlearning_scope,
            rollout_bias_unlearning_stalled_task_indices=tuple(
                config.rollout_bias_unlearning_stalled_task_indices
            ),
            rollout_bias_unlearning_target_task_count=config.rollout_bias_unlearning_target_task_count,
            rollout_bias_unlearning_cv_quantile=config.rollout_bias_unlearning_cv_quantile,
            rollout_bias_unlearning_tail_quantile=config.rollout_bias_unlearning_tail_quantile,
            rollout_bias_unlearning_min_source_tasks=config.rollout_bias_unlearning_min_source_tasks,
            rollout_bias_unlearning_warmup_steps=config.rollout_bias_unlearning_warmup_steps,
            rollout_bias_unlearning_epsilon=config.rollout_bias_unlearning_epsilon,
            rollout_bias_unlearning_noise_scale=config.rollout_bias_unlearning_noise_scale,
            rollout_bias_unlearning_noise_clip=config.rollout_bias_unlearning_noise_clip,
            rollout_bias_unlearning_target_mode=config.rollout_bias_unlearning_target_mode,
            xtd_task_balance_mode=config.xtd_task_balance_mode,
            xtd_task_balance_beta=config.xtd_task_balance_beta,
            xtd_task_balance_min=config.xtd_task_balance_min,
            xtd_task_balance_max=config.xtd_task_balance_max,
            xtd_dispersion_weighting_enabled=config.xtd_dispersion_weighting_enabled,
            xtd_dispersion_sampling_enabled=config.xtd_dispersion_sampling_enabled,
            xtd_dispersion_xtd_mix=config.xtd_dispersion_xtd_mix,
            xtd_dispersion_floor_ratio=config.xtd_dispersion_floor_ratio,
            xtd_dispersion_beta=config.xtd_dispersion_beta,
            xtd_dispersion_min=config.xtd_dispersion_min,
            xtd_dispersion_max=config.xtd_dispersion_max,
            xtd_dispersion_sampling_mix=config.xtd_dispersion_sampling_mix,
            xtd_dispersion_transition_sampling_enabled=config.xtd_dispersion_transition_sampling_enabled,
            xtd_dispersion_transition_candidate_size=config.xtd_dispersion_transition_candidate_size,
            xtd_dispersion_transition_beta=config.xtd_dispersion_transition_beta,
            xtd_dispersion_transition_max_weight=config.xtd_dispersion_transition_max_weight,
            xtd_hard_replay_enabled=config.xtd_hard_replay_enabled,
            xtd_hard_replay_mode=config.xtd_hard_replay_mode,
            xtd_hard_replay_candidate_size=config.xtd_hard_replay_candidate_size,
            xtd_hard_replay_mix=config.xtd_hard_replay_mix,
            xtd_hard_replay_deficit_alpha=config.xtd_hard_replay_deficit_alpha,
            xtd_hard_replay_tail_threshold=config.xtd_hard_replay_tail_threshold,
            xtd_quadrant_rescue_strength=config.xtd_quadrant_rescue_strength,
            xtd_intra_sampling_mode=config.xtd_intra_sampling_mode,
            xtd_intra_sampling_candidate_size=config.xtd_intra_sampling_candidate_size,
            xtd_intra_sampling_mix=config.xtd_intra_sampling_mix,
            xtd_intra_sampling_beta=config.xtd_intra_sampling_beta,
            xtd_intra_sampling_top_quantile=config.xtd_intra_sampling_top_quantile,
            xtd_intra_sampling_positive_threshold=config.xtd_intra_sampling_positive_threshold,
            xtd_intra_sampling_low_positive_ratio_threshold=config.xtd_intra_sampling_low_positive_ratio_threshold,
            xtd_activity_score_mode=config.xtd_activity_score_mode,
            xtd_activity_top_quantile=config.xtd_activity_top_quantile,
            xtd_activity_epsilon=config.xtd_activity_epsilon,
            xtd_dead_score_mode=config.xtd_dead_score_mode,
            xtd_performance_delta_kappa=config.xtd_performance_delta_kappa,
            xtd_recovery_enabled=config.xtd_recovery_enabled,
            xtd_recovery_lambda_max=config.xtd_recovery_lambda_max,
            xtd_recovery_action_beta=config.xtd_recovery_action_beta,
            task_dropout_enabled=config.task_dropout_enabled,
            task_dropout_actor_enabled=config.task_dropout_actor_enabled,
            task_dropout_critic_enabled=config.task_dropout_critic_enabled,
            task_dropout_actor_base_rate=config.task_dropout_actor_base_rate,
            task_dropout_critic_base_rate=config.task_dropout_critic_base_rate,
            task_dropout_max_rate=config.task_dropout_max_rate,
            task_dropout_location=config.task_dropout_location,
            task_dropout_warmup_steps=config.task_dropout_warmup_steps,
            task_dropout_ramp_steps=config.task_dropout_ramp_steps,
            within_task_q_gap_weight_warmup_steps=config.within_task_q_gap_weight_warmup_steps,
            within_task_q_gap_weight_uncertainty_mode=config.within_task_q_gap_weight_uncertainty_mode,
            within_task_q_gap_weight_expectile=config.within_task_q_gap_weight_expectile,
            within_task_q_gap_weight_expectile_excess_scale=config.within_task_q_gap_weight_expectile_excess_scale,
            within_task_q_gap_weight_expectile_iters=config.within_task_q_gap_weight_expectile_iters,
            within_task_q_gap_weight_top_percentile=config.within_task_q_gap_weight_top_percentile,
            adaptive_task_sampling_enabled=config.adaptive_task_sampling_enabled,
            adaptive_task_sampling_warmup_steps=config.adaptive_task_sampling_warmup_steps,
            adaptive_task_return_ema_tau=config.adaptive_task_return_ema_tau,
            adaptive_task_progress_ema_tau=config.adaptive_task_progress_ema_tau,
            adaptive_task_useful_ema_tau=config.adaptive_task_useful_ema_tau,
            adaptive_task_return_beta=config.adaptive_task_return_beta,
            adaptive_task_progress_beta=config.adaptive_task_progress_beta,
            adaptive_task_weight_min=config.adaptive_task_weight_min,
            adaptive_task_weight_max=config.adaptive_task_weight_max,
            adaptive_task_useful_epsilon=config.adaptive_task_useful_epsilon,
            adaptive_task_sampling_score_max=config.adaptive_task_sampling_score_max,
            stalled_task_micro_signal_protection_enabled=config.stalled_task_micro_signal_protection_enabled,
            stalled_task_protection_warmup_steps=config.stalled_task_protection_warmup_steps,
            stalled_task_return_deficit_threshold=config.stalled_task_return_deficit_threshold,
            stalled_task_progress_stagnation_threshold=config.stalled_task_progress_stagnation_threshold,
            stalled_task_useful_fraction_threshold=config.stalled_task_useful_fraction_threshold,
            trajectory_return_sampling_enabled=config.trajectory_return_sampling_enabled,
            trajectory_return_sampling_warmup_steps=config.trajectory_return_sampling_warmup_steps,
            trajectory_return_weight_beta=config.trajectory_return_weight_beta,
            trajectory_return_min_score=config.trajectory_return_min_score,
            trajectory_return_candidate_size=config.trajectory_return_candidate_size,
            trajectory_return_adaptive_mix_enabled=config.trajectory_return_adaptive_mix_enabled,
            critic_scale_ema=jnp.ones((config.num_tasks,), dtype=jnp.float32),
            critic_task_share_ema=jnp.full(
                (config.num_tasks,),
                1.0 / config.num_tasks,
                dtype=jnp.float32,
            ),
            critic_target_mean_ema=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            critic_target_sq_mean_ema=jnp.ones((config.num_tasks,), dtype=jnp.float32),
            critic_grad_norm_ema=jnp.ones((config.num_tasks,), dtype=jnp.float32),
            xtd_predictor_ema_by_task=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            xtd_predictor_std_ema_by_task=jnp.zeros(
                (config.num_tasks,), dtype=jnp.float32
            ),
            xtd_signal_separation_ema_by_task=jnp.zeros(
                (config.num_tasks,), dtype=jnp.float32
            ),
            xtd_tail_mass_ema_by_task=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            xtd_ema_target_gap_by_task=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            xtd_peak_by_task=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            xtd_positive_ratio_ema_by_task=jnp.zeros(
                (config.num_tasks,), dtype=jnp.float32
            ),
            xtd_dispersion_ema_by_task=jnp.zeros(
                (config.num_tasks,), dtype=jnp.float32
            ),
            xtd_peak_revisit_ema_by_task=jnp.zeros(
                (config.num_tasks,), dtype=jnp.float32
            ),
            xtd_activity_score_by_task=jnp.zeros(
                (config.num_tasks,), dtype=jnp.float32
            ),
            xtd_dead_score_by_task=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            xtd_performance_score_by_task=jnp.zeros(
                (config.num_tasks,), dtype=jnp.float32
            ),
            td_error_mean_ema_by_task=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            td_error_std_ema_by_task=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            rollout_unlearning_actor_delta=jax.tree.map(jnp.zeros_like, actor.params),
            rollout_unlearning_stalled_task_mask=jnp.zeros(
                (config.num_tasks,), dtype=jnp.float32
            ),
            rollout_unlearning_source_task_mask=jnp.zeros(
                (config.num_tasks,), dtype=jnp.float32
            ),
            rollout_unlearning_active=jnp.asarray(0.0, dtype=jnp.float32),
            actor_q_gradient_norm_ema_by_task=jnp.zeros(
                (config.num_tasks,), dtype=jnp.float32
            ),
            train_return_ema_by_task=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            train_progress_ema_by_task=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            train_progress_sq_ema_by_task=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            train_return_best_by_task=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            adaptive_task_weight_by_task=jnp.ones((config.num_tasks,), dtype=jnp.float32),
            stalled_task_protected_mask=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            adaptive_useful_fraction_ema_by_task=jnp.ones(
                (config.num_tasks,), dtype=jnp.float32
            ),
            offpolicy_improve_ema=jnp.ones((config.num_tasks,), dtype=jnp.float32),
            success_ema_by_task=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            solved_task_mask=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            success_count_by_task=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            solved_eval_pass_count=jnp.zeros((config.num_tasks,), dtype=jnp.float32),
            learned_status_eval_count=jnp.asarray(0.0, dtype=jnp.float32),
            critic_uam_harm_norm_ema=jnp.asarray(0.0, dtype=jnp.float32),
            dynamic_reset_count=jnp.asarray(0.0, dtype=jnp.float32),
            stall_best_metric=jnp.asarray(-jnp.inf, dtype=jnp.float32),
            stall_no_improve_evals=jnp.asarray(0.0, dtype=jnp.float32),
            stall_cooldown_evals_left=jnp.asarray(0.0, dtype=jnp.float32),
            single_task_focus_active=jnp.asarray(
                float(config.single_task_focus_from_start), dtype=jnp.float32
            ),
            single_task_focus_switch_applied=jnp.asarray(
                float(config.single_task_focus_from_start), dtype=jnp.float32
            ),
            adaptive_task_sampling_active=jnp.asarray(0.0, dtype=jnp.float32),
            stalled_task_micro_signal_protection_active=jnp.asarray(
                0.0, dtype=jnp.float32
            ),
        )

    @override
    def spawn_replay_buffer(
        self, env_config: EnvConfig, config: OffPolicyTrainingConfig, seed: int = 1
    ) -> MultiTaskReplayBuffer:
        return MultiTaskReplayBuffer(
            total_capacity=config.buffer_size,
            num_tasks=self.num_tasks,
            env_obs_space=env_config.observation_space,
            env_action_space=env_config.action_space,
            seed=seed,
        )

    @override
    def spawn_success_buffer(
        self, env_config: EnvConfig, config: OffPolicyTrainingConfig, seed: int = 1
    ) -> ReplayBuffer | None:
        del config
        if not self.dual_actor_enabled:
            return None
        return ReplayBuffer(
            capacity=self.success_buffer_size,
            env_obs_space=env_config.observation_space,
            env_action_space=env_config.action_space,
            seed=seed,
        )

    @override
    def get_num_params(self) -> dict[str, int]:
        params = {
            "actor_num_params": sum(x.size for x in jax.tree.leaves(self.actor.params)),
            "critic_num_params": sum(
                x.size for x in jax.tree.leaves(self.critic.params)
            ),
            "xtd_predictor_num_params": sum(
                x.size for x in jax.tree.leaves(self.xtd_predictor.params)
            ),
        }
        if self.dual_actor_enabled:
            params["bc_actor_num_params"] = sum(
                x.size for x in jax.tree.leaves(self.bc_actor.params)
            )
        return params

    def _build_dummy_observations(self) -> jax.Array:
        return jnp.zeros((self.num_tasks, *self.observation_shape), dtype=jnp.float32)

    def _build_dummy_actions(self) -> jax.Array:
        return jnp.zeros((self.num_tasks, *self.action_shape), dtype=jnp.float32)

    def _spawn_actor_state(self, init_key: PRNGKeyArray) -> TrainState:
        actor_cls = (
            TaskDropoutContinuousActionPolicy
            if self._uses_hidden_actor_task_dropout()
            else ContinuousActionPolicy
        )
        actor_net = actor_cls(int(np.prod(self.action_shape)), config=self.actor_config)
        return TrainState.create(
            apply_fn=actor_net.apply,
            params=actor_net.init(init_key, self._build_dummy_observations()),
            tx=self.actor_config.network_config.optimizer.spawn(),
        )

    def _spawn_critic_state(self, init_key: PRNGKeyArray) -> CriticTrainState:
        critic_cls = partial(
            TaskDropoutQValueFunction
            if self._uses_hidden_critic_task_dropout()
            else QValueFunction,
            config=self.critic_config,
        )
        critic_net = Ensemble(critic_cls, num=self.num_critics)
        critic_init_params = critic_net.init(
            init_key,
            self._build_dummy_observations(),
            self._build_dummy_actions(),
        )
        return CriticTrainState.create(
            apply_fn=critic_net.apply,
            params=critic_init_params,
            target_params=critic_init_params,
            tx=self.critic_config.network_config.optimizer.spawn(),
        )

    def _spawn_alpha_state(self, init_key: PRNGKeyArray) -> TrainState:
        alpha_net = MultiTaskTemperature(self.num_tasks, self.initial_temperature)
        dummy_task_ids = jnp.ones((self.num_tasks, self.num_tasks), dtype=jnp.float32)
        return TrainState.create(
            apply_fn=alpha_net.apply,
            params=alpha_net.init(init_key, dummy_task_ids),
            tx=self.temperature_optimizer_config.spawn(),
        )

    def _spawn_xtd_predictor_state(self, init_key: PRNGKeyArray) -> TrainState:
        xtd_predictor_net = QValueFunction(config=self.critic_config)
        return TrainState.create(
            apply_fn=xtd_predictor_net.apply,
            params=xtd_predictor_net.init(
                init_key,
                self._build_dummy_observations(),
                self._build_dummy_actions(),
            ),
            tx=self.critic_config.network_config.optimizer.spawn(),
        )

    def _spawn_reset_states(
        self, mode: ResetMode, reset_key: PRNGKeyArray
    ) -> tuple[TrainState, CriticTrainState, TrainState, TrainState]:
        if mode == "rewind":
            master_key = jax.random.PRNGKey(self.initialization_seed)
            _, actor_key, critic_key, alpha_key, xtd_predictor_key = jax.random.split(
                master_key, 5
            )
        elif mode == "reinit":
            actor_key, critic_key, alpha_key, xtd_predictor_key = jax.random.split(
                reset_key, 4
            )
        else:
            raise ValueError(f"Invalid reset mode: {mode}")

        return (
            self._spawn_actor_state(actor_key),
            self._spawn_critic_state(critic_key),
            self._spawn_alpha_state(alpha_key),
            self._spawn_xtd_predictor_state(xtd_predictor_key),
        )

    def _initial_critic_stat_state(
        self,
    ) -> tuple[
        Float[Array, " num_tasks"],
        Float[Array, " num_tasks"],
        Float[Array, " num_tasks"],
        Float[Array, " num_tasks"],
    ]:
        return (
            jnp.ones((self.num_tasks,), dtype=jnp.float32),
            jnp.zeros((self.num_tasks,), dtype=jnp.float32),
            jnp.ones((self.num_tasks,), dtype=jnp.float32),
            jnp.ones((self.num_tasks,), dtype=jnp.float32),
        )

    def _params_norm(self, params: FrozenDict) -> Float[Array, ""]:
        flat_params, _ = flatten_util.ravel_pytree(params)
        return jnp.linalg.norm(flat_params)

    def _tree_zeros_like(self, tree: PyTree) -> PyTree:
        return jax.tree.map(jnp.zeros_like, tree)

    def _tree_scale(self, tree: PyTree, scalar: Float[Array, ""] | float) -> PyTree:
        return jax.tree.map(lambda x: x * scalar, tree)

    def _tree_add(self, tree_a: PyTree, tree_b: PyTree) -> PyTree:
        return jax.tree.map(lambda a, b: a + b, tree_a, tree_b)

    def _tree_sub(self, tree_a: PyTree, tree_b: PyTree) -> PyTree:
        return jax.tree.map(lambda a, b: a - b, tree_a, tree_b)

    def _tree_dot(self, tree_a: PyTree, tree_b: PyTree) -> Float[Array, ""]:
        flat_a, _ = flatten_util.ravel_pytree(tree_a)
        flat_b, _ = flatten_util.ravel_pytree(tree_b)
        return jnp.dot(flat_a, flat_b)

    def _tree_l2_norm(self, tree: PyTree) -> Float[Array, ""]:
        flat_tree, _ = flatten_util.ravel_pytree(tree)
        return jnp.linalg.norm(flat_tree)

    def _tree_all_finite(self, tree: PyTree) -> bool:
        leaves = jax.tree.leaves(tree)
        return bool(all(np.isfinite(np.asarray(jax.device_get(leaf))).all() for leaf in leaves))

    def _apply_tree_mask(self, tree: PyTree, mask_tree: PyTree) -> PyTree:
        return jax.tree.map(lambda x, m: x * m, tree, mask_tree)

    def _build_critic_uam_scope_mask(self, params: FrozenDict) -> FrozenDict:
        if self.critic_uam_scope == "full":
            return jax.tree.map(jnp.ones_like, params)

        depth = self.critic_config.network_config.depth
        selected_layers = {f"layer_{depth}"}
        if self.critic_uam_scope == "top_layers" and depth > 0:
            selected_layers.add(f"layer_{depth - 1}")

        def mask_leaf(path, leaf):
            path_keys = [getattr(key, "key", str(key)) for key in path]
            selected = any(layer_name in path_keys for layer_name in selected_layers)
            if not selected and self.critic_uam_scope == "head":
                selected = any(layer_name in path_keys for layer_name in {f"layer_{depth}"})
            return jnp.ones_like(leaf) if selected else jnp.zeros_like(leaf)

        return jax.tree_util.tree_map_with_path(mask_leaf, params)

    def _get_pending_reset_spec(
        self, total_steps: int
    ) -> tuple[ResetTarget, ResetMode, bool] | None:
        if (
            self.reset_target != "none"
            and total_steps in self.reset_steps
            and total_steps not in self.applied_reset_steps
        ):
            return self.reset_target, self.reset_mode, False
        if (
            self.late_reset_target != "none"
            and total_steps in self.late_reset_steps
            and total_steps not in self.applied_late_reset_steps
        ):
            return self.late_reset_target, self.late_reset_mode, True
        return None

    def _apply_reset_event(
        self,
        *,
        total_steps: int,
        reset_target: ResetTarget,
        reset_mode: ResetMode,
        is_late_reset: bool,
    ) -> tuple[Self, LogDict]:
        key, reset_key = jax.random.split(self.key)
        next_self = self.replace(key=key)
        reset_actor, reset_critic, reset_alpha, reset_xtd_predictor = (
            next_self._spawn_reset_states(
            reset_mode, reset_key
            )
        )

        actor_norm_before = self._params_norm(self.actor.params)
        bc_actor_norm_before = self._params_norm(self.bc_actor.params)
        critic_norm_before = self._params_norm(self.critic.params)
        alpha_norm_before = self._params_norm(self.alpha.params)
        xtd_predictor_norm_before = self._params_norm(self.xtd_predictor.params)

        new_actor = self.actor
        new_critic = self.critic
        new_alpha = self.alpha
        new_xtd_predictor = self.xtd_predictor
        critic_scale_ema = self.critic_scale_ema
        critic_target_mean_ema = self.critic_target_mean_ema
        critic_target_sq_mean_ema = self.critic_target_sq_mean_ema
        critic_grad_norm_ema = self.critic_grad_norm_ema
        xtd_predictor_ema_by_task = self.xtd_predictor_ema_by_task
        xtd_predictor_std_ema_by_task = self.xtd_predictor_std_ema_by_task
        xtd_signal_separation_ema_by_task = self.xtd_signal_separation_ema_by_task
        xtd_ema_target_gap_by_task = self.xtd_ema_target_gap_by_task
        xtd_peak_by_task = self.xtd_peak_by_task
        xtd_positive_ratio_ema_by_task = self.xtd_positive_ratio_ema_by_task
        xtd_dispersion_ema_by_task = self.xtd_dispersion_ema_by_task
        xtd_peak_revisit_ema_by_task = self.xtd_peak_revisit_ema_by_task
        xtd_activity_score_by_task = self.xtd_activity_score_by_task
        xtd_dead_score_by_task = self.xtd_dead_score_by_task
        xtd_performance_score_by_task = self.xtd_performance_score_by_task
        td_error_mean_ema_by_task = self.td_error_mean_ema_by_task
        td_error_std_ema_by_task = self.td_error_std_ema_by_task

        if reset_target in ("critic", "full", "rl"):
            new_critic = reset_critic
            new_xtd_predictor = reset_xtd_predictor
            (
                critic_scale_ema,
                critic_target_mean_ema,
                critic_target_sq_mean_ema,
                critic_grad_norm_ema,
            ) = self._initial_critic_stat_state()
            xtd_predictor_ema_by_task = jnp.zeros_like(self.xtd_predictor_ema_by_task)
            xtd_predictor_std_ema_by_task = jnp.zeros_like(
                self.xtd_predictor_std_ema_by_task
            )
            xtd_signal_separation_ema_by_task = jnp.zeros_like(
                self.xtd_signal_separation_ema_by_task
            )
            xtd_ema_target_gap_by_task = jnp.zeros_like(self.xtd_ema_target_gap_by_task)
            xtd_peak_by_task = jnp.zeros_like(self.xtd_peak_by_task)
            xtd_positive_ratio_ema_by_task = jnp.zeros_like(
                self.xtd_positive_ratio_ema_by_task
            )
            xtd_dispersion_ema_by_task = jnp.zeros_like(
                self.xtd_dispersion_ema_by_task
            )
            xtd_peak_revisit_ema_by_task = jnp.zeros_like(
                self.xtd_peak_revisit_ema_by_task
            )
            xtd_activity_score_by_task = jnp.zeros_like(self.xtd_activity_score_by_task)
            xtd_dead_score_by_task = jnp.zeros_like(self.xtd_dead_score_by_task)
            xtd_performance_score_by_task = jnp.zeros_like(
                self.xtd_performance_score_by_task
            )
            td_error_mean_ema_by_task = jnp.zeros_like(self.td_error_mean_ema_by_task)
            td_error_std_ema_by_task = jnp.zeros_like(self.td_error_std_ema_by_task)

        if reset_target in ("actor", "full", "rl"):
            new_actor = reset_actor
            new_alpha = reset_alpha

        applied_reset_steps = self.applied_reset_steps
        applied_late_reset_steps = self.applied_late_reset_steps
        if is_late_reset:
            applied_late_reset_steps = applied_late_reset_steps + (total_steps,)
        else:
            applied_reset_steps = applied_reset_steps + (total_steps,)

        next_self = next_self.replace(
            actor=new_actor,
            critic=new_critic,
            alpha=new_alpha,
            xtd_predictor=new_xtd_predictor,
            critic_scale_ema=critic_scale_ema,
            critic_target_mean_ema=critic_target_mean_ema,
            critic_target_sq_mean_ema=critic_target_sq_mean_ema,
            critic_grad_norm_ema=critic_grad_norm_ema,
            xtd_predictor_ema_by_task=xtd_predictor_ema_by_task,
            xtd_predictor_std_ema_by_task=xtd_predictor_std_ema_by_task,
            xtd_signal_separation_ema_by_task=xtd_signal_separation_ema_by_task,
            xtd_ema_target_gap_by_task=xtd_ema_target_gap_by_task,
            xtd_peak_by_task=xtd_peak_by_task,
            xtd_positive_ratio_ema_by_task=xtd_positive_ratio_ema_by_task,
            xtd_dispersion_ema_by_task=xtd_dispersion_ema_by_task,
            xtd_peak_revisit_ema_by_task=xtd_peak_revisit_ema_by_task,
            xtd_activity_score_by_task=xtd_activity_score_by_task,
            xtd_dead_score_by_task=xtd_dead_score_by_task,
            xtd_performance_score_by_task=xtd_performance_score_by_task,
            td_error_mean_ema_by_task=td_error_mean_ema_by_task,
            td_error_std_ema_by_task=td_error_std_ema_by_task,
            applied_reset_steps=applied_reset_steps,
            applied_late_reset_steps=applied_late_reset_steps,
        )

        total_reset_count = len(next_self.applied_reset_steps) + len(
            next_self.applied_late_reset_steps
        )
        logs: LogDict = {
            "reset/triggered": jnp.asarray(1.0, dtype=jnp.float32),
            "reset/count": jnp.asarray(float(total_reset_count), dtype=jnp.float32),
            "reset/primary_count": jnp.asarray(
                float(len(next_self.applied_reset_steps)), dtype=jnp.float32
            ),
            "reset/late_count": jnp.asarray(
                float(len(next_self.applied_late_reset_steps)), dtype=jnp.float32
            ),
            "reset/step": jnp.asarray(float(total_steps), dtype=jnp.float32),
            "reset/is_primary_schedule": jnp.asarray(
                float(not is_late_reset), dtype=jnp.float32
            ),
            "reset/is_late_schedule": jnp.asarray(
                float(is_late_reset), dtype=jnp.float32
            ),
            "reset/is_reinit": jnp.asarray(
                float(reset_mode == "reinit"), dtype=jnp.float32
            ),
            "reset/is_rewind": jnp.asarray(
                float(reset_mode == "rewind"), dtype=jnp.float32
            ),
            "reset/is_actor_target": jnp.asarray(
                float(reset_target == "actor"), dtype=jnp.float32
            ),
            "reset/is_critic_target": jnp.asarray(
                float(reset_target == "critic"), dtype=jnp.float32
            ),
            "reset/is_full_target": jnp.asarray(
                float(reset_target == "full"), dtype=jnp.float32
            ),
            "reset/is_rl_target": jnp.asarray(
                float(reset_target == "rl"), dtype=jnp.float32
            ),
            "reset/actor_params_norm_before": actor_norm_before,
            "reset/bc_actor_params_norm_before": bc_actor_norm_before,
            "reset/critic_params_norm_before": critic_norm_before,
            "reset/alpha_params_norm_before": alpha_norm_before,
            "reset/xtd_predictor_params_norm_before": xtd_predictor_norm_before,
            "reset/actor_params_norm_after": next_self._params_norm(
                next_self.actor.params
            ),
            "reset/bc_actor_params_norm_after": next_self._params_norm(
                next_self.bc_actor.params
            ),
            "reset/critic_params_norm_after": next_self._params_norm(
                next_self.critic.params
            ),
            "reset/alpha_params_norm_after": next_self._params_norm(
                next_self.alpha.params
            ),
            "reset/xtd_predictor_params_norm_after": next_self._params_norm(
                next_self.xtd_predictor.params
            ),
        }
        return next_self, logs

    def _apply_dynamic_reset(
        self,
        *,
        total_steps: int,
        reset_target: ResetTarget,
        reset_mode: ResetMode,
        reason: str,
    ) -> tuple[Self, LogDict]:
        key, reset_key = jax.random.split(self.key)
        next_self = self.replace(key=key)
        reset_actor, reset_critic, reset_alpha, reset_xtd_predictor = (
            next_self._spawn_reset_states(
            reset_mode, reset_key
            )
        )

        actor_norm_before = self._params_norm(self.actor.params)
        bc_actor_norm_before = self._params_norm(self.bc_actor.params)
        critic_norm_before = self._params_norm(self.critic.params)
        alpha_norm_before = self._params_norm(self.alpha.params)
        xtd_predictor_norm_before = self._params_norm(self.xtd_predictor.params)

        new_actor = self.actor
        new_critic = self.critic
        new_alpha = self.alpha
        new_xtd_predictor = self.xtd_predictor
        critic_scale_ema = self.critic_scale_ema
        critic_target_mean_ema = self.critic_target_mean_ema
        critic_target_sq_mean_ema = self.critic_target_sq_mean_ema
        critic_grad_norm_ema = self.critic_grad_norm_ema
        xtd_predictor_ema_by_task = self.xtd_predictor_ema_by_task
        xtd_predictor_std_ema_by_task = self.xtd_predictor_std_ema_by_task
        xtd_signal_separation_ema_by_task = self.xtd_signal_separation_ema_by_task
        xtd_ema_target_gap_by_task = self.xtd_ema_target_gap_by_task
        xtd_peak_by_task = self.xtd_peak_by_task
        xtd_positive_ratio_ema_by_task = self.xtd_positive_ratio_ema_by_task
        xtd_dispersion_ema_by_task = self.xtd_dispersion_ema_by_task
        xtd_peak_revisit_ema_by_task = self.xtd_peak_revisit_ema_by_task
        xtd_activity_score_by_task = self.xtd_activity_score_by_task
        xtd_dead_score_by_task = self.xtd_dead_score_by_task
        xtd_performance_score_by_task = self.xtd_performance_score_by_task
        td_error_mean_ema_by_task = self.td_error_mean_ema_by_task
        td_error_std_ema_by_task = self.td_error_std_ema_by_task

        if reset_target in ("critic", "full", "rl"):
            new_critic = reset_critic
            new_xtd_predictor = reset_xtd_predictor
            (
                critic_scale_ema,
                critic_target_mean_ema,
                critic_target_sq_mean_ema,
                critic_grad_norm_ema,
            ) = self._initial_critic_stat_state()
            xtd_predictor_ema_by_task = jnp.zeros_like(self.xtd_predictor_ema_by_task)
            xtd_predictor_std_ema_by_task = jnp.zeros_like(
                self.xtd_predictor_std_ema_by_task
            )
            xtd_signal_separation_ema_by_task = jnp.zeros_like(
                self.xtd_signal_separation_ema_by_task
            )
            xtd_ema_target_gap_by_task = jnp.zeros_like(self.xtd_ema_target_gap_by_task)
            xtd_peak_by_task = jnp.zeros_like(self.xtd_peak_by_task)
            xtd_positive_ratio_ema_by_task = jnp.zeros_like(
                self.xtd_positive_ratio_ema_by_task
            )
            xtd_dispersion_ema_by_task = jnp.zeros_like(
                self.xtd_dispersion_ema_by_task
            )
            xtd_peak_revisit_ema_by_task = jnp.zeros_like(
                self.xtd_peak_revisit_ema_by_task
            )
            xtd_activity_score_by_task = jnp.zeros_like(self.xtd_activity_score_by_task)
            xtd_dead_score_by_task = jnp.zeros_like(self.xtd_dead_score_by_task)
            xtd_performance_score_by_task = jnp.zeros_like(
                self.xtd_performance_score_by_task
            )
            td_error_mean_ema_by_task = jnp.zeros_like(self.td_error_mean_ema_by_task)
            td_error_std_ema_by_task = jnp.zeros_like(self.td_error_std_ema_by_task)

        if reset_target in ("actor", "full", "rl"):
            new_actor = reset_actor
            new_alpha = reset_alpha

        next_self = next_self.replace(
            actor=new_actor,
            critic=new_critic,
            alpha=new_alpha,
            xtd_predictor=new_xtd_predictor,
            critic_scale_ema=critic_scale_ema,
            critic_target_mean_ema=critic_target_mean_ema,
            critic_target_sq_mean_ema=critic_target_sq_mean_ema,
            critic_grad_norm_ema=critic_grad_norm_ema,
            xtd_predictor_ema_by_task=xtd_predictor_ema_by_task,
            xtd_predictor_std_ema_by_task=xtd_predictor_std_ema_by_task,
            xtd_signal_separation_ema_by_task=xtd_signal_separation_ema_by_task,
            xtd_ema_target_gap_by_task=xtd_ema_target_gap_by_task,
            xtd_peak_by_task=xtd_peak_by_task,
            xtd_positive_ratio_ema_by_task=xtd_positive_ratio_ema_by_task,
            xtd_dispersion_ema_by_task=xtd_dispersion_ema_by_task,
            xtd_peak_revisit_ema_by_task=xtd_peak_revisit_ema_by_task,
            xtd_activity_score_by_task=xtd_activity_score_by_task,
            xtd_dead_score_by_task=xtd_dead_score_by_task,
            xtd_performance_score_by_task=xtd_performance_score_by_task,
            td_error_mean_ema_by_task=td_error_mean_ema_by_task,
            td_error_std_ema_by_task=td_error_std_ema_by_task,
            dynamic_reset_count=self.dynamic_reset_count + 1.0,
            stall_no_improve_evals=jnp.asarray(0.0, dtype=jnp.float32),
            stall_cooldown_evals_left=jnp.asarray(
                float(self.stall_reset_cooldown_evals), dtype=jnp.float32
            ),
        )

        reason_is_solved = float(reason == "new_solved")
        reason_is_stall = float(reason == "stall")
        return next_self, {
            "dynamic_reset/triggered": jnp.asarray(1.0, dtype=jnp.float32),
            "dynamic_reset/count": next_self.dynamic_reset_count,
            "dynamic_reset/step": jnp.asarray(float(total_steps), dtype=jnp.float32),
            "dynamic_reset/is_reinit": jnp.asarray(
                float(reset_mode == "reinit"), dtype=jnp.float32
            ),
            "dynamic_reset/is_rewind": jnp.asarray(
                float(reset_mode == "rewind"), dtype=jnp.float32
            ),
            "dynamic_reset/is_actor_target": jnp.asarray(
                float(reset_target == "actor"), dtype=jnp.float32
            ),
            "dynamic_reset/is_critic_target": jnp.asarray(
                float(reset_target == "critic"), dtype=jnp.float32
            ),
            "dynamic_reset/is_full_target": jnp.asarray(
                float(reset_target == "full"), dtype=jnp.float32
            ),
            "dynamic_reset/is_rl_target": jnp.asarray(
                float(reset_target == "rl"), dtype=jnp.float32
            ),
            "dynamic_reset/reason_new_solved": jnp.asarray(
                reason_is_solved, dtype=jnp.float32
            ),
            "dynamic_reset/reason_stall": jnp.asarray(
                reason_is_stall, dtype=jnp.float32
            ),
            "dynamic_reset/actor_params_norm_before": actor_norm_before,
            "dynamic_reset/bc_actor_params_norm_before": bc_actor_norm_before,
            "dynamic_reset/critic_params_norm_before": critic_norm_before,
            "dynamic_reset/alpha_params_norm_before": alpha_norm_before,
            "dynamic_reset/xtd_predictor_params_norm_before": xtd_predictor_norm_before,
            "dynamic_reset/actor_params_norm_after": next_self._params_norm(
                next_self.actor.params
            ),
            "dynamic_reset/bc_actor_params_norm_after": next_self._params_norm(
                next_self.bc_actor.params
            ),
            "dynamic_reset/critic_params_norm_after": next_self._params_norm(
                next_self.critic.params
            ),
            "dynamic_reset/alpha_params_norm_after": next_self._params_norm(
                next_self.alpha.params
            ),
            "dynamic_reset/xtd_predictor_params_norm_after": next_self._params_norm(
                next_self.xtd_predictor.params
            ),
        }

    def _build_rl_task_weights(
        self, task_ids: Float[Array, "*batch num_tasks"]
    ) -> Float[Array, "*batch 1"]:
        solved_mask = task_ids @ self._get_bc_policy_task_mask().reshape(-1, 1)
        return 1.0 - solved_mask + solved_mask * self.solved_critic_weight

    def _normalize_batch_weights(
        self, weights: Float[Array, "*batch 1"] | None
    ) -> Float[Array, "*batch 1"] | None:
        if weights is None:
            return None
        mean_weight = weights.mean()
        return jnp.where(mean_weight > 1e-6, weights / mean_weight, weights)

    @override
    def get_task_solved_mask(self) -> npt.NDArray[np.bool_] | None:
        if not self.dual_actor_enabled:
            return None
        return np.asarray(
            jax.device_get(self._get_bc_policy_task_mask() > 0.5), dtype=bool
        )

    def _get_single_task_focus_mask(self) -> Float[Array, " num_tasks"]:
        task_mask = jax.nn.one_hot(
            self.single_task_focus_task_idx,
            self.num_tasks,
            dtype=jnp.float32,
        )
        return jnp.where(self.single_task_focus_active > 0.5, task_mask, jnp.zeros_like(task_mask))

    @override
    def get_replay_sampling_task_mask(self) -> npt.NDArray[np.bool_] | None:
        if self.single_task_focus_enabled and self.single_task_focus_active > 0.5:
            return np.asarray(
                jax.device_get(self._get_single_task_focus_mask() > 0.5), dtype=bool
            )
        if not self.dual_actor_enabled:
            return None
        return np.asarray(
            jax.device_get(self._get_bc_policy_task_mask() <= 0.5), dtype=bool
        )

    @override
    def get_online_replay_task_mask(self) -> npt.NDArray[np.bool_] | None:
        if self.single_task_focus_enabled and self.single_task_focus_active > 0.5:
            if self.single_task_focus_keep_online_replay:
                return None
            return np.asarray(
                jax.device_get(self._get_single_task_focus_mask() > 0.5), dtype=bool
            )
        if not self.offload_online_replay or not self.dual_actor_enabled:
            return None
        return np.asarray(
            jax.device_get(self._get_bc_policy_task_mask() <= 0.5), dtype=bool
        )

    def get_unlearning_task_mask(self) -> npt.NDArray[np.bool_] | None:
        if not self.dual_actor_enabled or self.unlearning_mode == "none":
            return None
        task_mask = np.asarray(
            jax.device_get(self._get_bc_policy_task_mask() > 0.5), dtype=bool
        )
        return task_mask if task_mask.any() else None

    @override
    def update_train_task_metrics(
        self,
        mean_train_return_per_task: dict[str, float],
        task_names: list[str],
        total_steps: int,
    ) -> tuple[Self, LogDict]:
        if not (
            self._uses_adaptive_task_sampling()
            or self._uses_stalled_task_micro_signal_protection()
            or self.stall_reset_metric_source == "progress_cv"
            or self.progress_noise_enabled
            or self.task_state_enabled
            or self._uses_xtd_activity_scoring()
            or self._uses_xtd_recovery()
        ):
            return self, {}

        return_ema = np.asarray(
            jax.device_get(self.train_return_ema_by_task), dtype=np.float32
        ).copy()
        progress_ema = np.asarray(
            jax.device_get(self.train_progress_ema_by_task), dtype=np.float32
        ).copy()
        best_return = np.asarray(
            jax.device_get(self.train_return_best_by_task), dtype=np.float32
        ).copy()
        adaptive_task_weight = np.asarray(
            jax.device_get(self.adaptive_task_weight_by_task), dtype=np.float32
        ).copy()
        useful_fraction_ema = np.asarray(
            jax.device_get(self.adaptive_useful_fraction_ema_by_task), dtype=np.float32
        ).reshape(-1).copy()
        stalled_task_protected_mask = np.zeros((self.num_tasks,), dtype=np.float32)
        current_returns = np.full((self.num_tasks,), np.nan, dtype=np.float32)
        available_task_names = set(mean_train_return_per_task)

        for task_idx, task_name in enumerate(task_names):
            resolved_task_name, _, matched = _resolve_eval_task_name(
                task_name, available_task_names
            )
            if matched:
                current_returns[task_idx] = float(mean_train_return_per_task[resolved_task_name])

        observed_mask = np.isfinite(current_returns)
        previous_return_ema = return_ema.copy()
        return_ema[observed_mask] = (
            self.adaptive_task_return_ema_tau * return_ema[observed_mask]
            + (1.0 - self.adaptive_task_return_ema_tau) * current_returns[observed_mask]
        )
        raw_progress = return_ema - previous_return_ema
        progress_ema[observed_mask] = (
            self.adaptive_task_progress_ema_tau * progress_ema[observed_mask]
            + (1.0 - self.adaptive_task_progress_ema_tau) * raw_progress[observed_mask]
        )
        progress_sq_ema = np.asarray(
            jax.device_get(self.train_progress_sq_ema_by_task), dtype=np.float32
        ).copy()
        progress_sq_ema[observed_mask] = (
            self.adaptive_task_progress_ema_tau * progress_sq_ema[observed_mask]
            + (1.0 - self.adaptive_task_progress_ema_tau) * raw_progress[observed_mask] ** 2
        )
        best_return = np.maximum(best_return, np.maximum(return_ema, 0.0))

        # --- Task-state signals (self-history normalized) ---
        # Always compute for logging; used for sampling/exploration when task_state_enabled.
        return_worst = np.asarray(
            jax.device_get(self.train_return_worst_by_task), dtype=np.float32
        ).copy()
        # Track min seen return; init to 0 so early steps treat 0 as worst.
        return_worst[observed_mask] = np.minimum(
            return_worst[observed_mask], return_ema[observed_mask]
        )
        return_range = np.maximum(best_return - return_worst, 1.0)
        # level ∈ [0,1]: 0 = at own worst, 1 = at own all-time best
        ts_level = np.clip((return_ema - return_worst) / return_range, 0.0, 1.0)
        ts_best_gap = 1.0 - ts_level
        # progress mean/std normalized by the task's own observed return range
        ts_progress_norm = progress_ema / return_range
        progress_var = np.maximum(progress_sq_ema - progress_ema**2, 0.0)
        ts_progress_std = np.sqrt(progress_var)
        ts_progress_std_norm = ts_progress_std / return_range
        # High recent progress std means the task is still moving; suppress rescue boost there.
        ts_quiet_gate = 1.0 - jax.nn.sigmoid(
            self.task_state_progress_std_gamma
            * (ts_progress_std_norm - self.task_state_progress_std_threshold)
        )

        history_mask = observed_mask | (np.abs(return_ema) > 1e-6) | (best_return > 1e-6)
        if history_mask.any():
            # Self-history state estimation, avoid cross-task raw return comparison.
            best_scale = np.maximum(np.maximum(best_return, np.abs(return_ema)), 1.0)
            return_deficit = np.maximum((best_return - return_ema) / best_scale, 0.0)

            progress_var = np.maximum(progress_sq_ema - progress_ema**2, 0.0)
            progress_std = np.sqrt(progress_var)
            progress_scale = np.maximum(progress_std, 1e-6)
            progress_stagnation = np.maximum(-progress_ema / progress_scale, 0.0)

            support_level = np.clip(useful_fraction_ema, 0.0, 1.0)
            support_gate = np.clip(
                support_level / max(self.adaptive_task_useful_epsilon, 1e-6),
                0.0,
                1.0,
            )

            raw_task_weight = (
                1.0
                + support_gate
                * (
                    self.adaptive_task_return_beta * return_deficit
                    + self.adaptive_task_progress_beta * progress_stagnation
                )
            )
            raw_task_weight = np.clip(
                raw_task_weight,
                self.adaptive_task_weight_min,
                self.adaptive_task_weight_max,
            )
            raw_task_weight[~history_mask] = 1.0
            mean_active_weight = max(float(raw_task_weight[history_mask].mean()), 1e-6)
            adaptive_task_weight = raw_task_weight / mean_active_weight
        else:
            return_deficit = np.zeros((self.num_tasks,), dtype=np.float32)
            progress_stagnation = np.zeros((self.num_tasks,), dtype=np.float32)
            support_level = np.zeros((self.num_tasks,), dtype=np.float32)
            support_gate = np.zeros((self.num_tasks,), dtype=np.float32)
            adaptive_task_weight.fill(1.0)

        # Task-state sampling weight: oversample underlearned tasks only when recent progress std is low.
        # weight_k = 1 + beta * best_gap_k * quiet_gate_k
        if self.task_state_enabled and history_mask.any():
            ts_weight_raw = 1.0 + self.task_state_sampling_beta * ts_best_gap * np.asarray(ts_quiet_gate, dtype=np.float32)
            ts_weight_raw[~history_mask] = 1.0
            mean_ts_weight = max(float(ts_weight_raw[history_mask].mean()), 1e-6)
            adaptive_task_weight = ts_weight_raw / mean_ts_weight

        adaptive_active = float(
            total_steps >= self.adaptive_task_sampling_warmup_steps and history_mask.any()
        )
        if adaptive_active <= 0.5:
            adaptive_task_weight.fill(1.0)

        if self._uses_stalled_task_micro_signal_protection():
            protection_active = float(
                total_steps >= self.stalled_task_protection_warmup_steps
                and history_mask.any()
            )
            stalled_mask = (
                history_mask
                & (return_deficit > self.stalled_task_return_deficit_threshold)
                & (
                    progress_stagnation
                    > self.stalled_task_progress_stagnation_threshold
                )
                & (
                    useful_fraction_ema
                    > self.stalled_task_useful_fraction_threshold
                )
            )
            if protection_active <= 0.5:
                stalled_mask[:] = False
            stalled_task_protected_mask = stalled_mask.astype(np.float32)
        else:
            protection_active = 0.0

        next_self = self.replace(
            train_return_ema_by_task=jnp.asarray(return_ema, dtype=jnp.float32),
            train_progress_ema_by_task=jnp.asarray(progress_ema, dtype=jnp.float32),
            train_progress_sq_ema_by_task=jnp.asarray(progress_sq_ema, dtype=jnp.float32),
            train_return_best_by_task=jnp.asarray(best_return, dtype=jnp.float32),
            train_return_worst_by_task=jnp.asarray(return_worst, dtype=jnp.float32),
            adaptive_task_weight_by_task=jnp.asarray(
                adaptive_task_weight, dtype=jnp.float32
            ),
            adaptive_task_sampling_active=jnp.asarray(adaptive_active, dtype=jnp.float32),
            stalled_task_protected_mask=jnp.asarray(
                stalled_task_protected_mask, dtype=jnp.float32
            ),
            stalled_task_micro_signal_protection_active=jnp.asarray(
                protection_active, dtype=jnp.float32
            ),
        )
        (
            xtd_performance_score,
            xtd_signal_score,
            xtd_dead_score,
            xtd_quadrant_id,
        ) = next_self._compute_xtd_quadrant_scores()
        task_dropout_actor_rate, task_dropout_critic_rate, task_dropout_logs = (
            next_self._compute_task_dropout_rates()
        )
        next_self = next_self.replace(
            xtd_activity_score_by_task=xtd_signal_score,
            xtd_dead_score_by_task=xtd_dead_score,
            xtd_performance_score_by_task=xtd_performance_score,
        )

        logs: LogDict = {
            "task_state/enabled": float(self.task_state_enabled),
            "task_state/level_mean": float(ts_level.mean()),
            "task_state/best_gap_mean": float(ts_best_gap.mean()),
            "task_state/progress_mean_norm_mean": float(ts_progress_norm.mean()),
            "task_state/progress_std_norm_mean": float(ts_progress_std_norm.mean()),
            "task_state/quiet_gate_mean": float(np.asarray(ts_quiet_gate, dtype=np.float32).mean()),
            "task_state/task_weight_mean": float(adaptive_task_weight.mean()),
            "task_state/task_weight_max": float(adaptive_task_weight.max()),
            "xtd/activity_score_mode_positive_ratio": float(
                self.xtd_activity_score_mode == "positive_ratio"
            ),
            "xtd/activity_score_mode_dispersion": float(
                self.xtd_activity_score_mode == "dispersion"
            ),
            "xtd/activity_score_mode_peak_revisit": float(
                self.xtd_activity_score_mode == "peak_revisit"
            ),
            "xtd/activity_score_mode_weighted": float(
                self.xtd_activity_score_mode == "weighted"
            ),
            "xtd/dead_score_mean": float(jax.device_get(xtd_dead_score.mean())),
            "quadrant/performance_score_mean": float(
                jax.device_get(xtd_performance_score.mean())
            ),
            "quadrant/signal_score_mean": float(jax.device_get(xtd_signal_score.mean())),
        }
        logs |= {
            key: float(jax.device_get(value)) if isinstance(value, jax.Array) else float(value)
            for key, value in task_dropout_logs.items()
        }
        logs |= {
            f"task_state/level_task_{task_idx}": float(v)
            for task_idx, v in enumerate(ts_level)
        }
        logs |= {
            f"task_state/best_gap_task_{task_idx}": float(v)
            for task_idx, v in enumerate(ts_best_gap)
        }
        logs |= {
            f"task_state/progress_mean_norm_task_{task_idx}": float(v)
            for task_idx, v in enumerate(ts_progress_norm)
        }
        logs |= {
            f"task_state/progress_std_norm_task_{task_idx}": float(v)
            for task_idx, v in enumerate(ts_progress_std_norm)
        }
        logs |= {
            f"task_state/quiet_gate_task_{task_idx}": float(v)
            for task_idx, v in enumerate(np.asarray(ts_quiet_gate, dtype=np.float32))
        }
        if self.task_state_enabled:
            ts_samp_w = 1.0 + self.task_state_sampling_beta * ts_best_gap * np.asarray(ts_quiet_gate, dtype=np.float32)
            logs |= {
                f"task_state/sampling_weight_task_{task_idx}": float(v)
                for task_idx, v in enumerate(ts_samp_w)
            }
        if self._uses_progress_noise():
            noise_scales = np.asarray(
                jax.device_get(self._get_progress_noise_scales()), dtype=np.float32
            )
            progress_std_vals = np.sqrt(
                np.maximum(progress_sq_ema - progress_ema ** 2, 0.0)
            )
            safe_std = np.maximum(progress_std_vals, self.progress_noise_std_min)
            z_vals = np.where(
                progress_std_vals > self.progress_noise_std_min,
                progress_ema / safe_std,
                0.0,
            )
            logs |= {"progress_noise/enabled": 1.0}
            logs |= {
                f"progress_noise/scale_task_{task_idx}": float(value)
                for task_idx, value in enumerate(noise_scales)
            }
            logs |= {
                f"progress_noise/z_task_{task_idx}": float(value)
                for task_idx, value in enumerate(z_vals)
            }
        logs |= {
            f"adaptive_sampling/return_deficit_task_{task_idx}": float(value)
            for task_idx, value in enumerate(return_deficit)
        }
        logs |= {
            f"adaptive_sampling/progress_stagnation_task_{task_idx}": float(value)
            for task_idx, value in enumerate(progress_stagnation)
        }
        logs |= {
            f"adaptive_sampling/task_weight_task_{task_idx}": float(value)
            for task_idx, value in enumerate(adaptive_task_weight)
        }
        if self._uses_stalled_task_micro_signal_protection():
            logs |= {
                "micro_signal_protection/enabled": 1.0,
                "micro_signal_protection/active": protection_active,
                "micro_signal_protection/protected_task_count": float(
                    stalled_task_protected_mask.sum()
                ),
            }
            logs |= {
                f"micro_signal_protection/return_deficit_task_{task_idx}": float(
                    value
                )
                for task_idx, value in enumerate(return_deficit)
            }
            logs |= {
                f"micro_signal_protection/progress_stagnation_task_{task_idx}": float(
                    value
                )
                for task_idx, value in enumerate(progress_stagnation)
            }
            logs |= {
                f"micro_signal_protection/useful_fraction_ema_task_{task_idx}": float(
                    value
                )
                for task_idx, value in enumerate(useful_fraction_ema)
            }
            logs |= {
                f"micro_signal_protection/protected_task_{task_idx}": float(value)
                for task_idx, value in enumerate(stalled_task_protected_mask)
            }
        logs |= {
            f"xtd/dead_score_task_{task_idx}": float(
                jax.device_get(xtd_dead_score[task_idx])
            )
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd/activity_score_task_{task_idx}": float(
                jax.device_get(xtd_signal_score[task_idx])
            )
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"quadrant/performance_score_task_{task_idx}": float(
                jax.device_get(xtd_performance_score[task_idx])
            )
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"quadrant/signal_score_task_{task_idx}": float(
                jax.device_get(xtd_signal_score[task_idx])
            )
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"quadrant/id_task_{task_idx}": float(
                jax.device_get(xtd_quadrant_id[task_idx])
            )
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"task_dropout/actor_rate_task_{task_idx}": float(
                jax.device_get(task_dropout_actor_rate[task_idx])
            )
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"task_dropout/critic_rate_task_{task_idx}": float(
                jax.device_get(task_dropout_critic_rate[task_idx])
            )
            for task_idx in range(self.num_tasks)
        }
        return next_self, logs

    @override
    def get_replay_sampling_task_distribution(
        self, task_indices: npt.NDArray[np.int_]
    ) -> tuple[npt.NDArray[np.float32] | None, LogDict]:
        task_indices_array = np.asarray(task_indices, dtype=np.int64).reshape(-1)
        # Task-state path: best-gap oversampling, suppressed when recent progress std is still high.
        if self.task_state_enabled and self._uses_adaptive_task_sampling():
            active = float(jax.device_get(self.adaptive_task_sampling_active))
            ret_ema = np.asarray(
                jax.device_get(self.train_return_ema_by_task), dtype=np.float32
            )
            ret_best = np.asarray(
                jax.device_get(self.train_return_best_by_task), dtype=np.float32
            )
            ret_worst = np.asarray(
                jax.device_get(self.train_return_worst_by_task), dtype=np.float32
            )
            progress_ema = np.asarray(
                jax.device_get(self.train_progress_ema_by_task), dtype=np.float32
            )
            progress_sq_ema = np.asarray(
                jax.device_get(self.train_progress_sq_ema_by_task), dtype=np.float32
            )
            ret_range = np.maximum(ret_best - ret_worst, 1.0)
            level_all = np.clip((ret_ema - ret_worst) / ret_range, 0.0, 1.0)
            best_gap_all = 1.0 - level_all
            progress_var = np.maximum(progress_sq_ema - progress_ema**2, 0.0)
            progress_std_norm_all = np.sqrt(progress_var) / ret_range
            quiet_gate_all = 1.0 - jax.nn.sigmoid(
                self.task_state_progress_std_gamma
                * (progress_std_norm_all - self.task_state_progress_std_threshold)
            )
            scores = (1.0 + self.task_state_sampling_beta * best_gap_all * np.asarray(quiet_gate_all, dtype=np.float32))[task_indices_array]
            if active <= 0.5:
                scores = np.ones_like(scores)
            sampling_probs = (scores / scores.sum()).astype(np.float32)
            logs: LogDict = {
                "task_state/sampling_active": active,
                "task_state/sampling_score_mean": float(scores.mean()),
                "task_state/sampling_score_max": float(scores.max()),
            }
            logs |= {
                f"task_state/sampling_prob_task_{int(idx)}": float(p)
                for idx, p in zip(task_indices_array, sampling_probs)
            }
            logs |= {
                f"task_state/sampling_weight_task_{int(idx)}": float(scores[i])
                for i, idx in enumerate(task_indices_array)
            }
            return sampling_probs, logs

        if self._uses_adaptive_task_sampling():
            active = float(jax.device_get(self.adaptive_task_sampling_active))
            task_weights = np.asarray(
                jax.device_get(self.adaptive_task_weight_by_task), dtype=np.float32
            ).reshape(-1)[task_indices_array]
            useful_fraction = np.asarray(
                jax.device_get(self.adaptive_useful_fraction_ema_by_task),
                dtype=np.float32,
            ).reshape(-1)[task_indices_array]
            corrected_scores = task_weights / np.maximum(
                useful_fraction,
                self.adaptive_task_useful_epsilon,
            )
            corrected_scores = np.clip(
                corrected_scores,
                self.adaptive_task_weight_min,
                self.adaptive_task_sampling_score_max,
            )
            if active <= 0.5 or not np.any(corrected_scores > 0.0):
                corrected_scores = np.ones_like(corrected_scores)
            corrected_scores = np.asarray(corrected_scores, dtype=np.float32).reshape(-1)
            sampling_probs = corrected_scores / corrected_scores.sum()
            sampling_probs = np.asarray(sampling_probs, dtype=np.float32).reshape(-1)

            logs: LogDict = {
                "adaptive_sampling/active_current": active,
                "adaptive_sampling/sampled_task_count": float(task_indices_array.size),
                "adaptive_sampling/sampling_score_mean": float(corrected_scores.mean()),
                "adaptive_sampling/sampling_score_max": float(corrected_scores.max()),
            }
            logs |= {
                f"adaptive_sampling/sampling_prob_task_{int(task_idx)}": float(prob)
                for task_idx, prob in zip(task_indices_array, sampling_probs)
            }
            logs |= {
                f"adaptive_sampling/useful_fraction_ema_task_{int(task_idx)}": float(value)
                for task_idx, value in zip(task_indices_array, useful_fraction)
            }
            logs |= {
                f"adaptive_sampling/sampling_score_task_{int(task_idx)}": float(value)
                for task_idx, value in zip(task_indices_array, corrected_scores)
            }
            return sampling_probs.astype(np.float32), logs

        if self._uses_xtd_hard_replay():
            active = float(jax.device_get(jnp.asarray(self._xtd_predictor_is_active())))
            scores, score_logs = self._compute_xtd_hard_replay_task_scores(
                task_indices_array
            )
            if active <= 0.5 or not np.any(scores > 0.0):
                scores = np.ones_like(scores, dtype=np.float32)
            hard_probs = scores / np.maximum(scores.sum(), 1e-8)
            uniform_probs = np.full_like(
                hard_probs,
                1.0 / max(hard_probs.size, 1),
                dtype=np.float32,
            )
            sampling_probs = (
                (1.0 - self.xtd_hard_replay_mix) * uniform_probs
                + self.xtd_hard_replay_mix * hard_probs
            )
            sampling_probs = sampling_probs / np.maximum(sampling_probs.sum(), 1e-8)
            logs: LogDict = {
                "xtd_hard_replay/enabled": 1.0,
                "xtd_hard_replay/active_current": active,
                "xtd_hard_replay/mode_regime": float(
                    self.xtd_hard_replay_mode == "regime"
                ),
                "xtd_hard_replay/mode_quadrant": float(
                    self.xtd_hard_replay_mode == "quadrant"
                ),
                "xtd_hard_replay/mode_quadrant_rescue": float(
                    self.xtd_hard_replay_mode == "quadrant_rescue"
                ),
                "xtd_hard_replay/mode_undertraining": float(
                    self.xtd_hard_replay_mode == "undertraining"
                ),
                "xtd_hard_replay/mix": float(self.xtd_hard_replay_mix),
                "xtd_hard_replay/sampled_task_count": float(task_indices_array.size),
            }
            logs |= {
                f"xtd_hard_replay/prob_task_{int(task_idx)}": float(prob)
                for task_idx, prob in zip(task_indices_array, sampling_probs)
            }
            logs |= score_logs
            return sampling_probs.astype(np.float32), logs

        if not self._uses_xtd_dispersion_sampling():
            return None, {}

        active = float(jax.device_get(jnp.asarray(self._xtd_dispersion_control_is_active())))
        dispersion_boost, dispersion_logs = self._compute_xtd_dispersion_boost()
        sampling_scores = np.asarray(
            jax.device_get(dispersion_boost), dtype=np.float32
        ).reshape(-1)[task_indices_array]
        if active <= 0.5 or not np.any(sampling_scores > 0.0):
            sampling_scores = np.ones_like(sampling_scores)
        boost_probs = sampling_scores / np.maximum(sampling_scores.sum(), 1e-8)
        uniform_probs = np.full_like(
            boost_probs,
            1.0 / max(boost_probs.size, 1),
            dtype=np.float32,
        )
        sampling_probs = (
            (1.0 - self.xtd_dispersion_sampling_mix) * uniform_probs
            + self.xtd_dispersion_sampling_mix * boost_probs
        )
        sampling_probs = sampling_probs / np.maximum(sampling_probs.sum(), 1e-8)
        logs = {
            "xtd_dispersion_sampling/active_current": active,
            "xtd_dispersion_sampling/sampled_task_count": float(task_indices_array.size),
            "xtd_dispersion_sampling/mix": float(self.xtd_dispersion_sampling_mix),
            "xtd_dispersion_sampling/score_mean": float(sampling_scores.mean()),
            "xtd_dispersion_sampling/score_max": float(sampling_scores.max()),
        }
        logs |= {
            f"xtd_dispersion_sampling/prob_task_{int(task_idx)}": float(prob)
            for task_idx, prob in zip(task_indices_array, sampling_probs)
        }
        logs |= {
            f"xtd_dispersion_sampling/score_task_{int(task_idx)}": float(value)
            for task_idx, value in zip(task_indices_array, sampling_scores)
        }
        logs |= {
            key.replace("xtd_dispersion/", "xtd_dispersion_sampling/source_"): float(
                jax.device_get(value)
            )
            for key, value in dispersion_logs.items()
            if key.startswith("xtd_dispersion/")
            and ("/boost_task_" in key or key.endswith("/boost_mean"))
        }
        return sampling_probs.astype(np.float32), logs

    @override
    def uses_trajectory_return_weighted_sampling(self) -> bool:
        return self._uses_trajectory_return_weighted_sampling()

    def _compute_trajectory_return_mix_by_task(
        self,
    ) -> tuple[npt.NDArray[np.float32], LogDict]:
        return_rank = np.asarray(
            jax.device_get(self._rank_normalize_task_values(self.train_return_ema_by_task)),
            dtype=np.float32,
        ).reshape(-1)
        signal_rank = np.asarray(
            jax.device_get(
                self._rank_normalize_task_values(self._selected_xtd_activity_signal())
            ),
            dtype=np.float32,
        ).reshape(-1)
        low_return = 1.0 - return_rank
        low_signal = 1.0 - signal_rank
        recovery_pressure = np.clip(low_return * low_signal, 0.0, 1.0)
        task_mix = recovery_pressure
        task_mix = np.asarray(np.clip(task_mix, 0.0, 1.0), dtype=np.float32)
        logs: LogDict = {
            "trajectory_sampling/adaptive_mix_enabled": 1.0,
            "trajectory_sampling/adaptive_mix_basis_return_xtd": 1.0,
            "trajectory_sampling/adaptive_mix_mean": float(task_mix.mean()),
            "trajectory_sampling/adaptive_mix_max": float(task_mix.max()),
            "trajectory_sampling/adaptive_mix_return_rank_mean": float(
                return_rank.mean()
            ),
            "trajectory_sampling/adaptive_mix_signal_rank_mean": float(
                signal_rank.mean()
            ),
            "trajectory_sampling/adaptive_mix_low_return_mean": float(
                low_return.mean()
            ),
            "trajectory_sampling/adaptive_mix_low_signal_mean": float(
                low_signal.mean()
            ),
            "trajectory_sampling/adaptive_mix_recovery_pressure_mean": float(
                recovery_pressure.mean()
            ),
            "trajectory_sampling/adaptive_mix_recovery_pressure_max": float(
                recovery_pressure.max()
            ),
        }
        logs |= {
            f"trajectory_sampling/adaptive_mix_task_{task_idx}": float(value)
            for task_idx, value in enumerate(task_mix)
        }
        logs |= {
            f"trajectory_sampling/adaptive_mix_return_rank_task_{task_idx}": float(
                value
            )
            for task_idx, value in enumerate(return_rank)
        }
        logs |= {
            f"trajectory_sampling/adaptive_mix_signal_rank_task_{task_idx}": float(
                value
            )
            for task_idx, value in enumerate(signal_rank)
        }
        logs |= {
            f"trajectory_sampling/adaptive_mix_low_signal_task_{task_idx}": float(
                value
            )
            for task_idx, value in enumerate(low_signal)
        }
        logs |= {
            f"trajectory_sampling/adaptive_mix_recovery_pressure_task_{task_idx}": float(
                value
            )
            for task_idx, value in enumerate(recovery_pressure)
        }
        return task_mix, logs

    @override
    def get_transition_sampling_options(
        self,
        total_steps: int,
        replay_buffer: AbstractReplayBuffer | None = None,
    ) -> tuple[dict[str, object], LogDict]:
        options: dict[str, object] = {}
        logs: LogDict = {}

        if self._uses_trajectory_return_weighted_sampling():
            active = float(total_steps >= self.trajectory_return_sampling_warmup_steps)
            protected_task_indices: list[int] | None = None
            task_mix_by_task: npt.NDArray[np.float32] | None = None
            if self._uses_stalled_task_micro_signal_protection():
                protected_task_indices = (
                    np.flatnonzero(
                        np.asarray(
                            jax.device_get(self.stalled_task_protected_mask),
                            dtype=np.float32,
                        )
                        > 0.5
                    )
                    .astype(np.int64)
                    .tolist()
                )
            adaptive_mix_logs: LogDict = {}
            if (
                self.trajectory_return_adaptive_mix_enabled
                and self.xtd_predictor_enabled
                and self._xtd_predictor_is_active()
            ):
                task_mix_by_task, adaptive_mix_logs = (
                    self._compute_trajectory_return_mix_by_task()
                )
            options |= {
                "trajectory_return_weighted": active > 0.5,
                "trajectory_return_weight_beta": self.trajectory_return_weight_beta,
                "trajectory_return_min_score": self.trajectory_return_min_score,
                "trajectory_return_candidate_size": self.trajectory_return_candidate_size,
                "trajectory_return_weighted_task_indices": protected_task_indices,
                "trajectory_return_mix_by_task": task_mix_by_task,
            }
            logs |= {
                "trajectory_sampling/enabled": 1.0,
                "trajectory_sampling/active": active,
                "trajectory_sampling/warmup_steps": float(
                    self.trajectory_return_sampling_warmup_steps
                ),
                "trajectory_sampling/weight_beta": float(
                    self.trajectory_return_weight_beta
                ),
                "trajectory_sampling/min_score": float(
                    self.trajectory_return_min_score
                ),
                "trajectory_sampling/candidate_size": float(
                    self.trajectory_return_candidate_size
                ),
                "trajectory_sampling/adaptive_mix_active": float(
                    task_mix_by_task is not None
                ),
            }
            logs |= adaptive_mix_logs
            if protected_task_indices is not None:
                logs["trajectory_sampling/protected_task_count"] = float(
                    len(protected_task_indices)
                )
                logs |= {
                    f"trajectory_sampling/protected_task_{task_idx}": 1.0
                    for task_idx in protected_task_indices
                }

        intra_sampling_options, intra_sampling_logs = (
            self._get_xtd_intra_transition_sampling_options(
                replay_buffer=replay_buffer,
                total_steps=total_steps,
            )
        )
        options |= intra_sampling_options
        logs |= intra_sampling_logs

        hard_replay_options, hard_replay_logs = self._get_xtd_hard_replay_transition_sampling_options(
            replay_buffer=replay_buffer,
        )
        options |= hard_replay_options
        logs |= hard_replay_logs

        td_priority_options, td_priority_logs = (
            self._get_dispersion_td_priority_sampling_options(
                replay_buffer=replay_buffer,
                total_steps=total_steps,
            )
        )
        if not hard_replay_options and not intra_sampling_options:
            options |= td_priority_options
            logs |= td_priority_logs
        return options, logs

    def _get_xtd_intra_transition_sampling_options(
        self,
        replay_buffer: AbstractReplayBuffer | None,
        total_steps: int,
    ) -> tuple[dict[str, object], LogDict]:
        if not self._uses_xtd_intra_sampling() or not isinstance(
            replay_buffer, MultiTaskReplayBuffer
        ):
            return {}, {}

        active = float(jax.device_get(jnp.asarray(self._xtd_predictor_is_active())))
        logs: LogDict = {
            "xtd_intra_sampling/enabled": 1.0,
            "xtd_intra_sampling/active": active,
            "xtd_intra_sampling/mode_high_xtd": float(
                self.xtd_intra_sampling_mode == "high_xtd"
            ),
            "xtd_intra_sampling/mode_positive_xtd": float(
                self.xtd_intra_sampling_mode == "positive_xtd"
            ),
            "xtd_intra_sampling/mode_topk_xtd": float(
                self.xtd_intra_sampling_mode == "topk_xtd"
            ),
            "xtd_intra_sampling/mode_low_positive_high_xtd": float(
                self.xtd_intra_sampling_mode == "low_positive_high_xtd"
            ),
            "xtd_intra_sampling/candidate_size": float(
                self.xtd_intra_sampling_candidate_size
            ),
            "xtd_intra_sampling/mix": float(self.xtd_intra_sampling_mix),
            "xtd_intra_sampling/beta": float(self.xtd_intra_sampling_beta),
            "xtd_intra_sampling/top_quantile": float(
                self.xtd_intra_sampling_top_quantile
            ),
            "xtd_intra_sampling/positive_threshold": float(
                self.xtd_intra_sampling_positive_threshold
            ),
            "xtd_intra_sampling/low_positive_ratio_threshold": float(
                self.xtd_intra_sampling_low_positive_ratio_threshold
            ),
        }
        if active <= 0.5:
            return {}, logs

        candidate_size = max(int(self.xtd_intra_sampling_candidate_size), 1)
        task_indices = np.arange(self.num_tasks, dtype=np.int64)
        candidate_map, candidate_batch = replay_buffer.get_task_candidate_batch(
            task_indices.tolist(), candidate_size=candidate_size
        )
        split_data = ReplayBufferSamples(
            jnp.asarray(candidate_batch.observations),
            jnp.asarray(candidate_batch.actions),
            jnp.asarray(candidate_batch.next_observations),
            jnp.asarray(candidate_batch.dones),
            jnp.asarray(candidate_batch.rewards),
        )
        task_ids = split_data.observations[..., -self.num_tasks :]
        split_alpha_vals = self._compute_probe_alpha_values(task_ids)
        split_target_means = split_target_stds = None
        if self._uses_target_stats():
            current_target_means, current_target_stds = (
                self._current_critic_target_stats()
            )
            split_target_means = current_target_means.reshape(self.num_tasks, 1, 1)
            split_target_stds = current_target_stds.reshape(self.num_tasks, 1, 1)

        predictions = self._predict_split_xtd_errors(
            self.xtd_predictor.params,
            split_data,
        )
        td_key = jax.random.fold_in(
            self.key, int(np.asarray(self.critic.step).item()) + int(total_steps)
        )
        signed_td, _ = self._compute_split_signed_td_errors(
            split_data,
            split_alpha_vals,
            split_target_means,
            split_target_stds,
            td_key,
        )

        predictions_np = np.asarray(
            jax.device_get(predictions), dtype=np.float32
        ).squeeze(-1)
        signed_td_np = np.asarray(jax.device_get(signed_td), dtype=np.float32).squeeze(-1)
        priority_prob_map: dict[int, npt.NDArray[np.float64]] = {}
        mode = self.xtd_intra_sampling_mode

        for row_idx, task_idx in enumerate(task_indices):
            task_pred = predictions_np[row_idx]
            task_signed_td = signed_td_np[row_idx]
            positive_mask = (
                task_signed_td > self.xtd_intra_sampling_positive_threshold
            )
            positive_ratio = float(positive_mask.mean())
            task_mix = float(self.xtd_intra_sampling_mix)

            if mode == "positive_xtd":
                signal = np.maximum(
                    task_signed_td - self.xtd_intra_sampling_positive_threshold,
                    0.0,
                )
                scale = max(float(signal.std()), float(self.xtd_predictor_epsilon))
                priority_weights = 1.0 + self.xtd_intra_sampling_beta * (signal / scale)
            elif mode == "topk_xtd":
                top_quantile = float(
                    np.clip(self.xtd_intra_sampling_top_quantile, 1e-6, 1.0)
                )
                cutoff = float(np.quantile(task_pred, 1.0 - top_quantile))
                priority_weights = 1.0 + self.xtd_intra_sampling_beta * (
                    task_pred >= cutoff
                ).astype(np.float32)
            else:
                task_mean = float(task_pred.mean())
                task_std = max(float(task_pred.std()), float(self.xtd_predictor_epsilon))
                task_z = (task_pred - task_mean) / task_std
                priority_weights = 1.0 + self.xtd_intra_sampling_beta * np.maximum(
                    task_z, 0.0
                )
                if (
                    mode == "low_positive_high_xtd"
                    and positive_ratio
                    >= self.xtd_intra_sampling_low_positive_ratio_threshold
                ):
                    task_mix = 0.0

            priority_weights = np.maximum(priority_weights, 0.0).astype(np.float32)
            if not np.any(priority_weights > 0.0):
                priority_weights = np.ones_like(priority_weights, dtype=np.float32)
            priority_probs = priority_weights / np.maximum(priority_weights.sum(), 1e-8)
            uniform_probs = np.full_like(
                priority_probs,
                1.0 / max(priority_probs.size, 1),
                dtype=np.float32,
            )
            final_probs = (
                (1.0 - task_mix) * uniform_probs
                + task_mix * priority_probs
            )
            final_probs = final_probs / np.maximum(final_probs.sum(), 1e-8)
            priority_prob_map[int(task_idx)] = final_probs.astype(np.float64)

            logs[f"xtd_intra_sampling/positive_ratio_task_{int(task_idx)}"] = (
                positive_ratio
            )
            logs[f"xtd_intra_sampling/prob_max_task_{int(task_idx)}"] = float(
                final_probs.max()
            )
            logs[f"xtd_intra_sampling/mix_task_{int(task_idx)}"] = task_mix
            logs[f"xtd_intra_sampling/signal_mean_task_{int(task_idx)}"] = float(
                task_pred.mean()
            )
            logs[f"xtd_intra_sampling/signal_std_task_{int(task_idx)}"] = float(
                task_pred.std()
            )

        return {
            "td_priority_candidate_indices_by_task": candidate_map,
            "td_priority_sample_probs_by_task": priority_prob_map,
        }, logs

    def _get_xtd_hard_replay_transition_sampling_options(
        self,
        replay_buffer: AbstractReplayBuffer | None,
    ) -> tuple[dict[str, object], LogDict]:
        if not self._uses_xtd_hard_replay() or not isinstance(
            replay_buffer, MultiTaskReplayBuffer
        ):
            return {}, {}

        active = float(jax.device_get(jnp.asarray(self._xtd_predictor_is_active())))
        logs: LogDict = {
            "xtd_hard_replay/enabled_transition": 1.0,
            "xtd_hard_replay/active_transition": active,
            "xtd_hard_replay/candidate_size": float(self.xtd_hard_replay_candidate_size),
            "xtd_hard_replay/tail_threshold": float(self.xtd_hard_replay_tail_threshold),
        }
        if active <= 0.5:
            return {}, logs

        candidate_size = max(int(self.xtd_hard_replay_candidate_size), 1)
        task_indices = np.arange(self.num_tasks, dtype=np.int64)
        candidate_map, candidate_batch = replay_buffer.get_task_candidate_batch(
            task_indices.tolist(), candidate_size=candidate_size
        )
        predictions = self._predict_split_xtd_errors(
            self.xtd_predictor.params,
            ReplayBufferSamples(
                jnp.asarray(candidate_batch.observations),
                jnp.asarray(candidate_batch.actions),
                jnp.asarray(candidate_batch.next_observations),
                jnp.asarray(candidate_batch.dones),
                jnp.asarray(candidate_batch.rewards),
            ),
        )
        predictions_np = np.asarray(jax.device_get(predictions), dtype=np.float32).squeeze(-1)
        priority_prob_map: dict[int, npt.NDArray[np.float64]] = {}
        if self._uses_xtd_hard_replay_undertraining():
            (
                _task_score_scale,
                transition_mix_scale,
                rank_emphasis,
                undertraining_logs,
            ) = self._compute_xtd_undertraining_controller()
            tail_emphasis = rank_emphasis
            transition_mix_scale_np = np.asarray(
                jax.device_get(transition_mix_scale), dtype=np.float32
            ).reshape(-1)
            tail_emphasis_np = np.asarray(
                jax.device_get(tail_emphasis), dtype=np.float32
            ).reshape(-1)
            mode_index_np = np.full((self.num_tasks,), -3, dtype=np.int32)
            logs |= {
                key: float(jax.device_get(value))
                if isinstance(value, jax.Array)
                else float(value)
                for key, value in undertraining_logs.items()
                if key.startswith("xtd_undertraining/")
            }
        elif self._uses_xtd_hard_replay_quadrant_rescue():
            (
                _task_score_scale,
                transition_mix_scale,
                tail_emphasis,
                _gradient_uplift,
                quadrant_index,
                quadrant_logs,
            ) = self._compute_xtd_quadrant_rescue_controller()
            transition_mix_scale_np = np.asarray(
                jax.device_get(transition_mix_scale), dtype=np.float32
            ).reshape(-1)
            tail_emphasis_np = np.asarray(
                jax.device_get(tail_emphasis), dtype=np.float32
            ).reshape(-1)
            mode_index_np = np.asarray(
                jax.device_get(quadrant_index), dtype=np.int32
            ).reshape(-1)
            logs |= {
                key: float(jax.device_get(value))
                if isinstance(value, jax.Array)
                else float(value)
                for key, value in quadrant_logs.items()
                if key.startswith("xtd_quadrant_rescue/")
            }
        elif self._uses_xtd_hard_replay_regime():
            (
                _task_score_scale,
                transition_mix_scale,
                tail_emphasis,
                regime_logs,
            ) = self._compute_xtd_regime_controller()
            transition_mix_scale_np = np.asarray(
                jax.device_get(transition_mix_scale), dtype=np.float32
            ).reshape(-1)
            tail_emphasis_np = np.asarray(
                jax.device_get(tail_emphasis), dtype=np.float32
            ).reshape(-1)
            mode_index_np = np.full((self.num_tasks,), -2, dtype=np.int32)
            logs |= {
                key: float(jax.device_get(value))
                if isinstance(value, jax.Array)
                else float(value)
                for key, value in regime_logs.items()
                if key.startswith("xtd_regime/")
            }
        elif self._uses_xtd_hard_replay_quadrant():
            (
                _task_score_scale,
                transition_mix_scale,
                tail_emphasis,
                quadrant_index,
                quadrant_logs,
            ) = self._compute_xtd_quadrant_controller()
            transition_mix_scale_np = np.asarray(
                jax.device_get(transition_mix_scale), dtype=np.float32
            ).reshape(-1)
            tail_emphasis_np = np.asarray(
                jax.device_get(tail_emphasis), dtype=np.float32
            ).reshape(-1)
            mode_index_np = np.asarray(
                jax.device_get(quadrant_index), dtype=np.int32
            ).reshape(-1)
            logs |= {
                key: float(jax.device_get(value))
                if isinstance(value, jax.Array)
                else float(value)
                for key, value in quadrant_logs.items()
                if key.startswith("xtd_quadrant/")
            }
        else:
            transition_mix_scale_np = np.ones((self.num_tasks,), dtype=np.float32)
            tail_emphasis_np = np.ones((self.num_tasks,), dtype=np.float32)
            mode_index_np = np.full((self.num_tasks,), -1, dtype=np.int32)

        for row_idx, task_idx in enumerate(task_indices):
            task_pred = predictions_np[row_idx]
            if self._uses_xtd_hard_replay_undertraining():
                task_rank = (
                    np.argsort(np.argsort(task_pred, kind="stable"), kind="stable").astype(
                        np.float32
                    )
                    / max(task_pred.size - 1, 1)
                )
                task_tail = task_rank
            else:
                task_mean = float(task_pred.mean())
                task_std = float(max(task_pred.std(), float(self.xtd_predictor_epsilon)))
                task_z = (task_pred - task_mean) / task_std
                task_tail = np.maximum(task_z - self.xtd_hard_replay_tail_threshold, 0.0)
            tail_scale = float(tail_emphasis_np[int(task_idx)])
            task_mix = float(self.xtd_hard_replay_mix * transition_mix_scale_np[int(task_idx)])
            priority_weights = 1.0 + tail_scale * task_tail
            priority_probs = priority_weights / np.maximum(priority_weights.sum(), 1e-8)
            uniform_probs = np.full_like(
                priority_probs,
                1.0 / max(priority_probs.size, 1),
                dtype=np.float32,
            )
            final_probs = (
                (1.0 - task_mix) * uniform_probs
                + task_mix * priority_probs
            )
            final_probs = final_probs / np.maximum(final_probs.sum(), 1e-8)
            priority_prob_map[int(task_idx)] = final_probs.astype(np.float64)
            logs[f"xtd_hard_replay/tail_mass_task_{int(task_idx)}"] = float(task_tail.mean())
            logs[f"xtd_hard_replay/prob_max_task_{int(task_idx)}"] = float(
                final_probs.max()
            )
            logs[f"xtd_hard_replay/transition_mix_task_{int(task_idx)}"] = task_mix
            logs[f"xtd_hard_replay/tail_scale_task_{int(task_idx)}"] = tail_scale
            if self._uses_xtd_hard_replay_undertraining():
                logs[f"xtd_hard_replay/rank_mean_task_{int(task_idx)}"] = float(
                    task_tail.mean()
                )
            logs[f"xtd_hard_replay/quadrant_index_task_{int(task_idx)}"] = float(
                mode_index_np[int(task_idx)]
            )

        return {
            "td_priority_candidate_indices_by_task": candidate_map,
            "td_priority_sample_probs_by_task": priority_prob_map,
        }, logs

    def _get_dispersion_td_priority_sampling_options(
        self,
        replay_buffer: AbstractReplayBuffer | None,
        total_steps: int,
    ) -> tuple[dict[str, object], LogDict]:
        if (
            not self._uses_xtd_dispersion_transition_sampling()
            or not isinstance(replay_buffer, MultiTaskReplayBuffer)
        ):
            return {}, {}

        active = float(jax.device_get(jnp.asarray(self._xtd_dispersion_control_is_active())))
        logs: LogDict = {
            "td_priority_sampling/enabled": 1.0,
            "td_priority_sampling/active": active,
            "td_priority_sampling/candidate_size": float(
                self.xtd_dispersion_transition_candidate_size
            ),
            "td_priority_sampling/beta": float(
                self.xtd_dispersion_transition_beta
            ),
            "td_priority_sampling/max_weight": float(
                self.xtd_dispersion_transition_max_weight
            ),
        }
        if active <= 0.5:
            return {}, logs

        candidate_size = max(int(self.xtd_dispersion_transition_candidate_size), 1)
        task_indices = np.arange(self.num_tasks, dtype=np.int64)
        candidate_map, candidate_batch = replay_buffer.get_task_candidate_batch(
            task_indices.tolist(), candidate_size=candidate_size
        )
        split_data = ReplayBufferSamples(
            jnp.asarray(candidate_batch.observations),
            jnp.asarray(candidate_batch.actions),
            jnp.asarray(candidate_batch.next_observations),
            jnp.asarray(candidate_batch.dones),
            jnp.asarray(candidate_batch.rewards),
        )
        split_alpha_vals = self.alpha.apply_fn(self.alpha.params, split_data.observations)

        split_target_means = split_target_stds = None
        if self.critic_scale_method == "popart_style":
            target_means, target_stds = self._current_critic_target_stats()
            split_target_means = target_means.reshape(self.num_tasks, 1, 1)
            split_target_stds = target_stds.reshape(self.num_tasks, 1, 1)

        td_key = jax.random.PRNGKey(int(total_steps + self.initialization_seed))
        td_errors, _ = self._compute_split_abs_td_errors(
            split_data,
            split_alpha_vals,
            split_target_means,
            split_target_stds,
            td_key,
        )
        td_errors_np = np.asarray(jax.device_get(td_errors), dtype=np.float32).squeeze(-1)
        dispersion_boost, _ = self._compute_xtd_dispersion_boost()
        dispersion_boost_np = np.asarray(
            jax.device_get(dispersion_boost), dtype=np.float32
        ).reshape(-1)

        denom = max(self.xtd_dispersion_max - 1.0, float(self.xtd_predictor_epsilon))
        strength_by_task = np.clip((dispersion_boost_np - 1.0) / denom, 0.0, 1.0)
        priority_prob_map: dict[int, npt.NDArray[np.float64]] = {}

        for row_idx, task_idx in enumerate(task_indices):
            task_td = td_errors_np[row_idx]
            task_td_mean = float(task_td.mean())
            task_td_std = float(max(task_td.std(), float(self.within_task_td_weight_epsilon)))
            normalized_td = (task_td - task_td_mean) / task_td_std
            raw_weights = 1.0 + self.xtd_dispersion_transition_beta * np.maximum(
                normalized_td, 0.0
            )
            raw_weights = np.clip(
                raw_weights,
                a_min=1.0,
                a_max=self.xtd_dispersion_transition_max_weight,
            )
            priority_probs = raw_weights / np.maximum(raw_weights.sum(), 1e-8)
            uniform_probs = np.full_like(
                priority_probs,
                1.0 / max(priority_probs.size, 1),
                dtype=np.float32,
            )
            task_strength = float(strength_by_task[int(task_idx)])
            final_probs = (1.0 - task_strength) * uniform_probs + task_strength * priority_probs
            final_probs = final_probs / np.maximum(final_probs.sum(), 1e-8)
            priority_prob_map[int(task_idx)] = final_probs.astype(np.float64)

            logs[f"td_priority_sampling/strength_task_{int(task_idx)}"] = task_strength
            logs[f"td_priority_sampling/td_mean_task_{int(task_idx)}"] = task_td_mean
            logs[f"td_priority_sampling/td_std_task_{int(task_idx)}"] = task_td_std
            logs[f"td_priority_sampling/prob_max_task_{int(task_idx)}"] = float(
                final_probs.max()
            )

        logs["td_priority_sampling/enabled_task_count"] = float(
            np.sum(strength_by_task > 1e-6)
        )
        options: dict[str, object] = {
            "td_priority_candidate_indices_by_task": candidate_map,
            "td_priority_sample_probs_by_task": priority_prob_map,
        }
        return options, logs

    @override
    def register_successful_tasks(
        self, task_indices: npt.NDArray[np.int_]
    ) -> tuple[Self, LogDict]:
        if not self.dual_actor_enabled or task_indices.size == 0:
            return self, {}

        counts = np.asarray(jax.device_get(self.success_count_by_task), dtype=np.float32)
        np.add.at(counts, task_indices.astype(np.int64), 1.0)
        next_self = self.replace(
            success_count_by_task=jnp.asarray(counts, dtype=jnp.float32)
        )
        bc_ready_mask = counts >= self.bc_min_success_samples
        logs: LogDict = {
            "dual_actor/recent_success_episodes": float(task_indices.size),
            "dual_actor/num_bc_ready_tasks": float(bc_ready_mask.sum()),
            "dual_actor/success_count_mean": float(counts.mean()),
            "dual_actor/success_count_max": float(counts.max()),
        }
        logs |= {
            f"dual_actor/task_success_count_{task_idx}": float(count)
            for task_idx, count in enumerate(counts)
        }
        return next_self, logs

    @override
    def update_task_solved_status(
        self,
        mean_success_per_task: dict[str, float],
        task_names: list[str],
        total_steps: int,
    ) -> tuple[Self, LogDict]:
        if not self._uses_task_partitioning():
            return self, {}

        current_mask = np.asarray(
            jax.device_get(self._get_learned_task_mask() > 0.5), dtype=bool
        ).copy()
        success_ema = np.asarray(
            jax.device_get(self.success_ema_by_task), dtype=np.float32
        ).copy()
        success_counts = np.asarray(
            jax.device_get(self.success_count_by_task), dtype=np.float32
        )
        bc_ready_mask = success_counts >= self.bc_min_success_samples
        learned_ready_mask = (
            bc_ready_mask
            if self.dual_actor_enabled and self.bc_route_requires_ready
            else np.ones((self.num_tasks,), dtype=bool)
        )
        pass_counts = np.asarray(
            jax.device_get(self.solved_eval_pass_count), dtype=np.float32
        ).copy()
        eval_count = float(jax.device_get(self.learned_status_eval_count)) + 1.0
        should_update_partition = (
            int(eval_count) % self.learned_status_update_interval_evals == 0
        )
        next_mask = current_mask.copy()
        task_success_values = np.zeros((self.num_tasks,), dtype=np.float32)
        td_scales = np.asarray(jax.device_get(self.critic_scale_ema), dtype=np.float32)
        td_scale_mean = max(float(td_scales.mean()), float(self.critic_scale_epsilon))
        td_ratio = td_scales / td_scale_mean
        improve_scores = np.asarray(
            jax.device_get(self.offpolicy_improve_ema), dtype=np.float32
        )
        improve_mean = max(
            float(improve_scores.mean()), float(self.critic_scale_epsilon)
        )
        improve_ratio = improve_scores / improve_mean
        available_task_names = set(mean_success_per_task)
        alias_used_count = 0
        eval_match_count = 0
        internal_candidate_mask = np.zeros((self.num_tasks,), dtype=bool)

        for task_idx, task_name in enumerate(task_names):
            resolved_task_name, alias_used, matched = _resolve_eval_task_name(
                task_name, available_task_names
            )
            success_rate = float(mean_success_per_task.get(resolved_task_name, 0.0))
            task_success_values[task_idx] = success_rate
            success_ema[task_idx] = (
                self.learned_success_ema_tau * success_ema[task_idx]
                + (1.0 - self.learned_success_ema_tau) * success_rate
            )
            alias_used_count += int(alias_used)
            eval_match_count += int(matched)
            if not should_update_partition:
                next_mask[task_idx] = current_mask[task_idx]
                continue

            if self.internal_learned_partition_enabled:
                learned_candidate = (
                    td_ratio[task_idx] <= self.internal_learned_td_ratio_threshold
                    and improve_ratio[task_idx]
                    <= self.internal_learned_improve_ratio_threshold
                    and learned_ready_mask[task_idx]
                )
            else:
                learned_candidate = (
                    success_ema[task_idx] >= self.learned_threshold
                    and learned_ready_mask[task_idx]
                )
            internal_candidate_mask[task_idx] = learned_candidate
            if current_mask[task_idx] and self.solved_lock_enabled:
                next_mask[task_idx] = True
                continue
            if learned_candidate:
                pass_counts[task_idx] += 1.0
            else:
                pass_counts[task_idx] = 0.0
            next_mask[task_idx] = pass_counts[task_idx] >= self.learned_patience

        newly_solved = np.logical_and(next_mask, np.logical_not(current_mask))
        next_self = self.replace(
            success_ema_by_task=jnp.asarray(success_ema, dtype=jnp.float32),
            solved_task_mask=jnp.asarray(next_mask, dtype=jnp.float32),
            solved_eval_pass_count=jnp.asarray(pass_counts, dtype=jnp.float32),
            learned_status_eval_count=jnp.asarray(eval_count, dtype=jnp.float32),
        )

        unresolved_mask = np.logical_not(next_mask)
        target_task_success = mean_success_per_task.get(self.stall_reset_target_task)
        if (
            self.stall_reset_target_task in available_task_names
            and self.stall_reset_target_task in task_names
        ):
            focus_task_idx = task_names.index(self.stall_reset_target_task)
            focus_success_metric = (
                task_success_values[focus_task_idx]
                if unresolved_mask[focus_task_idx]
                else (
                    float(task_success_values[unresolved_mask].mean())
                    if unresolved_mask.any()
                    else 1.0
                )
            )
        elif target_task_success is not None:
            focus_success_metric = float(target_task_success)
        else:
            focus_success_metric = (
                float(task_success_values[unresolved_mask].mean())
                if unresolved_mask.any()
                else 1.0
            )
        focus_metric = focus_success_metric
        focus_xtd_gap = np.nan
        focus_xtd_gap_norm = np.nan
        focus_cv = np.nan
        focus_progress = np.nan
        if self.stall_reset_metric_source == "progress_cv":
            progress_ema_arr = np.asarray(
                jax.device_get(self.train_progress_ema_by_task), dtype=np.float32
            ).reshape(-1)
            if (
                self.stall_reset_target_task in available_task_names
                and self.stall_reset_target_task in task_names
            ):
                focus_task_idx = task_names.index(self.stall_reset_target_task)
                focus_progress = float(
                    progress_ema_arr[focus_task_idx]
                    if unresolved_mask[focus_task_idx]
                    else (
                        float(progress_ema_arr[unresolved_mask].mean())
                        if unresolved_mask.any()
                        else 0.0
                    )
                )
            else:
                focus_progress = (
                    float(progress_ema_arr[unresolved_mask].mean())
                    if unresolved_mask.any()
                    else 0.0
                )
            focus_metric = focus_progress
            if self._xtd_predictor_is_active():
                std_ema_arr = np.asarray(
                    jax.device_get(self.xtd_predictor_std_ema_by_task), dtype=np.float32
                ).reshape(-1)
                mean_ema_arr = np.asarray(
                    jax.device_get(self.xtd_predictor_ema_by_task), dtype=np.float32
                ).reshape(-1)
                cv_by_task = std_ema_arr / np.maximum(
                    mean_ema_arr, self.xtd_predictor_epsilon
                )
                if (
                    self.stall_reset_target_task in available_task_names
                    and self.stall_reset_target_task in task_names
                ):
                    focus_task_idx = task_names.index(self.stall_reset_target_task)
                    focus_cv = float(
                        cv_by_task[focus_task_idx]
                        if unresolved_mask[focus_task_idx]
                        else (
                            float(cv_by_task[unresolved_mask].mean())
                            if unresolved_mask.any()
                            else float(cv_by_task.mean())
                        )
                    )
                else:
                    focus_cv = (
                        float(cv_by_task[unresolved_mask].mean())
                        if unresolved_mask.any()
                        else float(cv_by_task.mean())
                    )
        if (
            self.stall_reset_metric_source != "success"
            and self.stall_reset_metric_source != "progress_cv"
            and self._xtd_predictor_is_active()
        ):
            xtd_gap_by_task = np.asarray(
                jax.device_get(self.xtd_ema_target_gap_by_task), dtype=np.float32
            ).reshape(-1)
            if (
                self.stall_reset_target_task in available_task_names
                and self.stall_reset_target_task in task_names
            ):
                focus_task_idx = task_names.index(self.stall_reset_target_task)
                focus_xtd_gap = (
                    float(xtd_gap_by_task[focus_task_idx])
                    if unresolved_mask[focus_task_idx]
                    else (
                        float(xtd_gap_by_task[unresolved_mask].mean())
                        if unresolved_mask.any()
                        else float(xtd_gap_by_task.mean())
                    )
                )
            else:
                focus_xtd_gap = (
                    float(xtd_gap_by_task[unresolved_mask].mean())
                    if unresolved_mask.any()
                    else float(xtd_gap_by_task.mean())
                )
            gap_reference = max(
                float(xtd_gap_by_task[unresolved_mask].mean())
                if unresolved_mask.any()
                else float(xtd_gap_by_task.mean()),
                self.xtd_predictor_epsilon,
            )
            focus_xtd_gap_norm = focus_xtd_gap / gap_reference
            if self.stall_reset_metric_source == "xtd_gap":
                focus_metric = -focus_xtd_gap_norm
            else:
                focus_metric = (
                    focus_success_metric
                    - self.stall_reset_xtd_gap_beta * focus_xtd_gap_norm
                )

        best_metric = float(jax.device_get(self.stall_best_metric))
        no_improve_evals = float(jax.device_get(self.stall_no_improve_evals))
        cooldown_evals_left = float(jax.device_get(self.stall_cooldown_evals_left))

        if focus_metric > best_metric + self.stall_reset_min_delta:
            best_metric = focus_metric
            no_improve_evals = 0.0
        elif unresolved_mask.any():
            no_improve_evals += 1.0

        cooldown_evals_left = max(cooldown_evals_left - 1.0, 0.0)

        next_self = next_self.replace(
            stall_best_metric=jnp.asarray(best_metric, dtype=jnp.float32),
            stall_no_improve_evals=jnp.asarray(no_improve_evals, dtype=jnp.float32),
            stall_cooldown_evals_left=jnp.asarray(
                cooldown_evals_left, dtype=jnp.float32
            ),
        )

        dynamic_reset_logs: LogDict = {}
        if (
            self.dynamic_reset_target != "none"
            and self.reset_on_new_solved
            and newly_solved.any()
        ):
            next_self, dynamic_reset_logs = next_self._apply_dynamic_reset(
                total_steps=total_steps,
                reset_target=self.dynamic_reset_target,
                reset_mode=self.dynamic_reset_mode,
                reason="new_solved",
            )
            next_self = next_self.replace(
                stall_best_metric=jnp.asarray(focus_metric, dtype=jnp.float32)
            )
        elif (
            self.dynamic_reset_target != "none"
            and self.stall_reset_enabled
            and unresolved_mask.any()
            and cooldown_evals_left <= 0.0
            and no_improve_evals >= self.stall_reset_patience_evals
            and (
                self.stall_reset_metric_source != "progress_cv"
                or (np.isfinite(focus_cv) and focus_cv < self.stall_reset_cv_threshold)
            )
        ):
            next_self, dynamic_reset_logs = next_self._apply_dynamic_reset(
                total_steps=total_steps,
                reset_target=self.dynamic_reset_target,
                reset_mode=self.dynamic_reset_mode,
                reason="stall",
            )
            next_self = next_self.replace(
                stall_best_metric=jnp.asarray(focus_metric, dtype=jnp.float32)
            )

        logs: LogDict = {
            "partition/num_learned_tasks": float(next_mask.sum()),
            "partition/num_active_tasks": float(np.logical_not(next_mask).sum()),
            "partition/newly_learned_tasks": float(newly_solved.sum()),
            "partition/update_applied": float(should_update_partition),
            "partition/internal_enabled": float(self.internal_learned_partition_enabled),
            "partition/internal_td_ratio_threshold": float(
                self.internal_learned_td_ratio_threshold
            ),
            "partition/internal_improve_ratio_threshold": float(
                self.internal_learned_improve_ratio_threshold
            ),
            "partition/internal_candidate_tasks": float(
                internal_candidate_mask.sum()
            ),
            "partition/internal_td_ratio_mean": float(td_ratio.mean()),
            "partition/internal_improve_ratio_mean": float(improve_ratio.mean()),
            "dual_actor/num_solved_tasks": float(next_mask.sum()),
            "dual_actor/newly_solved_tasks": float(newly_solved.sum()),
            "dual_actor/num_bc_ready_tasks": float(bc_ready_mask.sum()),
            "dual_actor/num_bc_policy_tasks": float(
                np.logical_and(next_mask, bc_ready_mask).sum()
            ),
            "dual_actor/task_name_alias_used_count": float(alias_used_count),
            "dual_actor/task_eval_match_count": float(eval_match_count),
            "scheduler/focus_metric": float(focus_metric),
            "scheduler/focus_success_metric": float(focus_success_metric),
            "scheduler/focus_xtd_gap": float(focus_xtd_gap)
            if np.isfinite(focus_xtd_gap)
            else np.nan,
            "scheduler/focus_xtd_gap_norm": float(focus_xtd_gap_norm)
            if np.isfinite(focus_xtd_gap_norm)
            else np.nan,
            "scheduler/focus_cv": float(focus_cv) if np.isfinite(focus_cv) else np.nan,
            "scheduler/focus_progress": float(focus_progress) if np.isfinite(focus_progress) else np.nan,
            "scheduler/cv_gate_open": float(
                self.stall_reset_metric_source != "progress_cv"
                or not np.isfinite(focus_cv)
                or focus_cv < self.stall_reset_cv_threshold
            ),
            "scheduler/focus_metric_source_success": float(
                self.stall_reset_metric_source == "success"
            ),
            "scheduler/focus_metric_source_hybrid": float(
                self.stall_reset_metric_source == "hybrid_success_xtd_gap"
            ),
            "scheduler/focus_metric_source_gap": float(
                self.stall_reset_metric_source == "xtd_gap"
            ),
            "scheduler/focus_metric_source_progress_cv": float(
                self.stall_reset_metric_source == "progress_cv"
            ),
            "scheduler/stall_no_improve_evals": float(no_improve_evals),
            "scheduler/stall_cooldown_evals_left": float(cooldown_evals_left),
            "partition/learned_tasks_csv": ",".join(
                [task_name for task_name, is_learned in zip(task_names, next_mask) if is_learned]
            ),
            "partition/active_tasks_csv": ",".join(
                [task_name for task_name, is_learned in zip(task_names, next_mask) if not is_learned]
            ),
        }
        logs |= {
            f"dual_actor/task_success_eval_{task_idx}": float(success)
            for task_idx, success in enumerate(task_success_values)
        }
        logs |= {
            f"partition/task_success_ema_{task_idx}": float(success)
            for task_idx, success in enumerate(success_ema)
        }
        logs |= {
            f"partition/task_td_ratio_{task_idx}": float(value)
            for task_idx, value in enumerate(td_ratio)
        }
        logs |= {
            f"partition/task_improve_ratio_{task_idx}": float(value)
            for task_idx, value in enumerate(improve_ratio)
        }
        logs |= {
            f"partition/task_internal_candidate_{task_idx}": float(is_candidate)
            for task_idx, is_candidate in enumerate(internal_candidate_mask)
        }
        logs |= {
            f"dual_actor/task_is_solved_{task_idx}": float(is_solved)
            for task_idx, is_solved in enumerate(next_mask)
        }
        logs |= {
            f"dual_actor/task_bc_ready_{task_idx}": float(is_ready)
            for task_idx, is_ready in enumerate(bc_ready_mask)
        }
        return next_self, logs | dynamic_reset_logs

    @override
    def maybe_parameter_reset(self, total_steps: int) -> tuple[Self, LogDict]:
        reset_spec = self._get_pending_reset_spec(total_steps)
        if reset_spec is None:
            return self, {}
        reset_target, reset_mode, is_late_reset = reset_spec
        return self._apply_reset_event(
            total_steps=total_steps,
            reset_target=reset_target,
            reset_mode=reset_mode,
            is_late_reset=is_late_reset,
        )

    @override
    def maybe_single_task_focus_switch(
        self, total_steps: int
    ) -> tuple[Self, LogDict, bool]:
        if (
            not self.single_task_focus_enabled
            or self.single_task_focus_active > 0.5
            or self.single_task_focus_switch_applied > 0.5
            or total_steps < self.single_task_focus_switch_step
        ):
            return self, {}, False

        next_self = self
        logs: LogDict = {}
        if self.single_task_focus_switch_reset_target != "none":
            next_self, reset_logs = next_self._apply_dynamic_reset(
                total_steps=total_steps,
                reset_target=self.single_task_focus_switch_reset_target,
                reset_mode=self.single_task_focus_switch_reset_mode,
                reason="single_task_focus_switch",
            )
            logs |= {
                f"single_task_focus_reset/{key}": value
                for key, value in reset_logs.items()
            }

        next_self = next_self.replace(
            single_task_focus_active=jnp.asarray(1.0, dtype=jnp.float32),
            single_task_focus_switch_applied=jnp.asarray(1.0, dtype=jnp.float32),
        )
        logs |= {
            "single_task_focus/enabled": 1.0,
            "single_task_focus/active": 1.0,
            "single_task_focus/switch_applied": 1.0,
            "single_task_focus/switch_step": float(total_steps),
            "single_task_focus/task_idx": float(self.single_task_focus_task_idx),
            "single_task_focus/from_start": float(self.single_task_focus_from_start),
            "single_task_focus/keep_online_replay": float(
                self.single_task_focus_keep_online_replay
            ),
            "single_task_focus/clear_replay_on_switch": float(
                self.single_task_focus_clear_replay_on_switch
            ),
            "single_task_focus/reset_on_switch": float(
                self.single_task_focus_switch_reset_target != "none"
            ),
        }
        return next_self, logs, self.single_task_focus_clear_replay_on_switch

    @override
    def sample_action(self, observation: Observation) -> tuple[Self, Action]:
        if self.dual_actor_enabled:
            bc_policy_task_mask = self._get_bc_policy_task_mask()
            action, key, use_bc_actor = _sample_dual_action(
                self.actor,
                self.bc_actor,
                observation,
                bc_policy_task_mask,
                self.key,
            )
            next_self = self.replace(key=key)
            del use_bc_actor
            return next_self, jax.device_get(action)
        if self._uses_rollout_bias_unlearning():
            if self.rollout_bias_unlearning_mode == "noise_control":
                action, key = _sample_action_with_rollout_target_noise(
                    self.actor,
                    observation,
                    self.key,
                    self.rollout_unlearning_stalled_task_mask,
                    self.rollout_bias_unlearning_noise_scale,
                    self.rollout_bias_unlearning_noise_clip,
                )
            else:
                action, key = _sample_action_with_rollout_bias_unlearning(
                    self.actor,
                    observation,
                    self.key,
                    self.rollout_unlearning_actor_delta,
                    self.rollout_unlearning_stalled_task_mask,
                )
            return self.replace(key=key), jax.device_get(action)
        if (
            self._uses_adv_exploration_noise()
            or self._uses_offpolicy_improve_noise()
            or self._uses_trap_rescue_noise()
        ):
            rollout_task_multipliers = jnp.ones_like(self.critic_scale_ema)
            rollout_noise_scale = 0.0
            rollout_noise_clip = 0.0
            if self._uses_adv_exploration_noise():
                rollout_task_multipliers *= self._get_adv_exploration_task_multipliers()
                rollout_noise_scale = max(
                    rollout_noise_scale, self.adv_exploration_noise_scale
                )
                rollout_noise_clip = max(
                    rollout_noise_clip, self.adv_exploration_noise_clip
                )
            if self._uses_offpolicy_improve_noise():
                rollout_task_multipliers *= (
                    self._get_offpolicy_improve_task_multipliers()
                )
                rollout_noise_scale = max(
                    rollout_noise_scale, self.offpolicy_improve_noise_scale
                )
                rollout_noise_clip = max(
                    rollout_noise_clip, self.offpolicy_improve_noise_clip
                )
            if self._uses_trap_rescue_noise():
                rollout_task_multipliers *= self._get_trap_rescue_task_multipliers()
                rollout_noise_scale = max(
                    rollout_noise_scale, self.trap_rescue_noise_scale
                )
                rollout_noise_clip = max(
                    rollout_noise_clip, self.trap_rescue_noise_clip
                )
            action, key = _sample_action_with_task_noise(
                self.actor,
                observation,
                self.key,
                rollout_task_multipliers,
                rollout_noise_scale,
                rollout_noise_clip,
            )
        elif self._uses_progress_noise():
            noise_scales = self._get_progress_noise_scales()
            action, key = _sample_action_with_progress_noise(
                self.actor,
                observation,
                self.key,
                noise_scales,
            )
        else:
            action, key = _sample_action(self.actor, observation, self.key)
        return self.replace(key=key), jax.device_get(action)

    @override
    def eval_action(self, observations: Observation) -> Action:
        if self.dual_actor_enabled:
            bc_policy_task_mask = self._get_bc_policy_task_mask()
            action, use_bc_actor = _eval_dual_action(
                self.actor,
                self.bc_actor,
                observations,
                bc_policy_task_mask,
            )
            del use_bc_actor
            return jax.device_get(action)
        return jax.device_get(_eval_action(self.actor, observations))

    def split_data_by_tasks(
        self,
        data: PyTree[Float[Array, "batch data_dim"]],
        task_ids: Float[npt.NDArray, "batch num_tasks"],
    ) -> PyTree[Float[Array, "num_tasks per_task_batch data_dim"]]:
        tasks = jnp.argmax(task_ids, axis=1)
        sorted_indices = jnp.argsort(tasks)

        def group_by_task_leaf(
            leaf: Float[Array, "batch data_dim"],
        ) -> Float[Array, "task task_batch data_dim"]:
            leaf_sorted = leaf[sorted_indices]
            return leaf_sorted.reshape(self.num_tasks, -1, leaf.shape[1])

        return jax.tree.map(group_by_task_leaf, data), sorted_indices

    def unsplit_data_by_tasks(
        self,
        split_data: PyTree[Float[Array, "num_tasks per_task_batch data_dim"]],
        sort_indices: jax.Array,
    ) -> PyTree[Float[Array, "batch data_dim"]]:
        def reconstruct_leaf(
            leaf: Float[Array, "num_tasks per_task_batch data_dim"],
        ) -> Float[Array, "batch data_dim"]:
            batch_size = leaf.shape[0] * leaf.shape[1]
            flat = leaf.reshape(batch_size, leaf.shape[-1])
            # Create inverse permutation
            inverse_indices = jnp.zeros_like(sort_indices)
            inverse_indices = inverse_indices.at[sort_indices].set(
                jnp.arange(batch_size)
            )
            return flat[inverse_indices]

        return jax.tree.map(reconstruct_leaf, split_data)

    def _clip_q_values(self, q_values: Float[Array, "..."]) -> Float[Array, "..."]:
        if self.max_q_value is None:
            return q_values
        return jnp.clip(q_values, -self.max_q_value, self.max_q_value)

    def _uses_batch_scale_method(self) -> bool:
        return self.critic_scale_method in (
            "adv_std",
            "adv_abs_mean",
            "hard_q_gap_std",
            "td_std",
            "xtd_std",
        )

    def _uses_target_stats(self) -> bool:
        return self.critic_scale_method in ("target_zscore", "popart_style")

    def _uses_popart_style(self) -> bool:
        return self.critic_scale_method == "popart_style"

    def _uses_gradient_balancing(self) -> bool:
        return self.critic_scale_method in (
            "ema_unitgrad",
            "shared_ema_unitgrad",
            "per_task_clip",
        )

    def _uses_adv_exploration_alpha(self) -> bool:
        return self.adv_exploration_mode in ("alpha", "alpha_noise")

    def _uses_adv_exploration_noise(self) -> bool:
        return self.adv_exploration_mode in ("noise", "alpha_noise")

    def _uses_offpolicy_improve_alpha(self) -> bool:
        return self.offpolicy_improve_alpha_enabled and self._uses_scale_guided_rescue()

    def _uses_offpolicy_improve_noise(self) -> bool:
        return self.offpolicy_improve_noise_enabled and self._uses_scale_guided_rescue()

    def _uses_offpolicy_improve_actor_weight(self) -> bool:
        return (
            self.offpolicy_improve_actor_weight_enabled
            and self._uses_scale_guided_rescue()
        )

    def _uses_internal_learned_partition(self) -> bool:
        return self.internal_learned_partition_enabled and self._uses_task_partitioning()

    def _uses_trap_rescue_alpha(self) -> bool:
        return self.trap_rescue_alpha_enabled and self._uses_scale_guided_rescue()

    def _uses_trap_rescue_noise(self) -> bool:
        return self.trap_rescue_noise_enabled and self._uses_scale_guided_rescue()

    def _uses_trap_rescue_actor_weight(self) -> bool:
        return self.trap_rescue_actor_weight_enabled and self._uses_scale_guided_rescue()

    def _uses_progress_noise(self) -> bool:
        return self.progress_noise_enabled

    def _get_progress_noise_scales(self) -> Float[Array, " num_tasks"]:
        progress_ema = self.train_progress_ema_by_task
        progress_sq_ema = self.train_progress_sq_ema_by_task
        progress_var = jnp.maximum(progress_sq_ema - progress_ema ** 2, 0.0)
        progress_std = jnp.sqrt(progress_var)
        # When std is unreliable (cold start), z = 0 → sigmoid(0) = 0.5 → sigma/2
        std_reliable = progress_std > self.progress_noise_std_min
        safe_std = jnp.where(std_reliable, progress_std, jnp.ones_like(progress_std))
        z = jnp.where(std_reliable, progress_ema / safe_std, jnp.zeros_like(progress_ema))
        return self.progress_noise_sigma * jax.nn.sigmoid(-self.progress_noise_beta * z)

    def _uses_scale_guided_rescue(self) -> bool:
        return self.critic_scale_method in ("adv_std", "td_std", "xtd_std", "xtd_cv")

    def _uses_state_adv_weighting(self) -> bool:
        return self.state_adv_weighting_enabled and self.critic_scale_method == "adv_std"

    def _uses_critic_gini_balancing(self) -> bool:
        return (
            self.critic_gini_balancing_enabled
            and self.critic_scale_method == "adv_std"
        )

    def _uses_within_task_td_weighting(self) -> bool:
        return self.within_task_td_weighting_enabled

    def _uses_xtd_predictor(self) -> bool:
        return self.xtd_predictor_enabled

    def _uses_rollout_bias_unlearning(self) -> bool:
        return self.rollout_bias_unlearning_enabled and self.xtd_predictor_enabled

    def _uses_xtd_probe(self) -> bool:
        return self.xtd_probe_enabled and self.xtd_predictor_enabled

    def _uses_xtd_task_balancing(self) -> bool:
        return self.xtd_task_balance_mode != "none" and self.xtd_predictor_enabled

    def _uses_xtd_dispersion_weighting(self) -> bool:
        return self.xtd_dispersion_weighting_enabled and self.xtd_predictor_enabled

    def _uses_xtd_dispersion_sampling(self) -> bool:
        return self.xtd_dispersion_sampling_enabled and self.xtd_predictor_enabled

    def _uses_xtd_dispersion_transition_sampling(self) -> bool:
        return (
            self.xtd_dispersion_transition_sampling_enabled and self.xtd_predictor_enabled
        )

    def _uses_xtd_hard_replay(self) -> bool:
        return self.xtd_hard_replay_enabled and self.xtd_predictor_enabled

    def _uses_xtd_hard_replay_quadrant(self) -> bool:
        return self._uses_xtd_hard_replay() and self.xtd_hard_replay_mode == "quadrant"

    def _uses_xtd_hard_replay_quadrant_rescue(self) -> bool:
        return (
            self._uses_xtd_hard_replay()
            and self.xtd_hard_replay_mode == "quadrant_rescue"
        )

    def _uses_xtd_hard_replay_regime(self) -> bool:
        return self._uses_xtd_hard_replay() and self.xtd_hard_replay_mode == "regime"

    def _uses_xtd_hard_replay_undertraining(self) -> bool:
        return (
            self._uses_xtd_hard_replay() and self.xtd_hard_replay_mode == "undertraining"
        )

    def _uses_xtd_intra_sampling(self) -> bool:
        return (
            self.xtd_intra_sampling_mode != "none"
            and self.xtd_predictor_enabled
        )

    def _uses_xtd_activity_scoring(self) -> bool:
        return self.xtd_predictor_enabled

    def _uses_xtd_recovery(self) -> bool:
        return self.xtd_recovery_enabled and self.xtd_predictor_enabled

    def _rank_normalize_task_values(
        self, values: Float[Array, " num_tasks"]
    ) -> Float[Array, " num_tasks"]:
        values = jnp.nan_to_num(values.reshape((self.num_tasks,)))
        # Tie-aware ranks avoid arbitrary task-index bias when many tasks have
        # identical early returns or XTD statistics.
        less = (values[None, :] < values[:, None]).astype(jnp.float32).sum(axis=1)
        equal = (values[None, :] == values[:, None]).astype(jnp.float32).sum(axis=1)
        ranks = less + 0.5 * (equal - 1.0)
        denom = jnp.maximum(jnp.asarray(self.num_tasks - 1, dtype=jnp.float32), 1.0)
        return ranks / denom

    def _selected_xtd_activity_signal(self) -> Float[Array, " num_tasks"]:
        if self.xtd_activity_score_mode == "dispersion":
            return self.xtd_dispersion_ema_by_task
        if self.xtd_activity_score_mode == "peak_revisit":
            return self.xtd_peak_revisit_ema_by_task
        if self.xtd_activity_score_mode == "weighted":
            dispersion_rank = self._rank_normalize_task_values(
                self.xtd_dispersion_ema_by_task
            )
            return (
                0.5 * self.xtd_positive_ratio_ema_by_task
                + 0.3 * self.xtd_peak_revisit_ema_by_task
                + 0.2 * dispersion_rank
            )
        return self.xtd_positive_ratio_ema_by_task

    def _uses_task_dropout(self) -> bool:
        return self.task_dropout_enabled

    def _uses_input_task_dropout(self) -> bool:
        return self._uses_task_dropout() and self.task_dropout_location == "input"

    def _uses_hidden_task_dropout(self) -> bool:
        return self._uses_task_dropout() and self.task_dropout_location == "hidden"

    def _uses_hidden_actor_task_dropout(self) -> bool:
        return self._uses_hidden_task_dropout() and self.task_dropout_actor_enabled

    def _uses_hidden_critic_task_dropout(self) -> bool:
        return self._uses_hidden_task_dropout() and self.task_dropout_critic_enabled

    def _compute_task_dropout_rates(
        self,
    ) -> tuple[Float[Array, " num_tasks"], Float[Array, " num_tasks"], LogDict]:
        zeros = jnp.zeros((self.num_tasks,), dtype=jnp.float32)
        if not self._uses_task_dropout():
            return zeros, zeros, {
                "task_dropout/enabled": 0.0,
                "task_dropout/actor_rate_mean": 0.0,
                "task_dropout/critic_rate_mean": 0.0,
            }

        return_rank = self._rank_normalize_task_values(self.train_return_ema_by_task)
        signal_rank = self._rank_normalize_task_values(
            self._selected_xtd_activity_signal()
        )

        # Easy tasks that already solved most of the reward chain but have weak
        # XTD signal are the main candidates for capacity regularization.
        dominance_pressure = jnp.clip(return_rank * (1.0 - signal_rank), 0.0, 1.0)
        actor_rate = jnp.clip(
            self.task_dropout_actor_base_rate * dominance_pressure,
            0.0,
            self.task_dropout_max_rate,
        )
        critic_rate = jnp.clip(
            self.task_dropout_critic_base_rate * dominance_pressure,
            0.0,
            self.task_dropout_max_rate,
        )
        ramp_steps = jnp.maximum(
            jnp.asarray(self.task_dropout_ramp_steps, dtype=jnp.float32), 1.0
        )
        dropout_progress = (
            jnp.asarray(self.critic.step, dtype=jnp.float32)
            - jnp.asarray(self.task_dropout_warmup_steps, dtype=jnp.float32)
        ) / ramp_steps
        dropout_scale = jnp.clip(dropout_progress, 0.0, 1.0)
        actor_rate = actor_rate * dropout_scale
        critic_rate = critic_rate * dropout_scale
        actor_rate = jnp.where(self.task_dropout_actor_enabled, actor_rate, 0.0)
        critic_rate = jnp.where(self.task_dropout_critic_enabled, critic_rate, 0.0)
        logs: LogDict = {
            "task_dropout/enabled": 1.0,
            "task_dropout/schedule_scale": dropout_scale,
            "task_dropout/warmup_steps": float(self.task_dropout_warmup_steps),
            "task_dropout/ramp_steps": float(self.task_dropout_ramp_steps),
            "task_dropout/location_input": float(self.task_dropout_location == "input"),
            "task_dropout/location_hidden": float(self.task_dropout_location == "hidden"),
            "task_dropout/actor_rate_mean": actor_rate.mean(),
            "task_dropout/critic_rate_mean": critic_rate.mean(),
            "task_dropout/return_rank_mean": return_rank.mean(),
            "task_dropout/signal_rank_mean": signal_rank.mean(),
            "task_dropout/dominance_pressure_mean": dominance_pressure.mean(),
            "task_dropout/dominance_pressure_max": dominance_pressure.max(),
        }
        logs |= {
            f"task_dropout/actor_rate_task_{task_idx}": actor_rate[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"task_dropout/critic_rate_task_{task_idx}": critic_rate[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"task_dropout/dominance_pressure_task_{task_idx}": dominance_pressure[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        return actor_rate, critic_rate, logs

    def _apply_task_dropout(
        self,
        observations: Float[Array, "*batch obs_dim"],
        task_dropout_rates: Float[Array, " num_tasks"],
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "*batch obs_dim"], PRNGKeyArray]:
        if not self._uses_input_task_dropout():
            return observations, key
        if observations.shape[-1] <= self.num_tasks:
            return observations, key

        shared_obs = observations[..., :-self.num_tasks]
        task_ids = observations[..., -self.num_tasks :]
        keep_prob = 1.0 - jnp.clip(
            task_ids @ task_dropout_rates.reshape(-1, 1), 0.0, self.task_dropout_max_rate
        )
        key, mask_key = jax.random.split(key)
        mask = jax.random.bernoulli(mask_key, p=keep_prob, shape=shared_obs.shape)
        shared_obs = jnp.where(
            keep_prob > 0.0,
            shared_obs * mask / jnp.maximum(keep_prob, self.critic_grad_epsilon),
            shared_obs,
        )
        return jnp.concatenate((shared_obs, task_ids), axis=-1), key

    def _compute_xtd_quadrant_scores(
        self,
    ) -> tuple[
        Float[Array, " num_tasks"],
        Float[Array, " num_tasks"],
        Float[Array, " num_tasks"],
        Float[Array, " num_tasks"],
    ]:
        return_rank = self._rank_normalize_task_values(self.train_return_ema_by_task)
        delta_rank = self._rank_normalize_task_values(self.train_progress_ema_by_task)
        performance_score = (
            return_rank + self.xtd_performance_delta_kappa * delta_rank
        ) / (1.0 + self.xtd_performance_delta_kappa)
        activity_raw = self._selected_xtd_activity_signal()
        signal_score = self._rank_normalize_task_values(activity_raw)
        low_return = 1.0 - return_rank
        low_delta = 1.0 - delta_rank
        low_activity = 1.0 - signal_score
        if self.xtd_dead_score_mode == "low_return":
            dead_score = low_return
        elif self.xtd_dead_score_mode == "low_delta_return":
            dead_score = low_delta
        elif self.xtd_dead_score_mode == "low_activity":
            dead_score = low_activity
        elif self.xtd_dead_score_mode == "low_return_low_activity":
            dead_score = low_return * low_activity
        elif self.xtd_dead_score_mode == "low_delta_low_activity":
            dead_score = low_delta * low_activity
        elif self.xtd_dead_score_mode == "low_return_low_delta":
            dead_score = low_return * low_delta
        else:
            dead_score = low_return * low_delta * low_activity
        high_return = performance_score >= 0.5
        high_signal = signal_score >= 0.5
        quadrant_id = jnp.where(
            high_return & ~high_signal,
            0.0,
            jnp.where(
                high_return & high_signal,
                1.0,
                jnp.where(~high_return & high_signal, 2.0, 3.0),
            ),
        )
        return performance_score, signal_score, dead_score, quadrant_id

    def _uses_xtd_dispersion_control(self) -> bool:
        return (
            self._uses_xtd_dispersion_weighting()
            or self._uses_xtd_dispersion_sampling()
            or self._uses_xtd_dispersion_transition_sampling()
        )

    def _uses_xtd_predictor_for_td_weighting(self) -> bool:
        return (
            self.within_task_td_weighting_enabled
            and self.within_task_td_weight_source == "xtd_predictor"
            and self.xtd_predictor_enabled
        )

    def _uses_xtd_task_conditioned_td_weighting(self) -> bool:
        return (
            self.within_task_td_weighting_enabled
            and self.within_task_td_weight_task_boost_enabled
            and self.within_task_td_weight_source == "xtd_predictor"
            and self._uses_xtd_task_balancing()
        )

    def _uses_within_task_q_gap_weighting(self) -> bool:
        return self.within_task_q_gap_weighting_enabled

    def _uses_adaptive_task_sampling(self) -> bool:
        return self.adaptive_task_sampling_enabled

    def _uses_stalled_task_micro_signal_protection(self) -> bool:
        return self.stalled_task_micro_signal_protection_enabled

    def _uses_trajectory_return_weighted_sampling(self) -> bool:
        return self.trajectory_return_sampling_enabled

    def _uses_useful_fraction_tracking(self) -> bool:
        return self._uses_adaptive_task_sampling() or self._uses_stalled_task_micro_signal_protection()

    def _within_task_q_gap_weighting_is_active(self) -> bool:
        return self.critic.step >= self.within_task_q_gap_weight_warmup_steps

    def _xtd_predictor_is_active(self) -> bool:
        return self.xtd_predictor.step >= self.xtd_predictor_warmup_steps

    def _xtd_task_balancing_is_active(self) -> bool:
        return self._uses_xtd_task_balancing() and self._xtd_predictor_is_active()

    def _xtd_dispersion_control_is_active(self) -> bool:
        return self._uses_xtd_dispersion_control() and self._xtd_predictor_is_active()

    def _compute_xtd_quadrant_controller(
        self,
    ) -> tuple[
        Float[Array, " task"],
        Float[Array, " task"],
        Float[Array, " task"],
        Float[Array, " task"],
        LogDict,
    ]:
        epsilon = self.xtd_predictor_epsilon
        xtd_mean = jnp.maximum(self.xtd_predictor_ema_by_task, epsilon)
        xtd_cv = self.xtd_predictor_std_ema_by_task / jnp.maximum(xtd_mean, epsilon)
        mean_z = self._compute_task_z_scores(xtd_mean, epsilon)
        cv_z = self._compute_task_z_scores(xtd_cv, epsilon)

        high_mean = mean_z >= 0.0
        high_cv = cv_z >= 0.0
        is_hl = high_mean & ~high_cv
        is_lh = ~high_mean & high_cv
        is_ll = ~high_mean & ~high_cv
        is_hh = high_mean & high_cv

        # HL: broad-hard, reduce task replay and keep within-task replay near uniform.
        # LH: sparse-hard, prioritize task replay and hard-transition replay.
        # LL: starved, upweight task replay but keep within-task replay mostly uniform.
        # HH: unstable-hard, keep moderate hard replay.
        task_score_scale = jnp.where(
            is_hl,
            0.75,
            jnp.where(is_lh, 1.0, jnp.where(is_ll, 1.25, 1.0)),
        )
        transition_mix_scale = jnp.where(
            is_hl,
            0.0,
            jnp.where(is_lh, 1.0, jnp.where(is_ll, 0.2, 0.5)),
        )
        tail_emphasis = jnp.where(
            is_hl,
            0.0,
            jnp.where(is_lh, 1.0, jnp.where(is_ll, 0.0, 0.5)),
        )
        quadrant_index = jnp.where(is_hl, 0, jnp.where(is_lh, 1, jnp.where(is_ll, 2, 3)))

        logs: LogDict = {
            "xtd_quadrant/enabled": jnp.asarray(
                self._uses_xtd_hard_replay_quadrant(), dtype=jnp.float32
            ),
            "xtd_quadrant/active": jnp.asarray(
                self._xtd_predictor_is_active(), dtype=jnp.float32
            ),
            "xtd_quadrant/hl_count": is_hl.astype(jnp.float32).sum(),
            "xtd_quadrant/lh_count": is_lh.astype(jnp.float32).sum(),
            "xtd_quadrant/ll_count": is_ll.astype(jnp.float32).sum(),
            "xtd_quadrant/hh_count": is_hh.astype(jnp.float32).sum(),
        }
        logs |= {
            f"xtd_quadrant/mean_z_task_{task_idx}": mean_z[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_quadrant/cv_z_task_{task_idx}": cv_z[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_quadrant/index_task_{task_idx}": quadrant_index[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_quadrant/task_score_scale_task_{task_idx}": task_score_scale[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_quadrant/transition_mix_scale_task_{task_idx}": transition_mix_scale[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_quadrant/tail_emphasis_task_{task_idx}": tail_emphasis[task_idx]
            for task_idx in range(self.num_tasks)
        }
        return task_score_scale, transition_mix_scale, tail_emphasis, quadrant_index, logs

    def _compute_xtd_quadrant_rescue_controller(
        self,
    ) -> tuple[
        Float[Array, " task"],
        Float[Array, " task"],
        Float[Array, " task"],
        Float[Array, " task"],
        Float[Array, " task"],
        LogDict,
    ]:
        epsilon = self.xtd_predictor_epsilon
        xtd_mean = jnp.maximum(self.xtd_predictor_ema_by_task, epsilon)
        xtd_cv = self.xtd_predictor_std_ema_by_task / jnp.maximum(xtd_mean, epsilon)
        scale_z = self._compute_task_z_scores(jnp.log(xtd_mean), epsilon)
        cv_z = self._compute_task_z_scores(jnp.log(xtd_cv), epsilon)

        high_scale = scale_z >= 0.0
        high_cv = cv_z >= 0.0
        is_hl = high_scale & ~high_cv
        is_lh = ~high_scale & high_cv
        is_ll = ~high_scale & ~high_cv
        is_hh = high_scale & high_cv

        rescue_strength = jnp.asarray(
            self.xtd_quadrant_rescue_strength, dtype=jnp.float32
        )
        task_replay_bonus = jnp.where(
            is_lh,
            1.0,
            jnp.where(is_ll, 0.75, jnp.where(is_hh, 0.25, 0.0)),
        )
        gradient_bonus = jnp.where(
            is_lh,
            1.0,
            jnp.where(is_ll, 0.5, jnp.where(is_hh, 0.25, 0.0)),
        )
        task_score_scale = 1.0 + rescue_strength * task_replay_bonus
        gradient_uplift = 1.0 + rescue_strength * gradient_bonus
        transition_mix_scale = jnp.where(
            is_lh,
            1.0,
            jnp.where(is_ll, 0.0, jnp.where(is_hh, 0.25, 0.0)),
        )
        tail_emphasis = jnp.where(
            is_lh,
            1.0,
            jnp.where(is_ll, 0.0, jnp.where(is_hh, 0.25, 0.0)),
        )
        quadrant_index = jnp.where(
            is_hl, 0, jnp.where(is_lh, 1, jnp.where(is_ll, 2, 3))
        )

        logs: LogDict = {
            "xtd_quadrant_rescue/enabled": jnp.asarray(
                self._uses_xtd_hard_replay_quadrant_rescue(), dtype=jnp.float32
            ),
            "xtd_quadrant_rescue/active": jnp.asarray(
                self._xtd_predictor_is_active(), dtype=jnp.float32
            ),
            "xtd_quadrant_rescue/rescue_strength": rescue_strength,
            "xtd_quadrant_rescue/hl_count": is_hl.astype(jnp.float32).sum(),
            "xtd_quadrant_rescue/lh_count": is_lh.astype(jnp.float32).sum(),
            "xtd_quadrant_rescue/ll_count": is_ll.astype(jnp.float32).sum(),
            "xtd_quadrant_rescue/hh_count": is_hh.astype(jnp.float32).sum(),
        }
        logs |= {
            f"xtd_quadrant_rescue/scale_z_task_{task_idx}": scale_z[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_quadrant_rescue/cv_z_task_{task_idx}": cv_z[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_quadrant_rescue/index_task_{task_idx}": quadrant_index[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_quadrant_rescue/task_score_scale_task_{task_idx}": task_score_scale[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_quadrant_rescue/transition_mix_scale_task_{task_idx}": transition_mix_scale[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_quadrant_rescue/tail_emphasis_task_{task_idx}": tail_emphasis[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_quadrant_rescue/gradient_uplift_task_{task_idx}": gradient_uplift[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        return (
            task_score_scale,
            transition_mix_scale,
            tail_emphasis,
            gradient_uplift,
            quadrant_index,
            logs,
        )

    def _compute_xtd_regime_controller(
        self,
    ) -> tuple[
        Float[Array, " task"],
        Float[Array, " task"],
        Float[Array, " task"],
        LogDict,
    ]:
        epsilon = self.xtd_predictor_epsilon
        xtd_mean = jnp.maximum(self.xtd_predictor_ema_by_task, epsilon)
        xtd_cv = self.xtd_predictor_std_ema_by_task / jnp.maximum(xtd_mean, epsilon)
        mean_z = self._compute_task_z_scores(xtd_mean, epsilon)
        cv_z = self._compute_task_z_scores(xtd_cv, epsilon)

        low_mean = jax.nn.sigmoid(-mean_z)
        high_disp = jax.nn.sigmoid(cv_z)
        broad_hard = jax.nn.sigmoid(mean_z) * jax.nn.sigmoid(-cv_z)
        unstable_hard = jax.nn.sigmoid(mean_z) * jax.nn.sigmoid(cv_z)

        task_score_scale = 1.0 + low_mean + 0.75 * high_disp - 0.75 * broad_hard
        task_score_scale = jnp.clip(task_score_scale, a_min=0.5, a_max=2.5)

        transition_mix_scale = (
            high_disp + 0.2 * low_mean - 0.8 * broad_hard - 0.3 * unstable_hard
        )
        transition_mix_scale = jnp.clip(
            transition_mix_scale,
            a_min=0.0,
            a_max=1.0,
        )

        tail_emphasis = (
            high_disp + 0.25 * low_mean - 0.75 * broad_hard - 0.25 * unstable_hard
        )
        tail_emphasis = jnp.clip(tail_emphasis, a_min=0.0, a_max=1.0)

        logs: LogDict = {
            "xtd_regime/enabled": jnp.asarray(
                self._uses_xtd_hard_replay_regime(), dtype=jnp.float32
            ),
            "xtd_regime/active": jnp.asarray(
                self._xtd_predictor_is_active(), dtype=jnp.float32
            ),
            "xtd_regime/mean_z_mean": mean_z.mean(),
            "xtd_regime/cv_z_mean": cv_z.mean(),
            "xtd_regime/low_mean_mean": low_mean.mean(),
            "xtd_regime/high_disp_mean": high_disp.mean(),
            "xtd_regime/broad_hard_mean": broad_hard.mean(),
            "xtd_regime/unstable_hard_mean": unstable_hard.mean(),
            "xtd_regime/task_score_scale_mean": task_score_scale.mean(),
            "xtd_regime/transition_mix_scale_mean": transition_mix_scale.mean(),
            "xtd_regime/tail_emphasis_mean": tail_emphasis.mean(),
        }
        logs |= {
            f"xtd_regime/mean_z_task_{task_idx}": mean_z[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_regime/cv_z_task_{task_idx}": cv_z[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_regime/low_mean_task_{task_idx}": low_mean[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_regime/high_disp_task_{task_idx}": high_disp[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_regime/broad_hard_task_{task_idx}": broad_hard[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_regime/unstable_hard_task_{task_idx}": unstable_hard[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_regime/task_score_scale_task_{task_idx}": task_score_scale[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_regime/transition_mix_scale_task_{task_idx}": transition_mix_scale[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_regime/tail_emphasis_task_{task_idx}": tail_emphasis[task_idx]
            for task_idx in range(self.num_tasks)
        }
        return task_score_scale, transition_mix_scale, tail_emphasis, logs

    def _compute_xtd_undertraining_controller(
        self,
    ) -> tuple[
        Float[Array, " task"],
        Float[Array, " task"],
        Float[Array, " task"],
        LogDict,
    ]:
        epsilon = self.xtd_predictor_epsilon
        xtd_mean = jnp.maximum(self.xtd_predictor_ema_by_task, epsilon)
        xtd_cv = self.xtd_predictor_std_ema_by_task / jnp.maximum(xtd_mean, epsilon)
        share = jnp.maximum(self.critic_task_share_ema, epsilon)

        scale_z = self._compute_task_z_scores(jnp.log(xtd_mean), epsilon)
        cv_z = self._compute_task_z_scores(jnp.log(xtd_cv), epsilon)
        share_z = self._compute_task_z_scores(jnp.log(share), epsilon)

        undertraining_score = -scale_z + cv_z - share_z
        task_score_scale = jnp.exp(0.5 * undertraining_score)
        task_score_scale = jnp.clip(task_score_scale, a_min=0.25, a_max=4.0)

        transition_mix_scale = jax.nn.sigmoid(undertraining_score)
        rank_emphasis = transition_mix_scale

        logs: LogDict = {
            "xtd_undertraining/enabled": jnp.asarray(
                self._uses_xtd_hard_replay_undertraining(), dtype=jnp.float32
            ),
            "xtd_undertraining/active": jnp.asarray(
                self._xtd_predictor_is_active(), dtype=jnp.float32
            ),
            "xtd_undertraining/scale_z_mean": scale_z.mean(),
            "xtd_undertraining/cv_z_mean": cv_z.mean(),
            "xtd_undertraining/share_z_mean": share_z.mean(),
            "xtd_undertraining/score_mean": undertraining_score.mean(),
            "xtd_undertraining/task_score_scale_mean": task_score_scale.mean(),
            "xtd_undertraining/transition_mix_scale_mean": transition_mix_scale.mean(),
        }
        logs |= {
            f"xtd_undertraining/scale_z_task_{task_idx}": scale_z[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_undertraining/cv_z_task_{task_idx}": cv_z[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_undertraining/share_z_task_{task_idx}": share_z[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_undertraining/score_task_{task_idx}": undertraining_score[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_undertraining/task_score_scale_task_{task_idx}": task_score_scale[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_undertraining/transition_mix_scale_task_{task_idx}": transition_mix_scale[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_undertraining/rank_emphasis_task_{task_idx}": rank_emphasis[task_idx]
            for task_idx in range(self.num_tasks)
        }
        return task_score_scale, transition_mix_scale, rank_emphasis, logs

    def _compute_xtd_dispersion_values(
        self,
    ) -> tuple[Float[Array, " task"], Float[Array, " task"], Float[Array, " task"]]:
        xtd_mean = jnp.maximum(self.xtd_predictor_ema_by_task, self.xtd_predictor_epsilon)
        td_mean = jnp.maximum(self.td_error_mean_ema_by_task, self.xtd_predictor_epsilon)
        xtd_floor = jnp.maximum(
            self.xtd_dispersion_floor_ratio * xtd_mean.mean(),
            self.xtd_predictor_epsilon,
        )
        td_floor = jnp.maximum(
            self.xtd_dispersion_floor_ratio * td_mean.mean(),
            self.xtd_predictor_epsilon,
        )
        xtd_dispersion = self.xtd_predictor_std_ema_by_task / jnp.maximum(
            xtd_mean,
            xtd_floor,
        )
        td_dispersion = self.td_error_std_ema_by_task / jnp.maximum(
            td_mean,
            td_floor,
        )
        blended_dispersion = (
            self.xtd_dispersion_xtd_mix * xtd_dispersion
            + (1.0 - self.xtd_dispersion_xtd_mix) * td_dispersion
        )
        return (
            jnp.maximum(blended_dispersion, self.xtd_predictor_epsilon),
            jnp.maximum(xtd_dispersion, self.xtd_predictor_epsilon),
            jnp.maximum(td_dispersion, self.xtd_predictor_epsilon),
        )

    def _compute_xtd_dispersion_boost(
        self,
    ) -> tuple[Float[Array, " task"], LogDict]:
        active = self._xtd_dispersion_control_is_active()
        signal, xtd_dispersion, td_dispersion = self._compute_xtd_dispersion_values()
        signal_mean = jnp.maximum(signal.mean(), self.xtd_predictor_epsilon)
        normalized_signal = signal / signal_mean
        boost = jnp.clip(
            jnp.power(normalized_signal, self.xtd_dispersion_beta),
            a_min=self.xtd_dispersion_min,
            a_max=self.xtd_dispersion_max,
        )
        active_arr = jnp.asarray(active, dtype=boost.dtype)
        boost = jnp.where(active_arr > 0.5, boost, jnp.ones_like(boost))
        logs: LogDict = {
            "xtd_dispersion/enabled": jnp.asarray(
                self._uses_xtd_dispersion_control(), dtype=jnp.float32
            ),
            "xtd_dispersion/active": active_arr,
            "xtd_dispersion/weighting_enabled": jnp.asarray(
                self._uses_xtd_dispersion_weighting(), dtype=jnp.float32
            ),
            "xtd_dispersion/sampling_enabled": jnp.asarray(
                self._uses_xtd_dispersion_sampling(), dtype=jnp.float32
            ),
            "xtd_dispersion/xtd_mix": jnp.asarray(
                self.xtd_dispersion_xtd_mix, dtype=jnp.float32
            ),
            "xtd_dispersion/floor_ratio": jnp.asarray(
                self.xtd_dispersion_floor_ratio, dtype=jnp.float32
            ),
            "xtd_dispersion/signal_mean": signal.mean(),
            "xtd_dispersion/signal_min": signal.min(),
            "xtd_dispersion/signal_max": signal.max(),
            "xtd_dispersion/xtd_mean": xtd_dispersion.mean(),
            "xtd_dispersion/td_mean": td_dispersion.mean(),
            "xtd_dispersion/boost_mean": boost.mean(),
            "xtd_dispersion/boost_min": boost.min(),
            "xtd_dispersion/boost_max": boost.max(),
        }
        logs |= {
            f"xtd_dispersion/xtd_task_{task_idx}": xtd_dispersion[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_dispersion/td_task_{task_idx}": td_dispersion[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_dispersion/boost_task_{task_idx}": boost[task_idx]
            for task_idx in range(self.num_tasks)
        }
        return boost, logs

    def _compute_xtd_task_balance_boost(self) -> tuple[Float[Array, " task"], LogDict]:
        active = self._xtd_task_balancing_is_active()
        if self.xtd_task_balance_mode == "ema_prediction":
            signal = self.xtd_predictor_ema_by_task
        elif self.xtd_task_balance_mode in (
            "inverse_ema_prediction",
            "one_sided_inverse_ema_prediction",
            "gated_inverse_ema_prediction",
        ):
            signal = self.xtd_predictor_ema_by_task
        elif self.xtd_task_balance_mode == "ema_target_gap":
            signal = self.xtd_ema_target_gap_by_task
        else:
            signal = jnp.ones((self.num_tasks,), dtype=jnp.float32)

        signal = jnp.maximum(signal, self.xtd_predictor_epsilon)
        signal_mean = jnp.maximum(signal.mean(), self.xtd_predictor_epsilon)
        base_boost = None
        signal_present_gate = jnp.ones((self.num_tasks,), dtype=signal.dtype)
        if self.xtd_task_balance_mode == "inverse_ema_prediction":
            normalized_signal = signal_mean / signal
        elif self.xtd_task_balance_mode == "one_sided_inverse_ema_prediction":
            inverse_signal = signal_mean / signal
            normalized_signal = jnp.where(signal < signal_mean, inverse_signal, 1.0)
        elif self.xtd_task_balance_mode == "gated_inverse_ema_prediction":
            inverse_signal = signal_mean / signal
            normalized_signal = jnp.where(signal < signal_mean, inverse_signal, 1.0)
        else:
            normalized_signal = signal / signal_mean
        base_boost = jnp.clip(
            jnp.power(normalized_signal, self.xtd_task_balance_beta),
            a_min=self.xtd_task_balance_min,
            a_max=self.xtd_task_balance_max,
        )
        if self.xtd_task_balance_mode == "gated_inverse_ema_prediction":
            signal_separation = jnp.maximum(
                self.xtd_signal_separation_ema_by_task, 0.0
            )
            signal_present_gate = 1.0 - jnp.exp(-signal_separation)
            boost = 1.0 + (base_boost - 1.0) * signal_present_gate
            boost = jnp.clip(
                boost,
                a_min=1.0,
                a_max=self.xtd_task_balance_max,
            )
        else:
            boost = base_boost
        active_arr = jnp.asarray(active, dtype=boost.dtype)
        boost = jnp.where(active_arr > 0.5, boost, jnp.ones_like(boost))
        logs: LogDict = {
            "xtd_task_balance/enabled": jnp.asarray(
                self._uses_xtd_task_balancing(), dtype=jnp.float32
            ),
            "xtd_task_balance/active": active_arr,
            "xtd_task_balance/source_prediction": jnp.asarray(
                self.xtd_task_balance_mode == "ema_prediction", dtype=jnp.float32
            ),
            "xtd_task_balance/source_inverse_prediction": jnp.asarray(
                self.xtd_task_balance_mode == "inverse_ema_prediction",
                dtype=jnp.float32,
            ),
            "xtd_task_balance/source_one_sided_inverse_prediction": jnp.asarray(
                self.xtd_task_balance_mode == "one_sided_inverse_ema_prediction",
                dtype=jnp.float32,
            ),
            "xtd_task_balance/source_gated_inverse_prediction": jnp.asarray(
                self.xtd_task_balance_mode == "gated_inverse_ema_prediction",
                dtype=jnp.float32,
            ),
            "xtd_task_balance/source_gap": jnp.asarray(
                self.xtd_task_balance_mode == "ema_target_gap", dtype=jnp.float32
            ),
            "xtd_task_balance/signal_mean": signal.mean(),
            "xtd_task_balance/signal_min": signal.min(),
            "xtd_task_balance/signal_max": signal.max(),
            "xtd_task_balance/base_boost_mean": base_boost.mean(),
            "xtd_task_balance/base_boost_min": base_boost.min(),
            "xtd_task_balance/base_boost_max": base_boost.max(),
            "xtd_task_balance/signal_present_gate_mean": signal_present_gate.mean(),
            "xtd_task_balance/signal_present_gate_min": signal_present_gate.min(),
            "xtd_task_balance/signal_present_gate_max": signal_present_gate.max(),
            "xtd_task_balance/separation_mean": self.xtd_signal_separation_ema_by_task.mean(),
            "xtd_task_balance/separation_min": self.xtd_signal_separation_ema_by_task.min(),
            "xtd_task_balance/separation_max": self.xtd_signal_separation_ema_by_task.max(),
            "xtd_task_balance/boost_mean": boost.mean(),
            "xtd_task_balance/boost_min": boost.min(),
            "xtd_task_balance/boost_max": boost.max(),
        }
        logs |= {
            f"xtd_task_balance/boost_task_{task_idx}": boost[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_task_balance/signal_present_gate_task_{task_idx}": signal_present_gate[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_task_balance/separation_task_{task_idx}": self.xtd_signal_separation_ema_by_task[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        return boost, logs

    def _canonicalize_probe_task_names(self, task_names: list[str]) -> list[str]:
        canonical_names: list[str] = []
        for task_idx in range(self.num_tasks):
            raw_name = (
                task_names[task_idx]
                if task_idx < len(task_names)
                else f"task_{task_idx}"
            )
            canonical_name = METAWORLD_CLASS_TO_TASK_NAME.get(raw_name, raw_name)
            canonical_name = canonical_name.replace("/", "-").replace(" ", "-")
            canonical_names.append(canonical_name or f"task_{task_idx}")
        return canonical_names

    def _compute_probe_alpha_values(
        self, task_ids: Float[Array, "batch num_tasks"]
    ) -> Float[Array, "batch 1"]:
        alpha_vals = self.alpha.apply_fn(self.alpha.params, task_ids)
        if self._uses_adv_exploration_alpha():
            exploration_task_multipliers = self._get_adv_exploration_task_multipliers()
            alpha_vals = alpha_vals * (
                task_ids @ exploration_task_multipliers.reshape(-1, 1)
            )
        if self._uses_offpolicy_improve_alpha():
            offpolicy_improve_task_multipliers = (
                self._get_offpolicy_improve_task_multipliers()
            )
            alpha_vals = alpha_vals * (
                task_ids @ offpolicy_improve_task_multipliers.reshape(-1, 1)
            )
        if self._uses_trap_rescue_alpha():
            trap_rescue_task_multipliers = self._get_trap_rescue_task_multipliers()
            alpha_vals = alpha_vals * (
                task_ids @ trap_rescue_task_multipliers.reshape(-1, 1)
            )
        return alpha_vals

    def _compute_task_z_scores(
        self, values: Float[Array, " task"], epsilon: float
    ) -> Float[Array, " task"]:
        mean = values.mean()
        std = jnp.maximum(values.std(), epsilon)
        return (values - mean) / std

    @override
    def get_diagnostic_metrics(
        self,
        replay_buffer: AbstractReplayBuffer | None,
        task_names: list[str],
    ) -> dict[str, float]:
        metrics: dict[str, float] = {
            "xtd_probe/enabled": float(self.xtd_probe_enabled),
            "xtd_probe/xtd_predictor_enabled": float(self.xtd_predictor_enabled),
        }
        if not self.xtd_probe_enabled:
            return metrics
        if replay_buffer is None or not isinstance(replay_buffer, MultiTaskReplayBuffer):
            metrics["xtd_probe/available"] = 0.0
            return metrics
        if not self.xtd_predictor_enabled:
            metrics["xtd_probe/available"] = 0.0
            return metrics

        probe_batch_size = max(
            self.num_tasks,
            ((self.xtd_probe_batch_size + self.num_tasks - 1) // self.num_tasks)
            * self.num_tasks,
        )
        data = replay_buffer.sample(probe_batch_size)
        task_ids = data.observations[..., -self.num_tasks :]
        alpha_vals = self._compute_probe_alpha_values(task_ids)
        split_data, _ = self.split_data_by_tasks(data, task_ids)
        split_alpha_vals, _ = self.split_data_by_tasks(alpha_vals, task_ids)

        split_target_means = split_target_stds = None
        if self._uses_target_stats():
            current_target_means, current_target_stds = (
                self._current_critic_target_stats()
            )
            split_target_means = current_target_means.reshape(self.num_tasks, 1, 1)
            split_target_stds = current_target_stds.reshape(self.num_tasks, 1, 1)

        probe_key = jax.random.fold_in(
            self.key, int(np.asarray(self.critic.step).item())
        )
        probe_key, sample_key = jax.random.split(probe_key)
        next_actions, next_action_log_probs = self.actor.apply_fn(
            self.actor.params,
            split_data.next_observations,
        ).sample_and_log_prob(seed=sample_key)
        next_action_log_probs = next_action_log_probs.reshape(self.num_tasks, -1, 1)

        q_next = self.critic.apply_fn(
            self.critic.target_params,
            split_data.next_observations,
            next_actions,
        )
        q_next = self._maybe_unnormalize_q_values(
            q_next, split_target_means, split_target_stds
        )
        q_next = self._clip_q_values(q_next)

        q_target = split_data.rewards + (1 - split_data.dones) * self.gamma * (
            jnp.min(q_next, axis=0) - split_alpha_vals * next_action_log_probs
        )
        q_target = jax.lax.stop_gradient(q_target)

        q_pred = self.critic.apply_fn(
            self.critic.params,
            split_data.observations,
            split_data.actions,
        )
        if self.max_q_value is not None:
            q_target = jnp.clip(q_target, -self.max_q_value, self.max_q_value)
            q_pred = jnp.clip(q_pred, -self.max_q_value, self.max_q_value)

        q_pred_min = jnp.min(q_pred, axis=0)
        td_signed = q_target - q_pred_min
        td_positive = jax.nn.relu(td_signed)
        td_negative = jax.nn.relu(-td_signed)

        normalized_q_pred = self._normalize_q_predictions_for_loss(
            q_pred, split_target_means, split_target_stds
        )
        normalized_target = self._normalize_targets_for_loss(
            q_target, split_target_means, split_target_stds
        )
        raw_td_errors = jnp.abs(jnp.min(normalized_q_pred, axis=0) - normalized_target)
        raw_td_errors = jnp.maximum(raw_td_errors, self.within_task_td_weight_epsilon)

        xtd_predictions = self._predict_split_xtd_errors(
            self.xtd_predictor.params,
            split_data,
        )

        epsilon = max(self.xtd_predictor_epsilon, self.within_task_td_weight_epsilon)
        raw_td_mean = raw_td_errors.mean(axis=1).reshape(-1)
        raw_td_std = raw_td_errors.std(axis=1).reshape(-1)
        raw_td_cv = raw_td_std / jnp.maximum(raw_td_mean, epsilon)
        xtd_mean = xtd_predictions.mean(axis=1).reshape(-1)
        xtd_std = xtd_predictions.std(axis=1).reshape(-1)
        xtd_cv = xtd_std / jnp.maximum(xtd_mean, epsilon)
        xtd_flat = xtd_predictions.squeeze(-1)
        xtd_topk = max(1, int(np.ceil(float(xtd_flat.shape[1]) * 0.1)))
        xtd_topk_values, _ = jax.lax.top_k(xtd_flat, xtd_topk)
        xtd_topk_mean = xtd_topk_values.mean(axis=1).reshape(-1)
        xtd_median = jnp.quantile(xtd_flat, 0.5, axis=1).reshape(-1)
        xtd_dispersion = xtd_topk_mean / jnp.maximum(xtd_mean, epsilon)
        xtd_dispersion_median = xtd_topk_mean / jnp.maximum(xtd_median, epsilon)
        xtd_peak_ratio = xtd_topk_mean / jnp.maximum(
            self.xtd_peak_by_task, epsilon
        )

        q_pred_mean = q_pred_min.mean(axis=1).reshape(-1)
        q_target_mean = q_target.mean(axis=1).reshape(-1)
        q_gap_mean = td_signed.mean(axis=1).reshape(-1)
        q_gap_abs_mean = jnp.abs(td_signed).mean(axis=1).reshape(-1)
        td_signed_mean = td_signed.mean(axis=1).reshape(-1)
        td_signed_std = td_signed.std(axis=1).reshape(-1)
        td_positive_mean = td_positive.mean(axis=1).reshape(-1)
        td_positive_frac = jnp.mean(td_signed > 0.0, axis=1).reshape(-1)
        td_negative_mean = td_negative.mean(axis=1).reshape(-1)
        td_negative_frac = jnp.mean(td_signed < 0.0, axis=1).reshape(-1)
        td_positive_tail_mass = jnp.mean(
            jnp.maximum(td_positive - td_positive.mean(axis=1, keepdims=True), 0.0),
            axis=1,
        ).reshape(-1)

        raw_td_mean_z = self._compute_task_z_scores(raw_td_mean, epsilon)
        raw_td_std_z = self._compute_task_z_scores(raw_td_std, epsilon)
        raw_td_cv_z = self._compute_task_z_scores(raw_td_cv, epsilon)
        xtd_mean_z = self._compute_task_z_scores(xtd_mean, epsilon)
        xtd_std_z = self._compute_task_z_scores(xtd_std, epsilon)
        xtd_cv_z = self._compute_task_z_scores(xtd_cv, epsilon)
        q_pred_mean_z = self._compute_task_z_scores(q_pred_mean, epsilon)
        q_target_mean_z = self._compute_task_z_scores(q_target_mean, epsilon)
        q_gap_mean_z = self._compute_task_z_scores(q_gap_mean, epsilon)
        td_positive_mean_z = self._compute_task_z_scores(td_positive_mean, epsilon)

        raw_td_sample_z = (
            raw_td_errors - raw_td_mean[:, None, None]
        ) / jnp.maximum(raw_td_std[:, None, None], epsilon)
        xtd_sample_z = (
            xtd_predictions - xtd_mean[:, None, None]
        ) / jnp.maximum(xtd_std[:, None, None], epsilon)
        sample_quad_hh = jnp.mean(
            (raw_td_sample_z >= 0.0) & (xtd_sample_z >= 0.0),
            axis=1,
        ).reshape(-1)
        sample_quad_hl = jnp.mean(
            (raw_td_sample_z >= 0.0) & (xtd_sample_z < 0.0),
            axis=1,
        ).reshape(-1)
        sample_quad_lh = jnp.mean(
            (raw_td_sample_z < 0.0) & (xtd_sample_z >= 0.0),
            axis=1,
        ).reshape(-1)
        sample_quad_ll = jnp.mean(
            (raw_td_sample_z < 0.0) & (xtd_sample_z < 0.0),
            axis=1,
        ).reshape(-1)
        raw_td_tail_frac_z1 = jnp.mean(raw_td_sample_z >= 1.0, axis=1).reshape(-1)
        raw_td_tail_frac_z2 = jnp.mean(raw_td_sample_z >= 2.0, axis=1).reshape(-1)
        xtd_tail_frac_z1 = jnp.mean(xtd_sample_z >= 1.0, axis=1).reshape(-1)
        xtd_tail_frac_z2 = jnp.mean(xtd_sample_z >= 2.0, axis=1).reshape(-1)
        raw_td_tail_mass_z1 = jnp.mean(
            jnp.maximum(raw_td_sample_z - 1.0, 0.0), axis=1
        ).reshape(-1)
        xtd_tail_mass_z1 = jnp.mean(
            jnp.maximum(xtd_sample_z - 1.0, 0.0), axis=1
        ).reshape(-1)

        canonical_task_names = self._canonicalize_probe_task_names(task_names)
        (
            performance_score,
            signal_score,
            dead_score,
            quadrant_id,
        ) = self._compute_xtd_quadrant_scores()
        metrics |= {
            "xtd_probe/available": 1.0,
            "xtd_probe/batch_size": float(probe_batch_size),
            "xtd_probe/per_task_batch_size": float(probe_batch_size // self.num_tasks),
            "xtd_probe/xtd_predictor_active": float(self._xtd_predictor_is_active()),
            "xtd_probe/raw_td_mean_global": float(np.asarray(raw_td_mean.mean())),
            "xtd_probe/raw_td_cv_global": float(np.asarray(raw_td_cv.mean())),
            "xtd_probe/xtd_mean_global": float(np.asarray(xtd_mean.mean())),
            "xtd_probe/xtd_cv_global": float(np.asarray(xtd_cv.mean())),
            "xtd_probe/q_pred_mean_global": float(np.asarray(q_pred_mean.mean())),
            "xtd_probe/q_target_mean_global": float(np.asarray(q_target_mean.mean())),
            "xtd_probe/q_gap_mean_global": float(np.asarray(q_gap_mean.mean())),
            "xtd_probe/td_signed_mean_global": float(np.asarray(td_signed_mean.mean())),
            "xtd_probe/positive_td_mean_global": float(np.asarray(td_positive_mean.mean())),
            "xtd_probe/positive_td_frac_global": float(np.asarray(td_positive_frac.mean())),
            "xtd_probe/negative_td_mean_global": float(np.asarray(td_negative_mean.mean())),
            "xtd_probe/negative_td_frac_global": float(np.asarray(td_negative_frac.mean())),
            "xtd_probe/positive_td_tail_mass_global": float(np.asarray(td_positive_tail_mass.mean())),
            "xtd_probe/raw_td_tail_frac_z1_global": float(np.asarray(raw_td_tail_frac_z1.mean())),
            "xtd_probe/xtd_tail_frac_z1_global": float(np.asarray(xtd_tail_frac_z1.mean())),
            "xtd_probe/raw_td_tail_mass_z1_global": float(np.asarray(raw_td_tail_mass_z1.mean())),
            "xtd_probe/xtd_tail_mass_z1_global": float(np.asarray(xtd_tail_mass_z1.mean())),
        }

        for task_idx, task_name in enumerate(canonical_task_names):
            metrics[f"eval/delta_return/{task_name}"] = float(
                np.asarray(self.train_progress_ema_by_task[task_idx])
            )
            metrics[f"xtd/positive_ratio/{task_name}"] = float(
                np.asarray(self.xtd_positive_ratio_ema_by_task[task_idx])
            )
            metrics[f"xtd/dispersion/{task_name}"] = float(
                np.asarray(self.xtd_dispersion_ema_by_task[task_idx])
            )
            metrics[f"xtd/peak_revisit/{task_name}"] = float(
                np.asarray(self.xtd_peak_revisit_ema_by_task[task_idx])
            )
            metrics[f"xtd/activity_score/{task_name}"] = float(
                np.asarray(signal_score[task_idx])
            )
            metrics[f"xtd/dead_score/{task_name}"] = float(
                np.asarray(dead_score[task_idx])
            )
            metrics[f"quadrant/id/{task_name}"] = float(
                np.asarray(quadrant_id[task_idx])
            )
            metrics[f"quadrant/performance_score/{task_name}"] = float(
                np.asarray(performance_score[task_idx])
            )
            metrics[f"quadrant/signal_score/{task_name}"] = float(
                np.asarray(signal_score[task_idx])
            )
            metrics[f"xtd_probe/raw_td_mean/{task_name}"] = float(np.asarray(raw_td_mean[task_idx]))
            metrics[f"xtd_probe/raw_td_std/{task_name}"] = float(np.asarray(raw_td_std[task_idx]))
            metrics[f"xtd_probe/raw_td_cv/{task_name}"] = float(np.asarray(raw_td_cv[task_idx]))
            metrics[f"xtd_probe/raw_td_mean_z/{task_name}"] = float(np.asarray(raw_td_mean_z[task_idx]))
            metrics[f"xtd_probe/raw_td_std_z/{task_name}"] = float(np.asarray(raw_td_std_z[task_idx]))
            metrics[f"xtd_probe/raw_td_cv_z/{task_name}"] = float(np.asarray(raw_td_cv_z[task_idx]))
            metrics[f"xtd_probe/xtd_mean/{task_name}"] = float(np.asarray(xtd_mean[task_idx]))
            metrics[f"xtd_probe/xtd_std/{task_name}"] = float(np.asarray(xtd_std[task_idx]))
            metrics[f"xtd_probe/xtd_cv/{task_name}"] = float(np.asarray(xtd_cv[task_idx]))
            metrics[f"xtd_probe/xtd_top10_mean/{task_name}"] = float(np.asarray(xtd_topk_mean[task_idx]))
            metrics[f"xtd_probe/xtd_dispersion/{task_name}"] = float(np.asarray(xtd_dispersion[task_idx]))
            metrics[f"xtd_probe/xtd_dispersion_median/{task_name}"] = float(np.asarray(xtd_dispersion_median[task_idx]))
            metrics[f"xtd_probe/xtd_peak_ratio/{task_name}"] = float(np.asarray(xtd_peak_ratio[task_idx]))
            metrics[f"xtd_probe/xtd_mean_z/{task_name}"] = float(np.asarray(xtd_mean_z[task_idx]))
            metrics[f"xtd_probe/xtd_std_z/{task_name}"] = float(np.asarray(xtd_std_z[task_idx]))
            metrics[f"xtd_probe/xtd_cv_z/{task_name}"] = float(np.asarray(xtd_cv_z[task_idx]))
            metrics[f"xtd_probe/q_pred_mean/{task_name}"] = float(np.asarray(q_pred_mean[task_idx]))
            metrics[f"xtd_probe/q_target_mean/{task_name}"] = float(np.asarray(q_target_mean[task_idx]))
            metrics[f"xtd_probe/q_gap_mean/{task_name}"] = float(np.asarray(q_gap_mean[task_idx]))
            metrics[f"xtd_probe/q_gap_abs_mean/{task_name}"] = float(np.asarray(q_gap_abs_mean[task_idx]))
            metrics[f"xtd_probe/q_pred_mean_z/{task_name}"] = float(np.asarray(q_pred_mean_z[task_idx]))
            metrics[f"xtd_probe/q_target_mean_z/{task_name}"] = float(np.asarray(q_target_mean_z[task_idx]))
            metrics[f"xtd_probe/q_gap_mean_z/{task_name}"] = float(np.asarray(q_gap_mean_z[task_idx]))
            metrics[f"xtd_probe/td_signed_mean/{task_name}"] = float(np.asarray(td_signed_mean[task_idx]))
            metrics[f"xtd_probe/td_signed_std/{task_name}"] = float(np.asarray(td_signed_std[task_idx]))
            metrics[f"xtd_probe/positive_td_mean/{task_name}"] = float(np.asarray(td_positive_mean[task_idx]))
            metrics[f"xtd_probe/positive_td_frac/{task_name}"] = float(np.asarray(td_positive_frac[task_idx]))
            metrics[f"xtd_probe/positive_td_tail_mass/{task_name}"] = float(np.asarray(td_positive_tail_mass[task_idx]))
            metrics[f"xtd_probe/positive_td_mean_z/{task_name}"] = float(np.asarray(td_positive_mean_z[task_idx]))
            metrics[f"xtd_probe/negative_td_mean/{task_name}"] = float(np.asarray(td_negative_mean[task_idx]))
            metrics[f"xtd_probe/negative_td_frac/{task_name}"] = float(np.asarray(td_negative_frac[task_idx]))
            metrics[f"xtd_probe/sample_quad_hh/{task_name}"] = float(np.asarray(sample_quad_hh[task_idx]))
            metrics[f"xtd_probe/sample_quad_hl/{task_name}"] = float(np.asarray(sample_quad_hl[task_idx]))
            metrics[f"xtd_probe/sample_quad_lh/{task_name}"] = float(np.asarray(sample_quad_lh[task_idx]))
            metrics[f"xtd_probe/sample_quad_ll/{task_name}"] = float(np.asarray(sample_quad_ll[task_idx]))
            metrics[f"xtd_probe/raw_td_tail_frac_z1/{task_name}"] = float(np.asarray(raw_td_tail_frac_z1[task_idx]))
            metrics[f"xtd_probe/raw_td_tail_frac_z2/{task_name}"] = float(np.asarray(raw_td_tail_frac_z2[task_idx]))
            metrics[f"xtd_probe/xtd_tail_frac_z1/{task_name}"] = float(np.asarray(xtd_tail_frac_z1[task_idx]))
            metrics[f"xtd_probe/xtd_tail_frac_z2/{task_name}"] = float(np.asarray(xtd_tail_frac_z2[task_idx]))
            metrics[f"xtd_probe/raw_td_tail_mass_z1/{task_name}"] = float(np.asarray(raw_td_tail_mass_z1[task_idx]))
            metrics[f"xtd_probe/xtd_tail_mass_z1/{task_name}"] = float(np.asarray(xtd_tail_mass_z1[task_idx]))
            metrics[f"train/intra_xtd_mean/{task_name}"] = float(np.asarray(xtd_mean[task_idx]))
            metrics[f"train/intra_xtd_std/{task_name}"] = float(np.asarray(xtd_std[task_idx]))
            metrics[f"train/positive_xtd_ratio/{task_name}"] = float(np.asarray(td_positive_frac[task_idx]))
            metrics[f"train/max_xtd_ratio/{task_name}"] = float(np.asarray(xtd_peak_ratio[task_idx]))
            metrics[f"train/xtd_peak_ratio/{task_name}"] = float(np.asarray(xtd_peak_ratio[task_idx]))
            metrics[f"train/xtd_dispersion/{task_name}"] = float(np.asarray(xtd_dispersion[task_idx]))
            metrics[f"train/xtd_dispersion_median/{task_name}"] = float(np.asarray(xtd_dispersion_median[task_idx]))
            metrics[f"train/td_error_mean/{task_name}"] = float(np.asarray(raw_td_mean[task_idx]))
            metrics[f"train/critic_grad_norm/{task_name}"] = float(
                np.asarray(self.critic_grad_norm_ema[task_idx])
            )

        return metrics

    def _uses_critic_scale_gini_strength(self) -> bool:
        return (
            self.critic_scale_gini_strength_enabled
            and self.critic_scale_method == "adv_std"
        )

    def _uses_adv_std_probe(self) -> bool:
        return self.adv_std_probe_enabled

    def _uses_task_partitioning(self) -> bool:
        return self.dual_actor_enabled or self.critic_uam_enabled

    def _uses_critic_uam(self) -> bool:
        return self.critic_uam_enabled

    def _get_learned_task_mask(self) -> Float[Array, " num_tasks"]:
        return self.solved_task_mask

    def _get_manual_bc_task_mask(self) -> Float[Array, " num_tasks"]:
        if not self.dual_actor_enabled or len(self.manual_bc_task_indices) == 0:
            return jnp.zeros_like(self.solved_task_mask)
        manual_bc_task_indices = jnp.asarray(self.manual_bc_task_indices, dtype=jnp.int32)
        return jnp.zeros_like(self.solved_task_mask).at[manual_bc_task_indices].set(1.0)

    def _get_bc_target_task_mask(self) -> Float[Array, " num_tasks"]:
        return jnp.maximum(self._get_learned_task_mask(), self._get_manual_bc_task_mask())

    def _get_active_task_mask(self) -> Float[Array, " num_tasks"]:
        if not self.dual_actor_enabled:
            return 1.0 - self._get_learned_task_mask()
        return 1.0 - self._get_bc_policy_task_mask()

    def _gini_coefficient(
        self,
        values: Float[Array, " task"],
    ) -> Float[Array, ""]:
        safe_values = jnp.maximum(values, self.critic_gini_epsilon)
        pairwise_diff = jnp.abs(
            safe_values.reshape(-1, 1) - safe_values.reshape(1, -1)
        )
        denom = 2.0 * safe_values.shape[0] * jnp.maximum(
            safe_values.sum(), self.critic_gini_epsilon
        )
        return pairwise_diff.sum() / denom

    def _get_bc_ready_task_mask(self) -> Float[Array, " num_tasks"]:
        return (self.success_count_by_task >= self.bc_min_success_samples).astype(
            jnp.float32
        )

    def _get_bc_policy_task_mask(self) -> Float[Array, " num_tasks"]:
        if not self.dual_actor_enabled:
            return jnp.zeros_like(self.solved_task_mask)
        bc_target_task_mask = self._get_bc_target_task_mask()
        if not self.bc_route_requires_ready:
            return bc_target_task_mask
        return bc_target_task_mask * self._get_bc_ready_task_mask()

    def _get_effective_critic_scales_from_ema(self) -> Float[Array, " num_tasks"]:
        if self.critic_scale_method == "none":
            return jnp.ones_like(self.critic_scale_ema)
        scale_mean = jnp.maximum(self.critic_scale_ema.mean(), self.critic_scale_epsilon)
        normalized_scales = self.critic_scale_ema / scale_mean
        scale_strength_gamma = jnp.asarray(1.0, dtype=self.critic_scale_ema.dtype)
        if self._uses_critic_scale_gini_strength():
            scale_share = self.critic_scale_ema / jnp.maximum(
                self.critic_scale_ema.sum(), self.critic_scale_epsilon
            )
            share_gini = self._gini_coefficient(scale_share)
            scale_strength_gamma = jnp.clip(
                self.critic_scale_gini_strength_bias
                + self.critic_scale_gini_strength_slope * share_gini,
                a_min=self.critic_scale_gini_strength_min,
                a_max=self.critic_scale_gini_strength_max,
            )
        adapted_scales = jnp.where(
            self.critic_scale_method == "adv_std",
            scale_mean * jnp.power(normalized_scales, scale_strength_gamma),
            self.critic_scale_ema,
        )
        normalize_active = self.critic.step >= self.critic_scale_warmup_steps
        return jnp.where(
            normalize_active,
            jnp.clip(
                adapted_scales,
                a_min=self.critic_scale_min,
                a_max=self.critic_scale_max,
            ),
            jnp.ones_like(self.critic_scale_ema),
        )

    def _get_adv_exploration_task_multipliers(
        self,
    ) -> Float[Array, " num_tasks"]:
        if self.adv_exploration_mode == "none" or self.critic_scale_method != "adv_std":
            return jnp.ones_like(self.critic_scale_ema)

        scale_mean = jnp.maximum(self.critic_scale_ema.mean(), self.critic_scale_epsilon)
        normalized_scales = self.critic_scale_ema / scale_mean
        multipliers = jnp.power(
            jnp.maximum(normalized_scales, self.critic_scale_epsilon),
            self.adv_exploration_beta,
        )
        return jnp.clip(
            multipliers,
            a_min=self.adv_exploration_min_multiplier,
            a_max=self.adv_exploration_max_multiplier,
        )

    def _get_offpolicy_improve_task_multipliers(
        self,
    ) -> Float[Array, " num_tasks"]:
        if not (
            self._uses_offpolicy_improve_alpha()
            or self._uses_offpolicy_improve_noise()
            or self._uses_offpolicy_improve_actor_weight()
        ):
            return jnp.ones_like(self.offpolicy_improve_ema)

        improve_mean = jnp.maximum(
            self.offpolicy_improve_ema.mean(), self.critic_scale_epsilon
        )
        normalized_improve = self.offpolicy_improve_ema / improve_mean
        multipliers = jnp.power(
            jnp.maximum(normalized_improve, self.critic_scale_epsilon),
            self.offpolicy_improve_beta,
        )
        return jnp.clip(
            multipliers,
            a_min=self.offpolicy_improve_min_multiplier,
            a_max=self.offpolicy_improve_max_multiplier,
        )

    def _get_trap_rescue_task_multipliers(
        self,
    ) -> Float[Array, " num_tasks"]:
        if not (
            self._uses_trap_rescue_alpha()
            or self._uses_trap_rescue_noise()
            or self._uses_trap_rescue_actor_weight()
        ):
            return jnp.ones_like(self.critic_scale_ema)

        return self._get_inverse_scale_task_multipliers(
            self.trap_rescue_beta,
            self.trap_rescue_min_multiplier,
            self.trap_rescue_max_multiplier,
        )

    def _get_inverse_scale_task_multipliers(
        self,
        beta: float,
        min_multiplier: float,
        max_multiplier: float,
    ) -> Float[Array, " num_tasks"]:
        scale_mean = jnp.maximum(self.critic_scale_ema.mean(), self.critic_scale_epsilon)
        inverse_scales = scale_mean / jnp.maximum(
            self.critic_scale_ema, self.critic_scale_epsilon
        )
        multipliers = jnp.power(
            jnp.maximum(inverse_scales, self.critic_scale_epsilon),
            beta,
        )
        return jnp.clip(
            multipliers,
            a_min=min_multiplier,
            a_max=max_multiplier,
        )

    def _current_critic_target_stats(
        self,
    ) -> tuple[Float[Array, " num_tasks"], Float[Array, " num_tasks"]]:
        target_var = jnp.maximum(
            self.critic_target_sq_mean_ema - self.critic_target_mean_ema**2,
            self.critic_grad_epsilon,
        )
        target_std = jnp.clip(
            jnp.sqrt(target_var),
            self.critic_target_min_std,
            self.critic_target_max_std,
        )
        return self.critic_target_mean_ema, target_std

    def _expand_task_stats_for_q_values(
        self,
        stats: Float[Array, "... 1"],
        q_values: Float[Array, "... 1"],
    ) -> Float[Array, "... 1"]:
        if q_values.ndim == stats.ndim:
            return stats
        if q_values.ndim != stats.ndim + 1:
            raise ValueError("Unexpected q_values/stats rank mismatch.")
        if q_values.shape[0] == self.num_critics:
            return jnp.expand_dims(stats, axis=0)
        if q_values.shape[1] == self.num_critics:
            return jnp.expand_dims(stats, axis=1)
        raise ValueError("Unable to broadcast task stats to critic outputs.")

    def _maybe_unnormalize_q_values(
        self,
        q_values: Float[Array, "... 1"],
        target_means: Float[Array, "... 1"] | None,
        target_stds: Float[Array, "... 1"] | None,
    ) -> Float[Array, "... 1"]:
        if not self._uses_popart_style() or target_means is None or target_stds is None:
            return q_values
        expanded_means = self._expand_task_stats_for_q_values(target_means, q_values)
        expanded_stds = self._expand_task_stats_for_q_values(target_stds, q_values)
        return expanded_stds * q_values + expanded_means

    def _normalize_targets_for_loss(
        self,
        values: Float[Array, "... 1"],
        target_means: Float[Array, "... 1"] | None,
        target_stds: Float[Array, "... 1"] | None,
    ) -> Float[Array, "... 1"]:
        if not self._uses_target_stats() or target_means is None or target_stds is None:
            return values
        return (values - target_means) / target_stds

    def _normalize_q_predictions_for_loss(
        self,
        q_pred: Float[Array, "... 1"],
        target_means: Float[Array, "... 1"] | None,
        target_stds: Float[Array, "... 1"] | None,
    ) -> Float[Array, "... 1"]:
        if not self._uses_target_stats() or target_means is None or target_stds is None:
            return q_pred
        if self._uses_popart_style():
            return q_pred
        expanded_means = self._expand_task_stats_for_q_values(target_means, q_pred)
        expanded_stds = self._expand_task_stats_for_q_values(target_stds, q_pred)
        return (q_pred - expanded_means) / expanded_stds

    def _compute_batch_targets(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        key: PRNGKeyArray,
        split_target_means: Float[Array, "task 1 1"] | None = None,
        split_target_stds: Float[Array, "task 1 1"] | None = None,
    ) -> tuple[Float[Array, "task batch 1"], PRNGKeyArray]:
        key, target_key = jax.random.split(key)
        next_actions, next_action_log_probs = self.actor.apply_fn(
            self.actor.params,
            split_data.next_observations,
        ).sample_and_log_prob(seed=target_key)
        next_action_log_probs = next_action_log_probs.reshape(self.num_tasks, -1, 1)

        q_next = self.critic.apply_fn(
            self.critic.target_params,
            split_data.next_observations,
            next_actions,
        )
        q_next = self._maybe_unnormalize_q_values(
            q_next, split_target_means, split_target_stds
        )
        q_next = self._clip_q_values(q_next)

        next_q_value = split_data.rewards + (1 - split_data.dones) * self.gamma * (
            jnp.min(q_next, axis=0) - split_alpha_vals * next_action_log_probs
        )
        next_q_value = self._clip_q_values(next_q_value)
        return jax.lax.stop_gradient(next_q_value), key

    def _compute_split_q_gap_components(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        key: PRNGKeyArray,
    ) -> tuple[
        Float[Array, "task batch 1"],
        Float[Array, "task batch 1"],
        Float[Array, "task batch 1"],
        PRNGKeyArray,
    ]:
        key, advantage_key = jax.random.split(key)
        policy_actions, policy_log_probs = self.actor.apply_fn(
            self.actor.params, split_data.observations
        ).sample_and_log_prob(seed=advantage_key)
        policy_log_probs = policy_log_probs.reshape(self.num_tasks, -1, 1)

        q_data = self._clip_q_values(
            self.critic.apply_fn(
                self.critic.params,
                split_data.observations,
                split_data.actions,
            )
        )
        q_policy = self._clip_q_values(
            self.critic.apply_fn(
                self.critic.params,
                split_data.observations,
                policy_actions,
            )
        )
        hard_q_gap = jnp.min(q_data, axis=0) - jnp.min(q_policy, axis=0)
        # Current policy is evaluated with the SAC soft objective, Q - alpha * log pi.
        entropy_bonus = -split_alpha_vals * policy_log_probs
        soft_q_gap = hard_q_gap - entropy_bonus
        return soft_q_gap, hard_q_gap, entropy_bonus, key

    def _compute_split_advantages(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "task batch 1"], PRNGKeyArray]:
        soft_q_gap, _, _, key = self._compute_split_q_gap_components(
            split_data,
            split_alpha_vals,
            key,
        )
        return soft_q_gap, key

    def _compute_split_state_adv_weights(
        self,
        split_advantages: Float[Array, "task batch 1"],
        effective_scales: Float[Array, " task"],
    ) -> Float[Array, "task batch 1"] | None:
        if not self._uses_state_adv_weighting():
            return None

        centered_advantages = split_advantages - split_advantages.mean(
            axis=1, keepdims=True
        )
        normalized_advantages = centered_advantages / jnp.maximum(
            effective_scales.reshape(self.num_tasks, 1, 1),
            self.critic_scale_epsilon,
        )
        weights = jax.nn.sigmoid(self.state_adv_weight_beta * normalized_advantages)
        weights = jnp.clip(
            weights,
            a_min=self.state_adv_weight_min,
            a_max=self.state_adv_weight_max,
        )
        mean_weights = jnp.maximum(weights.mean(axis=1, keepdims=True), 1e-6)
        return jax.lax.stop_gradient(weights / mean_weights)

    def _compute_split_critic_contribution_proxies(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        split_task_weights: Float[Array, "task batch 1"] | None,
        split_critic_scales: Float[Array, "task 1 1"] | None,
        split_target_means: Float[Array, "task 1 1"] | None,
        split_target_stds: Float[Array, "task 1 1"] | None,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, " task"], PRNGKeyArray]:
        if not (self._uses_critic_gini_balancing() or self._uses_xtd_hard_replay()):
            return jnp.ones((self.num_tasks,), dtype=jnp.float32), key

        key, sample_key = jax.random.split(key)
        next_actions, next_action_log_probs = self.actor.apply_fn(
            self.actor.params,
            split_data.next_observations,
        ).sample_and_log_prob(seed=sample_key)
        next_action_log_probs = next_action_log_probs.reshape(self.num_tasks, -1, 1)

        q_next = self.critic.apply_fn(
            self.critic.target_params,
            split_data.next_observations,
            next_actions,
        )
        q_next = self._maybe_unnormalize_q_values(
            q_next, split_target_means, split_target_stds
        )
        q_next = self._clip_q_values(q_next)

        next_q_value = split_data.rewards + (1 - split_data.dones) * self.gamma * (
            jnp.min(q_next, axis=0) - split_alpha_vals * next_action_log_probs
        )
        next_q_value = jax.lax.stop_gradient(next_q_value)

        q_pred = self.critic.apply_fn(
            self.critic.params,
            split_data.observations,
            split_data.actions,
        )
        if self.max_q_value is not None:
            next_q_value = jnp.clip(
                next_q_value, -self.max_q_value, self.max_q_value
            )
            q_pred = jnp.clip(q_pred, -self.max_q_value, self.max_q_value)

        normalized_q_pred = self._normalize_q_predictions_for_loss(
            q_pred, split_target_means, split_target_stds
        )
        normalized_target = self._normalize_targets_for_loss(
            next_q_value, split_target_means, split_target_stds
        )
        residual = normalized_q_pred - normalized_target
        if split_critic_scales is not None:
            residual = residual / split_critic_scales

        squared_residual = residual**2
        if split_task_weights is not None:
            squared_residual = squared_residual * split_task_weights

        proxy = jnp.sqrt(
            jnp.mean(squared_residual, axis=(0, 2, 3)) + self.critic_gini_epsilon
        )
        return proxy, key

    def _compute_critic_gini_weights(
        self,
        batch_proxies: Float[Array, " task"],
    ) -> tuple[Self, Float[Array, " task"], LogDict]:
        safe_batch_proxies = jnp.maximum(batch_proxies, self.critic_gini_epsilon)
        batch_share = safe_batch_proxies / jnp.maximum(
            safe_batch_proxies.sum(), self.critic_gini_epsilon
        )
        critic_task_share_ema = (
            self.critic_gini_share_ema_tau * self.critic_task_share_ema
            + (1.0 - self.critic_gini_share_ema_tau) * batch_share
        )
        critic_task_share_ema = critic_task_share_ema / jnp.maximum(
            critic_task_share_ema.sum(),
            self.critic_gini_epsilon,
        )

        uniform_share = jnp.full_like(critic_task_share_ema, 1.0 / self.num_tasks)
        weights = (uniform_share / jnp.maximum(critic_task_share_ema, self.critic_gini_epsilon)) ** self.critic_gini_beta
        weights = jnp.clip(
            weights,
            a_min=self.critic_gini_min_weight,
            a_max=self.critic_gini_max_weight,
        )
        weights = weights / jnp.maximum(weights.mean(), self.critic_gini_epsilon)
        weights = jax.lax.stop_gradient(weights)

        batch_proxy_cv = safe_batch_proxies.std() / jnp.maximum(
            safe_batch_proxies.mean(), self.critic_gini_epsilon
        )
        ema_share_cv = critic_task_share_ema.std() / jnp.maximum(
            critic_task_share_ema.mean(), self.critic_gini_epsilon
        )

        logs: LogDict = {
            "gini/enabled": 1.0,
            "gini/batch_proxy_mean": safe_batch_proxies.mean(),
            "gini/batch_proxy_min": safe_batch_proxies.min(),
            "gini/batch_proxy_max": safe_batch_proxies.max(),
            "gini/batch_proxy_cv": batch_proxy_cv,
            "gini/batch_share_max": batch_share.max(),
            "gini/batch_share_min": batch_share.min(),
            "gini/batch_share_gini": self._gini_coefficient(batch_share),
            "gini/ema_share_max": critic_task_share_ema.max(),
            "gini/ema_share_min": critic_task_share_ema.min(),
            "gini/ema_share_cv": ema_share_cv,
            "gini/ema_share_gini": self._gini_coefficient(critic_task_share_ema),
            "gini/weight_mean": weights.mean(),
            "gini/weight_min": weights.min(),
            "gini/weight_max": weights.max(),
        }
        logs |= {
            f"gini/batch_proxy_task_{task_idx}": safe_batch_proxies[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"gini/batch_share_task_{task_idx}": batch_share[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"gini/ema_share_task_{task_idx}": critic_task_share_ema[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"gini/weight_task_{task_idx}": weights[task_idx]
            for task_idx in range(self.num_tasks)
        }

        return (
            self.replace(critic_task_share_ema=critic_task_share_ema),
            weights,
            logs,
        )

    def _update_critic_task_share_ema(
        self,
        batch_proxies: Float[Array, " task"],
    ) -> tuple[Self, Float[Array, " task"], LogDict]:
        safe_batch_proxies = jnp.maximum(batch_proxies, self.critic_gini_epsilon)
        batch_share = safe_batch_proxies / jnp.maximum(
            safe_batch_proxies.sum(), self.critic_gini_epsilon
        )
        critic_task_share_ema = (
            self.critic_gini_share_ema_tau * self.critic_task_share_ema
            + (1.0 - self.critic_gini_share_ema_tau) * batch_share
        )
        critic_task_share_ema = critic_task_share_ema / jnp.maximum(
            critic_task_share_ema.sum(),
            self.critic_gini_epsilon,
        )
        logs: LogDict = {
            "xtd_hard_replay/batch_share_max": batch_share.max(),
            "xtd_hard_replay/batch_share_min": batch_share.min(),
            "xtd_hard_replay/ema_share_max": critic_task_share_ema.max(),
            "xtd_hard_replay/ema_share_min": critic_task_share_ema.min(),
        }
        logs |= {
            f"xtd_hard_replay/ema_share_task_{task_idx}": critic_task_share_ema[task_idx]
            for task_idx in range(self.num_tasks)
        }
        return self.replace(critic_task_share_ema=critic_task_share_ema), critic_task_share_ema, logs

    def _compute_xtd_hard_replay_task_scores(
        self, task_indices: npt.NDArray[np.int_]
    ) -> tuple[npt.NDArray[np.float32], LogDict]:
        task_indices_array = np.asarray(task_indices, dtype=np.int64).reshape(-1)
        if task_indices_array.size == 0:
            return np.empty((0,), dtype=np.float32), {}

        tail_mass = np.asarray(
            jax.device_get(self.xtd_tail_mass_ema_by_task), dtype=np.float32
        ).reshape(-1)[task_indices_array]
        share_ema = np.asarray(
            jax.device_get(self.critic_task_share_ema), dtype=np.float32
        ).reshape(-1)[task_indices_array]
        uniform_share = 1.0 / float(self.num_tasks)
        deficit = np.power(
            uniform_share / np.maximum(share_ema, float(self.critic_gini_epsilon)),
            self.xtd_hard_replay_deficit_alpha,
        ).astype(np.float32)
        quadrant_logs = {}
        undertraining_logs = {}
        if self._uses_xtd_hard_replay_undertraining():
            (
                task_score_scale,
                _transition_mix_scale,
                rank_emphasis,
                undertraining_logs,
            ) = self._compute_xtd_undertraining_controller()
            task_score_scale = np.asarray(
                jax.device_get(task_score_scale), dtype=np.float32
            ).reshape(-1)[task_indices_array]
            rank_emphasis = np.asarray(
                jax.device_get(rank_emphasis), dtype=np.float32
            ).reshape(-1)[task_indices_array]
            mode_index = np.full_like(tail_mass, -3.0, dtype=np.float32)
            quadrant_logs = {}
            regime_logs = {}
            scores = task_score_scale * (1.0 + rank_emphasis * tail_mass)
        elif self._uses_xtd_hard_replay_quadrant_rescue():
            (
                task_score_scale,
                _transition_mix_scale,
                tail_emphasis,
                _gradient_uplift,
                quadrant_index,
                quadrant_logs,
            ) = self._compute_xtd_quadrant_rescue_controller()
            task_score_scale = np.asarray(
                jax.device_get(task_score_scale), dtype=np.float32
            ).reshape(-1)[task_indices_array]
            tail_emphasis = np.asarray(
                jax.device_get(tail_emphasis), dtype=np.float32
            ).reshape(-1)[task_indices_array]
            mode_index = np.asarray(
                jax.device_get(quadrant_index), dtype=np.float32
            ).reshape(-1)[task_indices_array]
            regime_logs = {}
            scores = task_score_scale * (1.0 + tail_emphasis * tail_mass)
        elif self._uses_xtd_hard_replay_regime():
            (
                task_score_scale,
                _transition_mix_scale,
                tail_emphasis,
                regime_logs,
            ) = self._compute_xtd_regime_controller()
            task_score_scale = np.asarray(
                jax.device_get(task_score_scale), dtype=np.float32
            ).reshape(-1)[task_indices_array]
            tail_emphasis = np.asarray(
                jax.device_get(tail_emphasis), dtype=np.float32
            ).reshape(-1)[task_indices_array]
            mode_index = np.full_like(tail_mass, -2.0, dtype=np.float32)
            scores = task_score_scale * (1.0 + tail_emphasis * tail_mass) * deficit
        elif self._uses_xtd_hard_replay_quadrant():
            (
                task_score_scale,
                _transition_mix_scale,
                tail_emphasis,
                quadrant_index,
                quadrant_logs,
            ) = self._compute_xtd_quadrant_controller()
            task_score_scale = np.asarray(
                jax.device_get(task_score_scale), dtype=np.float32
            ).reshape(-1)[task_indices_array]
            tail_emphasis = np.asarray(
                jax.device_get(tail_emphasis), dtype=np.float32
            ).reshape(-1)[task_indices_array]
            mode_index = np.asarray(
                jax.device_get(quadrant_index), dtype=np.float32
            ).reshape(-1)[task_indices_array]
            regime_logs = {}
            scores = task_score_scale * (1.0 + tail_emphasis * tail_mass) * deficit
        else:
            task_score_scale = np.ones_like(tail_mass, dtype=np.float32)
            tail_emphasis = np.ones_like(tail_mass, dtype=np.float32)
            mode_index = np.full_like(tail_mass, -1.0, dtype=np.float32)
            quadrant_logs = {}
            regime_logs = {}
            scores = (1.0 + tail_mass) * deficit
        if not np.any(np.isfinite(scores)) or not np.any(scores > 0.0):
            scores = np.ones_like(scores, dtype=np.float32)
        logs: LogDict = {
            "xtd_hard_replay/score_mean": float(scores.mean()),
            "xtd_hard_replay/score_max": float(scores.max()),
        }
        logs |= {
            f"xtd_hard_replay/tail_mass_task_{int(task_idx)}": float(value)
            for task_idx, value in zip(task_indices_array, tail_mass)
        }
        logs |= {
            f"xtd_hard_replay/share_deficit_task_{int(task_idx)}": float(value)
            for task_idx, value in zip(task_indices_array, deficit)
        }
        logs |= {
            f"xtd_hard_replay/score_task_{int(task_idx)}": float(value)
            for task_idx, value in zip(task_indices_array, scores)
        }
        logs |= {
            f"xtd_hard_replay/task_score_scale_task_{int(task_idx)}": float(value)
            for task_idx, value in zip(task_indices_array, task_score_scale)
        }
        logs |= {
            f"xtd_hard_replay/tail_emphasis_task_{int(task_idx)}": float(value)
            for task_idx, value in zip(task_indices_array, tail_emphasis)
        }
        logs |= {
            f"xtd_hard_replay/quadrant_index_task_{int(task_idx)}": float(value)
            for task_idx, value in zip(task_indices_array, mode_index)
        }
        if quadrant_logs:
            logs |= {
                key: float(jax.device_get(value))
                if isinstance(value, jax.Array)
                else float(value)
                for key, value in quadrant_logs.items()
                if key.startswith("xtd_quadrant/")
                or key.startswith("xtd_quadrant_rescue/")
            }
        if regime_logs:
            logs |= {
                key: float(jax.device_get(value))
                if isinstance(value, jax.Array)
                else float(value)
                for key, value in regime_logs.items()
                if key.startswith("xtd_regime/")
            }
        if self._uses_xtd_hard_replay_undertraining():
            logs |= {
                key: float(jax.device_get(value))
                if isinstance(value, jax.Array)
                else float(value)
                for key, value in undertraining_logs.items()
                if key.startswith("xtd_undertraining/")
            }
        return scores.astype(np.float32), logs

    def _compute_adv_std_probe_logs(
        self,
        split_soft_q_gap: Float[Array, "task batch 1"],
        split_hard_q_gap: Float[Array, "task batch 1"],
        split_entropy_bonus: Float[Array, "task batch 1"],
    ) -> LogDict:
        batch_soft_q_gap_std = jnp.std(split_soft_q_gap, axis=1).reshape(-1)
        batch_hard_q_gap_std = jnp.std(split_hard_q_gap, axis=1).reshape(-1)
        batch_entropy_bonus_std = jnp.std(split_entropy_bonus, axis=1).reshape(-1)
        batch_entropy_bonus_mean = jnp.mean(split_entropy_bonus, axis=1).reshape(-1)
        logs: LogDict = {
            "probe/adv_std_enabled": 1.0,
            # Backward-compatible alias. This is the std of the task-wise soft Q gap.
            "probe/adv_std_batch_mean": batch_soft_q_gap_std.mean(),
            "probe/adv_std_batch_min": batch_soft_q_gap_std.min(),
            "probe/adv_std_batch_max": batch_soft_q_gap_std.max(),
            "probe/soft_q_gap_std_batch_mean": batch_soft_q_gap_std.mean(),
            "probe/soft_q_gap_std_batch_min": batch_soft_q_gap_std.min(),
            "probe/soft_q_gap_std_batch_max": batch_soft_q_gap_std.max(),
            "probe/hard_q_gap_std_batch_mean": batch_hard_q_gap_std.mean(),
            "probe/hard_q_gap_std_batch_min": batch_hard_q_gap_std.min(),
            "probe/hard_q_gap_std_batch_max": batch_hard_q_gap_std.max(),
            "probe/entropy_bonus_std_batch_mean": batch_entropy_bonus_std.mean(),
            "probe/entropy_bonus_std_batch_min": batch_entropy_bonus_std.min(),
            "probe/entropy_bonus_std_batch_max": batch_entropy_bonus_std.max(),
            "probe/entropy_bonus_mean_batch_mean": batch_entropy_bonus_mean.mean(),
            "probe/entropy_bonus_mean_batch_min": batch_entropy_bonus_mean.min(),
            "probe/entropy_bonus_mean_batch_max": batch_entropy_bonus_mean.max(),
        }
        logs |= {
            f"probe/adv_std_task_{task_idx}": batch_soft_q_gap_std[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"probe/soft_q_gap_std_task_{task_idx}": batch_soft_q_gap_std[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"probe/hard_q_gap_std_task_{task_idx}": batch_hard_q_gap_std[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"probe/entropy_bonus_std_task_{task_idx}": batch_entropy_bonus_std[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"probe/entropy_bonus_mean_task_{task_idx}": batch_entropy_bonus_mean[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        return logs

    def _compute_offpolicy_improve_batch_scores(
        self,
        split_advantages: Float[Array, "task batch 1"],
        effective_scales: Float[Array, " task"],
    ) -> Float[Array, " task"]:
        positive_advantages = jnp.maximum(split_advantages, 0.0)
        batch_scores = jnp.mean(positive_advantages, axis=(1, 2))
        return batch_scores / jnp.maximum(effective_scales, self.critic_scale_epsilon)

    def _update_offpolicy_improve_ema(
        self,
        batch_scores: Float[Array, " task"],
    ) -> tuple[Self, Float[Array, " task"], LogDict]:
        safe_scores = jnp.maximum(batch_scores, self.critic_scale_epsilon)
        offpolicy_improve_ema = (
            self.offpolicy_improve_ema_tau * self.offpolicy_improve_ema
            + (1.0 - self.offpolicy_improve_ema_tau) * safe_scores
        )
        logs: LogDict = {
            "offpolicy_improve/enabled": 1.0,
            "offpolicy_improve/batch_score_mean": safe_scores.mean(),
            "offpolicy_improve/batch_score_min": safe_scores.min(),
            "offpolicy_improve/batch_score_max": safe_scores.max(),
            "offpolicy_improve/ema_mean": offpolicy_improve_ema.mean(),
            "offpolicy_improve/ema_min": offpolicy_improve_ema.min(),
            "offpolicy_improve/ema_max": offpolicy_improve_ema.max(),
        }
        logs |= {
            f"offpolicy_improve/batch_score_task_{task_idx}": safe_scores[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"offpolicy_improve/ema_task_{task_idx}": offpolicy_improve_ema[task_idx]
            for task_idx in range(self.num_tasks)
        }
        return (
            self.replace(offpolicy_improve_ema=offpolicy_improve_ema),
            offpolicy_improve_ema,
            logs,
        )

    def _compute_batch_critic_scales(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, " task"], PRNGKeyArray]:
        if not self._uses_batch_scale_method():
            return jnp.ones((self.num_tasks,), dtype=jnp.float32), key

        if self.critic_scale_method in ("adv_std", "adv_abs_mean"):
            advantages, key = self._compute_split_advantages(
                split_data,
                split_alpha_vals,
                key,
            )

            if self.critic_scale_method == "adv_abs_mean":
                batch_scales = jnp.mean(jnp.abs(advantages), axis=(1, 2))
            else:
                batch_scales = jnp.std(advantages, axis=1).reshape(-1)
        elif self.critic_scale_method == "hard_q_gap_std":
            _, hard_q_gap, _, key = self._compute_split_q_gap_components(
                split_data,
                split_alpha_vals,
                key,
            )
            batch_scales = jnp.std(hard_q_gap, axis=1).reshape(-1)
        elif self.critic_scale_method == "td_std":
            key, scale_key = jax.random.split(key)
            next_actions, next_action_log_probs = self.actor.apply_fn(
                self.actor.params, split_data.next_observations
            ).sample_and_log_prob(seed=scale_key)
            next_action_log_probs = next_action_log_probs.reshape(self.num_tasks, -1, 1)

            q_next = self._clip_q_values(
                self.critic.apply_fn(
                    self.critic.target_params,
                    split_data.next_observations,
                    next_actions,
                )
            )
            q_pred = self._clip_q_values(
                self.critic.apply_fn(
                    self.critic.params,
                    split_data.observations,
                    split_data.actions,
                )
            )
            next_q_value = split_data.rewards + (1 - split_data.dones) * self.gamma * (
                jnp.min(q_next, axis=0) - split_alpha_vals * next_action_log_probs
            )
            td_errors = jnp.min(q_pred, axis=0) - jax.lax.stop_gradient(next_q_value)
            batch_scales = jnp.std(td_errors, axis=1).reshape(-1)
        elif self.critic_scale_method == "xtd_std":
            predictions = self._predict_split_xtd_errors(
                self.xtd_predictor.params,
                split_data,
            )
            batch_scales = jnp.std(predictions, axis=1).reshape(-1)
        elif self.critic_scale_method == "xtd_cv":
            predictions = self._predict_split_xtd_errors(
                self.xtd_predictor.params,
                split_data,
            )
            pred_std = jnp.std(predictions, axis=1).reshape(-1)
            pred_mean = jnp.mean(predictions, axis=1).reshape(-1)
            batch_scales = pred_std / jnp.maximum(
                pred_mean, self.critic_scale_epsilon
            )
        else:
            raise ValueError(f"Invalid critic_scale_method: {self.critic_scale_method}")

        batch_scales = jnp.maximum(batch_scales, self.critic_scale_epsilon)
        return batch_scales, key

    def _compute_split_td_error_importance_weights(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        split_target_means: Float[Array, "task 1 1"] | None,
        split_target_stds: Float[Array, "task 1 1"] | None,
        key: PRNGKeyArray,
        td_weight_signal: Float[Array, "task batch 1"] | None = None,
        raw_td_errors: Float[Array, "task batch 1"] | None = None,
        weighting_active: bool = True,
        task_weight_boost: Float[Array, " task"] | None = None,
    ) -> tuple[Float[Array, "task batch 1"], LogDict, PRNGKeyArray]:
        if raw_td_errors is None:
            raw_td_errors, key = self._compute_split_abs_td_errors(
                split_data,
                split_alpha_vals,
                split_target_means,
                split_target_stds,
                key,
            )
        score_signal = raw_td_errors if td_weight_signal is None else td_weight_signal
        score_signal = jnp.maximum(score_signal, self.within_task_td_weight_epsilon)
        score_mean = score_signal.mean(axis=1, keepdims=True)
        score_std = score_signal.std(axis=1, keepdims=True)
        normalized_score = (score_signal - score_mean) / jnp.maximum(
            score_std, self.within_task_td_weight_epsilon
        )
        if task_weight_boost is None:
            task_weight_boost = jnp.ones((self.num_tasks,), dtype=score_signal.dtype)
        task_weight_boost = jnp.maximum(
            task_weight_boost,
            self.within_task_td_weight_epsilon,
        )
        task_weight_boost = task_weight_boost.reshape((self.num_tasks, 1, 1))
        task_weight_beta = self.within_task_td_weight_beta * task_weight_boost
        task_weight_max = 1.0 + (
            self.within_task_td_weight_max - 1.0
        ) * task_weight_boost
        raw_weights = 1.0 + task_weight_beta * jax.nn.relu(normalized_score)
        raw_weights = jnp.clip(
            raw_weights,
            a_min=1.0,
            a_max=task_weight_max,
        )
        weighting_active_arr = jnp.asarray(weighting_active, dtype=raw_weights.dtype)
        raw_weights = jnp.where(
            weighting_active_arr > 0.5,
            raw_weights,
            jnp.ones_like(raw_weights),
        )
        normalized_weights = raw_weights / jnp.maximum(
            raw_weights.mean(axis=1, keepdims=True),
            self.within_task_td_weight_epsilon,
        )
        normalized_weights = jax.lax.stop_gradient(normalized_weights)

        use_xtd_source = bool(
            td_weight_signal is not None
            and self.within_task_td_weight_source == "xtd_predictor"
        )
        logs: LogDict = {
            "td_weight/enabled": 1.0,
            "td_weight/active": jnp.asarray(weighting_active, dtype=jnp.float32),
            "td_weight/source_td_error": jnp.asarray(
                float(not use_xtd_source), dtype=jnp.float32
            ),
            "td_weight/source_xtd_predictor": jnp.asarray(
                float(use_xtd_source), dtype=jnp.float32
            ),
            "td_weight/raw_td_error_mean": raw_td_errors.mean(),
            "td_weight/raw_td_error_min": raw_td_errors.min(),
            "td_weight/raw_td_error_max": raw_td_errors.max(),
            "td_weight/score_mean": score_signal.mean(),
            "td_weight/score_min": score_signal.min(),
            "td_weight/score_max": score_signal.max(),
            "td_weight/weight_min": normalized_weights.min(),
            "td_weight/weight_max": normalized_weights.max(),
            "td_weight/weight_mean": normalized_weights.mean(),
            "td_weight/task_boost_enabled": jnp.asarray(
                float(self.within_task_td_weight_task_boost_enabled), dtype=jnp.float32
            ),
            "td_weight/task_boost_mean": task_weight_boost.mean(),
            "td_weight/task_boost_min": task_weight_boost.min(),
            "td_weight/task_boost_max": task_weight_boost.max(),
        }
        logs |= {
            f"td_weight/raw_td_error_mean_task_{task_idx}": raw_td_errors[task_idx].mean()
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"td_weight/score_mean_task_{task_idx}": score_mean[task_idx, 0, 0]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"td_weight/score_std_task_{task_idx}": score_std[task_idx, 0, 0]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"td_weight/task_boost_task_{task_idx}": task_weight_boost[task_idx, 0, 0]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"td_weight/task_beta_task_{task_idx}": task_weight_beta[task_idx, 0, 0]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"td_weight/task_cap_task_{task_idx}": task_weight_max[task_idx, 0, 0]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"td_weight/weight_max_task_{task_idx}": normalized_weights[
                task_idx
            ].max()
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"td_weight/boost_mean_task_{task_idx}": jnp.maximum(
                normalized_weights[task_idx] - 1.0, 0.0
            ).mean()
            for task_idx in range(self.num_tasks)
        }
        return normalized_weights, logs, key

    def _compute_task_expectile(
        self,
        values: Float[Array, "task batch 1"],
        expectile: float,
    ) -> Float[Array, "task 1 1"]:
        tau = jnp.asarray(expectile, dtype=values.dtype)
        estimate = values.mean(axis=1, keepdims=True)
        for _ in range(self.within_task_q_gap_weight_expectile_iters):
            diff = values - estimate
            weights = jnp.where(diff > 0.0, tau, 1.0 - tau)
            estimate = jnp.sum(weights * values, axis=1, keepdims=True) / jnp.maximum(
                jnp.sum(weights, axis=1, keepdims=True),
                self.within_task_td_weight_epsilon,
            )
        return estimate

    def _compute_split_abs_td_errors(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        split_target_means: Float[Array, "task 1 1"] | None,
        split_target_stds: Float[Array, "task 1 1"] | None,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "task batch 1"], PRNGKeyArray]:
        key, sample_key = jax.random.split(key)
        next_actions, next_action_log_probs = self.actor.apply_fn(
            self.actor.params,
            split_data.next_observations,
        ).sample_and_log_prob(seed=sample_key)
        next_action_log_probs = next_action_log_probs.reshape(self.num_tasks, -1, 1)

        q_next = self.critic.apply_fn(
            self.critic.target_params,
            split_data.next_observations,
            next_actions,
        )
        q_next = self._maybe_unnormalize_q_values(
            q_next, split_target_means, split_target_stds
        )
        q_next = self._clip_q_values(q_next)

        next_q_value = split_data.rewards + (1 - split_data.dones) * self.gamma * (
            jnp.min(q_next, axis=0) - split_alpha_vals * next_action_log_probs
        )
        next_q_value = jax.lax.stop_gradient(next_q_value)

        q_pred = self.critic.apply_fn(
            self.critic.params,
            split_data.observations,
            split_data.actions,
        )
        if self.max_q_value is not None:
            next_q_value = jnp.clip(
                next_q_value, -self.max_q_value, self.max_q_value
            )
            q_pred = jnp.clip(q_pred, -self.max_q_value, self.max_q_value)

        normalized_q_pred = self._normalize_q_predictions_for_loss(
            q_pred, split_target_means, split_target_stds
        )
        normalized_target = self._normalize_targets_for_loss(
            next_q_value, split_target_means, split_target_stds
        )
        td_errors = jnp.abs(jnp.min(normalized_q_pred, axis=0) - normalized_target)
        td_errors = jnp.maximum(td_errors, self.within_task_td_weight_epsilon)
        return td_errors, key

    def _compute_split_signed_td_errors(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        split_target_means: Float[Array, "task 1 1"] | None,
        split_target_stds: Float[Array, "task 1 1"] | None,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "task batch 1"], PRNGKeyArray]:
        """Signed TD error: target - Q_pred.  Negative = overestimation."""
        key, sample_key = jax.random.split(key)
        next_actions, next_action_log_probs = self.actor.apply_fn(
            self.actor.params,
            split_data.next_observations,
        ).sample_and_log_prob(seed=sample_key)
        next_action_log_probs = next_action_log_probs.reshape(self.num_tasks, -1, 1)

        q_next = self.critic.apply_fn(
            self.critic.target_params,
            split_data.next_observations,
            next_actions,
        )
        q_next = self._maybe_unnormalize_q_values(
            q_next, split_target_means, split_target_stds
        )
        q_next = self._clip_q_values(q_next)

        next_q_value = split_data.rewards + (1 - split_data.dones) * self.gamma * (
            jnp.min(q_next, axis=0) - split_alpha_vals * next_action_log_probs
        )
        next_q_value = jax.lax.stop_gradient(next_q_value)

        q_pred = self.critic.apply_fn(
            self.critic.params,
            split_data.observations,
            split_data.actions,
        )
        if self.max_q_value is not None:
            next_q_value = jnp.clip(
                next_q_value, -self.max_q_value, self.max_q_value
            )
            q_pred = jnp.clip(q_pred, -self.max_q_value, self.max_q_value)

        normalized_q_pred = self._normalize_q_predictions_for_loss(
            q_pred, split_target_means, split_target_stds
        )
        normalized_target = self._normalize_targets_for_loss(
            next_q_value, split_target_means, split_target_stds
        )
        # signed: target - pred.  negative = Q overestimates (more to learn)
        signed_td = normalized_target - jnp.min(normalized_q_pred, axis=0)
        return signed_td, key

    def _compute_split_xtd_targets(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        split_target_means: Float[Array, "task 1 1"] | None,
        split_target_stds: Float[Array, "task 1 1"] | None,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "task batch 1"], PRNGKeyArray]:
        """Compute XTD targets according to xtd_predictor_mode."""
        if self.xtd_predictor_mode == "signed":
            return self._compute_split_signed_td_errors(
                split_data, split_alpha_vals, split_target_means, split_target_stds, key
            )
        elif self.xtd_predictor_mode == "pos":
            signed_td, key = self._compute_split_signed_td_errors(
                split_data, split_alpha_vals, split_target_means, split_target_stds, key
            )
            # Only positive (underestimation) TD errors, zero out negatives
            return jnp.maximum(signed_td, 0.0), key
        else:  # "abs" — original
            return self._compute_split_abs_td_errors(
                split_data, split_alpha_vals, split_target_means, split_target_stds, key
            )

    def _predict_split_xtd_errors(
        self,
        params: FrozenDict,
        split_data: ReplayBufferSamples,
    ) -> Float[Array, "task batch 1"]:
        return self._predict_xtd_errors(
            params, split_data.observations, split_data.actions
        )

    def _predict_xtd_errors(
        self,
        params: FrozenDict,
        observations: Float[Array, "*batch obs_dim"],
        actions: Float[Array, "*batch action_dim"],
    ) -> Float[Array, "*batch 1"]:
        raw_predictions = self.xtd_predictor.apply_fn(params, observations, actions)
        if self.xtd_predictor_mode == "signed":
            # Signed mode: allow negative outputs, no softplus
            return raw_predictions
        elif self.xtd_predictor_mode == "pos":
            # Positive-only mode: softplus (output >= 0)
            return jax.nn.softplus(raw_predictions) + self.xtd_predictor_epsilon
        else:  # "abs"
            return jax.nn.softplus(raw_predictions) + self.xtd_predictor_epsilon

    def _xtd_expectile_loss(
        self,
        predictions: Float[Array, "task batch 1"],
        targets: Float[Array, "task batch 1"],
    ) -> Float[Array, "task batch 1"]:
        diff = targets - predictions
        weights = jnp.where(
            diff > 0.0,
            self.xtd_predictor_expectile,
            1.0 - self.xtd_predictor_expectile,
        )
        return weights * diff**2

    def update_xtd_predictor(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        split_target_means: Float[Array, "task 1 1"] | None,
        split_target_stds: Float[Array, "task 1 1"] | None,
        key: PRNGKeyArray,
    ) -> tuple[Self, Float[Array, "task batch 1"], Float[Array, "task batch 1"], LogDict, PRNGKeyArray]:
        td_targets, key = self._compute_split_xtd_targets(
            split_data,
            split_alpha_vals,
            split_target_means,
            split_target_stds,
            key,
        )
        td_targets = jax.lax.stop_gradient(td_targets)

        # Also compute signed TD for logging regardless of mode
        signed_td_for_log, _ = self._compute_split_signed_td_errors(
            split_data,
            split_alpha_vals,
            split_target_means,
            split_target_stds,
            key,
        )
        signed_td_for_log = jax.lax.stop_gradient(signed_td_for_log)

        def xtd_loss(
            params: FrozenDict,
        ) -> tuple[Float[Array, ""], Float[Array, "task batch 1"]]:
            predictions = self._predict_split_xtd_errors(params, split_data)
            loss = self._xtd_expectile_loss(predictions, td_targets).mean()
            return loss, predictions

        (loss_value, predictions), grads = jax.value_and_grad(
            xtd_loss,
            has_aux=True,
        )(self.xtd_predictor.params)
        xtd_predictor = self.xtd_predictor.apply_gradients(grads=grads)
        task_pred_mean = predictions.mean(axis=1).reshape(-1)
        task_pred_std = predictions.std(axis=1).reshape(-1)
        task_target_mean = td_targets.mean(axis=1).reshape(-1)
        task_target_std = td_targets.std(axis=1).reshape(-1)
        prediction_error = predictions - td_targets
        abs_prediction_error = jnp.abs(prediction_error)
        relative_abs_error = abs_prediction_error / jnp.maximum(
            jnp.abs(td_targets) + self.xtd_predictor_epsilon, self.xtd_predictor_epsilon
        )
        pred_to_target_ratio = predictions / jnp.maximum(
            td_targets, self.xtd_predictor_epsilon
        )
        task_mae = abs_prediction_error.mean(axis=1).reshape(-1)
        task_relative_mae = relative_abs_error.mean(axis=1).reshape(-1)
        task_bias = prediction_error.mean(axis=1).reshape(-1)
        xtd_predictor_ema_by_task = (
            self.xtd_predictor_ema_tau * self.xtd_predictor_ema_by_task
            + (1.0 - self.xtd_predictor_ema_tau) * task_pred_mean
        )
        xtd_predictor_std_ema_by_task = (
            self.xtd_predictor_ema_tau * self.xtd_predictor_std_ema_by_task
            + (1.0 - self.xtd_predictor_ema_tau) * task_pred_std
        )
        predictions_flat = predictions.squeeze(-1)
        task_pred_p50 = jnp.quantile(predictions_flat, 0.5, axis=1)
        task_pred_p90 = jnp.quantile(predictions_flat, 0.9, axis=1)
        activity_topk = max(
            1,
            int(
                np.ceil(
                    float(predictions_flat.shape[1]) * self.xtd_activity_top_quantile
                )
            ),
        )
        task_topk_values, _ = jax.lax.top_k(predictions_flat, activity_topk)
        task_topk_mean = task_topk_values.mean(axis=1)
        task_mad = jnp.median(
            jnp.abs(predictions_flat - task_pred_p50[:, None]),
            axis=1,
        )
        xtd_dispersion_batch = (
            task_topk_mean - task_pred_p50
        ) / jnp.maximum(task_mad, self.xtd_activity_epsilon)
        previous_peak = self.xtd_peak_by_task
        xtd_peak_revisit_batch = task_topk_mean / jnp.maximum(
            jnp.maximum(previous_peak, task_topk_mean),
            self.xtd_activity_epsilon,
        )
        xtd_peak_by_task = jnp.maximum(previous_peak, task_topk_mean)
        signal_separation = jnp.maximum(task_pred_p90 - task_pred_p50, 0.0) / jnp.maximum(
            task_pred_mean, self.xtd_predictor_epsilon
        )
        xtd_signal_separation_ema_by_task = (
            self.xtd_predictor_ema_tau * self.xtd_signal_separation_ema_by_task
            + (1.0 - self.xtd_predictor_ema_tau) * signal_separation
        )
        normalized_predictions = (predictions - task_pred_mean.reshape(-1, 1, 1)) / jnp.maximum(
            task_pred_std.reshape(-1, 1, 1), self.xtd_predictor_epsilon
        )
        tail_mass = jnp.mean(
            jnp.maximum(normalized_predictions - self.xtd_hard_replay_tail_threshold, 0.0),
            axis=1,
        ).reshape(-1)
        xtd_tail_mass_ema_by_task = (
            self.xtd_predictor_ema_tau * self.xtd_tail_mass_ema_by_task
            + (1.0 - self.xtd_predictor_ema_tau) * tail_mass
        )
        td_error_mean_ema_by_task = (
            self.xtd_predictor_ema_tau * self.td_error_mean_ema_by_task
            + (1.0 - self.xtd_predictor_ema_tau) * task_target_mean
        )
        td_error_std_ema_by_task = (
            self.xtd_predictor_ema_tau * self.td_error_std_ema_by_task
            + (1.0 - self.xtd_predictor_ema_tau) * task_target_std
        )
        ema_target_gap = jnp.abs(xtd_predictor_ema_by_task - task_target_mean)
        xtd_ema_target_gap_by_task = (
            self.xtd_predictor_ema_tau * self.xtd_ema_target_gap_by_task
            + (1.0 - self.xtd_predictor_ema_tau) * ema_target_gap
        )
        signed_td_task_mean = signed_td_for_log.mean(axis=1).reshape(-1)
        signed_td_task_std = signed_td_for_log.std(axis=1).reshape(-1)
        positive_td_mask = (signed_td_for_log > 0.0).astype(jnp.float32)
        positive_td_fraction = positive_td_mask.mean(axis=1).reshape(-1)
        xtd_positive_ratio_ema_by_task = (
            self.xtd_predictor_ema_tau * self.xtd_positive_ratio_ema_by_task
            + (1.0 - self.xtd_predictor_ema_tau) * positive_td_fraction
        )
        xtd_dispersion_ema_by_task = (
            self.xtd_predictor_ema_tau * self.xtd_dispersion_ema_by_task
            + (1.0 - self.xtd_predictor_ema_tau) * xtd_dispersion_batch
        )
        xtd_peak_revisit_ema_by_task = (
            self.xtd_predictor_ema_tau * self.xtd_peak_revisit_ema_by_task
            + (1.0 - self.xtd_predictor_ema_tau) * xtd_peak_revisit_batch
        )
        negative_td_mean = jnp.where(
            signed_td_for_log < 0.0, signed_td_for_log, 0.0
        ).sum(axis=1).reshape(-1) / jnp.maximum(
            (1.0 - positive_td_mask).sum(axis=1).reshape(-1), 1.0
        )
        logs: LogDict = {
            "xtd_predictor/enabled": 1.0,
            "xtd_predictor/active": jnp.asarray(
                self._xtd_predictor_is_active(), dtype=jnp.float32
            ),
            "xtd_predictor/loss": loss_value,
            "loss/xtd_predictor": loss_value,
            "xtd_predictor/pred_mean": predictions.mean(),
            "xtd_predictor/pred_min": predictions.min(),
            "xtd_predictor/pred_max": predictions.max(),
            "xtd_predictor/target_mean": td_targets.mean(),
            "xtd_predictor/target_min": td_targets.min(),
            "xtd_predictor/target_max": td_targets.max(),
            "xtd_predictor/ema_mean": xtd_predictor_ema_by_task.mean(),
            "xtd_predictor/std_ema_mean": xtd_predictor_std_ema_by_task.mean(),
            "xtd_predictor/signal_separation_ema_mean": xtd_signal_separation_ema_by_task.mean(),
            "xtd_predictor/td_error_mean_ema": td_error_mean_ema_by_task.mean(),
            "xtd_predictor/td_error_std_ema": td_error_std_ema_by_task.mean(),
            "xtd_predictor/tail_mass_ema_mean": xtd_tail_mass_ema_by_task.mean(),
            "xtd_predictor/peak_mean": xtd_peak_by_task.mean(),
            "xtd_predictor/mae": abs_prediction_error.mean(),
            "xtd_predictor/relative_mae": relative_abs_error.mean(),
            "xtd_predictor/bias_mean": prediction_error.mean(),
            "xtd_predictor/pred_to_target_ratio_mean": pred_to_target_ratio.mean(),
            "xtd_predictor/ema_target_gap_mean": xtd_ema_target_gap_by_task.mean(),
            "xtd_predictor/warmup_steps": jnp.asarray(
                self.xtd_predictor_warmup_steps, dtype=jnp.float32
            ),
        }
        logs |= {
            f"xtd_predictor/pred_mean_task_{task_idx}": task_pred_mean[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_predictor/target_mean_task_{task_idx}": task_target_mean[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_predictor/ema_task_{task_idx}": xtd_predictor_ema_by_task[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_predictor/std_ema_task_{task_idx}": xtd_predictor_std_ema_by_task[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_predictor/signal_separation_ema_task_{task_idx}": xtd_signal_separation_ema_by_task[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_predictor/td_error_mean_ema_task_{task_idx}": td_error_mean_ema_by_task[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_predictor/td_error_std_ema_task_{task_idx}": td_error_std_ema_by_task[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_predictor/tail_mass_ema_task_{task_idx}": xtd_tail_mass_ema_by_task[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_predictor/peak_task_{task_idx}": xtd_peak_by_task[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd/positive_ratio_task_{task_idx}": xtd_positive_ratio_ema_by_task[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd/dispersion_task_{task_idx}": xtd_dispersion_ema_by_task[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd/peak_revisit_task_{task_idx}": xtd_peak_revisit_ema_by_task[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_predictor/mae_task_{task_idx}": task_mae[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_predictor/relative_mae_task_{task_idx}": task_relative_mae[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_predictor/bias_task_{task_idx}": task_bias[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_predictor/ema_target_gap_task_{task_idx}": xtd_ema_target_gap_by_task[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        # Phase 1 signed TD diagnostics (always logged regardless of mode)
        logs["xtd_predictor/mode"] = jnp.asarray(
            {"abs": 0.0, "signed": 1.0, "pos": 2.0}[self.xtd_predictor_mode]
        )
        logs |= {
            f"xtd_signed/td_mean_task_{task_idx}": signed_td_task_mean[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_signed/td_std_task_{task_idx}": signed_td_task_std[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_signed/positive_td_fraction_task_{task_idx}": positive_td_fraction[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"xtd_signed/negative_td_mean_task_{task_idx}": negative_td_mean[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs["xtd_signed/td_mean_all"] = signed_td_for_log.mean()
        logs["xtd_signed/positive_td_fraction_all"] = positive_td_mask.mean()
        return (
            self.replace(
                xtd_predictor=xtd_predictor,
                xtd_predictor_ema_by_task=xtd_predictor_ema_by_task,
                xtd_predictor_std_ema_by_task=xtd_predictor_std_ema_by_task,
                xtd_signal_separation_ema_by_task=xtd_signal_separation_ema_by_task,
                xtd_tail_mass_ema_by_task=xtd_tail_mass_ema_by_task,
                xtd_ema_target_gap_by_task=xtd_ema_target_gap_by_task,
                xtd_peak_by_task=xtd_peak_by_task,
                xtd_positive_ratio_ema_by_task=xtd_positive_ratio_ema_by_task,
                xtd_dispersion_ema_by_task=xtd_dispersion_ema_by_task,
                xtd_peak_revisit_ema_by_task=xtd_peak_revisit_ema_by_task,
                td_error_mean_ema_by_task=td_error_mean_ema_by_task,
                td_error_std_ema_by_task=td_error_std_ema_by_task,
            ),
            predictions,
            td_targets,
            logs,
            key,
        )

    def _get_rollout_bias_unlearning_stalled_task_mask(
        self,
    ) -> Float[Array, " num_tasks"]:
        mask = np.zeros((self.num_tasks,), dtype=np.float32)
        for task_idx in self.rollout_bias_unlearning_stalled_task_indices:
            if 0 <= task_idx < self.num_tasks:
                mask[task_idx] = 1.0
        return jnp.asarray(mask, dtype=jnp.float32)

    def _compute_rollout_bias_unlearning_target_task_mask(
        self,
        xtd_cv: Float[Array, " num_tasks"],
        q_grad_norm_ema: Float[Array, " num_tasks"] | None = None,
    ) -> tuple[Float[Array, " num_tasks"], Float[Array, ""]]:
        manual_mask = self._get_rollout_bias_unlearning_stalled_task_mask()
        manual_count = manual_mask.sum()
        if self.rollout_bias_unlearning_stalled_task_indices:
            return manual_mask, jnp.asarray(1.0, dtype=jnp.float32)

        target_count = min(
            max(int(self.rollout_bias_unlearning_target_task_count), 1),
            self.num_tasks,
        )
        if (
            self.rollout_bias_unlearning_target_mode == "q_gradient"
            and q_grad_norm_ema is not None
        ):
            # Combine Q-gradient norm with return EMA:
            # Only consider tasks below median return as candidates.
            # Among those, pick the bottom-k by Q-gradient norm.
            return_ema = self.train_return_ema_by_task
            median_return = jnp.median(return_ema)
            low_return_mask = (return_ema <= median_return).astype(jnp.float32)
            # Tasks with high return get a large score so they're never selected
            adjusted_score = q_grad_norm_ema + (1.0 - low_return_mask) * 1e10
            target_indices = jnp.argsort(adjusted_score)[:target_count]
        else:
            target_indices = jnp.argsort(xtd_cv)[:target_count]
        target_mask = jnp.zeros((self.num_tasks,), dtype=jnp.float32)
        target_mask = target_mask.at[target_indices].set(1.0)
        return target_mask, jnp.asarray(0.0, dtype=jnp.float32) + 0.0 * manual_count

    def _actor_param_scope_mask(self, params: FrozenDict) -> PyTree:
        flat_params = traverse_util.flatten_dict(params)
        depth = getattr(self.actor_config.network_config, "depth", None)
        head_layer = f"layer_{depth}" if depth is not None else None
        top_layer = f"layer_{max(int(depth) - 1, 0)}" if depth is not None else None

        def include_path(path: tuple[str, ...]) -> bool:
            path_names = tuple(str(part) for part in path)
            if self.rollout_bias_unlearning_scope == "full":
                return True
            if "log_std" in path_names:
                return True
            if self.rollout_bias_unlearning_scope == "head":
                return head_layer is not None and head_layer in path_names
            if self.rollout_bias_unlearning_scope == "top_layers":
                return (
                    head_layer is not None
                    and (head_layer in path_names or top_layer in path_names)
                )
            raise ValueError(
                f"Invalid rollout bias unlearning scope: {self.rollout_bias_unlearning_scope}"
            )

        flat_mask = {
            path: (
                jnp.ones_like(value, dtype=value.dtype)
                if include_path(path)
                else jnp.zeros_like(value, dtype=value.dtype)
            )
            for path, value in flat_params.items()
        }
        return traverse_util.unflatten_dict(flat_mask)

    def _compute_rollout_bias_unlearning_update(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        split_actor_task_weights: Float[Array, "task batch 1"] | None,
        split_target_means: Float[Array, "task 1 1"] | None,
        split_target_stds: Float[Array, "task 1 1"] | None,
        key: PRNGKeyArray,
    ) -> tuple[Self, LogDict, PRNGKeyArray]:
        key, actor_grad_key = jax.random.split(key)
        actor_sample_keys = jax.random.split(actor_grad_key, self.num_tasks)
        task_weights = (
            split_actor_task_weights
            if split_actor_task_weights is not None
            else jnp.ones_like(split_data.rewards)
        )
        target_means = (
            split_target_means
            if split_target_means is not None
            else jnp.zeros_like(split_data.rewards)
        )
        target_stds = (
            split_target_stds
            if split_target_stds is not None
            else jnp.ones_like(split_data.rewards)
        )

        def actor_loss(
            params: FrozenDict,
            _data: ReplayBufferSamples,
            _alpha_val: Float[Array, "batch 1"],
            _task_weights: Float[Array, "batch 1"],
            _target_means: Float[Array, "batch 1"],
            _target_stds: Float[Array, "batch 1"],
            sample_key: PRNGKeyArray,
        ) -> Float[Array, ""]:
            action_samples, log_probs = self.actor.apply_fn(
                params, _data.observations
            ).sample_and_log_prob(seed=sample_key)
            log_probs = log_probs.reshape(-1, 1)
            q_values = self.critic.apply_fn(
                self.critic.params, _data.observations, action_samples
            )
            q_values = self._maybe_unnormalize_q_values(
                q_values, _target_means, _target_stds
            )
            min_qf_values = jnp.min(q_values, axis=0)
            return (_task_weights * (_alpha_val * log_probs - min_qf_values)).mean()

        actor_grads = jax.vmap(
            jax.grad(actor_loss),
            in_axes=(None, 0, 0, 0, 0, 0, 0),
            out_axes=0,
        )(
            self.actor.params,
            split_data,
            split_alpha_vals,
            task_weights,
            target_means,
            target_stds,
            actor_sample_keys,
        )

        scope_mask = self._actor_param_scope_mask(self.actor.params)
        scoped_actor_grads = jax.tree.map(
            lambda grad, mask: grad * jnp.expand_dims(mask, axis=0),
            actor_grads,
            scope_mask,
        )
        actor_task_grad_norms = jax.vmap(
            lambda grad: jnp.linalg.norm(flatten_util.ravel_pytree(grad)[0])
        )(scoped_actor_grads)

        # Compute per-task Q-gradient norm w.r.t. actions: ||∇_a min_Q(s, π(s))||
        def _q_grad_norm_for_task(
            obs: Float[Array, "batch obs_dim"],
            tmean: Float[Array, "1 1"],
            tstd: Float[Array, "1 1"],
        ) -> Float[Array, ""]:
            act = self.actor.apply_fn(self.actor.params, obs).mode()

            def min_q_sum(a: Float[Array, "batch act_dim"]) -> Float[Array, ""]:
                q = self.critic.apply_fn(self.critic.params, obs, a)
                q = self._maybe_unnormalize_q_values(q, tmean, tstd)
                return jnp.min(q, axis=0).sum()

            q_grad_a = jax.grad(min_q_sum)(act)
            return jnp.linalg.norm(q_grad_a, axis=-1).mean()

        per_task_q_grad_norms = jax.vmap(_q_grad_norm_for_task)(
            split_data.observations, target_means, target_stds
        )
        new_q_grad_ema = jnp.where(
            self.actor_q_gradient_norm_ema_by_task.sum() < 1e-12,
            per_task_q_grad_norms,
            self.xtd_predictor_ema_tau * self.actor_q_gradient_norm_ema_by_task
            + (1.0 - self.xtd_predictor_ema_tau) * per_task_q_grad_norms,
        )

        xtd_mean = jnp.maximum(
            jnp.abs(self.xtd_predictor_ema_by_task),
            self.rollout_bias_unlearning_epsilon,
        )
        xtd_cv = self.xtd_predictor_std_ema_by_task / xtd_mean
        xtd_tail_mass = jnp.maximum(self.xtd_tail_mass_ema_by_task, 0.0)
        target_mask, manual_target_selection = (
            self._compute_rollout_bias_unlearning_target_task_mask(
                xtd_cv, q_grad_norm_ema=new_q_grad_ema
            )
        )
        cv_threshold = jnp.quantile(xtd_cv, self.rollout_bias_unlearning_cv_quantile)
        tail_threshold = jnp.quantile(
            xtd_tail_mass, self.rollout_bias_unlearning_tail_quantile
        )
        converged_mask = (
            (xtd_cv <= cv_threshold)
            & (xtd_tail_mass <= tail_threshold)
            & (target_mask <= 0.5)
        ).astype(jnp.float32)
        source_count = converged_mask.sum()
        ready = (
            jnp.asarray(self._xtd_predictor_is_active(), dtype=jnp.float32)
            * jnp.asarray(
                self.actor.step >= self.rollout_bias_unlearning_warmup_steps,
                dtype=jnp.float32,
            )
        )
        active = ready * jnp.asarray(
            source_count >= self.rollout_bias_unlearning_min_source_tasks,
            dtype=jnp.float32,
        )
        source_mask = converged_mask * active
        active_target_mask = target_mask * active

        def source_sum(leaf: Float[Array, "task ..."]) -> Float[Array, "..."]:
            mask_shape = (self.num_tasks,) + (1,) * (leaf.ndim - 1)
            return jnp.sum(leaf * source_mask.reshape(mask_shape), axis=0)

        direction = jax.tree.map(source_sum, scoped_actor_grads)
        direction_flat = flatten_util.ravel_pytree(direction)[0]
        direction_norm = jnp.linalg.norm(direction_flat)
        safe_direction_norm = jnp.maximum(
            direction_norm, self.rollout_bias_unlearning_epsilon
        )
        actor_delta_tree = jax.tree.map(
            lambda grad: jnp.where(
                active > 0.5,
                self.rollout_bias_unlearning_eta * grad / safe_direction_norm,
                jnp.zeros_like(grad),
            ),
            direction,
        )
        actor_delta = actor_delta_tree

        task_grad_flat = jax.vmap(lambda grad: flatten_util.ravel_pytree(grad)[0])(
            scoped_actor_grads
        )
        task_grad_norms = jnp.linalg.norm(task_grad_flat, axis=1)
        cosines = jnp.where(
            direction_norm > self.rollout_bias_unlearning_epsilon,
            (task_grad_flat @ direction_flat)
            / jnp.maximum(
                task_grad_norms * direction_norm,
                self.rollout_bias_unlearning_epsilon,
            ),
            jnp.zeros((self.num_tasks,), dtype=jnp.float32),
        )

        rollout_params = jax.tree.map(
            lambda param, delta: param + delta, self.actor.params, actor_delta
        )
        flat_observations = split_data.observations.reshape(
            (-1, split_data.observations.shape[-1])
        )
        clean_actions = self.actor.apply_fn(self.actor.params, flat_observations).mode()
        perturbed_actions = self.actor.apply_fn(rollout_params, flat_observations).mode()
        action_delta_norms = jnp.linalg.norm(
            perturbed_actions - clean_actions, axis=-1
        ).reshape(self.num_tasks, -1)
        clean_action_norms = jnp.linalg.norm(clean_actions, axis=-1).reshape(
            self.num_tasks, -1
        )
        perturbed_action_norms = jnp.linalg.norm(perturbed_actions, axis=-1).reshape(
            self.num_tasks, -1
        )
        target_sample_mask = target_mask.reshape(-1, 1)
        target_denominator = jnp.maximum(
            target_sample_mask.sum() * action_delta_norms.shape[1], 1.0
        )
        target_action_delta_mean = (
            action_delta_norms * target_sample_mask
        ).sum() / target_denominator
        target_clean_action_norm_mean = (
            clean_action_norms * target_sample_mask
        ).sum() / target_denominator
        target_perturbed_action_norm_mean = (
            perturbed_action_norms * target_sample_mask
        ).sum() / target_denominator

        next_self = self.replace(
            rollout_unlearning_actor_delta=actor_delta,
            rollout_unlearning_stalled_task_mask=active_target_mask,
            rollout_unlearning_source_task_mask=source_mask,
            rollout_unlearning_active=active,
            actor_q_gradient_norm_ema_by_task=new_q_grad_ema,
        )
        delta_norm = jnp.linalg.norm(flatten_util.ravel_pytree(actor_delta_tree)[0])
        logs: LogDict = {
            "rollout_unlearn/enabled": jnp.asarray(1.0, dtype=jnp.float32),
            "rollout_unlearn/active": active,
            "rollout_unlearn/ready": ready,
            "rollout_unlearn/target_mode": jnp.asarray(
                {"xtd_cv": 0.0, "q_gradient": 1.0}[
                    self.rollout_bias_unlearning_target_mode
                ],
                dtype=jnp.float32,
            ),
            "rollout_unlearn/mode": jnp.asarray(
                {"ascent": 0.0, "noise_control": 1.0}[
                    self.rollout_bias_unlearning_mode
                ],
                dtype=jnp.float32,
            ),
            "rollout_unlearn/eta": jnp.asarray(
                self.rollout_bias_unlearning_eta, dtype=jnp.float32
            ),
            "rollout_unlearn/warmup_steps": jnp.asarray(
                self.rollout_bias_unlearning_warmup_steps, dtype=jnp.float32
            ),
            "rollout_unlearn/source_count": source_count,
            "rollout_unlearn/target_count": target_mask.sum(),
            "rollout_unlearn/manual_target_selection": manual_target_selection,
            "rollout_unlearn/direction_norm": direction_norm,
            "rollout_unlearn/delta_norm": delta_norm,
            "rollout_unlearn/cv_threshold": cv_threshold,
            "rollout_unlearn/tail_threshold": tail_threshold,
            "rollout_unlearn/action_delta_norm_mean_target": target_action_delta_mean,
            "rollout_unlearn/action_norm_mean_target_clean": target_clean_action_norm_mean,
            "rollout_unlearn/action_norm_mean_target_perturbed": target_perturbed_action_norm_mean,
            "rollout_unlearn/action_noise_scale": jnp.asarray(
                self.rollout_bias_unlearning_noise_scale, dtype=jnp.float32
            ),
        }
        logs |= {
            f"rollout_unlearn/stalled_mask_task_{task_idx}": target_mask[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"rollout_unlearn/target_mask_task_{task_idx}": target_mask[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"rollout_unlearn/active_target_mask_task_{task_idx}": active_target_mask[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"rollout_unlearn/source_mask_task_{task_idx}": source_mask[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"rollout_unlearn/converged_mask_task_{task_idx}": converged_mask[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"rollout_unlearn/xtd_cv_task_{task_idx}": xtd_cv[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"rollout_unlearn/xtd_tail_mass_task_{task_idx}": xtd_tail_mass[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"rollout_unlearn/actor_grad_norm_task_{task_idx}": actor_task_grad_norms[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"rollout_unlearn/cos_dom_task_{task_idx}": cosines[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"rollout_unlearn/q_grad_norm_task_{task_idx}": per_task_q_grad_norms[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"rollout_unlearn/q_grad_norm_ema_task_{task_idx}": new_q_grad_ema[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        return next_self, logs, key

    def _compute_split_q_gap_uncertainty(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        split_target_means: Float[Array, "task 1 1"] | None,
        split_target_stds: Float[Array, "task 1 1"] | None,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "task batch 1"], LogDict, PRNGKeyArray]:
        mode = self.within_task_q_gap_weight_uncertainty_mode
        if mode == "none":
            return jnp.ones_like(split_data.rewards), {}, key

        td_errors, key = self._compute_split_abs_td_errors(
            split_data,
            split_alpha_vals,
            split_target_means,
            split_target_stds,
            key,
        )
        logs: LogDict = {
            "qgap_weight/uncertainty_mode_td_error": jnp.asarray(
                float(mode == "td_error"), dtype=jnp.float32
            ),
            "qgap_weight/uncertainty_mode_expectile_td_error": jnp.asarray(
                float(mode == "expectile_td_error"), dtype=jnp.float32
            ),
        }
        if mode == "td_error":
            uncertainty = td_errors
        elif mode == "expectile_td_error":
            task_expectile = jax.lax.stop_gradient(
                self._compute_task_expectile(
                    td_errors, self.within_task_q_gap_weight_expectile
                )
            )
            excess_td = jax.nn.relu(td_errors - task_expectile)
            uncertainty = task_expectile + (
                self.within_task_q_gap_weight_expectile_excess_scale * excess_td
            )
            logs |= {
                "qgap_weight/uncertainty_expectile": jnp.asarray(
                    self.within_task_q_gap_weight_expectile, dtype=jnp.float32
                ),
                "qgap_weight/uncertainty_expectile_excess_scale": jnp.asarray(
                    self.within_task_q_gap_weight_expectile_excess_scale,
                    dtype=jnp.float32,
                ),
                "qgap_weight/uncertainty_expectile_mean": task_expectile.mean(),
                "qgap_weight/uncertainty_excess_mean": excess_td.mean(),
            }
            logs |= {
                f"qgap_weight/uncertainty_expectile_task_{task_idx}": task_expectile[
                    task_idx, 0, 0
                ]
                for task_idx in range(self.num_tasks)
            }
            logs |= {
                f"qgap_weight/uncertainty_excess_mean_task_{task_idx}": excess_td[
                    task_idx
                ].mean()
                for task_idx in range(self.num_tasks)
            }
        else:
            raise ValueError(
                "Invalid within_task_q_gap_weight_uncertainty_mode: "
                f"{self.within_task_q_gap_weight_uncertainty_mode}"
            )

        uncertainty = jax.lax.stop_gradient(
            jnp.maximum(uncertainty, self.within_task_td_weight_epsilon)
        )
        logs |= {
            "qgap_weight/uncertainty_mean": uncertainty.mean(),
            "qgap_weight/uncertainty_min": uncertainty.min(),
            "qgap_weight/uncertainty_max": uncertainty.max(),
        }
        logs |= {
            f"qgap_weight/uncertainty_mean_task_{task_idx}": uncertainty[task_idx].mean()
            for task_idx in range(self.num_tasks)
        }
        return uncertainty, logs, key

    def _compute_split_hard_q_gap_importance_weights(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        split_target_means: Float[Array, "task 1 1"] | None,
        split_target_stds: Float[Array, "task 1 1"] | None,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "task batch 1"], LogDict, PRNGKeyArray]:
        _, hard_q_gap, _, key = self._compute_split_q_gap_components(
            split_data,
            split_alpha_vals,
            key,
        )
        positive_hard_q_gap = jax.nn.relu(hard_q_gap)

        uncertainty, uncertainty_logs, key = self._compute_split_q_gap_uncertainty(
            split_data,
            split_alpha_vals,
            split_target_means,
            split_target_stds,
            key,
        )

        score = positive_hard_q_gap / jnp.maximum(
            uncertainty, self.within_task_td_weight_epsilon
        )
        score_mean = score.mean(axis=1, keepdims=True)
        score_std = score.std(axis=1, keepdims=True)
        normalized_gap = (score - score_mean) / jnp.maximum(
            score_std, self.within_task_td_weight_epsilon
        )
        raw_weights = 1.0 + self.within_task_td_weight_beta * jax.nn.relu(normalized_gap)

        if self.within_task_q_gap_weight_top_percentile < 1.0:
            quantile = jnp.asarray(
                1.0 - self.within_task_q_gap_weight_top_percentile,
                dtype=score.dtype,
            )
            score_threshold = jnp.quantile(score, quantile, axis=1, keepdims=True)
            top_mask = jnp.logical_and(score >= score_threshold, score > 0.0)
            raw_weights = jnp.where(top_mask, raw_weights, jnp.ones_like(raw_weights))
        else:
            top_mask = score > 0.0

        raw_weights = jnp.clip(raw_weights, a_min=1.0, a_max=self.within_task_td_weight_max)

        weighting_active = jnp.asarray(
            self._within_task_q_gap_weighting_is_active(), dtype=raw_weights.dtype
        )
        raw_weights = jnp.where(
            weighting_active > 0.5,
            raw_weights,
            jnp.ones_like(raw_weights),
        )
        if self._uses_stalled_task_micro_signal_protection():
            protected_task_mask = self.stalled_task_protected_mask.reshape(
                self.num_tasks, 1, 1
            )
            raw_weights = jnp.where(
                protected_task_mask > 0.5,
                raw_weights,
                jnp.ones_like(raw_weights),
            )
        normalized_weights = raw_weights / jnp.maximum(
            raw_weights.mean(axis=1, keepdims=True),
            self.within_task_td_weight_epsilon,
        )
        normalized_weights = jax.lax.stop_gradient(normalized_weights)

        logs: LogDict = {
            "qgap_weight/enabled": 1.0,
            "qgap_weight/active": weighting_active,
            "qgap_weight/hard_q_gap_mean": positive_hard_q_gap.mean(),
            "qgap_weight/hard_q_gap_min": positive_hard_q_gap.min(),
            "qgap_weight/hard_q_gap_max": positive_hard_q_gap.max(),
            "qgap_weight/score_mean": score.mean(),
            "qgap_weight/score_min": score.min(),
            "qgap_weight/score_max": score.max(),
            "qgap_weight/top_fraction_mean": top_mask.astype(jnp.float32).mean(),
            "qgap_weight/weight_min": normalized_weights.min(),
            "qgap_weight/weight_max": normalized_weights.max(),
            "qgap_weight/weight_mean": normalized_weights.mean(),
            "qgap_weight/warmup_steps": jnp.asarray(
                self.within_task_q_gap_weight_warmup_steps, dtype=jnp.float32
            ),
            "qgap_weight/top_percentile": jnp.asarray(
                self.within_task_q_gap_weight_top_percentile, dtype=jnp.float32
            ),
        }
        logs |= uncertainty_logs
        if self._uses_stalled_task_micro_signal_protection():
            logs["qgap_weight/protected_task_count"] = self.stalled_task_protected_mask.sum()
            logs |= {
                f"qgap_weight/protected_task_{task_idx}": self.stalled_task_protected_mask[
                    task_idx
                ]
                for task_idx in range(self.num_tasks)
            }
        logs |= {
            f"qgap_weight/hard_q_gap_mean_task_{task_idx}": positive_hard_q_gap[
                task_idx
            ].mean()
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"qgap_weight/hard_q_gap_std_task_{task_idx}": positive_hard_q_gap[
                task_idx
            ].std()
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"qgap_weight/score_mean_task_{task_idx}": score[task_idx].mean()
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"qgap_weight/score_std_task_{task_idx}": score[task_idx].std()
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"qgap_weight/top_fraction_task_{task_idx}": top_mask[task_idx]
            .astype(jnp.float32)
            .mean()
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"qgap_weight/weight_max_task_{task_idx}": normalized_weights[
                task_idx
            ].max()
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"qgap_weight/boost_mean_task_{task_idx}": jnp.maximum(
                normalized_weights[task_idx] - 1.0, 0.0
            ).mean()
            for task_idx in range(self.num_tasks)
        }
        return normalized_weights, logs, key

    def _compute_split_adaptive_useful_signal_stats(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        split_target_means: Float[Array, "task 1 1"] | None,
        split_target_stds: Float[Array, "task 1 1"] | None,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, " task"], Float[Array, " task"], PRNGKeyArray]:
        _, hard_q_gap, _, key = self._compute_split_q_gap_components(
            split_data,
            split_alpha_vals,
            key,
        )
        positive_hard_q_gap = jax.nn.relu(hard_q_gap)

        uncertainty, _, key = self._compute_split_q_gap_uncertainty(
            split_data,
            split_alpha_vals,
            split_target_means,
            split_target_stds,
            key,
        )

        score = positive_hard_q_gap / jnp.maximum(
            uncertainty, self.within_task_td_weight_epsilon
        )
        if self.within_task_q_gap_weight_top_percentile < 1.0:
            quantile = jnp.asarray(
                1.0 - self.within_task_q_gap_weight_top_percentile,
                dtype=score.dtype,
            )
            score_threshold = jnp.quantile(score, quantile, axis=1, keepdims=True)
            useful_mask = jnp.logical_and(score >= score_threshold, score > 0.0)
        else:
            useful_mask = score > 0.0

        useful_fraction = useful_mask.astype(jnp.float32).mean(axis=1).reshape(-1)
        useful_score_sum = jnp.where(useful_mask, score, 0.0).sum(axis=1).reshape(-1)
        useful_count = jnp.maximum(
            useful_mask.astype(jnp.float32).sum(axis=1).reshape(-1),
            1.0,
        )
        useful_score_mean = useful_score_sum / useful_count
        return useful_fraction, useful_score_mean, key

    def _update_adaptive_useful_fraction_ema(
        self,
        useful_fraction: Float[Array, " task"],
        useful_score_mean: Float[Array, " task"],
    ) -> tuple[Self, LogDict]:
        useful_fraction = useful_fraction.reshape(-1)
        useful_score_mean = useful_score_mean.reshape(-1)
        next_useful_fraction_ema = (
            self.adaptive_task_useful_ema_tau * self.adaptive_useful_fraction_ema_by_task
            + (1.0 - self.adaptive_task_useful_ema_tau) * useful_fraction
        )
        logs: LogDict = {
            "adaptive_sampling/useful_fraction_mean": useful_fraction.mean(),
            "adaptive_sampling/useful_fraction_ema_mean": next_useful_fraction_ema.mean(),
            "adaptive_sampling/useful_score_mean": useful_score_mean.mean(),
        }
        logs |= {
            f"adaptive_sampling/useful_fraction_batch_task_{task_idx}": useful_fraction[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"adaptive_sampling/useful_fraction_ema_task_{task_idx}": next_useful_fraction_ema[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"adaptive_sampling/useful_score_mean_task_{task_idx}": useful_score_mean[
                task_idx
            ]
            for task_idx in range(self.num_tasks)
        }
        return (
            self.replace(
                adaptive_useful_fraction_ema_by_task=next_useful_fraction_ema
            ),
            logs,
        )

    def _update_critic_target_stats(
        self,
        batch_targets: Float[Array, "task batch 1"],
    ) -> tuple[Self, LogDict]:
        batch_target_means = batch_targets.mean(axis=(1, 2))
        batch_target_sq_means = jnp.mean(batch_targets**2, axis=(1, 2))

        critic_target_mean_ema = (
            self.critic_target_ema_tau * self.critic_target_mean_ema
            + (1.0 - self.critic_target_ema_tau) * batch_target_means
        )
        critic_target_sq_mean_ema = (
            self.critic_target_ema_tau * self.critic_target_sq_mean_ema
            + (1.0 - self.critic_target_ema_tau) * batch_target_sq_means
        )

        updated = self.replace(
            critic_target_mean_ema=critic_target_mean_ema,
            critic_target_sq_mean_ema=critic_target_sq_mean_ema,
        )
        target_means, target_stds = updated._current_critic_target_stats()
        logs: LogDict = {
            "metrics/critic_target_mean_mean": target_means.mean(),
            "metrics/critic_target_std_mean": target_stds.mean(),
            "metrics/critic_target_std_min": target_stds.min(),
            "metrics/critic_target_std_max": target_stds.max(),
        }
        logs |= {
            f"metrics/critic_target_std_task_{task_idx}": target_stds[task_idx]
            for task_idx in range(self.num_tasks)
        }
        return updated, logs

    def _update_critic_grad_norm_ema(
        self,
        batch_grad_norms: Float[Array, " task"],
    ) -> tuple[Self, Float[Array, " task"], LogDict]:
        batch_grad_norms = jnp.maximum(batch_grad_norms, self.critic_grad_epsilon)
        critic_grad_norm_ema = (
            self.critic_grad_ema_tau * self.critic_grad_norm_ema
            + (1.0 - self.critic_grad_ema_tau) * batch_grad_norms
        )
        logs: LogDict = {
            "metrics/critic_grad_ema_mean": critic_grad_norm_ema.mean(),
            "metrics/critic_grad_ema_min": critic_grad_norm_ema.min(),
            "metrics/critic_grad_ema_max": critic_grad_norm_ema.max(),
        }
        logs |= {
            f"metrics/critic_grad_ema_task_{task_idx}": critic_grad_norm_ema[task_idx]
            for task_idx in range(self.num_tasks)
        }
        return (
            self.replace(critic_grad_norm_ema=critic_grad_norm_ema),
            critic_grad_norm_ema,
            logs,
        )

    def _is_critic_output_head_leaf(
        self,
        path: tuple[str, ...],
        leaf: jax.Array,
    ) -> bool:
        if path[-1] not in ("kernel", "bias"):
            return False
        if leaf.shape[-1] != 1:
            return False
        return any(
            part == "output_head" or part.startswith("layer_") for part in path[:-1]
        )

    def _aggregate_task_gradients(
        self,
        task_grads: PyTree[Float[Array, "task ..."]],
        task_grad_norms: Float[Array, " task"],
        grad_norm_ema: Float[Array, " task"],
    ) -> tuple[PyTree[Float[Array, "..."]], LogDict]:
        coeffs = None
        logs: LogDict = {}
        xtd_boost, xtd_task_balance_logs = self._compute_xtd_task_balance_boost()
        rescue_uplift = jnp.ones_like(grad_norm_ema)
        rescue_logs: LogDict = {}
        if self._uses_xtd_hard_replay_quadrant_rescue():
            (
                _task_score_scale,
                _transition_mix_scale,
                _tail_emphasis,
                rescue_uplift,
                _quadrant_index,
                rescue_logs,
            ) = self._compute_xtd_quadrant_rescue_controller()

        if self.critic_scale_method == "ema_unitgrad":
            coeffs = (
                1.0 / jnp.maximum(grad_norm_ema, self.critic_grad_epsilon)
            ) * xtd_boost * rescue_uplift
            aggregated_grads = jax.tree.map(
                lambda leaf: (
                    leaf
                    * coeffs.reshape(
                        (coeffs.shape[0],) + (1,) * (leaf.ndim - 1)
                    )
                ).mean(axis=0),
                task_grads,
            )
            logs = {
                "metrics/critic_unitgrad_coeff_mean": coeffs.mean(),
                "metrics/critic_unitgrad_coeff_max": coeffs.max(),
            }
        elif self.critic_scale_method == "shared_ema_unitgrad":
            coeffs = (
                1.0 / jnp.maximum(grad_norm_ema, self.critic_grad_epsilon)
            ) * xtd_boost * rescue_uplift
            flat_grads = traverse_util.flatten_dict(task_grads)
            aggregated_flat: dict[tuple[str, ...], jax.Array] = {}
            for path, leaf in flat_grads.items():
                if self._is_critic_output_head_leaf(path, leaf):
                    aggregated_flat[path] = leaf.mean(axis=0)
                else:
                    aggregated_flat[path] = (
                        leaf
                        * coeffs.reshape(
                            (coeffs.shape[0],) + (1,) * (leaf.ndim - 1)
                        )
                    ).mean(axis=0)
            aggregated_grads = traverse_util.unflatten_dict(aggregated_flat)
            logs = {
                "metrics/critic_shared_unitgrad_coeff_mean": coeffs.mean(),
                "metrics/critic_shared_unitgrad_coeff_max": coeffs.max(),
            }
        elif self.critic_scale_method == "per_task_clip":
            clip_threshold = self.critic_grad_clip_multiplier * grad_norm_ema.mean()
            coeffs = jnp.minimum(
                1.0, clip_threshold / jnp.maximum(task_grad_norms, self.critic_grad_epsilon)
            )
            aggregated_grads = jax.tree.map(
                lambda leaf: (
                    leaf
                    * coeffs.reshape(
                        (coeffs.shape[0],) + (1,) * (leaf.ndim - 1)
                    )
                ).mean(axis=0),
                task_grads,
            )
            logs = {
                "metrics/critic_clip_threshold": clip_threshold,
                "metrics/critic_clip_coeff_mean": coeffs.mean(),
                "metrics/critic_clip_coeff_min": coeffs.min(),
            }
        else:
            raise ValueError(f"Invalid gradient balancing method: {self.critic_scale_method}")

        if coeffs is not None:
            logs |= {
                f"metrics/critic_grad_adjust_coeff_{task_idx}": coeffs[task_idx]
                for task_idx in range(self.num_tasks)
            }
        if self._uses_xtd_hard_replay_quadrant_rescue():
            logs |= {
                "metrics/critic_quadrant_rescue_uplift_mean": rescue_uplift.mean(),
                "metrics/critic_quadrant_rescue_uplift_max": rescue_uplift.max(),
            }
            logs |= {
                f"metrics/critic_quadrant_rescue_uplift_{task_idx}": rescue_uplift[
                    task_idx
                ]
                for task_idx in range(self.num_tasks)
            }
            logs |= rescue_logs
        return aggregated_grads, logs | xtd_task_balance_logs

    def _update_critic_scale_ema(
        self,
        batch_scales: Float[Array, " task"],
    ) -> tuple[Self, Float[Array, " task"], LogDict]:
        if self.critic_scale_method == "none":
            ones = jnp.ones_like(self.critic_scale_ema)
            return self, ones, {}

        batch_scales = jnp.clip(
            batch_scales,
            self.critic_scale_min,
            self.critic_scale_max,
        )
        critic_scale_ema = (
            self.critic_scale_ema_tau * self.critic_scale_ema
            + (1.0 - self.critic_scale_ema_tau) * batch_scales
        )
        normalize_active = self.critic.step >= self.critic_scale_warmup_steps
        scale_share = critic_scale_ema / jnp.maximum(
            critic_scale_ema.sum(), self.critic_scale_epsilon
        )
        scale_share_gini = self._gini_coefficient(scale_share)
        scale_mean = jnp.maximum(critic_scale_ema.mean(), self.critic_scale_epsilon)
        normalized_scales = critic_scale_ema / scale_mean
        scale_strength_gamma = jnp.asarray(1.0, dtype=critic_scale_ema.dtype)
        if self._uses_critic_scale_gini_strength():
            scale_strength_gamma = jnp.clip(
                self.critic_scale_gini_strength_bias
                + self.critic_scale_gini_strength_slope * scale_share_gini,
                a_min=self.critic_scale_gini_strength_min,
                a_max=self.critic_scale_gini_strength_max,
            )
            adapted_scales = scale_mean * jnp.power(normalized_scales, scale_strength_gamma)
        else:
            adapted_scales = critic_scale_ema
        effective_scales = jnp.where(
            normalize_active,
            adapted_scales,
            jnp.ones_like(critic_scale_ema),
        )

        logs: LogDict = {
            "metrics/critic_scale_batch_mean": batch_scales.mean(),
            "metrics/critic_scale_ema_mean": critic_scale_ema.mean(),
            "metrics/critic_scale_ema_min": critic_scale_ema.min(),
            "metrics/critic_scale_ema_max": critic_scale_ema.max(),
            "metrics/critic_scale_active": jnp.asarray(
                normalize_active, dtype=jnp.float32
            ),
            "metrics/critic_scale_share_gini": scale_share_gini,
            "metrics/critic_scale_share_max": scale_share.max(),
            "metrics/critic_scale_share_min": scale_share.min(),
            "metrics/critic_scale_strength_enabled": jnp.asarray(
                self._uses_critic_scale_gini_strength(), dtype=jnp.float32
            ),
            "metrics/critic_scale_strength_gamma": scale_strength_gamma,
            "metrics/critic_scale_effective_mean": effective_scales.mean(),
            "metrics/critic_scale_effective_min": effective_scales.min(),
            "metrics/critic_scale_effective_max": effective_scales.max(),
        }
        logs |= {
            f"metrics/critic_scale_task_{task_idx}": effective_scales[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"metrics/critic_scale_batch_task_{task_idx}": batch_scales[task_idx]
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"metrics/critic_scale_share_task_{task_idx}": scale_share[task_idx]
            for task_idx in range(self.num_tasks)
        }
        if self.critic_scale_method == "td_std":
            logs |= {
                f"metrics/td_std_batch_task_{task_idx}": batch_scales[task_idx]
                for task_idx in range(self.num_tasks)
            }
            logs |= {
                f"metrics/td_std_task_{task_idx}": effective_scales[task_idx]
                for task_idx in range(self.num_tasks)
            }
        elif self.critic_scale_method == "xtd_std":
            logs |= {
                f"metrics/xtd_std_batch_task_{task_idx}": batch_scales[task_idx]
                for task_idx in range(self.num_tasks)
            }
            logs |= {
                f"metrics/xtd_std_task_{task_idx}": effective_scales[task_idx]
                for task_idx in range(self.num_tasks)
            }
        elif self.critic_scale_method == "xtd_cv":
            logs |= {
                f"metrics/xtd_cv_batch_task_{task_idx}": batch_scales[task_idx]
                for task_idx in range(self.num_tasks)
            }
            logs |= {
                f"metrics/xtd_cv_task_{task_idx}": effective_scales[task_idx]
                for task_idx in range(self.num_tasks)
            }
        elif self.critic_scale_method == "hard_q_gap_std":
            logs |= {
                f"metrics/hard_q_gap_std_batch_task_{task_idx}": batch_scales[task_idx]
                for task_idx in range(self.num_tasks)
            }
            logs |= {
                f"metrics/hard_q_gap_std_task_{task_idx}": effective_scales[task_idx]
                for task_idx in range(self.num_tasks)
            }

        return self.replace(critic_scale_ema=critic_scale_ema), effective_scales, logs

    def _empty_task_metric_logs(self) -> LogDict:
        nan = jnp.asarray(jnp.nan, dtype=jnp.float32)
        logs: LogDict = {
            "metrics/actor_task_grad_norm_mean": nan,
            "metrics/actor_task_grad_norm_max": nan,
            "metrics/critic_task_grad_norm_mean": nan,
            "metrics/critic_task_grad_norm_max": nan,
            "metrics/actor_task_grad_share_max": nan,
            "metrics/actor_task_grad_share_cv": nan,
            "metrics/actor_task_grad_share_gini": nan,
            "metrics/critic_task_grad_share_max": nan,
            "metrics/critic_task_grad_share_cv": nan,
            "metrics/critic_task_grad_share_gini": nan,
        }
        logs |= {
            f"metrics/actor_task_grad_norm_{task_idx}": nan
            for task_idx in range(self.num_tasks)
        }
        logs |= {
            f"metrics/critic_task_grad_norm_{task_idx}": nan
            for task_idx in range(self.num_tasks)
        }
        return logs

    def _compute_task_metric_logs(
        self,
        split_data: ReplayBufferSamples,
        split_alpha_vals: Float[Array, "task batch 1"],
        split_task_weights: Float[Array, "task batch 1"] | None,
        split_critic_scales: Float[Array, "task 1 1"] | None,
        split_target_means: Float[Array, "task 1 1"] | None,
        split_target_stds: Float[Array, "task 1 1"] | None,
        key: PRNGKeyArray,
        log_task_metrics: bool,
    ) -> tuple[LogDict, PRNGKeyArray]:
        empty_logs = self._empty_task_metric_logs()

        def compute_metrics(
            rng: PRNGKeyArray,
        ) -> tuple[LogDict, PRNGKeyArray]:
            rng, critic_rng, actor_rng = jax.random.split(rng, 3)
            critic_sample_keys = jax.random.split(critic_rng, self.num_tasks)
            actor_sample_keys = jax.random.split(actor_rng, self.num_tasks)

            task_weights = split_task_weights
            if task_weights is None:
                task_weights = jnp.ones_like(split_data.rewards)

            critic_scales = split_critic_scales
            if critic_scales is None:
                critic_scales = jnp.ones(
                    (self.num_tasks, 1, 1), dtype=split_data.rewards.dtype
                )

            next_actions, next_action_log_probs = jax.vmap(
                lambda observations, sample_key: self.actor.apply_fn(
                    self.actor.params, observations
                ).sample_and_log_prob(seed=sample_key)
            )(split_data.next_observations, critic_sample_keys)

            q_values = jax.vmap(self.critic.apply_fn, in_axes=(None, 0, 0))(
                self.critic.target_params, split_data.next_observations, next_actions
            )
            q_values = self._maybe_unnormalize_q_values(
                q_values, split_target_means, split_target_stds
            )

            def critic_loss(
                params: FrozenDict,
                _data: ReplayBufferSamples,
                _q_values: Float[Array, "#batch 1"],
                _alpha_val: Float[Array, "#batch 1"],
                _next_action_log_probs: Float[Array, " #batch"],
                _task_weights: Float[Array, "#batch 1"],
                _critic_scales: Float[Array, "#batch 1"],
                _target_means: Float[Array, "#batch 1"],
                _target_stds: Float[Array, "#batch 1"],
            ) -> Float[Array, ""]:
                min_qf_next_target = jnp.min(
                    _q_values, axis=0
                ) - _alpha_val * _next_action_log_probs.reshape(-1, 1)

                next_q_value = jax.lax.stop_gradient(
                    _data.rewards + (1 - _data.dones) * self.gamma * min_qf_next_target
                )
                q_pred = self.critic.apply_fn(params, _data.observations, _data.actions)

                if self.max_q_value is not None:
                    next_q_value = jnp.clip(
                        next_q_value, -self.max_q_value, self.max_q_value
                    )
                    q_pred = jnp.clip(q_pred, -self.max_q_value, self.max_q_value)

                normalized_q_pred = self._normalize_q_predictions_for_loss(
                    q_pred, _target_means, _target_stds
                )
                normalized_target = self._normalize_targets_for_loss(
                    next_q_value, _target_means, _target_stds
                )
                residual = (normalized_q_pred - normalized_target) / _critic_scales
                return (_task_weights * residual**2).mean()

            critic_grads = jax.vmap(
                jax.grad(critic_loss),
                in_axes=(None, 0, 0, 0, 0, 0, 0, 0, 0),
                out_axes=0,
            )(
                self.critic.params,
                split_data,
                q_values,
                split_alpha_vals,
                next_action_log_probs,
                task_weights,
                critic_scales,
                split_target_means
                if split_target_means is not None
                else jnp.zeros_like(split_data.rewards),
                split_target_stds
                if split_target_stds is not None
                else jnp.ones_like(split_data.rewards),
            )

            def actor_loss(
                params: FrozenDict,
                _data: ReplayBufferSamples,
                _alpha_val: Float[Array, "batch 1"],
                _task_weights: Float[Array, "batch 1"],
                _target_means: Float[Array, "batch 1"],
                _target_stds: Float[Array, "batch 1"],
                sample_key: PRNGKeyArray,
            ) -> Float[Array, ""]:
                action_samples, log_probs = self.actor.apply_fn(
                    params, _data.observations
                ).sample_and_log_prob(seed=sample_key)
                log_probs = log_probs.reshape(-1, 1)
                q_values = self.critic.apply_fn(
                    self.critic.params, _data.observations, action_samples
                )
                q_values = self._maybe_unnormalize_q_values(
                    q_values, _target_means, _target_stds
                )
                min_qf_values = jnp.min(q_values, axis=0)
                return (_task_weights * (_alpha_val * log_probs - min_qf_values)).mean()

            actor_grads = jax.vmap(
                jax.grad(actor_loss),
                in_axes=(None, 0, 0, 0, 0, 0, 0),
                out_axes=0,
            )(
                self.actor.params,
                split_data,
                split_alpha_vals,
                task_weights,
                split_target_means
                if split_target_means is not None
                else jnp.zeros_like(split_data.rewards),
                split_target_stds
                if split_target_stds is not None
                else jnp.ones_like(split_data.rewards),
                actor_sample_keys,
            )

            critic_task_grad_norms = jax.vmap(
                lambda grad: jnp.linalg.norm(flatten_util.ravel_pytree(grad)[0])
            )(critic_grads)
            actor_task_grad_norms = jax.vmap(
                lambda grad: jnp.linalg.norm(flatten_util.ravel_pytree(grad)[0])
            )(actor_grads)
            actor_task_grad_share = actor_task_grad_norms / jnp.maximum(
                actor_task_grad_norms.sum(), self.critic_gini_epsilon
            )
            critic_task_grad_share = critic_task_grad_norms / jnp.maximum(
                critic_task_grad_norms.sum(), self.critic_gini_epsilon
            )

            logs: LogDict = {
                "metrics/actor_task_grad_norm_mean": actor_task_grad_norms.mean(),
                "metrics/actor_task_grad_norm_max": actor_task_grad_norms.max(),
                "metrics/critic_task_grad_norm_mean": critic_task_grad_norms.mean(),
                "metrics/critic_task_grad_norm_max": critic_task_grad_norms.max(),
                "metrics/actor_task_grad_share_max": actor_task_grad_share.max(),
                "metrics/actor_task_grad_share_cv": actor_task_grad_norms.std()
                / jnp.maximum(actor_task_grad_norms.mean(), self.critic_gini_epsilon),
                "metrics/actor_task_grad_share_gini": self._gini_coefficient(
                    actor_task_grad_share
                ),
                "metrics/critic_task_grad_share_max": critic_task_grad_share.max(),
                "metrics/critic_task_grad_share_cv": critic_task_grad_norms.std()
                / jnp.maximum(critic_task_grad_norms.mean(), self.critic_gini_epsilon),
                "metrics/critic_task_grad_share_gini": self._gini_coefficient(
                    critic_task_grad_share
                ),
            }
            logs |= {
                f"metrics/actor_task_grad_norm_{task_idx}": actor_task_grad_norms[
                    task_idx
                ]
                for task_idx in range(self.num_tasks)
            }
            logs |= {
                f"metrics/critic_task_grad_norm_{task_idx}": critic_task_grad_norms[
                    task_idx
                ]
                for task_idx in range(self.num_tasks)
            }
            return logs, rng

        def skip_metrics(
            rng: PRNGKeyArray,
        ) -> tuple[LogDict, PRNGKeyArray]:
            return empty_logs, rng

        return jax.lax.cond(log_task_metrics, compute_metrics, skip_metrics, key)

    def update_critic(
        self,
        data: ReplayBufferSamples,
        alpha_val: Float[Array, "*batch 1"],
        task_weights: Float[Array, "*batch 1"] | None = None,
        critic_scales: Float[Array, "*batch 1"] | None = None,
        target_means: Float[Array, "*batch 1"] | None = None,
        target_stds: Float[Array, "*batch 1"] | None = None,
    ) -> tuple[Self, LogDict]:
        key, actor_dropout_key, critic_dropout_key, critic_loss_key = jax.random.split(
            self.key, 4
        )
        actor_dropout_rates, critic_dropout_rates, dropout_logs = (
            self._compute_task_dropout_rates()
        )

        def apply_actor_with_optional_dropout(
            params: FrozenDict,
            observations: Float[Array, "*batch obs_dim"],
            dropout_key: PRNGKeyArray,
        ):
            if self._uses_hidden_actor_task_dropout():
                return self.actor.apply_fn(
                    params,
                    observations,
                    actor_dropout_rates,
                    self.num_tasks,
                    True,
                    rngs={"dropout": dropout_key},
                )
            return self.actor.apply_fn(params, observations)

        def apply_critic_with_optional_dropout(
            params: FrozenDict,
            observations: Float[Array, "*batch obs_dim"],
            actions: Float[Array, "*batch action_dim"],
            dropout_key: PRNGKeyArray,
        ):
            if self._uses_hidden_critic_task_dropout():
                return self.critic.apply_fn(
                    params,
                    observations,
                    actions,
                    critic_dropout_rates,
                    self.num_tasks,
                    True,
                    rngs={"dropout": dropout_key},
                )
            return self.critic.apply_fn(params, observations, actions)

        # Sample a'
        if self.split_critic_losses or self._uses_gradient_balancing():
            actor_obs, _ = self._apply_task_dropout(
                data.next_observations, actor_dropout_rates, actor_dropout_key
            )
            next_actions, next_action_log_probs = jax.vmap(
                lambda x: apply_actor_with_optional_dropout(
                    self.actor.params, x, actor_dropout_key
                ).sample_and_log_prob(seed=critic_loss_key)
            )(actor_obs)
            next_obs, _ = self._apply_task_dropout(
                data.next_observations, critic_dropout_rates, critic_dropout_key
            )
            q_values = jax.vmap(
                lambda obs, action: apply_critic_with_optional_dropout(
                    self.critic.target_params, obs, action, critic_dropout_key
                )
            )(
                next_obs, next_actions
            )
        else:
            actor_obs, _ = self._apply_task_dropout(
                data.next_observations, actor_dropout_rates, actor_dropout_key
            )
            next_actions, next_action_log_probs = apply_actor_with_optional_dropout(
                self.actor.params, actor_obs, actor_dropout_key
            ).sample_and_log_prob(seed=critic_loss_key)
            next_obs, _ = self._apply_task_dropout(
                data.next_observations, critic_dropout_rates, critic_dropout_key
            )
            q_values = apply_critic_with_optional_dropout(
                self.critic.target_params, next_obs, next_actions, critic_dropout_key
            )
        q_values = self._maybe_unnormalize_q_values(q_values, target_means, target_stds)
        q_values = self._clip_q_values(q_values)

        def critic_loss(
            params: FrozenDict,
            _data: ReplayBufferSamples,
            _q_values: Float[Array, "#batch 1"],
            _alpha_val: Float[Array, "#batch 1"],
            _next_action_log_probs: Float[Array, " #batch"],
            _task_weights: Float[Array, "#batch 1"] | None = None,
            _critic_scales: Float[Array, "#batch 1"] | None = None,
            _target_means: Float[Array, "#batch 1"] | None = None,
            _target_stds: Float[Array, "#batch 1"] | None = None,
        ) -> tuple[Float[Array, ""], Float[Array, ""]]:
            _data_obs, _ = self._apply_task_dropout(
                _data.observations, critic_dropout_rates, critic_dropout_key
            )
            # next_action_log_probs is (B,) shaped because of the sum(axis=1), while Q values are (B, 1)
            min_qf_next_target = jnp.min(
                _q_values, axis=0
            ) - _alpha_val * _next_action_log_probs.reshape(-1, 1)

            next_q_value = jax.lax.stop_gradient(
                _data.rewards + (1 - _data.dones) * self.gamma * min_qf_next_target
            )

            q_pred = apply_critic_with_optional_dropout(
                params, _data_obs, _data.actions, critic_dropout_key
            )

            if self.max_q_value is not None:
                # HACK: Clipping Q values to approximate theoretical maximum for Metaworld
                next_q_value = jnp.clip(
                    next_q_value, -self.max_q_value, self.max_q_value
                )
                q_pred = jnp.clip(q_pred, -self.max_q_value, self.max_q_value)

            logged_q_pred = self._maybe_unnormalize_q_values(
                q_pred, _target_means, _target_stds
            )
            normalized_q_pred = self._normalize_q_predictions_for_loss(
                q_pred, _target_means, _target_stds
            )
            normalized_target = self._normalize_targets_for_loss(
                next_q_value, _target_means, _target_stds
            )

            residual = normalized_q_pred - normalized_target
            if _critic_scales is not None:
                residual = residual / _critic_scales

            if _task_weights is not None:
                loss = (_task_weights * residual**2).mean()
            else:
                loss = (residual**2).mean()
            return loss, logged_q_pred.mean()

        if self._uses_gradient_balancing():
            if not self.split_critic_losses:
                assert target_means is not None or not self._uses_target_stats()
            mapped_task_weights = task_weights
            if mapped_task_weights is None:
                mapped_task_weights = jnp.ones_like(data.rewards)

            mapped_critic_scales = critic_scales
            if mapped_critic_scales is None:
                mapped_critic_scales = jnp.ones_like(data.rewards)

            mapped_target_means = target_means
            mapped_target_stds = target_stds

            if mapped_target_means is None:
                mapped_target_means = jnp.zeros_like(data.rewards)
            if mapped_target_stds is None:
                mapped_target_stds = jnp.ones_like(data.rewards)

            (critic_loss_value, qf_values), critic_task_grads = jax.vmap(
                jax.value_and_grad(critic_loss, has_aux=True),
                in_axes=(None, 0, 0, 0, 0, 0, 0, 0, 0),
                out_axes=0,
            )(
                self.critic.params,
                data,
                q_values,
                alpha_val,
                next_action_log_probs,
                mapped_task_weights,
                mapped_critic_scales,
                mapped_target_means,
                mapped_target_stds,
            )
            critic_task_grad_norms = jax.vmap(
                lambda grad: jnp.linalg.norm(flatten_util.ravel_pytree(grad)[0])
            )(critic_task_grads)
            self, critic_grad_norm_ema, critic_grad_logs = self._update_critic_grad_norm_ema(
                critic_task_grad_norms
            )
            critic_grads, critic_grad_adjust_logs = self._aggregate_task_gradients(
                critic_task_grads,
                critic_task_grad_norms,
                critic_grad_norm_ema,
            )
            flat_grads, _ = flatten_util.ravel_pytree(critic_grads)
            extra_logs = critic_grad_logs | critic_grad_adjust_logs
        elif self.split_critic_losses:
            mapped_task_weights = task_weights
            if mapped_task_weights is None:
                mapped_task_weights = jnp.ones_like(data.rewards)

            mapped_critic_scales = critic_scales
            if mapped_critic_scales is None:
                mapped_critic_scales = jnp.ones_like(data.rewards)

            mapped_target_means = target_means
            mapped_target_stds = target_stds
            if mapped_target_means is None:
                mapped_target_means = jnp.zeros_like(data.rewards)
            if mapped_target_stds is None:
                mapped_target_stds = jnp.ones_like(data.rewards)

            (critic_loss_value, qf_values), critic_grads = jax.vmap(
                jax.value_and_grad(critic_loss, has_aux=True),
                in_axes=(None, 0, 0, 0, 0, 0, 0, 0, 0),
                out_axes=0,
            )(
                self.critic.params,
                data,
                q_values,
                alpha_val,
                next_action_log_probs,
                mapped_task_weights,
                mapped_critic_scales,
                mapped_target_means,
                mapped_target_stds,
            )
            flat_grads, _ = flatten_util.ravel_pytree(
                jax.tree.map(lambda x: x.mean(axis=0), critic_grads)
            )
            extra_logs = {}
        else:
            (critic_loss_value, qf_values), critic_grads = jax.value_and_grad(
                critic_loss, has_aux=True
            )(
                self.critic.params,
                data,
                q_values,
                alpha_val,
                next_action_log_probs,
                task_weights,
                critic_scales,
                target_means,
                target_stds,
            )
            flat_grads, _ = flatten_util.ravel_pytree(critic_grads)
            extra_logs = {}

        key, optimizer_key = jax.random.split(key)
        critic = self.critic.apply_gradients(
            grads=critic_grads,
            optimizer_extra_args={
                "task_losses": critic_loss_value,
                "key": optimizer_key,
            },
        )
        critic = critic.replace(
            target_params=optax.incremental_update(
                critic.params,
                critic.target_params,  # pyright: ignore [reportArgumentType]
                self.tau,
            )
        )
        flat_params_crit, _ = flatten_util.ravel_pytree(critic.params)

        return self.replace(critic=critic, key=key), {
            "losses/qf_values": qf_values.mean(),
            "losses/qf_loss": critic_loss_value.mean(),
            "loss/sac_critic": critic_loss_value.mean(),
            "metrics/critic_grad_magnitude": jnp.linalg.norm(flat_grads),
            "metrics/critic_params_norm": jnp.linalg.norm(flat_params_crit),
        } | extra_logs | dropout_logs

    def _compute_recover_actor_logs(
        self,
        data: ReplayBufferSamples,
        actor_params: FrozenDict,
    ) -> LogDict:
        recovery_active = jnp.asarray(
            self.xtd_predictor.step >= self.xtd_predictor_warmup_steps,
            dtype=jnp.float32,
        ) * jnp.asarray(float(self._uses_xtd_recovery()), dtype=jnp.float32)
        task_ids = data.observations[..., -self.num_tasks :]
        action_mean = self.actor.apply_fn(actor_params, data.observations).mode()
        xtd_potential = jax.nn.relu(
            self._predict_xtd_errors(
                self.xtd_predictor.params,
                data.observations,
                action_mean,
            )
        )
        action_shift = jnp.sum(
            jnp.square(action_mean - data.actions),
            axis=-1,
            keepdims=True,
        )
        recover_lambda = (
            task_ids @ self.xtd_dead_score_by_task.reshape(-1, 1)
        ) * self.xtd_recovery_lambda_max * recovery_active
        recover_loss = -xtd_potential + self.xtd_recovery_action_beta * action_shift
        weighted_recover_loss = (recover_lambda * recover_loss).mean()

        logs: LogDict = {
            "recover/enabled": jnp.asarray(
                float(self.xtd_recovery_enabled), dtype=jnp.float32
            ),
            "recover/active": recovery_active,
            "recover/lambda_mean": recover_lambda.mean(),
            "recover/lambda_max": recover_lambda.max(),
            "recover/action_shift_mean": action_shift.mean(),
            "recover/kl_to_old_policy_mean": action_shift.mean(),
            "recover/xtd_potential_mean": xtd_potential.mean(),
            "loss/recover_actor": weighted_recover_loss,
        }
        for task_idx in range(self.num_tasks):
            mask = task_ids[..., task_idx : task_idx + 1]
            denom = jnp.maximum(mask.sum(), 1.0)
            logs[f"recover/lambda_task_{task_idx}"] = (
                mask * recover_lambda
            ).sum() / denom
            logs[f"recover/action_shift_task_{task_idx}"] = (
                mask * action_shift
            ).sum() / denom
            logs[f"recover/kl_to_old_policy_task_{task_idx}"] = (
                mask * action_shift
            ).sum() / denom
            logs[f"recover/xtd_potential_task_{task_idx}"] = (
                mask * xtd_potential
            ).sum() / denom
            logs[f"loss/recover_actor_task_{task_idx}"] = (
                mask * recover_lambda * recover_loss
            ).sum() / jnp.maximum((mask * recover_lambda).sum(), 1e-6)
        return logs

    def update_actor(
        self,
        data: ReplayBufferSamples,
        alpha_val: Float[Array, "batch 1"],
        task_weights: Float[Array, "batch 1"] | None = None,
        target_means: Float[Array, "batch 1"] | None = None,
        target_stds: Float[Array, "batch 1"] | None = None,
    ) -> tuple[Self, Float[Array, " batch"], LogDict]:
        key, actor_dropout_key, critic_dropout_key, actor_loss_key = jax.random.split(
            self.key, 4
        )
        actor_dropout_rates, critic_dropout_rates, dropout_logs = (
            self._compute_task_dropout_rates()
        )

        def apply_actor_with_optional_dropout(
            params: FrozenDict,
            observations: Float[Array, "*batch obs_dim"],
        ):
            if self._uses_hidden_actor_task_dropout():
                return self.actor.apply_fn(
                    params,
                    observations,
                    actor_dropout_rates,
                    self.num_tasks,
                    True,
                    rngs={"dropout": actor_dropout_key},
                )
            return self.actor.apply_fn(params, observations)

        def apply_critic_clean_or_hidden_dropout(
            observations: Float[Array, "*batch obs_dim"],
            actions: Float[Array, "*batch action_dim"],
        ):
            if self._uses_hidden_critic_task_dropout():
                return self.critic.apply_fn(
                    self.critic.params,
                    observations,
                    actions,
                    critic_dropout_rates,
                    self.num_tasks,
                    True,
                    rngs={"dropout": critic_dropout_key},
                )
            return self.critic.apply_fn(self.critic.params, observations, actions)

        def actor_loss(
            params: FrozenDict,
            _data: ReplayBufferSamples,
            _alpha_val: Float[Array, "batch 1"],
            _task_weights: Float[Array, "batch 1"] | None = None,
            _target_means: Float[Array, "batch 1"] | None = None,
            _target_stds: Float[Array, "batch 1"] | None = None,
        ):
            actor_obs, _ = self._apply_task_dropout(
                _data.observations, actor_dropout_rates, actor_dropout_key
            )
            action_samples, log_probs = apply_actor_with_optional_dropout(
                params, actor_obs
            ).sample_and_log_prob(seed=actor_loss_key)
            log_probs = log_probs.reshape(-1, 1)

            q_values = apply_critic_clean_or_hidden_dropout(actor_obs, action_samples)
            q_values = self._maybe_unnormalize_q_values(
                q_values, _target_means, _target_stds
            )
            min_qf_values = jnp.min(q_values, axis=0)
            if _task_weights is not None:
                loss = (_task_weights * (_alpha_val * log_probs - min_qf_values)).mean()
            else:
                loss = (_alpha_val * log_probs - min_qf_values).mean()
            sac_loss = loss

            if self._uses_xtd_recovery():
                recovery_active = jnp.asarray(
                    self.xtd_predictor.step >= self.xtd_predictor_warmup_steps,
                    dtype=jnp.float32,
                )
                task_ids = _data.observations[..., -self.num_tasks :]
                recover_lambda = (
                    task_ids @ self.xtd_dead_score_by_task.reshape(-1, 1)
                ) * self.xtd_recovery_lambda_max * recovery_active
                xtd_potential = jax.nn.relu(
                    self._predict_xtd_errors(
                        self.xtd_predictor.params,
                        _data.observations,
                        action_samples,
                    )
                )
                action_shift = jnp.sum(
                    jnp.square(action_samples - _data.actions),
                    axis=-1,
                    keepdims=True,
                )
                recover_loss = (
                    -xtd_potential + self.xtd_recovery_action_beta * action_shift
                )
                loss = loss + (recover_lambda * recover_loss).mean()

            return loss, (log_probs, sac_loss)

        if self.split_actor_losses:
            mapped_task_weights = task_weights
            if mapped_task_weights is None:
                mapped_task_weights = jnp.ones_like(data.rewards)
            mapped_target_means = target_means
            mapped_target_stds = target_stds
            if mapped_target_means is None:
                mapped_target_means = jnp.zeros_like(data.rewards)
            if mapped_target_stds is None:
                mapped_target_stds = jnp.ones_like(data.rewards)

            (actor_loss_value, (log_probs, sac_actor_loss_value)), actor_grads = jax.vmap(
                jax.value_and_grad(actor_loss, has_aux=True),
                in_axes=(None, 0, 0, 0, 0, 0),
                out_axes=0,
            )(
                self.actor.params,
                data,
                alpha_val,
                mapped_task_weights,
                mapped_target_means,
                mapped_target_stds,
            )
            flat_grads, _ = flatten_util.ravel_pytree(
                jax.tree.map(lambda x: x.mean(axis=0), actor_grads)
            )
        else:
            (actor_loss_value, (log_probs, sac_actor_loss_value)), actor_grads = jax.value_and_grad(
                actor_loss, has_aux=True
            )(
                self.actor.params,
                data,
                alpha_val,
                task_weights,
                target_means,
                target_stds,
            )
            flat_grads, _ = flatten_util.ravel_pytree(actor_grads)

        key, optimizer_key = jax.random.split(key)
        actor = self.actor.apply_gradients(
            grads=actor_grads,
            optimizer_extra_args={
                "task_losses": actor_loss_value,
                "key": optimizer_key,
            },
        )

        flat_params_act, _ = flatten_util.ravel_pytree(actor.params)
        logs = {
            "losses/actor_loss": actor_loss_value.mean(),
            "loss/sac_actor": sac_actor_loss_value.mean(),
            "metrics/actor_grad_magnitude": jnp.linalg.norm(flat_grads),
            "metrics/actor_params_norm": jnp.linalg.norm(flat_params_act),
        }
        logs |= dropout_logs
        if self._uses_xtd_recovery():
            logs |= self._compute_recover_actor_logs(data, actor.params)

        return (self.replace(actor=actor, key=key), log_probs, logs)

    def update_alpha(
        self,
        log_probs: Float[Array, " batch"],
        task_ids: Float[npt.NDArray, " batch num_tasks"],
        sample_weights: Float[Array, " batch 1"] | None = None,
    ) -> tuple[Self, LogDict]:
        def alpha_loss(params: FrozenDict) -> Float[Array, ""]:
            log_alpha: jax.Array
            log_alpha = task_ids @ params["params"]["log_alpha"].reshape(-1, 1)  # pyright: ignore [reportAttributeAccessIssue]
            alpha_terms = -log_alpha * (log_probs + self.target_entropy)
            if sample_weights is not None:
                normalizer = jnp.maximum(sample_weights.sum(), 1e-6)
                return (sample_weights * alpha_terms).sum() / normalizer
            return alpha_terms.mean()

        alpha_loss_value, alpha_grads = jax.value_and_grad(alpha_loss)(
            self.alpha.params
        )
        alpha = self.alpha.apply_gradients(grads=alpha_grads)

        # Progress-conditioned alpha floor — quadrant-gated.
        #
        # 2D signal space:
        #   X = CV_k = xtd_std_ema / xtd_mean_ema   (critic uncertainty)
        #   Y = return_z_k = (return_ema_k - mean_k) / std_k  (relative return level)
        #
        # Target quadrant: high CV AND low return_z  (critic uncertain + under-performing)
        #   → floor = alpha_max  (force exploration for stuck tasks)
        # All other quadrants: floor inactive (SAC controls alpha normally)
        #
        # Why return_z instead of progress_ema:
        #   progress_ema oscillates around 0 for ALL tasks at convergence → too broad
        #   return_z persistently separates failed tasks (pick≈6, peg≈8) from
        #   solved tasks (drawer≈4800, reach≈4400) even after training converges.
        #
        # Gate formula:
        #   cv_gate      = sigmoid(beta * (CV_k - cv_threshold))  ∈ (0,1)
        #   underperf    = sigmoid(-beta * return_z_k)            ∈ (0,1)
        #   gate         = cv_gate * underperf                    ∈ [0,1]
        #   log_floor    = log(alpha_max * gate + ε)
        # Task-state exploration: alpha floor for tasks with low level AND low progress_norm.
        # gate_k = deficit_k * stuck_k
        #   deficit  = 1 - level   (far from own best)
        #   stuck    = sigmoid(-beta * progress_norm / threshold)  (not improving relative to own range)
        # floor = log(alpha_max * gate)   →  alpha_max when fully stuck+deficit, inactive otherwise.
        if self.task_state_exploration_enabled:
            ret_ema = self.train_return_ema_by_task
            ret_best = self.train_return_best_by_task
            ret_worst = self.train_return_worst_by_task
            ret_range = jnp.maximum(ret_best - ret_worst, 1.0)
            level_k = jnp.clip((ret_ema - ret_worst) / ret_range, 0.0, 1.0)
            progress_norm_k = self.train_progress_ema_by_task / ret_range
            deficit_k = 1.0 - level_k
            # soft stuck: sigmoid peaks when progress_norm ≤ 0, decays when improving
            thresh = jnp.maximum(
                jnp.abs(self.task_state_exploration_progress_threshold), 1e-6
            )
            stuck_k = jax.nn.sigmoid(
                -self.task_state_exploration_beta * progress_norm_k / thresh
            )
            gate_k = deficit_k * stuck_k  # [0,1]: 1 when stuck AND far from own best
            log_floor_ts = jnp.log(self.task_state_exploration_alpha_max * gate_k + 1e-10)
            current_log_alpha_ts = alpha.params["params"]["log_alpha"]  # pyright: ignore
            alpha = alpha.replace(
                params={"params": {"log_alpha": jnp.maximum(current_log_alpha_ts, log_floor_ts)}}
            )

        if self.progress_alpha_enabled:
            xtd_mean = self.xtd_predictor_ema_by_task
            xtd_std  = self.xtd_predictor_std_ema_by_task
            cv_k = xtd_std / jnp.maximum(xtd_mean, 1e-6)
            cv_gate = jax.nn.sigmoid(
                self.progress_alpha_beta * (cv_k - self.progress_alpha_cv_threshold)
            )
            # return z-score across tasks (cross-task normalization)
            ret = self.train_return_ema_by_task
            ret_mean = ret.mean()
            ret_std  = jnp.maximum(jnp.std(ret), 1.0)
            return_z = (ret - ret_mean) / ret_std
            underperf = jax.nn.sigmoid(-self.progress_alpha_beta * return_z)
            gate = cv_gate * underperf  # Q4: high CV AND low return
            log_floor = jnp.log(self.progress_alpha_max * gate + 1e-10)
            current_log_alpha = alpha.params["params"]["log_alpha"]  # pyright: ignore [reportArgumentType]
            floored_log_alpha = jnp.maximum(current_log_alpha, log_floor)
            alpha = alpha.replace(
                params={"params": {"log_alpha": floored_log_alpha}}
            )

        alpha_by_task = jnp.exp(alpha.params["params"]["log_alpha"]).reshape(-1)  # pyright: ignore [reportArgumentType]

        logs: LogDict = {
            "losses/alpha_loss": alpha_loss_value,
            "alpha": alpha_by_task.sum(),
            "metrics/alpha_task_mean": alpha_by_task.mean(),
            "metrics/alpha_task_min": alpha_by_task.min(),
            "metrics/alpha_task_max": alpha_by_task.max(),
        }
        logs |= {
            f"metrics/alpha_task_{task_idx}": alpha_by_task[task_idx]
            for task_idx in range(self.num_tasks)
        }
        # Log task_state exploration gate per task (for verification)
        if self.task_state_exploration_enabled:
            _ret_ema = self.train_return_ema_by_task
            _ret_best = self.train_return_best_by_task
            _ret_worst = self.train_return_worst_by_task
            _range = jnp.maximum(_ret_best - _ret_worst, 1.0)
            _level = jnp.clip((_ret_ema - _ret_worst) / _range, 0.0, 1.0)
            _pnorm = self.train_progress_ema_by_task / _range
            _thresh = jnp.maximum(
                jnp.abs(self.task_state_exploration_progress_threshold), 1e-6
            )
            _stuck = jax.nn.sigmoid(-self.task_state_exploration_beta * _pnorm / _thresh)
            _gate = (1.0 - _level) * _stuck
            logs |= {
                f"task_state/exploration_gate_task_{k}": _gate[k]
                for k in range(self.num_tasks)
            }
            logs |= {
                f"task_state/exploration_level_task_{k}": _level[k]
                for k in range(self.num_tasks)
            }
        return self.replace(alpha=alpha), logs

    def update_bc_actor(
        self,
        data: ReplayBufferSamples,
        sample_weights: Float[Array, " batch 1"] | None = None,
    ) -> tuple[Self, LogDict]:
        key = self.key

        def bc_loss(params: FrozenDict) -> Float[Array, ""]:
            dist = self.bc_actor.apply_fn(params, data.observations)
            log_probs = dist.log_prob(data.actions).reshape(-1, 1)
            weighted_log_probs = self.bc_loss_weight * self.lambda_bc * log_probs
            if sample_weights is not None:
                normalizer = jnp.maximum(sample_weights.sum(), 1e-6)
                return -((sample_weights * weighted_log_probs).sum() / normalizer)
            return -weighted_log_probs.mean()

        bc_loss_value, bc_actor_grads = jax.value_and_grad(bc_loss)(self.bc_actor.params)
        key, optimizer_key = jax.random.split(key)
        bc_actor = self.bc_actor.apply_gradients(
            grads=bc_actor_grads,
            optimizer_extra_args={
                "task_losses": bc_loss_value,
                "key": optimizer_key,
            },
        )
        flat_grads, _ = flatten_util.ravel_pytree(bc_actor_grads)
        flat_params, _ = flatten_util.ravel_pytree(bc_actor.params)

        return self.replace(bc_actor=bc_actor, key=key), {
            "losses/bc_actor_loss": bc_loss_value,
            "metrics/bc_actor_grad_magnitude": jnp.linalg.norm(flat_grads),
            "metrics/bc_actor_params_norm": jnp.linalg.norm(flat_params),
            "dual_actor/bc_sample_weight_mean": (
                sample_weights.mean() if sample_weights is not None else 1.0
            ),
        }

    def _get_critic_batch_metadata(
        self,
        task_ids: Float[Array, " batch num_tasks"],
    ) -> tuple[
        Float[Array, "batch 1"],
        Float[Array, "batch 1"] | None,
        Float[Array, "batch 1"] | None,
        Float[Array, "batch 1"] | None,
        Float[Array, "batch 1"] | None,
    ]:
        alpha_vals = self.alpha.apply_fn(self.alpha.params, task_ids)
        task_weights = (
            extract_task_weights(self.alpha.params, task_ids)
            if self.use_task_weights
            else None
        )
        task_weights = self._normalize_batch_weights(task_weights)

        critic_scales = None
        if self._uses_batch_scale_method():
            effective_scales = self._get_effective_critic_scales_from_ema()
            critic_scales = task_ids @ effective_scales.reshape(-1, 1)

        target_means = target_stds = None
        if self._uses_target_stats():
            current_target_means, current_target_stds = self._current_critic_target_stats()
            target_means = task_ids @ current_target_means.reshape(-1, 1)
            target_stds = task_ids @ current_target_stds.reshape(-1, 1)

        return alpha_vals, task_weights, critic_scales, target_means, target_stds

    def _critic_loss_on_batch(
        self,
        params: FrozenDict,
        data: ReplayBufferSamples,
        alpha_val: Float[Array, "batch 1"],
        critic_loss_key: PRNGKeyArray,
        task_weights: Float[Array, "batch 1"] | None = None,
        critic_scales: Float[Array, "batch 1"] | None = None,
        target_means: Float[Array, "batch 1"] | None = None,
        target_stds: Float[Array, "batch 1"] | None = None,
    ) -> tuple[Float[Array, ""], Float[Array, ""]]:
        next_actions, next_action_log_probs = self.actor.apply_fn(
            self.actor.params, data.next_observations
        ).sample_and_log_prob(seed=critic_loss_key)
        q_values = self.critic.apply_fn(
            self.critic.target_params, data.next_observations, next_actions
        )
        q_values = self._maybe_unnormalize_q_values(q_values, target_means, target_stds)
        q_values = self._clip_q_values(q_values)

        min_qf_next_target = jnp.min(q_values, axis=0) - alpha_val * next_action_log_probs.reshape(-1, 1)
        next_q_value = jax.lax.stop_gradient(
            data.rewards + (1 - data.dones) * self.gamma * min_qf_next_target
        )

        q_pred = self.critic.apply_fn(params, data.observations, data.actions)
        if self.max_q_value is not None:
            next_q_value = jnp.clip(next_q_value, -self.max_q_value, self.max_q_value)
            q_pred = jnp.clip(q_pred, -self.max_q_value, self.max_q_value)

        logged_q_pred = self._maybe_unnormalize_q_values(
            q_pred, target_means, target_stds
        )
        normalized_q_pred = self._normalize_q_predictions_for_loss(
            q_pred, target_means, target_stds
        )
        normalized_target = self._normalize_targets_for_loss(
            next_q_value, target_means, target_stds
        )
        residual = normalized_q_pred - normalized_target
        if critic_scales is not None:
            residual = residual / critic_scales
        if task_weights is not None:
            loss = (task_weights * residual**2).mean()
        else:
            loss = (residual**2).mean()
        return loss, logged_q_pred.mean()

    def _critic_single_sample_loss(
        self,
        params: FrozenDict,
        observation: Float[Array, " obs_dim"],
        action: Float[Array, " action_dim"],
        next_observation: Float[Array, " obs_dim"],
        done: Float[Array, " 1"],
        reward: Float[Array, " 1"],
        alpha_val: Float[Array, " 1"],
        critic_loss_key: PRNGKeyArray,
        task_weight: Float[Array, " 1"],
        critic_scale: Float[Array, " 1"],
        target_mean: Float[Array, " 1"],
        target_std: Float[Array, " 1"],
    ) -> tuple[Float[Array, ""], Float[Array, ""]]:
        batched_obs = observation.reshape(1, -1)
        batched_action = action.reshape(1, -1)
        batched_next_obs = next_observation.reshape(1, -1)
        batched_done = done.reshape(1, 1)
        batched_reward = reward.reshape(1, 1)
        batched_alpha = alpha_val.reshape(1, 1)
        batched_weight = task_weight.reshape(1, 1)
        batched_scale = critic_scale.reshape(1, 1)
        batched_target_mean = target_mean.reshape(1, 1)
        batched_target_std = target_std.reshape(1, 1)

        next_actions, next_action_log_probs = self.actor.apply_fn(
            self.actor.params, batched_next_obs
        ).sample_and_log_prob(seed=critic_loss_key)
        q_values = self.critic.apply_fn(self.critic.target_params, batched_next_obs, next_actions)
        q_values = self._maybe_unnormalize_q_values(
            q_values, batched_target_mean, batched_target_std
        )
        q_values = self._clip_q_values(q_values)

        min_qf_next_target = jnp.min(q_values, axis=0) - batched_alpha * next_action_log_probs.reshape(
            -1, 1
        )
        next_q_value = jax.lax.stop_gradient(
            batched_reward + (1 - batched_done) * self.gamma * min_qf_next_target
        )

        q_pred = self.critic.apply_fn(params, batched_obs, batched_action)
        if self.max_q_value is not None:
            next_q_value = jnp.clip(next_q_value, -self.max_q_value, self.max_q_value)
            q_pred = jnp.clip(q_pred, -self.max_q_value, self.max_q_value)

        logged_q_pred = self._maybe_unnormalize_q_values(
            q_pred, batched_target_mean, batched_target_std
        )
        normalized_q_pred = self._normalize_q_predictions_for_loss(
            q_pred, batched_target_mean, batched_target_std
        )
        normalized_target = self._normalize_targets_for_loss(
            next_q_value, batched_target_mean, batched_target_std
        )
        residual = (normalized_q_pred - normalized_target) / batched_scale
        loss = (batched_weight * residual**2).mean()
        return loss, logged_q_pred.mean()

    def _tree_batched_dot(
        self,
        batched_tree: PyTree,
        tree: PyTree,
    ) -> Float[Array, " batch"]:
        batched_leaves = jax.tree.leaves(batched_tree)
        leaves = jax.tree.leaves(tree)
        dot = None
        for batched_leaf, leaf in zip(batched_leaves, leaves, strict=True):
            reduce_axes = tuple(range(1, batched_leaf.ndim))
            leaf_dot = jnp.sum(batched_leaf * leaf, axis=reduce_axes)
            dot = leaf_dot if dot is None else dot + leaf_dot
        assert dot is not None
        return dot

    def _tree_batched_l2_norm(
        self,
        batched_tree: PyTree,
    ) -> Float[Array, " batch"]:
        batched_leaves = jax.tree.leaves(batched_tree)
        squared_norm = None
        for batched_leaf in batched_leaves:
            reduce_axes = tuple(range(1, batched_leaf.ndim))
            leaf_sq = jnp.sum(batched_leaf**2, axis=reduce_axes)
            squared_norm = leaf_sq if squared_norm is None else squared_norm + leaf_sq
        assert squared_norm is not None
        return jnp.sqrt(jnp.maximum(squared_norm, 0.0))

    def _tree_weighted_mean(
        self,
        batched_tree: PyTree,
        weights: Float[Array, " batch"],
    ) -> PyTree:
        weight_sum = jnp.maximum(weights.sum(), self.critic_uam_eps)
        normalized_weights = weights / weight_sum
        return jax.tree.map(
            lambda leaf: jnp.tensordot(normalized_weights, leaf, axes=(0, 0)),
            batched_tree,
        )

    def _sample_proxy_bc_batch(
        self,
        replay_buffer: MultiTaskReplayBuffer,
        task_indices: list[int],
    ) -> ReplayBufferSamples:
        proxy_batch = replay_buffer.sample_from_tasks(
            task_indices,
            max(self.bc_batch_size * 4, self.bc_batch_size),
        )
        rewards = np.asarray(proxy_batch.rewards).reshape(-1)
        top_indices = np.argsort(rewards)[-self.bc_batch_size :]
        return ReplayBufferSamples(
            proxy_batch.observations[top_indices],
            proxy_batch.actions[top_indices],
            proxy_batch.next_observations[top_indices],
            proxy_batch.dones[top_indices],
            proxy_batch.rewards[top_indices],
        )

    def apply_critic_uam_unlearning(
        self,
        active_batch: ReplayBufferSamples,
        learned_batch: ReplayBufferSamples,
    ) -> tuple[Self, LogDict]:
        key, active_key, learned_key, outer_active_key, outer_learned_key, optimizer_key = jax.random.split(
            self.key, 6
        )

        active_task_ids = active_batch.observations[..., -self.num_tasks :]
        learned_task_ids = learned_batch.observations[..., -self.num_tasks :]
        (
            active_alpha_vals,
            active_task_weights,
            active_critic_scales,
            active_target_means,
            active_target_stds,
        ) = self._get_critic_batch_metadata(active_task_ids)
        (
            learned_alpha_vals,
            learned_task_weights,
            learned_critic_scales,
            learned_target_means,
            learned_target_stds,
        ) = self._get_critic_batch_metadata(learned_task_ids)

        if active_task_weights is None:
            active_task_weights = jnp.ones_like(active_batch.rewards)
        if active_critic_scales is None:
            active_critic_scales = jnp.ones_like(active_batch.rewards)
        if active_target_means is None:
            active_target_means = jnp.zeros_like(active_batch.rewards)
        if active_target_stds is None:
            active_target_stds = jnp.ones_like(active_batch.rewards)
        if learned_task_weights is None:
            learned_task_weights = jnp.ones_like(learned_batch.rewards)
        if learned_critic_scales is None:
            learned_critic_scales = jnp.ones_like(learned_batch.rewards)
        if learned_target_means is None:
            learned_target_means = jnp.zeros_like(learned_batch.rewards)
        if learned_target_stds is None:
            learned_target_stds = jnp.ones_like(learned_batch.rewards)

        (loss_active, q_active_mean), g_active = jax.value_and_grad(
            self._critic_loss_on_batch, has_aux=True
        )(
            self.critic.params,
            active_batch,
            active_alpha_vals,
            active_key,
            active_task_weights,
            active_critic_scales,
            active_target_means,
            active_target_stds,
        )
        (loss_learned, q_learned_mean), g_learned = jax.value_and_grad(
            self._critic_loss_on_batch, has_aux=True
        )(
            self.critic.params,
            learned_batch,
            learned_alpha_vals,
            learned_key,
            learned_task_weights,
            learned_critic_scales,
            learned_target_means,
            learned_target_stds,
        )

        scope_mask = self._build_critic_uam_scope_mask(self.critic.params)
        g_active_scoped = self._apply_tree_mask(g_active, scope_mask)
        g_learned_scoped = self._apply_tree_mask(g_learned, scope_mask)

        norm_active = self._tree_l2_norm(g_active_scoped)
        norm_learned = self._tree_l2_norm(g_learned_scoped)
        dot_active_learned = self._tree_dot(g_active_scoped, g_learned_scoped)
        cosine_active_learned = dot_active_learned / jnp.maximum(
            norm_active * norm_learned, self.critic_uam_eps
        )

        sample_harmful_fraction = jnp.asarray(jnp.nan, dtype=jnp.float32)
        sample_conflict_count = jnp.asarray(0.0, dtype=jnp.float32)
        sample_cosine_mean = cosine_active_learned
        sample_cosine_min = cosine_active_learned
        sample_cosine_max = cosine_active_learned

        if self.critic_uam_sample_level:
            sample_keys = jax.random.split(learned_key, learned_batch.rewards.shape[0])
            per_sample_grad_fn = jax.vmap(
                jax.grad(self._critic_single_sample_loss, has_aux=True),
                in_axes=(
                    None,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ),
            )
            per_sample_grads, _ = per_sample_grad_fn(
                self.critic.params,
                learned_batch.observations,
                learned_batch.actions,
                learned_batch.next_observations,
                learned_batch.dones,
                learned_batch.rewards,
                learned_alpha_vals,
                sample_keys,
                learned_task_weights,
                learned_critic_scales,
                learned_target_means,
                learned_target_stds,
            )
            per_sample_grads = self._apply_tree_mask(per_sample_grads, scope_mask)
            sample_dot = self._tree_batched_dot(per_sample_grads, g_active_scoped)
            sample_norms = self._tree_batched_l2_norm(per_sample_grads)
            sample_cosines = sample_dot / jnp.maximum(
                sample_norms * norm_active, self.critic_uam_eps
            )
            harmful_mask = sample_cosines < self.critic_uam_conflict_threshold
            sample_conflict_weights = jnp.where(
                harmful_mask,
                jnp.maximum(-sample_cosines, 1e-3),
                jnp.zeros_like(sample_cosines),
            )
            if self.critic_uam_conflict_mode == "projection":
                projection_coeff = sample_dot / jnp.maximum(
                    norm_active**2, self.critic_uam_eps
                )
                sample_conflict_weights = jnp.where(
                    projection_coeff < 0.0, sample_conflict_weights, 0.0
                )
                coeff_sum = jnp.maximum(
                    sample_conflict_weights.sum(), self.critic_uam_eps
                )
                normalized_coeff = (
                    sample_conflict_weights * projection_coeff
                ).sum() / coeff_sum
                harmful_grads = self._tree_scale(g_active_scoped, normalized_coeff)
            else:
                harmful_grads = self._tree_weighted_mean(
                    per_sample_grads,
                    sample_conflict_weights,
                )
            sample_harmful_fraction = harmful_mask.astype(jnp.float32).mean()
            sample_conflict_count = harmful_mask.astype(jnp.float32).sum()
            sample_cosine_mean = jnp.nanmean(sample_cosines)
            sample_cosine_min = jnp.nanmin(sample_cosines)
            sample_cosine_max = jnp.nanmax(sample_cosines)
        elif self.critic_uam_conflict_mode == "cosine_gate":
            harmful_grads = jax.tree.map(
                lambda g: jnp.where(
                    cosine_active_learned < self.critic_uam_conflict_threshold,
                    g,
                    jnp.zeros_like(g),
                ),
                g_learned_scoped,
            )
        else:
            projection_coeff = dot_active_learned / jnp.maximum(
                norm_active**2, self.critic_uam_eps
            )
            harmful_grads = jax.tree.map(
                lambda g: jnp.where(
                    jnp.logical_and(
                        cosine_active_learned < self.critic_uam_conflict_threshold,
                        projection_coeff < 0.0,
                    ),
                    projection_coeff * g,
                    jnp.zeros_like(g),
                ),
                g_active_scoped,
            )

        harm_norm = self._tree_l2_norm(harmful_grads)
        harm_norm_ema = (
            self.critic_uam_harm_norm_ema_tau * self.critic_uam_harm_norm_ema
            + (1.0 - self.critic_uam_harm_norm_ema_tau) * harm_norm
        )

        valid_harmful = (
            jnp.isfinite(norm_active)
            & jnp.isfinite(norm_learned)
            & jnp.isfinite(cosine_active_learned)
            & jnp.isfinite(harm_norm)
            & (harm_norm > self.critic_uam_eps)
        )
        if not bool(jax.device_get(valid_harmful)) or not self._tree_all_finite(
            harmful_grads
        ):
            return self.replace(
                key=key,
                critic_uam_harm_norm_ema=harm_norm_ema,
            ), {
                "critic_uam/enabled": 1.0,
                "critic_uam/applied": 0.0,
                "critic_uam/fallback_standard_update": 1.0,
                "critic_uam/loss_active": loss_active,
                "critic_uam/loss_learned": loss_learned,
                "critic_uam/loss_total": loss_active,
                "critic_uam/cosine_active_learned": cosine_active_learned,
                "critic_uam/norm_active": norm_active,
                "critic_uam/norm_learned": norm_learned,
                "critic_uam/norm_harm": harm_norm,
                "critic_uam/norm_delta": jnp.asarray(0.0, dtype=jnp.float32),
                "critic_uam/harm_norm_ema": harm_norm_ema,
                "critic_uam/q_active_mean": q_active_mean,
                "critic_uam/q_learned_mean": q_learned_mean,
                "critic_uam/sample_level": float(self.critic_uam_sample_level),
                "critic_uam/update_mode_simple_ascent": float(
                    self.critic_uam_update_mode == "simple_ascent"
                ),
                "critic_uam/sample_conflict_fraction": sample_harmful_fraction,
                "critic_uam/sample_conflict_count": sample_conflict_count,
                "critic_uam/sample_cosine_mean": sample_cosine_mean,
                "critic_uam/sample_cosine_min": sample_cosine_min,
                "critic_uam/sample_cosine_max": sample_cosine_max,
            }

        delta = self._tree_scale(
            harmful_grads,
            self.critic_uam_rho_q / jnp.maximum(harm_norm, self.critic_uam_eps),
        )
        delta_norm = self._tree_l2_norm(delta)
        delta = self._tree_scale(
            delta,
            jnp.minimum(
                1.0,
                self.critic_uam_delta_clip / jnp.maximum(delta_norm, self.critic_uam_eps),
            ),
        )
        delta_norm = self._tree_l2_norm(delta)
        delta = jax.tree.map(jax.lax.stop_gradient, delta)

        if self.critic_uam_update_mode == "simple_ascent":
            simple_ascent_grads = self._tree_scale(harmful_grads, -self.critic_uam_rho_q)
            critic = self.critic.apply_gradients(
                grads=simple_ascent_grads,
                optimizer_extra_args={
                    "task_losses": loss_active,
                    "key": optimizer_key,
                },
            )
            critic = critic.replace(
                target_params=optax.incremental_update(
                    critic.params,
                    critic.target_params,  # pyright: ignore [reportArgumentType]
                    self.tau,
                )
            )
            return self.replace(
                critic=critic,
                key=key,
                critic_uam_harm_norm_ema=harm_norm_ema,
            ), {
                "critic_uam/enabled": 1.0,
                "critic_uam/applied": 1.0,
                "critic_uam/fallback_standard_update": 0.0,
                "critic_uam/loss_active": loss_active,
                "critic_uam/loss_learned": loss_learned,
                "critic_uam/loss_active_perturbed": loss_active,
                "critic_uam/loss_learned_retain": jnp.asarray(0.0, dtype=jnp.float32),
                "critic_uam/loss_total": loss_active,
                "critic_uam/cosine_active_learned": cosine_active_learned,
                "critic_uam/norm_active": norm_active,
                "critic_uam/norm_learned": norm_learned,
                "critic_uam/norm_harm": harm_norm,
                "critic_uam/norm_delta": delta_norm,
                "critic_uam/harm_norm_ema": harm_norm_ema,
                "critic_uam/q_active_mean": q_active_mean,
                "critic_uam/q_learned_mean": q_learned_mean,
                "critic_uam/q_active_perturbed": q_active_mean,
                "critic_uam/q_learned_perturbed": q_learned_mean,
                "critic_uam/sample_level": float(self.critic_uam_sample_level),
                "critic_uam/update_mode_simple_ascent": 1.0,
                "critic_uam/sample_conflict_fraction": sample_harmful_fraction,
                "critic_uam/sample_conflict_count": sample_conflict_count,
                "critic_uam/sample_cosine_mean": sample_cosine_mean,
                "critic_uam/sample_cosine_min": sample_cosine_min,
                "critic_uam/sample_cosine_max": sample_cosine_max,
            }

        def critic_uam_loss(
            params: FrozenDict,
        ) -> tuple[
            Float[Array, ""],
            tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""], Float[Array, ""]],
        ]:
            perturbed_params = self._tree_add(params, delta)
            active_loss_perturbed, active_q_perturbed = self._critic_loss_on_batch(
                perturbed_params,
                active_batch,
                active_alpha_vals,
                outer_active_key,
                active_task_weights,
                active_critic_scales,
                active_target_means,
                active_target_stds,
            )
            learned_retain_loss = jnp.asarray(0.0, dtype=jnp.float32)
            learned_q_perturbed = jnp.asarray(jnp.nan, dtype=jnp.float32)
            if self.critic_uam_beta_l > 0.0:
                learned_retain_loss, learned_q_perturbed = self._critic_loss_on_batch(
                    perturbed_params,
                    learned_batch,
                    learned_alpha_vals,
                    outer_learned_key,
                    learned_task_weights,
                    learned_critic_scales,
                    learned_target_means,
                    learned_target_stds,
                )
            total_loss = active_loss_perturbed + self.critic_uam_beta_l * learned_retain_loss
            return total_loss, (
                active_loss_perturbed,
                learned_retain_loss,
                active_q_perturbed,
                learned_q_perturbed,
            )

        (critic_uam_loss_value, uam_aux), critic_uam_grads = jax.value_and_grad(
            critic_uam_loss, has_aux=True
        )(self.critic.params)
        (
            loss_active_perturbed,
            loss_learned_retain,
            q_active_perturbed,
            q_learned_perturbed,
        ) = uam_aux

        critic = self.critic.apply_gradients(
            grads=critic_uam_grads,
            optimizer_extra_args={
                "task_losses": critic_uam_loss_value,
                "key": optimizer_key,
            },
        )
        critic = critic.replace(
            target_params=optax.incremental_update(
                critic.params,
                critic.target_params,  # pyright: ignore [reportArgumentType]
                self.tau,
            )
        )
        return self.replace(
            critic=critic,
            key=key,
            critic_uam_harm_norm_ema=harm_norm_ema,
        ), {
            "critic_uam/enabled": 1.0,
            "critic_uam/applied": 1.0,
            "critic_uam/fallback_standard_update": 0.0,
            "critic_uam/loss_active": loss_active,
            "critic_uam/loss_learned": loss_learned,
            "critic_uam/loss_active_perturbed": loss_active_perturbed,
            "critic_uam/loss_learned_retain": loss_learned_retain,
            "critic_uam/loss_total": critic_uam_loss_value,
            "critic_uam/cosine_active_learned": cosine_active_learned,
            "critic_uam/norm_active": norm_active,
            "critic_uam/norm_learned": norm_learned,
            "critic_uam/norm_harm": harm_norm,
            "critic_uam/norm_delta": delta_norm,
            "critic_uam/harm_norm_ema": harm_norm_ema,
            "critic_uam/q_active_mean": q_active_mean,
            "critic_uam/q_learned_mean": q_learned_mean,
            "critic_uam/q_active_perturbed": q_active_perturbed,
            "critic_uam/q_learned_perturbed": q_learned_perturbed,
            "critic_uam/sample_level": float(self.critic_uam_sample_level),
            "critic_uam/update_mode_simple_ascent": 0.0,
            "critic_uam/sample_conflict_fraction": sample_harmful_fraction,
            "critic_uam/sample_conflict_count": sample_conflict_count,
            "critic_uam/sample_cosine_mean": sample_cosine_mean,
            "critic_uam/sample_cosine_min": sample_cosine_min,
            "critic_uam/sample_cosine_max": sample_cosine_max,
        }

    def update_qmin_critic(
        self,
        data: ReplayBufferSamples,
        sample_weight: float,
    ) -> tuple[Self, LogDict]:
        key = self.key

        def qmin_loss(params: FrozenDict) -> tuple[Float[Array, ""], Float[Array, ""]]:
            q_pred = self.critic.apply_fn(params, data.observations, data.actions)
            q_pred = self._clip_q_values(q_pred)
            positive_q = jax.nn.relu(q_pred)
            loss = sample_weight * positive_q.mean()
            return loss, q_pred.mean()

        (qmin_loss_value, q_values_mean), critic_grads = jax.value_and_grad(
            qmin_loss, has_aux=True
        )(self.critic.params)
        key, optimizer_key = jax.random.split(key)
        critic = self.critic.apply_gradients(
            grads=critic_grads,
            optimizer_extra_args={
                "task_losses": qmin_loss_value,
                "key": optimizer_key,
            },
        )
        critic = critic.replace(
            target_params=optax.incremental_update(
                critic.params,
                critic.target_params,  # pyright: ignore [reportArgumentType]
                self.tau,
            )
        )
        flat_grads, _ = flatten_util.ravel_pytree(critic_grads)

        return self.replace(critic=critic, key=key), {
            "unlearning/applied": jnp.asarray(1.0, dtype=jnp.float32),
            "unlearning/qmin_applied": jnp.asarray(1.0, dtype=jnp.float32),
            "unlearning/grad_ascent_applied": jnp.asarray(0.0, dtype=jnp.float32),
            "unlearning/weight": jnp.asarray(sample_weight, dtype=jnp.float32),
            "unlearning/forget_q_mean": q_values_mean,
            "unlearning/qmin_loss": qmin_loss_value,
            "unlearning/critic_grad_magnitude": jnp.linalg.norm(flat_grads),
        }

    def apply_partial_unlearning(
        self,
        forget_batch: ReplayBufferSamples,
    ) -> tuple[Self, LogDict]:
        if self.unlearning_mode == "none":
            return self, {
                "unlearning/applied": jnp.asarray(0.0, dtype=jnp.float32),
                "unlearning/qmin_applied": jnp.asarray(0.0, dtype=jnp.float32),
                "unlearning/grad_ascent_applied": jnp.asarray(0.0, dtype=jnp.float32),
            }

        forget_task_ids = forget_batch.observations[..., -self.num_tasks :]
        forget_alpha_vals = self.alpha.apply_fn(self.alpha.params, forget_task_ids)
        forget_weights = -jnp.ones_like(forget_batch.rewards) * self.unlearning_weight

        if self.unlearning_mode == "q_min":
            return self.update_qmin_critic(forget_batch, self.unlearning_weight)

        next_self = self
        logs: LogDict = {
            "unlearning/applied": jnp.asarray(1.0, dtype=jnp.float32),
            "unlearning/qmin_applied": jnp.asarray(0.0, dtype=jnp.float32),
            "unlearning/grad_ascent_applied": jnp.asarray(1.0, dtype=jnp.float32),
            "unlearning/weight": jnp.asarray(self.unlearning_weight, dtype=jnp.float32),
        }

        if self.unlearning_mode == "actor_critic_grad_ascent":
            next_self, critic_logs = next_self.update_critic(
                forget_batch,
                forget_alpha_vals,
                task_weights=forget_weights,
            )
            logs["unlearning/critic_ascent_loss"] = critic_logs["losses/qf_loss"]
            logs["unlearning/critic_ascent_q_mean"] = critic_logs["losses/qf_values"]
            logs["unlearning/critic_grad_magnitude"] = critic_logs[
                "metrics/critic_grad_magnitude"
            ]

        next_self, _, actor_logs = next_self.update_actor(
            forget_batch,
            forget_alpha_vals,
            task_weights=forget_weights,
        )
        logs["unlearning/actor_ascent_loss"] = actor_logs["losses/actor_loss"]
        logs["unlearning/actor_grad_magnitude"] = actor_logs[
            "metrics/actor_grad_magnitude"
        ]

        return next_self, logs

    @partial(jax.jit, static_argnames=("log_task_metrics",))
    def _update_inner(
        self, data: ReplayBufferSamples, log_task_metrics: bool
    ) -> tuple[Self, LogDict]:
        task_ids = data.observations[..., -self.num_tasks :]

        base_alpha_vals = self.alpha.apply_fn(self.alpha.params, task_ids)
        exploration_task_multipliers = self._get_adv_exploration_task_multipliers()
        exploration_batch_multipliers = task_ids @ exploration_task_multipliers.reshape(
            -1, 1
        )
        offpolicy_improve_task_multipliers = (
            self._get_offpolicy_improve_task_multipliers()
        )
        offpolicy_improve_batch_multipliers = task_ids @ offpolicy_improve_task_multipliers.reshape(
            -1, 1
        )
        trap_rescue_task_multipliers = self._get_trap_rescue_task_multipliers()
        trap_rescue_batch_multipliers = task_ids @ trap_rescue_task_multipliers.reshape(
            -1, 1
        )
        alpha_vals = base_alpha_vals
        if self._uses_adv_exploration_alpha():
            alpha_vals = alpha_vals * exploration_batch_multipliers
        if self._uses_offpolicy_improve_alpha():
            alpha_vals = alpha_vals * offpolicy_improve_batch_multipliers
        if self._uses_trap_rescue_alpha():
            alpha_vals = alpha_vals * trap_rescue_batch_multipliers
        base_task_weights = (
            extract_task_weights(self.alpha.params, task_ids)
            if self.use_task_weights
            else None
        )

        bc_policy_task_mask = self._get_bc_policy_task_mask()
        solved_batch_mask = task_ids @ bc_policy_task_mask.reshape(-1, 1)
        unsolved_batch_weights = 1.0 - solved_batch_mask
        critic_mask_weights = 1.0 - solved_batch_mask + (
            solved_batch_mask * self.solved_critic_weight
        )

        actor_update_weights = unsolved_batch_weights if self.dual_actor_enabled else None
        critic_update_weights = critic_mask_weights if self.dual_actor_enabled else None
        alpha_update_weights = unsolved_batch_weights if self.dual_actor_enabled else None

        if self._uses_trap_rescue_actor_weight():
            actor_update_weights = (
                trap_rescue_batch_multipliers
                if actor_update_weights is None
                else actor_update_weights * trap_rescue_batch_multipliers
            )
        if self._uses_offpolicy_improve_actor_weight():
            actor_update_weights = (
                offpolicy_improve_batch_multipliers
                if actor_update_weights is None
                else actor_update_weights * offpolicy_improve_batch_multipliers
            )

        if base_task_weights is not None:
            actor_update_weights = (
                base_task_weights
                if actor_update_weights is None
                else actor_update_weights * base_task_weights
            )
            critic_update_weights = (
                base_task_weights
                if critic_update_weights is None
                else critic_update_weights * base_task_weights
            )

        grad_damping_task_weights = jnp.ones((self.num_tasks,), dtype=jnp.float32)
        grad_damping_batch_weights = None
        if self.task_state_grad_damping_enabled:
            task_return_range = jnp.maximum(
                self.train_return_best_by_task - self.train_return_worst_by_task, 1.0
            )
            task_level = jnp.clip(
                (self.train_return_ema_by_task - self.train_return_worst_by_task)
                / task_return_range,
                0.0,
                1.0,
            )
            grad_damping_task_weights = jnp.clip(
                jnp.power(1.0 - task_level, self.task_state_grad_damping_power),
                a_min=self.task_state_grad_damping_min_weight,
                a_max=1.0,
            )
            grad_damping_batch_weights = task_ids @ grad_damping_task_weights.reshape(-1, 1)
            actor_update_weights = (
                grad_damping_batch_weights
                if actor_update_weights is None
                else actor_update_weights * grad_damping_batch_weights
            )

        actor_update_weights = self._normalize_batch_weights(actor_update_weights)
        critic_update_weights = self._normalize_batch_weights(critic_update_weights)
        alpha_update_weights = self._normalize_batch_weights(alpha_update_weights)

        actor_data = critic_data = data
        actor_alpha_vals = critic_alpha_vals = alpha_vals
        actor_task_weights = actor_update_weights
        critic_task_weights = critic_update_weights
        critic_scales = split_critic_scales = None
        state_adv_weight_logs: LogDict = {}
        adv_std_probe_logs: LogDict = {}
        offpolicy_improve_logs: LogDict = {}
        trap_rescue_logs: LogDict = {}
        critic_gini_logs: LogDict = {}
        td_error_weight_logs: LogDict = {}
        q_gap_weight_logs: LogDict = {}
        adaptive_sampling_logs: LogDict = {}
        xtd_predictor_logs: LogDict = {}
        rollout_unlearning_logs: LogDict = {}
        actor_target_means = actor_target_stds = None
        critic_target_means = critic_target_stds = None
        split_target_means = split_target_stds = None
        split_xtd_predictions = split_td_error_targets = None
        alpha_val_indices = None
        split_advantages = None

        if (
            self.split_critic_losses
            or self.split_actor_losses
            or self._uses_batch_scale_method()
            or self._uses_target_stats()
            or self._uses_gradient_balancing()
            or self._uses_critic_gini_balancing()
            or self._uses_adv_std_probe()
            or self._uses_within_task_td_weighting()
            or self._uses_within_task_q_gap_weighting()
            or self._uses_xtd_predictor()
            or self._uses_rollout_bias_unlearning()
            or log_task_metrics
        ):
            split_data, _ = self.split_data_by_tasks(data, task_ids)
            split_alpha_vals, alpha_val_indices = self.split_data_by_tasks(
                alpha_vals, task_ids
            )
            split_actor_task_weights, _ = (
                self.split_data_by_tasks(actor_update_weights, task_ids)
                if actor_update_weights is not None
                else (None, None)
            )
            split_critic_task_weights, _ = (
                self.split_data_by_tasks(critic_update_weights, task_ids)
                if critic_update_weights is not None
                else (None, None)
            )

            if self._uses_target_stats():
                current_target_means, current_target_stds = (
                    self._current_critic_target_stats()
                )
                actor_target_means = critic_target_means = (
                    task_ids @ current_target_means.reshape(-1, 1)
                )
                actor_target_stds = critic_target_stds = (
                    task_ids @ current_target_stds.reshape(-1, 1)
                )
                split_target_means = current_target_means.reshape(self.num_tasks, 1, 1)
                split_target_stds = current_target_stds.reshape(self.num_tasks, 1, 1)
                batch_targets, key = self._compute_batch_targets(
                    split_data,
                    split_alpha_vals,
                    self.key,
                    split_target_means,
                    split_target_stds,
                )
                self = self.replace(key=key)
                self, critic_target_logs = self._update_critic_target_stats(
                    batch_targets
                )
            else:
                critic_target_logs = {}

            if self._uses_xtd_predictor():
                self, split_xtd_predictions, split_td_error_targets, xtd_predictor_logs, key = (
                    self.update_xtd_predictor(
                        split_data,
                        split_alpha_vals,
                        split_target_means,
                        split_target_stds,
                        self.key,
                    )
                )
                self = self.replace(key=key)

            if self._uses_batch_scale_method():
                batch_scales, key = self._compute_batch_critic_scales(
                    split_data,
                    split_alpha_vals,
                    self.key,
                )
                self = self.replace(key=key)
                self, effective_scales, critic_scale_logs = (
                    self._update_critic_scale_ema(batch_scales)
                )
                critic_scales = task_ids @ effective_scales.reshape(-1, 1)
                split_critic_scales = effective_scales.reshape(self.num_tasks, 1, 1)

                if self._uses_state_adv_weighting():
                    assert alpha_val_indices is not None
                    split_advantages, key = self._compute_split_advantages(
                        split_data,
                        split_alpha_vals,
                        self.key,
                    )
                    self = self.replace(key=key)
                    split_state_adv_weights = self._compute_split_state_adv_weights(
                        split_advantages,
                        effective_scales,
                    )
                    assert split_state_adv_weights is not None
                    state_adv_weights = self.unsplit_data_by_tasks(
                        split_state_adv_weights,
                        alpha_val_indices,
                    )
                    critic_update_weights = (
                        state_adv_weights
                        if critic_update_weights is None
                        else critic_update_weights * state_adv_weights
                    )
                    split_critic_task_weights = (
                        split_state_adv_weights
                        if split_critic_task_weights is None
                        else split_critic_task_weights * split_state_adv_weights
                    )
                    critic_update_weights = self._normalize_batch_weights(
                        critic_update_weights
                    )
                    split_critic_task_weights = self._normalize_batch_weights(
                        split_critic_task_weights
                    )
                    critic_task_weights = critic_update_weights
                    state_adv_weight_logs = {
                        "state_adv_weight/enabled": 1.0,
                        "state_adv_weight/batch_mean": state_adv_weights.mean(),
                        "state_adv_weight/batch_min": state_adv_weights.min(),
                        "state_adv_weight/batch_max": state_adv_weights.max(),
                    }
            else:
                critic_scale_logs = {}

            if self._uses_within_task_td_weighting():
                td_weight_signal = None
                td_weight_active = True
                task_weight_boost = None
                td_weight_task_boost_logs: LogDict = {}
                if self._uses_xtd_predictor_for_td_weighting():
                    td_weight_signal = split_xtd_predictions
                    td_weight_active = self._xtd_predictor_is_active()
                if self._uses_xtd_dispersion_weighting():
                    task_weight_boost, xtd_dispersion_logs = (
                        self._compute_xtd_dispersion_boost()
                    )
                    td_weight_task_boost_logs = {
                        key.replace(
                            "xtd_dispersion/",
                            "td_weight_dispersion/",
                        ): value
                        for key, value in xtd_dispersion_logs.items()
                    }
                elif self._uses_xtd_task_conditioned_td_weighting():
                    task_weight_boost, xtd_task_boost_logs = (
                        self._compute_xtd_task_balance_boost()
                    )
                    td_weight_task_boost_logs = {
                        key.replace(
                            "xtd_task_balance/",
                            "td_weight_task_boost/",
                        ): value
                        for key, value in xtd_task_boost_logs.items()
                    }
                split_td_error_weights, td_error_weight_logs, key = (
                    self._compute_split_td_error_importance_weights(
                        split_data,
                        split_alpha_vals,
                        split_target_means,
                        split_target_stds,
                        self.key,
                        td_weight_signal=td_weight_signal,
                        raw_td_errors=split_td_error_targets,
                        weighting_active=td_weight_active,
                        task_weight_boost=task_weight_boost,
                    )
                )
                td_error_weight_logs |= td_weight_task_boost_logs
                self = self.replace(key=key)
                td_error_batch_weights = self.unsplit_data_by_tasks(
                    split_td_error_weights,
                    alpha_val_indices,
                )
                critic_update_weights = (
                    td_error_batch_weights
                    if critic_update_weights is None
                    else critic_update_weights * td_error_batch_weights
                )
                split_critic_task_weights = (
                    split_td_error_weights
                    if split_critic_task_weights is None
                    else split_critic_task_weights * split_td_error_weights
                )
                critic_update_weights = self._normalize_batch_weights(
                    critic_update_weights
                )
                split_critic_task_weights = self._normalize_batch_weights(
                    split_critic_task_weights
                )
                critic_task_weights = critic_update_weights

            if self._uses_within_task_q_gap_weighting():
                split_q_gap_weights, q_gap_weight_logs, key = (
                    self._compute_split_hard_q_gap_importance_weights(
                        split_data,
                        split_alpha_vals,
                        split_target_means,
                        split_target_stds,
                        self.key,
                    )
                )
                self = self.replace(key=key)
                q_gap_batch_weights = self.unsplit_data_by_tasks(
                    split_q_gap_weights,
                    alpha_val_indices,
                )
                critic_update_weights = (
                    q_gap_batch_weights
                    if critic_update_weights is None
                    else critic_update_weights * q_gap_batch_weights
                )
                split_critic_task_weights = (
                    split_q_gap_weights
                    if split_critic_task_weights is None
                    else split_critic_task_weights * split_q_gap_weights
                )
                critic_update_weights = self._normalize_batch_weights(
                    critic_update_weights
                )
                split_critic_task_weights = self._normalize_batch_weights(
                    split_critic_task_weights
                )
                critic_task_weights = critic_update_weights

            if self._uses_useful_fraction_tracking():
                useful_fraction, useful_score_mean, key = (
                    self._compute_split_adaptive_useful_signal_stats(
                        split_data,
                        split_alpha_vals,
                        split_target_means,
                        split_target_stds,
                        self.key,
                    )
                )
                self = self.replace(key=key)
                self, adaptive_sampling_logs = self._update_adaptive_useful_fraction_ema(
                    useful_fraction,
                    useful_score_mean,
                )

            if (
                self._uses_adv_std_probe()
                or self._uses_offpolicy_improve_alpha()
                or self._uses_offpolicy_improve_noise()
                or self._uses_offpolicy_improve_actor_weight()
                or self._uses_internal_learned_partition()
            ) and split_advantages is None:
                split_advantages, key = self._compute_split_advantages(
                    split_data,
                    split_alpha_vals,
                    self.key,
                )
                self = self.replace(key=key)

            if self._uses_adv_std_probe():
                if split_advantages is None:
                    split_advantages, key = self._compute_split_advantages(
                        split_data,
                        split_alpha_vals,
                        self.key,
                    )
                    self = self.replace(key=key)
                split_soft_q_gap, split_hard_q_gap, split_entropy_bonus, key = (
                    self._compute_split_q_gap_components(
                        split_data,
                        split_alpha_vals,
                        self.key,
                    )
                )
                self = self.replace(key=key)
                adv_std_probe_logs = self._compute_adv_std_probe_logs(
                    split_soft_q_gap,
                    split_hard_q_gap,
                    split_entropy_bonus,
                )

            if (
                self._uses_offpolicy_improve_alpha()
                or self._uses_offpolicy_improve_noise()
                or self._uses_offpolicy_improve_actor_weight()
                or self._uses_internal_learned_partition()
            ):
                assert split_advantages is not None
                assert split_critic_scales is not None
                batch_improve_scores = self._compute_offpolicy_improve_batch_scores(
                    split_advantages,
                    split_critic_scales.reshape(self.num_tasks),
                )
                self, _, batch_offpolicy_logs = self._update_offpolicy_improve_ema(
                    batch_improve_scores
                )
                offpolicy_improve_logs |= batch_offpolicy_logs

            if self._uses_critic_gini_balancing() or self._uses_xtd_hard_replay():
                batch_proxies, key = self._compute_split_critic_contribution_proxies(
                    split_data,
                    split_alpha_vals,
                    split_critic_task_weights,
                    split_critic_scales,
                    split_target_means,
                    split_target_stds,
                    self.key,
                )
                self = self.replace(key=key)
                if self._uses_xtd_hard_replay() and not self._uses_critic_gini_balancing():
                    self, _, hard_replay_share_logs = self._update_critic_task_share_ema(
                        batch_proxies
                    )
                    adaptive_sampling_logs |= hard_replay_share_logs

            if self._uses_critic_gini_balancing():
                self, critic_gini_task_weights, critic_gini_logs = (
                    self._compute_critic_gini_weights(batch_proxies)
                )
                critic_gini_batch_weights = (
                    task_ids @ critic_gini_task_weights.reshape(-1, 1)
                )
                critic_update_weights = (
                    critic_gini_batch_weights
                    if critic_update_weights is None
                    else critic_update_weights * critic_gini_batch_weights
                )
                split_critic_task_weights = (
                    critic_gini_task_weights.reshape(self.num_tasks, 1, 1)
                    if split_critic_task_weights is None
                    else split_critic_task_weights
                    * critic_gini_task_weights.reshape(self.num_tasks, 1, 1)
                )
                critic_update_weights = self._normalize_batch_weights(
                    critic_update_weights
                )
                split_critic_task_weights = self._normalize_batch_weights(
                    split_critic_task_weights
                )
                critic_task_weights = critic_update_weights

            task_metric_logs = {}
            if log_task_metrics:
                task_metric_logs, key = self._compute_task_metric_logs(
                    split_data,
                    split_alpha_vals,
                    split_critic_task_weights,
                    split_critic_scales,
                    split_target_means,
                    split_target_stds,
                    self.key,
                    log_task_metrics,
                )
                self = self.replace(key=key)

            if self.split_critic_losses:
                critic_data = split_data
                critic_alpha_vals = split_alpha_vals
                critic_task_weights = split_critic_task_weights
                critic_scales = split_critic_scales
                critic_target_means = split_target_means
                critic_target_stds = split_target_stds

            if self._uses_gradient_balancing():
                critic_data = split_data
                critic_alpha_vals = split_alpha_vals
                critic_task_weights = split_critic_task_weights
                critic_scales = split_critic_scales
                critic_target_means = split_target_means
                critic_target_stds = split_target_stds

            if self.split_actor_losses:
                actor_data = split_data
                actor_alpha_vals = split_alpha_vals
                actor_task_weights = split_actor_task_weights
                actor_target_means = split_target_means
                actor_target_stds = split_target_stds
        else:
            critic_scale_logs = {}
            critic_target_logs = {}
            task_metric_logs = {}

        self, critic_logs = self.update_critic(
            critic_data,
            critic_alpha_vals,
            critic_task_weights,
            critic_scales,
            critic_target_means,
            critic_target_stds,
        )
        self, log_probs, actor_logs = self.update_actor(
            actor_data,
            actor_alpha_vals,
            actor_task_weights,
            actor_target_means,
            actor_target_stds,
        )
        if self._uses_rollout_bias_unlearning():
            self, rollout_unlearning_logs, key = (
                self._compute_rollout_bias_unlearning_update(
                    split_data,
                    split_alpha_vals,
                    split_actor_task_weights,
                    split_target_means,
                    split_target_stds,
                    self.key,
                )
            )
            self = self.replace(key=key)
        if self.split_actor_losses:
            assert alpha_val_indices is not None
            log_probs = self.unsplit_data_by_tasks(log_probs, alpha_val_indices)
        self, alpha_logs = self.update_alpha(log_probs, task_ids, alpha_update_weights)

        dual_actor_logs: LogDict = {}
        if self.dual_actor_enabled:
            manual_bc_task_mask = self._get_manual_bc_task_mask()
            bc_target_task_mask = self._get_bc_target_task_mask()
            dual_actor_logs = {
                "dual_actor/num_solved_tasks_current": self.solved_task_mask.sum(),
                "dual_actor/num_manual_bc_tasks_current": manual_bc_task_mask.sum(),
                "dual_actor/num_bc_target_tasks_current": bc_target_task_mask.sum(),
                "dual_actor/num_bc_policy_tasks_current": bc_policy_task_mask.sum(),
                "dual_actor/num_bc_ready_tasks_current": self._get_bc_ready_task_mask().sum(),
                "dual_actor/solved_batch_fraction": solved_batch_mask.mean(),
                "dual_actor/unsolved_actor_weight_mean": unsolved_batch_weights.mean(),
                "dual_actor/critic_weight_mean": critic_mask_weights.mean(),
            }
            dual_actor_logs |= {
                f"dual_actor/task_manual_bc_{task_idx}": manual_bc_task_mask[task_idx]
                for task_idx in range(self.num_tasks)
            }
            dual_actor_logs |= {
                f"dual_actor/task_bc_target_{task_idx}": bc_target_task_mask[task_idx]
                for task_idx in range(self.num_tasks)
            }
            dual_actor_logs |= {
                f"dual_actor/task_bc_policy_{task_idx}": bc_policy_task_mask[task_idx]
                for task_idx in range(self.num_tasks)
            }

        exploration_noise_scales = jnp.clip(
            jnp.maximum(exploration_batch_multipliers - 1.0, 0.0)
            * self.adv_exploration_noise_scale,
            a_min=0.0,
            a_max=self.adv_exploration_noise_clip,
        )
        rescue_noise_scales = jnp.clip(
            jnp.maximum(trap_rescue_batch_multipliers - 1.0, 0.0)
            * self.trap_rescue_noise_scale,
            a_min=0.0,
            a_max=self.trap_rescue_noise_clip,
        )
        offpolicy_improve_noise_scales = jnp.clip(
            jnp.maximum(offpolicy_improve_batch_multipliers - 1.0, 0.0)
            * self.offpolicy_improve_noise_scale,
            a_min=0.0,
            a_max=self.offpolicy_improve_noise_clip,
        )
        adv_exploration_logs: LogDict = {}
        if self.adv_exploration_mode != "none":
            adv_exploration_logs = {
                "adv_explore/enabled": 1.0,
                "adv_explore/uses_alpha": float(self._uses_adv_exploration_alpha()),
                "adv_explore/uses_noise": float(self._uses_adv_exploration_noise()),
                "adv_explore/task_multiplier_mean": exploration_task_multipliers.mean(),
                "adv_explore/task_multiplier_min": exploration_task_multipliers.min(),
                "adv_explore/task_multiplier_max": exploration_task_multipliers.max(),
                "adv_explore/batch_multiplier_mean": exploration_batch_multipliers.mean(),
                "adv_explore/base_alpha_mean": base_alpha_vals.mean(),
                "adv_explore/effective_alpha_mean": alpha_vals.mean(),
                "adv_explore/rollout_noise_scale_mean": exploration_noise_scales.mean(),
                "adv_explore/rollout_noise_scale_max": exploration_noise_scales.max(),
            }
            adv_exploration_logs |= {
                f"adv_explore/task_multiplier_{task_idx}": exploration_task_multipliers[
                    task_idx
                ]
                for task_idx in range(self.num_tasks)
            }
        if (
            self._uses_offpolicy_improve_alpha()
            or self._uses_offpolicy_improve_noise()
            or self._uses_offpolicy_improve_actor_weight()
        ):
            offpolicy_improve_logs |= {
                "offpolicy_improve/enabled": 1.0,
                "offpolicy_improve/uses_alpha": float(
                    self._uses_offpolicy_improve_alpha()
                ),
                "offpolicy_improve/uses_noise": float(
                    self._uses_offpolicy_improve_noise()
                ),
                "offpolicy_improve/uses_actor_weight": float(
                    self._uses_offpolicy_improve_actor_weight()
                ),
                "offpolicy_improve/task_multiplier_mean": offpolicy_improve_task_multipliers.mean(),
                "offpolicy_improve/task_multiplier_min": offpolicy_improve_task_multipliers.min(),
                "offpolicy_improve/task_multiplier_max": offpolicy_improve_task_multipliers.max(),
                "offpolicy_improve/batch_multiplier_mean": offpolicy_improve_batch_multipliers.mean(),
                "offpolicy_improve/batch_multiplier_min": offpolicy_improve_batch_multipliers.min(),
                "offpolicy_improve/batch_multiplier_max": offpolicy_improve_batch_multipliers.max(),
                "offpolicy_improve/base_alpha_mean": base_alpha_vals.mean(),
                "offpolicy_improve/effective_alpha_mean": alpha_vals.mean(),
                "offpolicy_improve/rollout_noise_scale_mean": offpolicy_improve_noise_scales.mean(),
                "offpolicy_improve/rollout_noise_scale_max": offpolicy_improve_noise_scales.max(),
                "offpolicy_improve/final_actor_weight_mean": (
                    actor_task_weights.mean()
                    if actor_task_weights is not None
                    else jnp.asarray(1.0, dtype=jnp.float32)
                ),
                "offpolicy_improve/final_actor_weight_min": (
                    actor_task_weights.min()
                    if actor_task_weights is not None
                    else jnp.asarray(1.0, dtype=jnp.float32)
                ),
                "offpolicy_improve/final_actor_weight_max": (
                    actor_task_weights.max()
                    if actor_task_weights is not None
                    else jnp.asarray(1.0, dtype=jnp.float32)
                ),
            }
            offpolicy_improve_logs |= {
                f"offpolicy_improve/task_multiplier_{task_idx}": offpolicy_improve_task_multipliers[
                    task_idx
                ]
                for task_idx in range(self.num_tasks)
            }
        if (
            self._uses_trap_rescue_alpha()
            or self._uses_trap_rescue_noise()
            or self._uses_trap_rescue_actor_weight()
        ):
            trap_rescue_logs |= {
                "trap_rescue/enabled": 1.0,
                "trap_rescue/uses_alpha": float(self._uses_trap_rescue_alpha()),
                "trap_rescue/uses_noise": float(self._uses_trap_rescue_noise()),
                "trap_rescue/uses_actor_weight": float(
                    self._uses_trap_rescue_actor_weight()
                ),
                "trap_rescue/task_multiplier_mean": trap_rescue_task_multipliers.mean(),
                "trap_rescue/task_multiplier_min": trap_rescue_task_multipliers.min(),
                "trap_rescue/task_multiplier_max": trap_rescue_task_multipliers.max(),
                "trap_rescue/batch_multiplier_mean": trap_rescue_batch_multipliers.mean(),
                "trap_rescue/batch_multiplier_min": trap_rescue_batch_multipliers.min(),
                "trap_rescue/batch_multiplier_max": trap_rescue_batch_multipliers.max(),
                "trap_rescue/base_alpha_mean": base_alpha_vals.mean(),
                "trap_rescue/effective_alpha_mean": alpha_vals.mean(),
                "trap_rescue/rollout_noise_scale_mean": rescue_noise_scales.mean(),
                "trap_rescue/rollout_noise_scale_max": rescue_noise_scales.max(),
                "trap_rescue/final_actor_weight_mean": (
                    actor_task_weights.mean()
                    if actor_task_weights is not None
                    else jnp.asarray(1.0, dtype=jnp.float32)
                ),
                "trap_rescue/final_actor_weight_min": (
                    actor_task_weights.min()
                    if actor_task_weights is not None
                    else jnp.asarray(1.0, dtype=jnp.float32)
                ),
                "trap_rescue/final_actor_weight_max": (
                    actor_task_weights.max()
                    if actor_task_weights is not None
                    else jnp.asarray(1.0, dtype=jnp.float32)
                ),
            }
            trap_rescue_logs |= {
                f"trap_rescue/task_multiplier_{task_idx}": trap_rescue_task_multipliers[
                    task_idx
                ]
                for task_idx in range(self.num_tasks)
            }

        # HACK: PCGrad logs
        assert isinstance(self.critic.opt_state, tuple)
        assert isinstance(self.actor.opt_state, tuple)
        critic_optim_logs = (
            {
                f"metrics/critic_{key}": value
                for key, value in self.critic.opt_state[0]._asdict().items()
            }
            if isinstance(self.critic.opt_state[0], PCGradState)
            else {}
        )
        actor_optim_logs = (
            {
                f"metrics/actor_{key}": value
                for key, value in self.actor.opt_state[0]._asdict().items()
            }
            if isinstance(self.actor.opt_state[0], PCGradState)
            else {}
        )

        grad_damping_logs: LogDict = {}
        if self.task_state_grad_damping_enabled:
            grad_damping_logs = {
                "task_state/grad_damping_enabled": jnp.asarray(1.0, dtype=jnp.float32),
                "task_state/grad_damping_power": jnp.asarray(self.task_state_grad_damping_power, dtype=jnp.float32),
                "task_state/grad_damping_min_weight": jnp.asarray(self.task_state_grad_damping_min_weight, dtype=jnp.float32),
                "task_state/grad_damping_task_weight_mean": grad_damping_task_weights.mean(),
                "task_state/grad_damping_task_weight_min": grad_damping_task_weights.min(),
                "task_state/grad_damping_task_weight_max": grad_damping_task_weights.max(),
                "task_state/grad_damping_batch_weight_mean": (
                    grad_damping_batch_weights.mean()
                    if grad_damping_batch_weights is not None
                    else jnp.asarray(1.0, dtype=jnp.float32)
                ),
            }
            grad_damping_logs |= {
                f"task_state/grad_damping_task_weight_{task_idx}": grad_damping_task_weights[task_idx]
                for task_idx in range(self.num_tasks)
            }

        return self, {
            **critic_logs,
            **actor_logs,
            **alpha_logs,
            **critic_scale_logs,
            **critic_target_logs,
            **task_metric_logs,
            **dual_actor_logs,
            **adv_exploration_logs,
            **offpolicy_improve_logs,
            **trap_rescue_logs,
            **state_adv_weight_logs,
            **xtd_predictor_logs,
            **rollout_unlearning_logs,
            **td_error_weight_logs,
            **q_gap_weight_logs,
            **adaptive_sampling_logs,
            **grad_damping_logs,
            **critic_gini_logs,
            **adv_std_probe_logs,
            **critic_optim_logs,
            **actor_optim_logs,
        }

    @override
    def update(
        self, data: ReplayBufferSamples, log_task_metrics: bool = False
    ) -> tuple[Self, LogDict]:
        return self._update_inner(data, log_task_metrics)

    @override
    def update_with_success_buffer(
        self,
        data: ReplayBufferSamples,
        success_buffer: ReplayBuffer | None,
        replay_buffer: MultiTaskReplayBuffer | ReplayBuffer | None = None,
        log_task_metrics: bool = False,
    ) -> tuple[Self, LogDict]:
        self, logs = self._update_inner(data, log_task_metrics)
        learned_task_indices = np.flatnonzero(
            np.asarray(jax.device_get(self._get_learned_task_mask() > 0.5), dtype=bool)
        )
        bc_target_task_indices = np.flatnonzero(
            np.asarray(jax.device_get(self._get_bc_target_task_mask() > 0.5), dtype=bool)
        )
        bc_policy_task_indices = np.flatnonzero(
            np.asarray(jax.device_get(self._get_bc_policy_task_mask() > 0.5), dtype=bool)
        )
        active_task_indices = np.flatnonzero(
            np.asarray(jax.device_get(self._get_active_task_mask() > 0.5), dtype=bool)
        )
        logs["partition/num_learned_tasks_current"] = float(learned_task_indices.size)
        logs["partition/num_bc_target_tasks_current"] = float(
            bc_target_task_indices.size
        )
        logs["partition/num_bc_policy_tasks_current"] = float(
            bc_policy_task_indices.size
        )
        logs["partition/num_active_tasks_current"] = float(active_task_indices.size)
        logs["single_task_focus/enabled"] = float(self.single_task_focus_enabled)
        logs["single_task_focus/active_current"] = float(self.single_task_focus_active)
        logs["single_task_focus/task_idx"] = float(self.single_task_focus_task_idx)

        bc_update_applied = False
        if self.dual_actor_enabled and success_buffer is not None:
            success_buffer_size = (
                success_buffer.capacity if success_buffer.full else success_buffer.pos
            )
            logs["dual_actor/success_buffer_size"] = float(success_buffer_size)

            if success_buffer_size >= self.bc_batch_size:
                success_batch = success_buffer.sample(self.bc_batch_size)
                bc_task_ids = success_batch.observations[..., -self.num_tasks :]
                bc_target_sample_weights = (
                    bc_task_ids @ self._get_bc_target_task_mask().reshape(-1, 1)
                )
                bc_policy_sample_weights = (
                    bc_task_ids @ self._get_bc_policy_task_mask().reshape(-1, 1)
                )
                logs["dual_actor/bc_target_sample_fraction"] = float(
                    jax.device_get((bc_target_sample_weights > 0.5).mean())
                )
                logs["dual_actor/bc_policy_sample_fraction"] = float(
                    jax.device_get((bc_policy_sample_weights > 0.5).mean())
                )
                if float(jax.device_get(bc_target_sample_weights.sum())) >= 1e-6:
                    self, bc_logs = self.update_bc_actor(
                        success_batch, bc_target_sample_weights
                    )
                    logs |= bc_logs
                    logs["dual_actor/bc_update_applied"] = 1.0
                    logs["dual_actor/bc_proxy_fallback_used"] = 0.0
                    bc_update_applied = True

            if (
                not bc_update_applied
                and not self.use_success_only_bc
                and isinstance(replay_buffer, MultiTaskReplayBuffer)
                and bc_target_task_indices.size > 0
            ):
                proxy_batch = self._sample_proxy_bc_batch(
                    replay_buffer, bc_target_task_indices.tolist()
                )
                proxy_weights = jnp.ones_like(proxy_batch.rewards)
                self, bc_logs = self.update_bc_actor(proxy_batch, proxy_weights)
                logs |= bc_logs
                logs["dual_actor/bc_update_applied"] = 1.0
                logs["dual_actor/bc_proxy_fallback_used"] = 1.0
                bc_update_applied = True

        if self.dual_actor_enabled and not bc_update_applied:
            logs["dual_actor/bc_update_applied"] = 0.0
            logs["dual_actor/bc_proxy_fallback_used"] = 0.0

        logs["actor_retention/loss_active"] = logs.get(
            "losses/actor_loss", jnp.asarray(0.0, dtype=jnp.float32)
        )
        logs["actor_retention/loss_bc"] = logs.get(
            "losses/bc_actor_loss", jnp.asarray(0.0, dtype=jnp.float32)
        )

        if (
            replay_buffer is not None
            and isinstance(replay_buffer, MultiTaskReplayBuffer)
            and self.unlearning_mode != "none"
        ):
            unlearning_task_mask = self.get_unlearning_task_mask()
            if unlearning_task_mask is not None:
                unlearning_task_indices = np.flatnonzero(unlearning_task_mask)
                if unlearning_task_indices.size > 0:
                    forget_batch = replay_buffer.sample_from_tasks(
                        unlearning_task_indices.tolist(), self.unlearning_batch_size
                    )
                    self, unlearning_logs = self.apply_partial_unlearning(forget_batch)
                    logs |= unlearning_logs
                    logs["unlearning/num_tasks_current"] = float(
                        unlearning_task_indices.size
                    )
                    logs["unlearning/forget_batch_size"] = float(
                        self.unlearning_batch_size
                    )
                else:
                    logs["unlearning/applied"] = 0.0
                    logs["unlearning/num_tasks_current"] = 0.0
            else:
                logs["unlearning/applied"] = 0.0
                logs["unlearning/num_tasks_current"] = 0.0

        logs["critic_uam/enabled"] = float(self._uses_critic_uam())
        logs["critic_uam/interval"] = float(self.critic_uam_interval)
        logs["critic_uam/learned_task_count"] = float(learned_task_indices.size)
        logs["critic_uam/active_task_count"] = float(active_task_indices.size)
        logs["critic_uam/conflict_mode_projection"] = float(
            self.critic_uam_conflict_mode == "projection"
        )
        logs["critic_uam/sample_level"] = float(self.critic_uam_sample_level)
        logs["critic_uam/update_mode_simple_ascent"] = float(
            self.critic_uam_update_mode == "simple_ascent"
        )
        logs["critic_uam/scope_full"] = float(self.critic_uam_scope == "full")
        if (
            self._uses_critic_uam()
            and isinstance(replay_buffer, MultiTaskReplayBuffer)
            and learned_task_indices.size > 0
            and active_task_indices.size > 0
            and int(jax.device_get(self.critic.step)) % max(self.critic_uam_interval, 1)
            == 0
        ):
            active_batch = replay_buffer.sample_from_tasks(
                active_task_indices.tolist(), self.critic_uam_batch_size
            )
            learned_batch = replay_buffer.sample_from_tasks(
                learned_task_indices.tolist(), self.critic_uam_batch_size
            )
            self, critic_uam_logs = self.apply_critic_uam_unlearning(
                active_batch,
                learned_batch,
            )
            logs |= critic_uam_logs
        elif self._uses_critic_uam():
            logs |= {
                "critic_uam/applied": 0.0,
                "critic_uam/fallback_standard_update": 1.0,
            }

        logs |= {
            "replay_rescue/enabled": float(
                self.replay_rescue_enabled and self._uses_scale_guided_rescue()
            ),
            "replay_rescue/applied": 0.0,
            "replay_rescue/task_count": 0.0,
            "replay_rescue/batch_size": float(self.replay_rescue_batch_size),
        }
        if (
            self.replay_rescue_enabled
            and self._uses_scale_guided_rescue()
            and isinstance(replay_buffer, MultiTaskReplayBuffer)
            and int(jax.device_get(self.critic.step))
            % max(self.replay_rescue_interval, 1)
            == 0
        ):
            replay_rescue_task_multipliers = np.asarray(
                jax.device_get(
                    self._get_inverse_scale_task_multipliers(
                        self.replay_rescue_beta,
                        self.replay_rescue_min_multiplier,
                        self.replay_rescue_max_multiplier,
                    )
                ),
                dtype=np.float32,
            )
            selected_count = min(
                max(self.replay_rescue_task_count, 1),
                replay_rescue_task_multipliers.shape[0],
            )
            selected_indices = np.argsort(-replay_rescue_task_multipliers)[:selected_count]
            try:
                rescue_batch = replay_buffer.sample_top_reward_from_tasks(
                    selected_indices.tolist(),
                    self.replay_rescue_batch_size,
                    top_quantile=self.replay_rescue_top_quantile,
                )
                self, replay_rescue_logs = self.update(
                    rescue_batch,
                    log_task_metrics=False,
                )
                logs["replay_rescue/applied"] = 1.0
                logs["replay_rescue/task_count"] = float(selected_indices.size)
                logs["replay_rescue/top_quantile"] = float(
                    self.replay_rescue_top_quantile
                )
                logs["replay_rescue/task_multiplier_mean"] = float(
                    replay_rescue_task_multipliers[selected_indices].mean()
                )
                logs["replay_rescue/task_multiplier_max"] = float(
                    replay_rescue_task_multipliers[selected_indices].max()
                )
                logs["replay_rescue/batch_reward_mean"] = float(
                    np.asarray(rescue_batch.rewards).mean()
                )
                logs |= {
                    f"replay_rescue/selected_task_{task_idx}": float(
                        task_idx in selected_indices
                    )
                    for task_idx in range(self.num_tasks)
                }
                logs |= {
                    f"replay_rescue_update/{key}": value
                    for key, value in replay_rescue_logs.items()
                }
            except AssertionError as exc:
                logs["replay_rescue/applied"] = 0.0
                logs["replay_rescue/assertion_failure"] = 1.0

        return self, logs
