from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import tyro

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    QValueFunctionConfig,
)
from metaworld_algorithms.config.nn import VanillaNetworkConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.rl import OffPolicyTrainingConfig
from metaworld_algorithms.config.utils import Activation
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import MTSACConfig
from metaworld_algorithms.run import Run


@dataclass(frozen=True)
class Args:
    seed: int = 1
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    data_dir: Path = Path("./run_results")
    resume: bool = False
    run_name: str | None = None
    total_steps: int = int(20e6)
    buffer_size: int = int(1e7)
    batch_size: int = 1000
    warmstart_steps: int = int(4e3)
    evaluation_frequency: int = 200_000 // 500
    vector_strategy: Literal["async", "sync"] = "sync"
    max_grad_norm: float = 1.0
    max_q_value: float | None = 5000
    critic_scale_method: Literal[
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
    ] = "none"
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
    adv_exploration_mode: Literal["none", "alpha", "noise", "alpha_noise"] = "none"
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
    within_task_td_weight_source: Literal["td_error", "xtd_predictor"] = "td_error"
    within_task_td_weight_task_boost_enabled: bool = False
    xtd_predictor_enabled: bool = False
    xtd_predictor_mode: Literal["abs", "signed", "pos"] = "abs"
    xtd_predictor_expectile: float = 0.75
    xtd_predictor_ema_tau: float = 0.99
    xtd_predictor_epsilon: float = 1e-6
    xtd_predictor_warmup_steps: int = 0
    xtd_probe_enabled: bool = False
    xtd_probe_batch_size: int = 4000
    rollout_bias_unlearning_enabled: bool = False
    rollout_bias_unlearning_mode: Literal["ascent", "noise_control"] = "ascent"
    rollout_bias_unlearning_eta: float = 0.01
    rollout_bias_unlearning_scope: Literal["head", "top_layers", "full"] = "head"
    rollout_bias_unlearning_stalled_task_indices: tuple[int, ...] = ()
    rollout_bias_unlearning_target_task_count: int = 2
    rollout_bias_unlearning_cv_quantile: float = 0.4
    rollout_bias_unlearning_tail_quantile: float = 0.4
    rollout_bias_unlearning_min_source_tasks: int = 1
    rollout_bias_unlearning_warmup_steps: int = 20_000
    rollout_bias_unlearning_epsilon: float = 1e-8
    rollout_bias_unlearning_noise_scale: float = 0.05
    rollout_bias_unlearning_noise_clip: float = 0.15
    rollout_bias_unlearning_target_mode: Literal["xtd_cv", "q_gradient"] = "xtd_cv"
    xtd_task_balance_mode: Literal[
        "none",
        "ema_prediction",
        "inverse_ema_prediction",
        "one_sided_inverse_ema_prediction",
        "gated_inverse_ema_prediction",
        "ema_target_gap",
    ] = "none"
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
    xtd_hard_replay_mode: Literal[
        "deficit_tail",
        "quadrant",
        "quadrant_rescue",
        "regime",
        "undertraining",
    ] = "deficit_tail"
    xtd_hard_replay_candidate_size: int = 256
    xtd_hard_replay_mix: float = 0.3
    xtd_hard_replay_deficit_alpha: float = 0.5
    xtd_hard_replay_tail_threshold: float = 1.0
    xtd_quadrant_rescue_strength: float = 0.75
    xtd_intra_sampling_mode: Literal[
        "none",
        "high_xtd",
        "positive_xtd",
        "topk_xtd",
        "low_positive_high_xtd",
    ] = "none"
    xtd_intra_sampling_candidate_size: int = 256
    xtd_intra_sampling_mix: float = 0.3
    xtd_intra_sampling_beta: float = 1.0
    xtd_intra_sampling_top_quantile: float = 0.1
    xtd_intra_sampling_positive_threshold: float = 0.0
    xtd_intra_sampling_low_positive_ratio_threshold: float = 0.05
    xtd_activity_score_mode: Literal[
        "positive_ratio",
        "dispersion",
        "peak_revisit",
        "weighted",
    ] = "positive_ratio"
    xtd_activity_top_quantile: float = 0.1
    xtd_activity_epsilon: float = 1e-6
    xtd_dead_score_mode: Literal[
        "product",
        "low_return",
        "low_delta_return",
        "low_activity",
        "low_return_low_activity",
        "low_delta_low_activity",
        "low_return_low_delta",
    ] = "product"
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
    task_dropout_location: Literal["input", "hidden"] = "input"
    task_dropout_warmup_steps: int = 0
    task_dropout_ramp_steps: int = 1
    within_task_q_gap_weight_warmup_steps: int = 0
    within_task_q_gap_weight_uncertainty_mode: Literal[
        "none", "td_error", "expectile_td_error"
    ] = "none"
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
    unlearning_mode: Literal[
        "none", "q_min", "actor_grad_ascent", "actor_critic_grad_ascent"
    ] = "none"
    unlearning_weight: float = 0.01
    unlearning_batch_size: int = 1024
    critic_uam_enabled: bool = False
    critic_uam_batch_size: int = 1024
    critic_uam_interval: int = 1000
    critic_uam_rho_q: float = 0.02
    critic_uam_beta_l: float = 0.01
    critic_uam_conflict_mode: Literal["cosine_gate", "projection"] = "cosine_gate"
    critic_uam_conflict_threshold: float = 0.0
    critic_uam_update_mode: Literal["uam", "simple_ascent"] = "uam"
    critic_uam_sample_level: bool = False
    critic_uam_scope: Literal["head", "top_layers", "full"] = "top_layers"
    critic_uam_eps: float = 1e-6
    critic_uam_delta_clip: float = 0.02
    critic_uam_harm_norm_ema_tau: float = 0.99
    reset_on_new_solved: bool = False
    dynamic_reset_target: Literal["none", "critic", "actor", "full", "rl"] = "none"
    dynamic_reset_mode: Literal["reinit", "rewind"] = "reinit"
    stall_reset_enabled: bool = False
    stall_reset_patience_evals: int = 5
    stall_reset_min_delta: float = 0.01
    stall_reset_target_task: str = "pick-place-v3"
    stall_reset_cooldown_evals: int = 1
    stall_reset_metric_source: Literal[
        "success", "hybrid_success_xtd_gap", "xtd_gap", "progress_cv"
    ] = "success"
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
    task_state_enabled: bool = False
    task_state_sampling_beta: float = 2.0
    task_state_grad_damping_enabled: bool = False
    task_state_grad_damping_power: float = 2.0
    task_state_grad_damping_min_weight: float = 0.2
    task_state_progress_std_threshold: float = 0.01
    task_state_progress_std_gamma: float = 50.0
    task_state_exploration_enabled: bool = False
    task_state_exploration_alpha_max: float = 1.0
    task_state_exploration_beta: float = 5.0
    task_state_exploration_progress_threshold: float = 0.02
    single_task_focus_enabled: bool = False
    single_task_focus_task_idx: int = 2
    single_task_focus_task_name: str = "pick-place-v3"
    single_task_focus_switch_step: int = int(2e6)
    single_task_focus_from_start: bool = False
    single_task_focus_keep_online_replay: bool = False
    single_task_focus_clear_replay_on_switch: bool = False
    single_task_focus_switch_reset_target: Literal[
        "none", "critic", "actor", "full", "rl"
    ] = "none"
    single_task_focus_switch_reset_mode: Literal["reinit", "rewind"] = "reinit"
    reset_target: Literal["none", "critic", "actor", "full", "rl"] = "none"
    reset_mode: Literal["reinit", "rewind"] = "reinit"
    reset_steps: tuple[int, ...] = ()
    late_reset_target: Literal["none", "critic", "actor", "full", "rl"] = "none"
    late_reset_mode: Literal["reinit", "rewind"] = "reinit"
    late_reset_steps: tuple[int, ...] = ()


def build_run_name(args: Args) -> str:
    if args.run_name is not None:
        return args.run_name
    scale_name = "baseline" if args.critic_scale_method == "none" else args.critic_scale_method
    offload_name = ""
    if args.dual_actor_enabled:
        replay_name = "_offreplay" if args.offload_online_replay else ""
        reset_name = (
            ""
            if args.dynamic_reset_target == "none"
            else f"_dynreset_{args.dynamic_reset_target}_{args.dynamic_reset_mode}"
        )
        unlearning_name = (
            ""
            if args.unlearning_mode == "none"
            else (
                f"_unl_{args.unlearning_mode}"
                f"_w{str(args.unlearning_weight).replace('.', 'p')}"
            )
        )
        offload_name = (
            f"_offload_bc{args.bc_min_success_samples}"
            + ("_noroutegate" if not args.bc_route_requires_ready else "")
            + (
                f"_manbc{'-'.join(str(task_idx) for task_idx in args.manual_bc_task_indices)}"
                if args.manual_bc_task_indices
                else ""
            )
            + (
                f"_intpart_td{str(args.internal_learned_td_ratio_threshold).replace('.', 'p')}"
                f"_imp{str(args.internal_learned_improve_ratio_threshold).replace('.', 'p')}"
                if args.internal_learned_partition_enabled
                else ""
            )
            + f"_learn{str(args.learned_threshold).replace('.', 'p')}"
            + f"_pat{args.learned_patience}"
            + f"{replay_name}{unlearning_name}{reset_name}"
        )
    explore_name = (
        ""
        if args.adv_exploration_mode == "none"
        else (
            f"_explore_{args.adv_exploration_mode}"
            f"_b{str(args.adv_exploration_beta).replace('.', 'p')}"
        )
    )
    offpolicy_improve_modes: list[str] = []
    if args.offpolicy_improve_alpha_enabled:
        offpolicy_improve_modes.append("alpha")
    if args.offpolicy_improve_noise_enabled:
        offpolicy_improve_modes.append("noise")
    if args.offpolicy_improve_actor_weight_enabled:
        offpolicy_improve_modes.append("actorw")
    offpolicy_improve_name = (
        ""
        if not offpolicy_improve_modes
        else (
            f"_opi_{'-'.join(offpolicy_improve_modes)}"
            f"_b{str(args.offpolicy_improve_beta).replace('.', 'p')}"
        )
    )
    trap_rescue_modes: list[str] = []
    if args.trap_rescue_alpha_enabled:
        trap_rescue_modes.append("alpha")
    if args.trap_rescue_noise_enabled:
        trap_rescue_modes.append("noise")
    if args.trap_rescue_actor_weight_enabled:
        trap_rescue_modes.append("actorw")
    trap_rescue_name = (
        ""
        if not trap_rescue_modes
        else (
            f"_traprescue_{'-'.join(trap_rescue_modes)}"
            f"_b{str(args.trap_rescue_beta).replace('.', 'p')}"
        )
    )
    single_task_focus_name = (
        ""
        if not args.single_task_focus_enabled
        else (
            "_focuspp"
            + ("_fromstart" if args.single_task_focus_from_start else "")
            + (
                ""
                if args.single_task_focus_from_start
                else f"_sw{args.single_task_focus_switch_step}"
            )
            + ("_keeponline" if args.single_task_focus_keep_online_replay else "")
            + (
                ""
                if args.single_task_focus_switch_reset_target == "none"
                else f"_swreset_{args.single_task_focus_switch_reset_target}_{args.single_task_focus_switch_reset_mode}"
            )
            + ("_clearreplay" if args.single_task_focus_clear_replay_on_switch else "")
        )
    )
    replay_rescue_name = (
        ""
        if not args.replay_rescue_enabled
        else (
            "_replayrescue"
            f"_b{str(args.replay_rescue_beta).replace('.', 'p')}"
            f"_q{str(args.replay_rescue_top_quantile).replace('.', 'p')}"
            f"_k{args.replay_rescue_task_count}"
        )
    )
    uam_name = (
        ""
        if not args.critic_uam_enabled
        else (
            f"_cuam_{args.critic_uam_conflict_mode}"
            + ("_sample" if args.critic_uam_sample_level else "")
            + (
                "_simple"
                if args.critic_uam_update_mode == "simple_ascent"
                else ""
            )
            + f"_{args.critic_uam_scope}"
            f"_r{str(args.critic_uam_rho_q).replace('.', 'p')}"
        )
    )
    state_adv_name = (
        ""
        if not args.state_adv_weighting_enabled
        else (
            "_stateadv"
            f"_b{str(args.state_adv_weight_beta).replace('.', 'p')}"
            f"_w{str(args.state_adv_weight_min).replace('.', 'p')}"
            f"to{str(args.state_adv_weight_max).replace('.', 'p')}"
        )
    )
    gini_name = (
        ""
        if not args.critic_gini_balancing_enabled
        else (
            "_gini"
            f"_b{str(args.critic_gini_beta).replace('.', 'p')}"
            f"_w{str(args.critic_gini_min_weight).replace('.', 'p')}"
            f"to{str(args.critic_gini_max_weight).replace('.', 'p')}"
        )
    )
    scale_gini_name = (
        ""
        if not args.critic_scale_gini_strength_enabled
        else (
            "_scalegini"
            f"_bias{str(args.critic_scale_gini_strength_bias).replace('.', 'p')}"
            f"_s{str(args.critic_scale_gini_strength_slope).replace('.', 'p')}"
        )
    )
    td_weight_name = (
        ""
        if not args.within_task_td_weighting_enabled
        else (
            "_tdw"
            + (
                ""
                if args.within_task_td_weight_source == "td_error"
                else "_xtd"
            )
            + f"_b{str(args.within_task_td_weight_beta).replace('.', 'p')}"
            + f"_m{str(args.within_task_td_weight_max).replace('.', 'p')}"
            + (
                ""
                if not args.within_task_td_weight_task_boost_enabled
                else "_taskboost"
            )
        )
    )
    xtd_predictor_name = (
        ""
        if not args.xtd_predictor_enabled
        else (
            "_xtdpred"
            f"_e{str(args.xtd_predictor_expectile).replace('.', 'p')}"
            + (
                ""
                if args.xtd_predictor_warmup_steps <= 0
                else f"_wu{args.xtd_predictor_warmup_steps}"
            )
        )
    )
    xtd_probe_name = (
        ""
        if not args.xtd_probe_enabled
        else f"_xtdprobe_b{args.xtd_probe_batch_size}"
    )
    rollout_unlearn_name = (
        ""
        if not args.rollout_bias_unlearning_enabled
        else (
            f"_rollunl_{args.rollout_bias_unlearning_mode}_{args.rollout_bias_unlearning_scope}"
            f"_{args.rollout_bias_unlearning_target_mode}"
            f"_eta{str(args.rollout_bias_unlearning_eta).replace('.', 'p')}"
            f"_cvq{str(args.rollout_bias_unlearning_cv_quantile).replace('.', 'p')}"
            f"_tq{str(args.rollout_bias_unlearning_tail_quantile).replace('.', 'p')}"
            f"_wu{args.rollout_bias_unlearning_warmup_steps}"
        )
    )
    xtd_task_balance_name = (
        ""
        if args.xtd_task_balance_mode == "none"
        else (
            "_xtdbal"
            + (
                "_pred"
                if args.xtd_task_balance_mode == "ema_prediction"
                else (
                    "_invpred"
                    if args.xtd_task_balance_mode == "inverse_ema_prediction"
                    else (
                        "_oinvpred"
                        if args.xtd_task_balance_mode
                        == "one_sided_inverse_ema_prediction"
                        else (
                            "_ginvpred"
                            if args.xtd_task_balance_mode
                            == "gated_inverse_ema_prediction"
                            else "_gap"
                        )
                    )
                )
            )
            + f"_b{str(args.xtd_task_balance_beta).replace('.', 'p')}"
            + f"_m{str(args.xtd_task_balance_min).replace('.', 'p')}"
            + f"_x{str(args.xtd_task_balance_max).replace('.', 'p')}"
        )
    )
    xtd_dispersion_name = (
        ""
        if not (
            args.xtd_dispersion_weighting_enabled
            or args.xtd_dispersion_sampling_enabled
            or args.xtd_dispersion_transition_sampling_enabled
        )
        else (
            "_xtddisp"
            + ("_w" if args.xtd_dispersion_weighting_enabled else "")
            + ("_s" if args.xtd_dispersion_sampling_enabled else "")
            + ("_tp" if args.xtd_dispersion_transition_sampling_enabled else "")
            + f"_mix{str(args.xtd_dispersion_xtd_mix).replace('.', 'p')}"
            + f"_b{str(args.xtd_dispersion_beta).replace('.', 'p')}"
            + f"_m{str(args.xtd_dispersion_min).replace('.', 'p')}"
            + f"_x{str(args.xtd_dispersion_max).replace('.', 'p')}"
        )
    )
    xtd_hard_replay_name = (
        ""
        if not args.xtd_hard_replay_enabled
        else (
            (
                "_xquad"
                if args.xtd_hard_replay_mode == "quadrant"
                else (
                    "_xqres"
                    if args.xtd_hard_replay_mode == "quadrant_rescue"
                    else (
                    "_xreg"
                    if args.xtd_hard_replay_mode == "regime"
                    else ("_xunder" if args.xtd_hard_replay_mode == "undertraining" else "_xhard")
                    )
                )
            )
            + f"_m{str(args.xtd_hard_replay_mix).replace('.', 'p')}"
            + f"_a{str(args.xtd_hard_replay_deficit_alpha).replace('.', 'p')}"
            + f"_t{str(args.xtd_hard_replay_tail_threshold).replace('.', 'p')}"
            + (
                ""
                if args.xtd_hard_replay_mode != "quadrant_rescue"
                else f"_r{str(args.xtd_quadrant_rescue_strength).replace('.', 'p')}"
            )
        )
    )
    xtd_intra_sampling_name = (
        ""
        if args.xtd_intra_sampling_mode == "none"
        else (
            f"_xintra_{args.xtd_intra_sampling_mode}"
            f"_mix{str(args.xtd_intra_sampling_mix).replace('.', 'p')}"
            f"_b{str(args.xtd_intra_sampling_beta).replace('.', 'p')}"
        )
    )
    xtd_activity_name = (
        ""
        if not args.xtd_predictor_enabled
        else f"_xact_{args.xtd_activity_score_mode}"
    )
    xtd_dead_score_name = (
        ""
        if not args.xtd_recovery_enabled or args.xtd_dead_score_mode == "product"
        else f"_dead_{args.xtd_dead_score_mode}"
    )
    xtd_recovery_name = (
        ""
        if not args.xtd_recovery_enabled
        else (
            "_xrecover"
            f"_l{str(args.xtd_recovery_lambda_max).replace('.', 'p')}"
            f"_b{str(args.xtd_recovery_action_beta).replace('.', 'p')}"
        )
    )
    task_dropout_name = (
        ""
        if not args.task_dropout_enabled
        else (
            "_tdrop"
            + ("_a" if args.task_dropout_actor_enabled else "")
            + ("_c" if args.task_dropout_critic_enabled else "")
            + f"_ab{str(args.task_dropout_actor_base_rate).replace('.', 'p')}"
            + f"_cb{str(args.task_dropout_critic_base_rate).replace('.', 'p')}"
            + f"_mx{str(args.task_dropout_max_rate).replace('.', 'p')}"
            + f"_{args.task_dropout_location}"
            + (
                ""
                if args.task_dropout_warmup_steps <= 0
                else f"_wu{args.task_dropout_warmup_steps}"
            )
            + (
                ""
                if args.task_dropout_ramp_steps <= 1
                else f"_ramp{args.task_dropout_ramp_steps}"
            )
        )
    )
    q_gap_weight_name = (
        ""
        if not args.within_task_q_gap_weighting_enabled
        else (
            "_qgw"
            f"_b{str(args.within_task_td_weight_beta).replace('.', 'p')}"
            f"_m{str(args.within_task_td_weight_max).replace('.', 'p')}"
            + (
                ""
                if args.within_task_q_gap_weight_warmup_steps <= 0
                else f"_wu{args.within_task_q_gap_weight_warmup_steps}"
            )
            + (
                ""
                if args.within_task_q_gap_weight_uncertainty_mode == "none"
                else f"_u{args.within_task_q_gap_weight_uncertainty_mode}"
            )
            + (
                ""
                if args.within_task_q_gap_weight_uncertainty_mode
                != "expectile_td_error"
                else (
                    f"_e{str(args.within_task_q_gap_weight_expectile).replace('.', 'p')}"
                    f"_x{str(args.within_task_q_gap_weight_expectile_excess_scale).replace('.', 'p')}"
                )
            )
            + (
                ""
                if args.within_task_q_gap_weight_top_percentile >= 1.0
                else f"_top{str(args.within_task_q_gap_weight_top_percentile).replace('.', 'p')}"
            )
        )
    )
    adaptive_sampling_name = (
        ""
        if not args.adaptive_task_sampling_enabled
        else (
            "_ats"
            f"_rb{str(args.adaptive_task_return_beta).replace('.', 'p')}"
            f"_pb{str(args.adaptive_task_progress_beta).replace('.', 'p')}"
            f"_wu{args.adaptive_task_sampling_warmup_steps}"
        )
    )
    stalled_protection_name = (
        ""
        if not args.stalled_task_micro_signal_protection_enabled
        else (
            "_stallprot"
            f"_rd{str(args.stalled_task_return_deficit_threshold).replace('.', 'p')}"
            f"_ps{str(args.stalled_task_progress_stagnation_threshold).replace('.', 'p')}"
            f"_uf{str(args.stalled_task_useful_fraction_threshold).replace('.', 'p')}"
            f"_wu{args.stalled_task_protection_warmup_steps}"
        )
    )
    trajectory_sampling_name = (
        ""
        if not args.trajectory_return_sampling_enabled
        else (
            "_trajret"
            f"_b{str(args.trajectory_return_weight_beta).replace('.', 'p')}"
            f"_m{str(args.trajectory_return_min_score).replace('.', 'p')}"
            f"_c{args.trajectory_return_candidate_size}"
            + ("_cvmix" if args.trajectory_return_adaptive_mix_enabled else "")
            + (
                ""
                if args.trajectory_return_sampling_warmup_steps <= 0
                else f"_wu{args.trajectory_return_sampling_warmup_steps}"
            )
        )
    )
    stall_reset_name = (
        ""
        if not args.stall_reset_enabled
        else (
            "_stall"
            + (
                ""
                if args.stall_reset_metric_source == "success"
                else (
                    "_hyxtd"
                    if args.stall_reset_metric_source == "hybrid_success_xtd_gap"
                    else (
                        "_xtd"
                        if args.stall_reset_metric_source == "xtd_gap"
                        else "_pcv"
                    )
                )
            )
        )
    )
    progress_noise_name = (
        ""
        if not args.progress_noise_enabled
        else f"_pnoise_s{args.progress_noise_sigma}_b{args.progress_noise_beta}"
    )
    progress_alpha_name = (
        ""
        if not args.progress_alpha_enabled
        else f"_palpha_max{args.progress_alpha_max}_b{args.progress_alpha_beta}_cv{args.progress_alpha_cv_threshold}"
    )
    if args.task_state_enabled:
        _ts = f"_ts_sb{args.task_state_sampling_beta}"
        if args.task_state_grad_damping_enabled:
            _ts += f"_gd_p{args.task_state_grad_damping_power}_mw{args.task_state_grad_damping_min_weight}"
        if args.task_state_exploration_enabled:
            _ts += f"_ex{args.task_state_exploration_alpha_max}_eb{args.task_state_exploration_beta}"
        task_state_name = _ts
    else:
        task_state_name = ""
    return (
        f"mt10_mtsac_{scale_name}{offload_name}{explore_name}"
        f"{offpolicy_improve_name}{trap_rescue_name}{replay_rescue_name}{single_task_focus_name}{uam_name}{state_adv_name}{gini_name}{scale_gini_name}{td_weight_name}{xtd_predictor_name}{xtd_probe_name}{rollout_unlearn_name}{xtd_task_balance_name}{xtd_dispersion_name}{xtd_hard_replay_name}{xtd_intra_sampling_name}{xtd_activity_name}{xtd_dead_score_name}{xtd_recovery_name}{task_dropout_name}{q_gap_weight_name}{adaptive_sampling_name}{stalled_protection_name}{trajectory_sampling_name}{stall_reset_name}{progress_noise_name}{progress_alpha_name}{task_state_name}_seed{args.seed}"
    )


def main() -> None:
    args = tyro.cli(Args)
    if args.within_task_td_weighting_enabled and args.within_task_q_gap_weighting_enabled:
        raise ValueError(
            "Use only one of --within-task-td-weighting-enabled or "
            "--within-task-q-gap-weighting-enabled for clean comparison."
        )
    if args.within_task_td_weight_source == "xtd_predictor" and not args.xtd_predictor_enabled:
        raise ValueError(
            "--within-task-td-weight-source xtd_predictor requires --xtd-predictor-enabled"
        )
    if args.within_task_td_weight_task_boost_enabled and not args.within_task_td_weighting_enabled:
        raise ValueError(
            "--within-task-td-weight-task-boost-enabled requires "
            "--within-task-td-weighting-enabled"
        )
    if (
        args.within_task_td_weight_task_boost_enabled
        and args.within_task_td_weight_source != "xtd_predictor"
    ):
        raise ValueError(
            "--within-task-td-weight-task-boost-enabled requires "
            "--within-task-td-weight-source xtd_predictor"
        )
    if not 0.0 < args.xtd_predictor_expectile < 1.0:
        raise ValueError("--xtd-predictor-expectile must be in (0, 1).")
    if not 0.0 <= args.xtd_predictor_ema_tau < 1.0:
        raise ValueError("--xtd-predictor-ema-tau must be in [0, 1).")
    if args.xtd_predictor_epsilon <= 0.0:
        raise ValueError("--xtd-predictor-epsilon must be positive.")
    if args.xtd_predictor_warmup_steps < 0:
        raise ValueError("--xtd-predictor-warmup-steps must be non-negative.")
    if args.xtd_probe_enabled and not args.xtd_predictor_enabled:
        raise ValueError("--xtd-probe-enabled requires --xtd-predictor-enabled.")
    if args.rollout_bias_unlearning_enabled and not args.xtd_predictor_enabled:
        raise ValueError(
            "--rollout-bias-unlearning-enabled requires --xtd-predictor-enabled."
        )
    if (
        args.rollout_bias_unlearning_enabled
        and args.xtd_predictor_mode != "pos"
    ):
        raise ValueError(
            "--rollout-bias-unlearning-enabled currently requires "
            "--xtd-predictor-mode pos."
        )
    if args.rollout_bias_unlearning_mode not in ("ascent", "noise_control"):
        raise ValueError(
            "--rollout-bias-unlearning-mode must be ascent or noise_control."
        )
    if args.rollout_bias_unlearning_eta <= 0.0:
        raise ValueError("--rollout-bias-unlearning-eta must be positive.")
    if args.rollout_bias_unlearning_scope not in ("head", "top_layers", "full"):
        raise ValueError(
            "--rollout-bias-unlearning-scope must be head, top_layers, or full."
        )
    if any(
        task_idx < 0 or task_idx >= 10
        for task_idx in args.rollout_bias_unlearning_stalled_task_indices
    ):
        raise ValueError(
            "--rollout-bias-unlearning-stalled-task-indices must be MT10 task indices in [0, 9]."
        )
    if args.rollout_bias_unlearning_target_task_count <= 0:
        raise ValueError("--rollout-bias-unlearning-target-task-count must be positive.")
    if args.rollout_bias_unlearning_target_task_count > 10:
        raise ValueError("--rollout-bias-unlearning-target-task-count must be <= 10.")
    if not 0.0 <= args.rollout_bias_unlearning_cv_quantile <= 1.0:
        raise ValueError("--rollout-bias-unlearning-cv-quantile must be in [0, 1].")
    if not 0.0 <= args.rollout_bias_unlearning_tail_quantile <= 1.0:
        raise ValueError("--rollout-bias-unlearning-tail-quantile must be in [0, 1].")
    if args.rollout_bias_unlearning_min_source_tasks < 1:
        raise ValueError("--rollout-bias-unlearning-min-source-tasks must be >= 1.")
    if args.rollout_bias_unlearning_warmup_steps < 0:
        raise ValueError("--rollout-bias-unlearning-warmup-steps must be non-negative.")
    if args.rollout_bias_unlearning_epsilon <= 0.0:
        raise ValueError("--rollout-bias-unlearning-epsilon must be positive.")
    if args.rollout_bias_unlearning_noise_scale < 0.0:
        raise ValueError("--rollout-bias-unlearning-noise-scale must be non-negative.")
    if args.rollout_bias_unlearning_noise_clip < 0.0:
        raise ValueError("--rollout-bias-unlearning-noise-clip must be non-negative.")
    if args.rollout_bias_unlearning_target_mode not in ("xtd_cv", "q_gradient"):
        raise ValueError(
            "--rollout-bias-unlearning-target-mode must be xtd_cv or q_gradient."
        )
    if any(task_idx < 0 or task_idx >= 10 for task_idx in args.manual_bc_task_indices):
        raise ValueError(
            "--manual-bc-task-indices must be MT10 task indices in [0, 9]."
        )
    if args.critic_scale_method in ("xtd_std", "xtd_cv") and not args.xtd_predictor_enabled:
        raise ValueError(
            "--critic-scale-method xtd_std/xtd_cv requires --xtd-predictor-enabled."
        )
    if args.xtd_probe_batch_size <= 0:
        raise ValueError("--xtd-probe-batch-size must be positive.")
    if args.xtd_task_balance_mode != "none" and not args.xtd_predictor_enabled:
        raise ValueError("--xtd-task-balance-mode requires --xtd-predictor-enabled.")
    if (
        args.within_task_td_weight_task_boost_enabled
        and args.xtd_task_balance_mode == "none"
    ):
        raise ValueError(
            "--within-task-td-weight-task-boost-enabled requires "
            "--xtd-task-balance-mode to use an XTD task signal."
        )
    if args.xtd_task_balance_beta < 0.0:
        raise ValueError("--xtd-task-balance-beta must be non-negative.")
    if not 0.0 < args.xtd_task_balance_min <= args.xtd_task_balance_max:
        raise ValueError(
            "--xtd-task-balance min/max must satisfy 0 < min <= max."
        )
    if args.xtd_dispersion_weighting_enabled and not args.within_task_td_weighting_enabled:
        raise ValueError(
            "--xtd-dispersion-weighting-enabled requires "
            "--within-task-td-weighting-enabled."
        )
    if (
        args.xtd_dispersion_weighting_enabled
        and args.within_task_td_weight_task_boost_enabled
    ):
        raise ValueError(
            "Use only one of --xtd-dispersion-weighting-enabled or "
            "--within-task-td-weight-task-boost-enabled."
        )
    if (
        args.xtd_dispersion_sampling_enabled
        and args.adaptive_task_sampling_enabled
    ):
        raise ValueError(
            "Use only one of --xtd-dispersion-sampling-enabled or "
            "--adaptive-task-sampling-enabled."
        )
    if (
        args.xtd_dispersion_weighting_enabled
        or args.xtd_dispersion_sampling_enabled
        or args.xtd_dispersion_transition_sampling_enabled
    ) and not args.xtd_predictor_enabled:
        raise ValueError(
            "XTD dispersion controls require --xtd-predictor-enabled."
        )
    if not 0.0 <= args.xtd_dispersion_xtd_mix <= 1.0:
        raise ValueError("--xtd-dispersion-xtd-mix must be in [0, 1].")
    if args.xtd_dispersion_floor_ratio <= 0.0:
        raise ValueError("--xtd-dispersion-floor-ratio must be positive.")
    if args.xtd_dispersion_beta < 0.0:
        raise ValueError("--xtd-dispersion-beta must be non-negative.")
    if not 0.0 < args.xtd_dispersion_min <= args.xtd_dispersion_max:
        raise ValueError("--xtd-dispersion min/max must satisfy 0 < min <= max.")
    if not 0.0 <= args.xtd_dispersion_sampling_mix <= 1.0:
        raise ValueError("--xtd-dispersion-sampling-mix must be in [0, 1].")
    if args.xtd_dispersion_transition_candidate_size <= 0:
        raise ValueError(
            "--xtd-dispersion-transition-candidate-size must be positive."
        )
    if args.xtd_dispersion_transition_beta < 0.0:
        raise ValueError("--xtd-dispersion-transition-beta must be non-negative.")
    if args.xtd_dispersion_transition_max_weight < 1.0:
        raise ValueError(
            "--xtd-dispersion-transition-max-weight must be at least 1.0."
        )
    if args.xtd_hard_replay_enabled and not args.xtd_predictor_enabled:
        raise ValueError("--xtd-hard-replay-enabled requires --xtd-predictor-enabled.")
    if args.xtd_hard_replay_mode not in (
        "deficit_tail",
        "quadrant",
        "quadrant_rescue",
        "regime",
        "undertraining",
    ):
        raise ValueError(
            "--xtd-hard-replay-mode must be one of deficit_tail, quadrant, quadrant_rescue, regime, or undertraining."
        )
    if args.xtd_hard_replay_candidate_size <= 0:
        raise ValueError("--xtd-hard-replay-candidate-size must be positive.")
    if not 0.0 <= args.xtd_hard_replay_mix <= 1.0:
        raise ValueError("--xtd-hard-replay-mix must be in [0, 1].")
    if args.xtd_hard_replay_deficit_alpha < 0.0:
        raise ValueError("--xtd-hard-replay-deficit-alpha must be non-negative.")
    if args.xtd_hard_replay_tail_threshold < 0.0:
        raise ValueError("--xtd-hard-replay-tail-threshold must be non-negative.")
    if args.xtd_quadrant_rescue_strength < 0.0:
        raise ValueError("--xtd-quadrant-rescue-strength must be non-negative.")
    if args.xtd_intra_sampling_mode != "none" and not args.xtd_predictor_enabled:
        raise ValueError("--xtd-intra-sampling-mode requires --xtd-predictor-enabled.")
    if args.xtd_intra_sampling_mode not in (
        "none",
        "high_xtd",
        "positive_xtd",
        "topk_xtd",
        "low_positive_high_xtd",
    ):
        raise ValueError(
            "--xtd-intra-sampling-mode must be one of none, high_xtd, "
            "positive_xtd, topk_xtd, or low_positive_high_xtd."
        )
    if args.xtd_intra_sampling_candidate_size <= 0:
        raise ValueError("--xtd-intra-sampling-candidate-size must be positive.")
    if not 0.0 <= args.xtd_intra_sampling_mix <= 1.0:
        raise ValueError("--xtd-intra-sampling-mix must be in [0, 1].")
    if args.xtd_intra_sampling_beta < 0.0:
        raise ValueError("--xtd-intra-sampling-beta must be non-negative.")
    if not 0.0 < args.xtd_intra_sampling_top_quantile <= 1.0:
        raise ValueError("--xtd-intra-sampling-top-quantile must be in (0, 1].")
    if not 0.0 <= args.xtd_intra_sampling_low_positive_ratio_threshold <= 1.0:
        raise ValueError(
            "--xtd-intra-sampling-low-positive-ratio-threshold must be in [0, 1]."
        )
    if (
        args.xtd_intra_sampling_mode != "none"
        and args.xtd_hard_replay_enabled
    ):
        raise ValueError(
            "Use only one of --xtd-intra-sampling-mode or --xtd-hard-replay-enabled."
        )
    if args.xtd_activity_score_mode not in (
        "positive_ratio",
        "dispersion",
        "peak_revisit",
        "weighted",
    ):
        raise ValueError(
            "--xtd-activity-score-mode must be positive_ratio, dispersion, "
            "peak_revisit, or weighted."
        )
    if not 0.0 < args.xtd_activity_top_quantile <= 1.0:
        raise ValueError("--xtd-activity-top-quantile must be in (0, 1].")
    if args.xtd_activity_epsilon <= 0.0:
        raise ValueError("--xtd-activity-epsilon must be positive.")
    if args.xtd_dead_score_mode not in (
        "product",
        "low_return",
        "low_delta_return",
        "low_activity",
        "low_return_low_activity",
        "low_delta_low_activity",
        "low_return_low_delta",
    ):
        raise ValueError(
            "--xtd-dead-score-mode must be product, low_return, "
            "low_delta_return, low_activity, low_return_low_activity, "
            "low_delta_low_activity, or low_return_low_delta."
        )
    if args.xtd_performance_delta_kappa < 0.0:
        raise ValueError("--xtd-performance-delta-kappa must be non-negative.")
    if args.xtd_recovery_enabled and not args.xtd_predictor_enabled:
        raise ValueError("--xtd-recovery-enabled requires --xtd-predictor-enabled.")
    if args.xtd_recovery_lambda_max < 0.0:
        raise ValueError("--xtd-recovery-lambda-max must be non-negative.")
    if args.xtd_recovery_action_beta < 0.0:
        raise ValueError("--xtd-recovery-action-beta must be non-negative.")
    if not 0.0 <= args.task_dropout_actor_base_rate <= 1.0:
        raise ValueError("--task-dropout-actor-base-rate must be in [0, 1].")
    if not 0.0 <= args.task_dropout_critic_base_rate <= 1.0:
        raise ValueError("--task-dropout-critic-base-rate must be in [0, 1].")
    if not 0.0 <= args.task_dropout_max_rate <= 1.0:
        raise ValueError("--task-dropout-max-rate must be in [0, 1].")
    if args.task_dropout_location not in ("input", "hidden"):
        raise ValueError("--task-dropout-location must be input or hidden.")
    if args.task_dropout_warmup_steps < 0:
        raise ValueError("--task-dropout-warmup-steps must be non-negative.")
    if args.task_dropout_ramp_steps <= 0:
        raise ValueError("--task-dropout-ramp-steps must be positive.")
    if not 0.0 < args.within_task_q_gap_weight_top_percentile <= 1.0:
        raise ValueError("--within-task-q-gap-weight-top-percentile must be in (0, 1].")
    if args.within_task_q_gap_weight_warmup_steps < 0:
        raise ValueError("--within-task-q-gap-weight-warmup-steps must be non-negative.")
    if not 0.0 < args.within_task_q_gap_weight_expectile < 1.0:
        raise ValueError("--within-task-q-gap-weight-expectile must be in (0, 1).")
    if args.within_task_q_gap_weight_expectile_excess_scale < 0.0:
        raise ValueError(
            "--within-task-q-gap-weight-expectile-excess-scale must be non-negative."
        )
    if args.within_task_q_gap_weight_expectile_iters <= 0:
        raise ValueError("--within-task-q-gap-weight-expectile-iters must be positive.")
    if args.adaptive_task_sampling_warmup_steps < 0:
        raise ValueError("--adaptive-task-sampling-warmup-steps must be non-negative.")
    if args.adaptive_task_useful_epsilon <= 0.0:
        raise ValueError("--adaptive-task-useful-epsilon must be positive.")
    if args.adaptive_task_sampling_score_max < 1.0:
        raise ValueError("--adaptive-task-sampling-score-max must be at least 1.0.")
    if args.stalled_task_protection_warmup_steps < 0:
        raise ValueError("--stalled-task-protection-warmup-steps must be non-negative.")
    if args.stalled_task_useful_fraction_threshold < 0.0:
        raise ValueError("--stalled-task-useful-fraction-threshold must be non-negative.")
    if (
        args.stall_reset_metric_source not in ("success", "progress_cv")
        and not args.xtd_predictor_enabled
    ):
        raise ValueError(
            "--stall-reset-metric-source using XTD requires --xtd-predictor-enabled."
        )
    if (
        args.stall_reset_metric_source == "progress_cv"
        and not args.xtd_predictor_enabled
    ):
        raise ValueError(
            "--stall-reset-metric-source progress_cv requires --xtd-predictor-enabled "
            "for the CV gate."
        )
    if args.stall_reset_xtd_gap_beta < 0.0:
        raise ValueError("--stall-reset-xtd-gap-beta must be non-negative.")
    if args.stall_reset_cv_threshold <= 0.0:
        raise ValueError("--stall-reset-cv-threshold must be positive.")
    if args.trajectory_return_sampling_warmup_steps < 0:
        raise ValueError("--trajectory-return-sampling-warmup-steps must be non-negative.")
    if args.trajectory_return_weight_beta <= 0.0:
        raise ValueError("--trajectory-return-weight-beta must be positive.")
    if args.trajectory_return_min_score <= 0.0:
        raise ValueError("--trajectory-return-min-score must be positive.")
    if args.trajectory_return_candidate_size <= 0:
        raise ValueError("--trajectory-return-candidate-size must be positive.")
    if (
        args.trajectory_return_adaptive_mix_enabled
        and not args.trajectory_return_sampling_enabled
    ):
        raise ValueError(
            "--trajectory-return-adaptive-mix-enabled requires "
            "--trajectory-return-sampling-enabled."
        )
    if (
        args.trajectory_return_adaptive_mix_enabled
        and not args.xtd_predictor_enabled
    ):
        raise ValueError(
            "--trajectory-return-adaptive-mix-enabled requires "
            "--xtd-predictor-enabled."
        )
    if args.adv_exploration_mode != "none" and args.critic_scale_method != "adv_std":
        raise ValueError(
            "adv_std-guided exploration requires --critic-scale-method adv_std"
        )
    if (
        args.offpolicy_improve_alpha_enabled
        or args.offpolicy_improve_noise_enabled
        or args.offpolicy_improve_actor_weight_enabled
    ) and args.critic_scale_method not in ("adv_std", "td_std"):
        raise ValueError(
            "off-policy improvement exploration requires --critic-scale-method adv_std or td_std"
        )
    if (
        args.trap_rescue_alpha_enabled
        or args.trap_rescue_noise_enabled
        or args.trap_rescue_actor_weight_enabled
    ) and args.critic_scale_method not in ("adv_std", "td_std"):
        raise ValueError("trap rescue requires --critic-scale-method adv_std or td_std")
    if args.replay_rescue_enabled and args.critic_scale_method not in ("adv_std", "td_std"):
        raise ValueError(
            "replay rescue requires --critic-scale-method adv_std or td_std"
        )
    if args.state_adv_weighting_enabled and args.critic_scale_method != "adv_std":
        raise ValueError(
            "state-conditioned adv weighting requires --critic-scale-method adv_std"
        )
    if args.critic_scale_gini_strength_enabled and args.critic_scale_method != "adv_std":
        raise ValueError(
            "critic scale gini strength requires --critic-scale-method adv_std"
        )
    if args.critic_gini_balancing_enabled and args.critic_scale_method != "adv_std":
        raise ValueError(
            "critic gini balancing requires --critic-scale-method adv_std"
        )
    if args.unlearning_mode != "none" and not args.dual_actor_enabled:
        raise ValueError("partial unlearning requires --dual-actor-enabled")
    if args.critic_uam_enabled and args.critic_uam_interval <= 0:
        raise ValueError("critic UAM interval must be positive")
    if (
        args.internal_learned_partition_enabled
        and args.critic_scale_method not in ("adv_std", "td_std")
    ):
        raise ValueError(
            "internal learned partition requires --critic-scale-method adv_std or td_std"
        )
    if args.progress_alpha_enabled and not args.xtd_predictor_enabled:
        raise ValueError(
            "--progress-alpha-enabled requires --xtd-predictor-enabled "
            "for the CV gate (xtd_std_ema / xtd_mean_ema)."
        )
    if args.progress_alpha_max <= 0.0:
        raise ValueError("--progress-alpha-max must be positive.")
    if args.progress_alpha_beta < 0.0:
        raise ValueError("--progress-alpha-beta must be non-negative.")
    if args.progress_alpha_cv_threshold <= 0.0:
        raise ValueError("--progress-alpha-cv-threshold must be positive.")

    run = Run(
        run_name=build_run_name(args),
        seed=args.seed,
        data_dir=args.data_dir,
        env=MetaworldConfig(
            env_id="MT10",
            terminate_on_success=False,
            vector_strategy=args.vector_strategy,
        ),
        algorithm=MTSACConfig(
            num_tasks=10,
            gamma=0.99,
            actor_config=ContinuousActionPolicyConfig(
                network_config=VanillaNetworkConfig(
                    depth=4,
                    optimizer=OptimizerConfig(max_grad_norm=args.max_grad_norm)
                )
            ),
            critic_config=QValueFunctionConfig(
                network_config=VanillaNetworkConfig(
                    depth=4,
                    activation=Activation.Tanh,
                    optimizer=OptimizerConfig(max_grad_norm=args.max_grad_norm),
                )
            ),
            num_critics=2,
            max_q_value=args.max_q_value,
            critic_scale_method=args.critic_scale_method,
            critic_scale_ema_tau=args.critic_scale_ema_tau,
            critic_scale_min=args.critic_scale_min,
            critic_scale_max=args.critic_scale_max,
            critic_scale_warmup_steps=args.critic_scale_warmup_steps,
            critic_scale_epsilon=args.critic_scale_epsilon,
            critic_scale_gini_strength_enabled=args.critic_scale_gini_strength_enabled,
            critic_scale_gini_strength_bias=args.critic_scale_gini_strength_bias,
            critic_scale_gini_strength_slope=args.critic_scale_gini_strength_slope,
            critic_scale_gini_strength_min=args.critic_scale_gini_strength_min,
            critic_scale_gini_strength_max=args.critic_scale_gini_strength_max,
            critic_target_ema_tau=args.critic_target_ema_tau,
            critic_target_min_std=args.critic_target_min_std,
            critic_target_max_std=args.critic_target_max_std,
            critic_grad_ema_tau=args.critic_grad_ema_tau,
            critic_grad_epsilon=args.critic_grad_epsilon,
            critic_grad_clip_multiplier=args.critic_grad_clip_multiplier,
            adv_exploration_mode=args.adv_exploration_mode,
            adv_exploration_beta=args.adv_exploration_beta,
            adv_exploration_min_multiplier=args.adv_exploration_min_multiplier,
            adv_exploration_max_multiplier=args.adv_exploration_max_multiplier,
            adv_exploration_noise_scale=args.adv_exploration_noise_scale,
            adv_exploration_noise_clip=args.adv_exploration_noise_clip,
            offpolicy_improve_alpha_enabled=args.offpolicy_improve_alpha_enabled,
            offpolicy_improve_noise_enabled=args.offpolicy_improve_noise_enabled,
            offpolicy_improve_actor_weight_enabled=args.offpolicy_improve_actor_weight_enabled,
            offpolicy_improve_beta=args.offpolicy_improve_beta,
            offpolicy_improve_min_multiplier=args.offpolicy_improve_min_multiplier,
            offpolicy_improve_max_multiplier=args.offpolicy_improve_max_multiplier,
            offpolicy_improve_noise_scale=args.offpolicy_improve_noise_scale,
            offpolicy_improve_noise_clip=args.offpolicy_improve_noise_clip,
            offpolicy_improve_ema_tau=args.offpolicy_improve_ema_tau,
            trap_rescue_alpha_enabled=args.trap_rescue_alpha_enabled,
            trap_rescue_noise_enabled=args.trap_rescue_noise_enabled,
            trap_rescue_actor_weight_enabled=args.trap_rescue_actor_weight_enabled,
            trap_rescue_beta=args.trap_rescue_beta,
            trap_rescue_min_multiplier=args.trap_rescue_min_multiplier,
            trap_rescue_max_multiplier=args.trap_rescue_max_multiplier,
            trap_rescue_noise_scale=args.trap_rescue_noise_scale,
            trap_rescue_noise_clip=args.trap_rescue_noise_clip,
            replay_rescue_enabled=args.replay_rescue_enabled,
            replay_rescue_batch_size=args.replay_rescue_batch_size,
            replay_rescue_interval=args.replay_rescue_interval,
            replay_rescue_top_quantile=args.replay_rescue_top_quantile,
            replay_rescue_task_count=args.replay_rescue_task_count,
            replay_rescue_beta=args.replay_rescue_beta,
            replay_rescue_min_multiplier=args.replay_rescue_min_multiplier,
            replay_rescue_max_multiplier=args.replay_rescue_max_multiplier,
            state_adv_weighting_enabled=args.state_adv_weighting_enabled,
            state_adv_weight_beta=args.state_adv_weight_beta,
            state_adv_weight_min=args.state_adv_weight_min,
            state_adv_weight_max=args.state_adv_weight_max,
            critic_gini_balancing_enabled=args.critic_gini_balancing_enabled,
            critic_gini_beta=args.critic_gini_beta,
            critic_gini_min_weight=args.critic_gini_min_weight,
            critic_gini_max_weight=args.critic_gini_max_weight,
            critic_gini_share_ema_tau=args.critic_gini_share_ema_tau,
            critic_gini_epsilon=args.critic_gini_epsilon,
            adv_std_probe_enabled=args.adv_std_probe_enabled,
            within_task_td_weighting_enabled=args.within_task_td_weighting_enabled,
            within_task_q_gap_weighting_enabled=args.within_task_q_gap_weighting_enabled,
            within_task_td_weight_beta=args.within_task_td_weight_beta,
            within_task_td_weight_max=args.within_task_td_weight_max,
            within_task_td_weight_epsilon=args.within_task_td_weight_epsilon,
            within_task_td_weight_source=args.within_task_td_weight_source,
            within_task_td_weight_task_boost_enabled=args.within_task_td_weight_task_boost_enabled,
            xtd_predictor_enabled=args.xtd_predictor_enabled,
            xtd_predictor_mode=args.xtd_predictor_mode,
            xtd_predictor_expectile=args.xtd_predictor_expectile,
            xtd_predictor_ema_tau=args.xtd_predictor_ema_tau,
            xtd_predictor_epsilon=args.xtd_predictor_epsilon,
            xtd_predictor_warmup_steps=args.xtd_predictor_warmup_steps,
            xtd_probe_enabled=args.xtd_probe_enabled,
            xtd_probe_batch_size=args.xtd_probe_batch_size,
            rollout_bias_unlearning_enabled=args.rollout_bias_unlearning_enabled,
            rollout_bias_unlearning_mode=args.rollout_bias_unlearning_mode,
            rollout_bias_unlearning_eta=args.rollout_bias_unlearning_eta,
            rollout_bias_unlearning_scope=args.rollout_bias_unlearning_scope,
            rollout_bias_unlearning_stalled_task_indices=args.rollout_bias_unlearning_stalled_task_indices,
            rollout_bias_unlearning_target_task_count=args.rollout_bias_unlearning_target_task_count,
            rollout_bias_unlearning_cv_quantile=args.rollout_bias_unlearning_cv_quantile,
            rollout_bias_unlearning_tail_quantile=args.rollout_bias_unlearning_tail_quantile,
            rollout_bias_unlearning_min_source_tasks=args.rollout_bias_unlearning_min_source_tasks,
            rollout_bias_unlearning_warmup_steps=args.rollout_bias_unlearning_warmup_steps,
            rollout_bias_unlearning_epsilon=args.rollout_bias_unlearning_epsilon,
            rollout_bias_unlearning_noise_scale=args.rollout_bias_unlearning_noise_scale,
            rollout_bias_unlearning_noise_clip=args.rollout_bias_unlearning_noise_clip,
            rollout_bias_unlearning_target_mode=args.rollout_bias_unlearning_target_mode,
            xtd_task_balance_mode=args.xtd_task_balance_mode,
            xtd_task_balance_beta=args.xtd_task_balance_beta,
            xtd_task_balance_min=args.xtd_task_balance_min,
            xtd_task_balance_max=args.xtd_task_balance_max,
            xtd_dispersion_weighting_enabled=args.xtd_dispersion_weighting_enabled,
            xtd_dispersion_sampling_enabled=args.xtd_dispersion_sampling_enabled,
            xtd_dispersion_xtd_mix=args.xtd_dispersion_xtd_mix,
            xtd_dispersion_floor_ratio=args.xtd_dispersion_floor_ratio,
            xtd_dispersion_beta=args.xtd_dispersion_beta,
            xtd_dispersion_min=args.xtd_dispersion_min,
            xtd_dispersion_max=args.xtd_dispersion_max,
            xtd_dispersion_sampling_mix=args.xtd_dispersion_sampling_mix,
            xtd_dispersion_transition_sampling_enabled=args.xtd_dispersion_transition_sampling_enabled,
            xtd_dispersion_transition_candidate_size=args.xtd_dispersion_transition_candidate_size,
            xtd_dispersion_transition_beta=args.xtd_dispersion_transition_beta,
            xtd_dispersion_transition_max_weight=args.xtd_dispersion_transition_max_weight,
            xtd_hard_replay_enabled=args.xtd_hard_replay_enabled,
            xtd_hard_replay_mode=args.xtd_hard_replay_mode,
            xtd_hard_replay_candidate_size=args.xtd_hard_replay_candidate_size,
            xtd_hard_replay_mix=args.xtd_hard_replay_mix,
            xtd_hard_replay_deficit_alpha=args.xtd_hard_replay_deficit_alpha,
            xtd_hard_replay_tail_threshold=args.xtd_hard_replay_tail_threshold,
            xtd_quadrant_rescue_strength=args.xtd_quadrant_rescue_strength,
            xtd_intra_sampling_mode=args.xtd_intra_sampling_mode,
            xtd_intra_sampling_candidate_size=args.xtd_intra_sampling_candidate_size,
            xtd_intra_sampling_mix=args.xtd_intra_sampling_mix,
            xtd_intra_sampling_beta=args.xtd_intra_sampling_beta,
            xtd_intra_sampling_top_quantile=args.xtd_intra_sampling_top_quantile,
            xtd_intra_sampling_positive_threshold=args.xtd_intra_sampling_positive_threshold,
            xtd_intra_sampling_low_positive_ratio_threshold=args.xtd_intra_sampling_low_positive_ratio_threshold,
            xtd_activity_score_mode=args.xtd_activity_score_mode,
            xtd_activity_top_quantile=args.xtd_activity_top_quantile,
            xtd_activity_epsilon=args.xtd_activity_epsilon,
            xtd_dead_score_mode=args.xtd_dead_score_mode,
            xtd_performance_delta_kappa=args.xtd_performance_delta_kappa,
            xtd_recovery_enabled=args.xtd_recovery_enabled,
            xtd_recovery_lambda_max=args.xtd_recovery_lambda_max,
            xtd_recovery_action_beta=args.xtd_recovery_action_beta,
            task_dropout_enabled=args.task_dropout_enabled,
            task_dropout_actor_enabled=args.task_dropout_actor_enabled,
            task_dropout_critic_enabled=args.task_dropout_critic_enabled,
            task_dropout_actor_base_rate=args.task_dropout_actor_base_rate,
            task_dropout_critic_base_rate=args.task_dropout_critic_base_rate,
            task_dropout_max_rate=args.task_dropout_max_rate,
            task_dropout_location=args.task_dropout_location,
            task_dropout_warmup_steps=args.task_dropout_warmup_steps,
            task_dropout_ramp_steps=args.task_dropout_ramp_steps,
            within_task_q_gap_weight_warmup_steps=args.within_task_q_gap_weight_warmup_steps,
            within_task_q_gap_weight_uncertainty_mode=args.within_task_q_gap_weight_uncertainty_mode,
            within_task_q_gap_weight_expectile=args.within_task_q_gap_weight_expectile,
            within_task_q_gap_weight_expectile_excess_scale=args.within_task_q_gap_weight_expectile_excess_scale,
            within_task_q_gap_weight_expectile_iters=args.within_task_q_gap_weight_expectile_iters,
            within_task_q_gap_weight_top_percentile=args.within_task_q_gap_weight_top_percentile,
            adaptive_task_sampling_enabled=args.adaptive_task_sampling_enabled,
            adaptive_task_sampling_warmup_steps=args.adaptive_task_sampling_warmup_steps,
            adaptive_task_return_ema_tau=args.adaptive_task_return_ema_tau,
            adaptive_task_progress_ema_tau=args.adaptive_task_progress_ema_tau,
            adaptive_task_useful_ema_tau=args.adaptive_task_useful_ema_tau,
            adaptive_task_return_beta=args.adaptive_task_return_beta,
            adaptive_task_progress_beta=args.adaptive_task_progress_beta,
            adaptive_task_weight_min=args.adaptive_task_weight_min,
            adaptive_task_weight_max=args.adaptive_task_weight_max,
            adaptive_task_useful_epsilon=args.adaptive_task_useful_epsilon,
            adaptive_task_sampling_score_max=args.adaptive_task_sampling_score_max,
            stalled_task_micro_signal_protection_enabled=args.stalled_task_micro_signal_protection_enabled,
            stalled_task_protection_warmup_steps=args.stalled_task_protection_warmup_steps,
            stalled_task_return_deficit_threshold=args.stalled_task_return_deficit_threshold,
            stalled_task_progress_stagnation_threshold=args.stalled_task_progress_stagnation_threshold,
            stalled_task_useful_fraction_threshold=args.stalled_task_useful_fraction_threshold,
            trajectory_return_sampling_enabled=args.trajectory_return_sampling_enabled,
            trajectory_return_sampling_warmup_steps=args.trajectory_return_sampling_warmup_steps,
            trajectory_return_weight_beta=args.trajectory_return_weight_beta,
            trajectory_return_min_score=args.trajectory_return_min_score,
            trajectory_return_candidate_size=args.trajectory_return_candidate_size,
            trajectory_return_adaptive_mix_enabled=args.trajectory_return_adaptive_mix_enabled,
            dual_actor_enabled=args.dual_actor_enabled,
            success_buffer_size=args.success_buffer_size,
            bc_batch_size=args.bc_batch_size,
            bc_loss_weight=args.bc_loss_weight,
            lambda_bc=args.lambda_bc,
            use_success_only_bc=args.use_success_only_bc,
            bc_min_success_samples=args.bc_min_success_samples,
            bc_route_requires_ready=args.bc_route_requires_ready,
            manual_bc_task_indices=args.manual_bc_task_indices,
            learned_threshold=args.learned_threshold,
            learned_patience=args.learned_patience,
            learned_success_ema_tau=args.learned_success_ema_tau,
            internal_learned_partition_enabled=args.internal_learned_partition_enabled,
            internal_learned_td_ratio_threshold=args.internal_learned_td_ratio_threshold,
            internal_learned_improve_ratio_threshold=args.internal_learned_improve_ratio_threshold,
            learned_status_update_interval_evals=args.learned_status_update_interval_evals,
            solved_success_threshold=args.solved_success_threshold,
            unsolved_success_threshold=args.unsolved_success_threshold,
            solved_eval_passes_required=args.solved_eval_passes_required,
            solved_lock_enabled=args.solved_lock_enabled,
            solved_critic_weight=args.solved_critic_weight,
            offload_online_replay=args.offload_online_replay,
            unlearning_mode=args.unlearning_mode,
            unlearning_weight=args.unlearning_weight,
            unlearning_batch_size=args.unlearning_batch_size,
            critic_uam_enabled=args.critic_uam_enabled,
            critic_uam_batch_size=args.critic_uam_batch_size,
            critic_uam_interval=args.critic_uam_interval,
            critic_uam_rho_q=args.critic_uam_rho_q,
            critic_uam_beta_l=args.critic_uam_beta_l,
            critic_uam_conflict_mode=args.critic_uam_conflict_mode,
            critic_uam_conflict_threshold=args.critic_uam_conflict_threshold,
            critic_uam_update_mode=args.critic_uam_update_mode,
            critic_uam_sample_level=args.critic_uam_sample_level,
            critic_uam_scope=args.critic_uam_scope,
            critic_uam_eps=args.critic_uam_eps,
            critic_uam_delta_clip=args.critic_uam_delta_clip,
            critic_uam_harm_norm_ema_tau=args.critic_uam_harm_norm_ema_tau,
            reset_on_new_solved=args.reset_on_new_solved,
            dynamic_reset_target=args.dynamic_reset_target,
            dynamic_reset_mode=args.dynamic_reset_mode,
            stall_reset_enabled=args.stall_reset_enabled,
            stall_reset_patience_evals=args.stall_reset_patience_evals,
            stall_reset_min_delta=args.stall_reset_min_delta,
            stall_reset_target_task=args.stall_reset_target_task,
            stall_reset_cooldown_evals=args.stall_reset_cooldown_evals,
            stall_reset_metric_source=args.stall_reset_metric_source,
            stall_reset_xtd_gap_beta=args.stall_reset_xtd_gap_beta,
            stall_reset_cv_threshold=args.stall_reset_cv_threshold,
            progress_noise_enabled=args.progress_noise_enabled,
            progress_noise_sigma=args.progress_noise_sigma,
            progress_noise_beta=args.progress_noise_beta,
            progress_noise_std_min=args.progress_noise_std_min,
            progress_alpha_enabled=args.progress_alpha_enabled,
            progress_alpha_max=args.progress_alpha_max,
            progress_alpha_beta=args.progress_alpha_beta,
            progress_alpha_cv_threshold=args.progress_alpha_cv_threshold,
            task_state_enabled=args.task_state_enabled,
            task_state_sampling_beta=args.task_state_sampling_beta,
            task_state_grad_damping_enabled=args.task_state_grad_damping_enabled,
            task_state_grad_damping_power=args.task_state_grad_damping_power,
            task_state_grad_damping_min_weight=args.task_state_grad_damping_min_weight,
            task_state_progress_std_threshold=args.task_state_progress_std_threshold,
            task_state_progress_std_gamma=args.task_state_progress_std_gamma,
            task_state_exploration_enabled=args.task_state_exploration_enabled,
            task_state_exploration_alpha_max=args.task_state_exploration_alpha_max,
            task_state_exploration_beta=args.task_state_exploration_beta,
            task_state_exploration_progress_threshold=args.task_state_exploration_progress_threshold,
            single_task_focus_enabled=args.single_task_focus_enabled,
            single_task_focus_task_idx=args.single_task_focus_task_idx,
            single_task_focus_task_name=args.single_task_focus_task_name,
            single_task_focus_switch_step=args.single_task_focus_switch_step,
            single_task_focus_from_start=args.single_task_focus_from_start,
            single_task_focus_keep_online_replay=args.single_task_focus_keep_online_replay,
            single_task_focus_clear_replay_on_switch=args.single_task_focus_clear_replay_on_switch,
            single_task_focus_switch_reset_target=args.single_task_focus_switch_reset_target,
            single_task_focus_switch_reset_mode=args.single_task_focus_switch_reset_mode,
            reset_target=args.reset_target,
            reset_mode=args.reset_mode,
            reset_steps=args.reset_steps,
            late_reset_target=args.late_reset_target,
            late_reset_mode=args.late_reset_mode,
            late_reset_steps=args.late_reset_steps,
        ),
        training_config=OffPolicyTrainingConfig(
            total_steps=args.total_steps,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            warmstart_steps=args.warmstart_steps,
            evaluation_frequency=args.evaluation_frequency,
        ),
        checkpoint=True,
        resume=args.resume,
    )

    if args.track:
        assert args.wandb_project is not None and args.wandb_entity is not None
        run.enable_wandb(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=run,
            resume="allow",
        )

    run.start()


if __name__ == "__main__":
    main()
