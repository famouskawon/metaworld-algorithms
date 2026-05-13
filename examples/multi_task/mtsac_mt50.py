from dataclasses import dataclass

from mtsac_mt10 import Args as MT10Args, build_run_name as build_mt10_run_name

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
import tyro


@dataclass(frozen=True)
class Args(MT10Args):
    buffer_size: int = int(1e6)
    batch_size: int = 1250


def build_run_name(args: Args) -> str:
    if args.run_name is not None:
        return args.run_name
    return build_mt10_run_name(args).replace("mt10_", "mt50_", 1)


def main() -> None:
    args = tyro.cli(Args)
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

    run = Run(
        run_name=build_run_name(args),
        seed=args.seed,
        data_dir=args.data_dir,
        env=MetaworldConfig(
            env_id="MT50",
            terminate_on_success=False,
            vector_strategy=args.vector_strategy,
        ),
        algorithm=MTSACConfig(
            num_tasks=50,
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
