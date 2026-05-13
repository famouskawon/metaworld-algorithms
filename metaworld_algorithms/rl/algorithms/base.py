import abc
import time
from collections import deque
from typing import Deque, Generic, Self, TypeVar, override

import numpy as np
import numpy.typing as npt
import orbax.checkpoint as ocp
from flax import struct
from jaxtyping import Float

from metaworld_algorithms.checkpoint import (
    get_checkpoint_save_args,
    to_json_serializable,
)
from metaworld_algorithms.config.envs import EnvConfig, MetaLearningEnvConfig
from metaworld_algorithms.config.rl import (
    AlgorithmConfig,
    GradientBasedMetaLearningTrainingConfig,
    MetaLearningTrainingConfig,
    OffPolicyTrainingConfig,
    OnPolicyTrainingConfig,
    RNNBasedMetaLearningTrainingConfig,
    TrainingConfig,
)
from metaworld_algorithms.monitoring.utils import log
from metaworld_algorithms.rl.buffers import (
    AbstractReplayBuffer,
    MultiTaskReplayBuffer,
    MultiTaskRolloutBuffer,
    ReplayBuffer,
)
from metaworld_algorithms.types import (
    Action,
    AuxPolicyOutputs,
    CheckpointMetadata,
    GymVectorEnv,
    LogDict,
    MetaLearningAgent,
    Observation,
    ReplayBufferCheckpoint,
    ReplayBufferSamples,
    RNNState,
    Rollout,
)

AlgorithmConfigType = TypeVar("AlgorithmConfigType", bound=AlgorithmConfig)
TrainingConfigType = TypeVar("TrainingConfigType", bound=TrainingConfig)
EnvConfigType = TypeVar("EnvConfigType", bound=EnvConfig)
MetaLearningTrainingConfigType = TypeVar(
    "MetaLearningTrainingConfigType", bound=MetaLearningTrainingConfig
)
DataType = TypeVar("DataType", ReplayBufferSamples, Rollout, list[Rollout])


def build_eval_metrics(
    mean_success_rate: float,
    mean_returns: float,
    mean_success_per_task: dict[str, float],
    evaluation_returns_per_task: dict[str, list[float]] | None = None,
) -> dict[str, float]:
    worst_success = (
        min(mean_success_per_task.values()) if mean_success_per_task else 0.0
    )
    metrics = {
        "charts/mean_success_rate": float(mean_success_rate),
        "charts/mean_evaluation_return": float(mean_returns),
        "eval/mean_success": float(mean_success_rate),
        "eval/worst_success": float(worst_success),
        "eval/mean_return": float(mean_returns),
    } | {
        f"charts/{task_name}_success_rate": float(success_rate)
        for task_name, success_rate in mean_success_per_task.items()
    } | {
        f"eval/task_success/{task_name}": float(success_rate)
        for task_name, success_rate in mean_success_per_task.items()
    }
    if evaluation_returns_per_task is not None:
        metrics |= {
            f"charts/{task_name}_evaluation_return": float(np.mean(task_returns))
            for task_name, task_returns in evaluation_returns_per_task.items()
            if task_returns
        }
        metrics |= {
            f"eval/return/{task_name}": float(np.mean(task_returns))
            for task_name, task_returns in evaluation_returns_per_task.items()
            if task_returns
        }
    return metrics


class Algorithm(
    abc.ABC,
    Generic[AlgorithmConfigType, TrainingConfigType, EnvConfigType, DataType],
    struct.PyTreeNode,
):
    """Based on https://github.com/kevinzakka/nanorl/blob/main/nanorl/agent.py"""

    num_tasks: int = struct.field(pytree_node=False)
    gamma: float = struct.field(pytree_node=False)

    @staticmethod
    @abc.abstractmethod
    def initialize(
        config: AlgorithmConfigType, env_config: EnvConfigType, seed: int = 1
    ) -> "Algorithm": ...

    @abc.abstractmethod
    def get_num_params(self) -> dict[str, int]: ...

    @abc.abstractmethod
    def train(
        self,
        config: TrainingConfigType,
        envs: GymVectorEnv,
        env_config: EnvConfigType,
        run_timestamp: str | None = None,
        seed: int = 1,
        track: bool = True,
        checkpoint_manager: ocp.CheckpointManager | None = None,
        checkpoint_metadata: CheckpointMetadata | None = None,
        buffer_checkpoint: ReplayBufferCheckpoint | None = None,
    ) -> Self: ...


class MetaLearningAlgorithm(
    Algorithm[
        AlgorithmConfigType,
        MetaLearningTrainingConfigType,
        MetaLearningEnvConfig,
        DataType,
    ],
    Generic[AlgorithmConfigType, MetaLearningTrainingConfigType, DataType],
):
    @staticmethod
    @abc.abstractmethod
    def initialize(
        config: AlgorithmConfigType, env_config: MetaLearningEnvConfig, seed: int = 1
    ) -> "MetaLearningAlgorithm": ...

    @abc.abstractmethod
    def update(self, data: DataType) -> tuple[Self, LogDict]: ...

    @abc.abstractmethod
    def wrap(self) -> MetaLearningAgent: ...

    @abc.abstractmethod
    def train(
        self,
        config: MetaLearningTrainingConfigType,
        envs: GymVectorEnv,
        env_config: MetaLearningEnvConfig,
        run_timestamp: str | None = None,
        seed: int = 1,
        track: bool = True,
        checkpoint_manager: ocp.CheckpointManager | None = None,
        checkpoint_metadata: CheckpointMetadata | None = None,
        buffer_checkpoint: ReplayBufferCheckpoint | None = None,
    ) -> Self: ...


class GradientBasedMetaLearningAlgorithm(
    MetaLearningAlgorithm[
        AlgorithmConfigType, GradientBasedMetaLearningTrainingConfig, list[Rollout]
    ],
    Generic[AlgorithmConfigType],
):
    @abc.abstractmethod
    def sample_action_and_aux(
        self, observation: Observation
    ) -> tuple[Self, Action, AuxPolicyOutputs]: ...

    def spawn_rollout_buffer(
        self,
        env_config: EnvConfig,
        training_config: GradientBasedMetaLearningTrainingConfig,
        seed: int | None = None,
    ) -> MultiTaskRolloutBuffer:
        return MultiTaskRolloutBuffer(
            num_tasks=training_config.meta_batch_size,
            num_rollout_steps=training_config.rollouts_per_task
            * env_config.max_episode_steps,
            env_obs_space=env_config.observation_space,
            env_action_space=env_config.action_space,
            seed=seed,
        )

    @abc.abstractmethod
    def adapt(self, rollouts: Rollout) -> Self: ...

    @abc.abstractmethod
    def init_ensemble_networks(self) -> Self: ...

    @override
    def train(
        self,
        config: GradientBasedMetaLearningTrainingConfig,
        envs: GymVectorEnv,
        env_config: MetaLearningEnvConfig,
        run_timestamp: str | None = None,
        seed: int = 1,
        track: bool = True,
        checkpoint_manager: ocp.CheckpointManager | None = None,
        checkpoint_metadata: CheckpointMetadata | None = None,
        buffer_checkpoint: ReplayBufferCheckpoint | None = None,
    ) -> Self:
        global_episodic_return: Deque[float] = deque([], maxlen=20 * self.num_tasks)
        global_episodic_length: Deque[int] = deque([], maxlen=20 * self.num_tasks)
        start_step, episodes_ended = 0, 0

        if checkpoint_metadata is not None:
            start_step = checkpoint_metadata["step"]
            episodes_ended = checkpoint_metadata["episodes_ended"]

        rollout_buffer = self.spawn_rollout_buffer(env_config, config, seed)

        # NOTE: We assume that eval evns are deterministically initialised and there's no state
        # that needs to be carried over when they're used.
        eval_envs = env_config.spawn_test(seed)

        start_time = time.time()

        steps_per_iter = (
            config.meta_batch_size
            * config.rollouts_per_task
            * env_config.max_episode_steps
            * (config.num_inner_gradient_steps + 1)
        )

        for _iter in range(
            start_step, config.total_steps // steps_per_iter
        ):  # Outer step
            global_step = _iter * steps_per_iter
            print(f"Iteration {_iter}, Global num of steps {global_step}")

            envs.call("sample_tasks")
            self = self.init_ensemble_networks()
            all_rollouts: list[Rollout] = []

            # Sampling step
            # Collect num_inner_gradient_steps D datasets + collect 1 D' dataset
            for _step in range(config.num_inner_gradient_steps + 1):
                print(f"- Collecting inner step {_step}")
                obs, _ = envs.reset()
                rollout_buffer.reset()
                episode_started = np.ones((envs.num_envs,))

                while not rollout_buffer.ready:
                    self, actions, aux_policy_outs = self.sample_action_and_aux(obs)

                    next_obs, rewards, terminations, truncations, infos = envs.step(
                        actions
                    )

                    rollout_buffer.add(
                        obs,
                        actions,
                        rewards,
                        episode_started,
                        value=aux_policy_outs.get("value"),
                        log_prob=aux_policy_outs.get("log_prob"),
                        mean=aux_policy_outs.get("mean"),
                        std=aux_policy_outs.get("std"),
                    )

                    episode_started = np.logical_or(terminations, truncations)
                    obs = next_obs

                    for i, env_ended in enumerate(episode_started):
                        if env_ended:
                            global_episodic_return.append(
                                infos["final_info"]["episode"]["r"][i]
                            )
                            global_episodic_length.append(
                                infos["final_info"]["episode"]["l"][i]
                            )

                rollouts = rollout_buffer.get()
                all_rollouts.append(rollouts)

                # Inner policy update for the sake of sampling close to adapted policy during the
                # computation of the objective.
                if _step < config.num_inner_gradient_steps:
                    print(f"- Adaptation step {_step}")
                    self = self.adapt(rollouts)

            mean_episodic_return = np.mean(list(global_episodic_return))
            print("- Mean episodic return: ", mean_episodic_return)
            if track:
                log(
                    {"charts/mean_episodic_returns": mean_episodic_return},
                    step=global_step,
                )

            # Outer policy update
            print("- Computing outer step")
            self, logs = self.update(all_rollouts)

            # Evaluation
            if global_step % config.evaluation_frequency == 0 and global_step > 0:
                print("- Evaluating on the test set...")
                mean_success_rate, mean_returns, mean_success_per_task = (
                    env_config.evaluate_metalearning(eval_envs, self.wrap())
                )

                eval_metrics = {
                    "charts/mean_success_rate": float(mean_success_rate),
                    "charts/mean_evaluation_return": float(mean_returns),
                } | {
                    f"charts/{task_name}_success_rate": float(success_rate)
                    for task_name, success_rate in mean_success_per_task.items()
                }

                if config.evaluate_on_train:
                    print("- Evaluating on the train set...")
                    _, _, eval_success_rate_per_train_task = (
                        env_config.evaluate_metalearning_on_train(
                            envs=envs,
                            agent=self.wrap(),
                        )
                    )
                    for (
                        task_name,
                        success_rate,
                    ) in eval_success_rate_per_train_task.items():
                        eval_metrics[f"charts/{task_name}_train_success_rate"] = float(
                            success_rate
                        )

                print(
                    f"Mean evaluation success rate: {mean_success_rate:.4f}"
                    + f" return: {mean_returns:.4f}"
                )

                if track:
                    log(eval_metrics, step=global_step)

                if checkpoint_manager is not None:
                    checkpoint_manager.save(
                        global_step,
                        args=get_checkpoint_save_args(
                            self,
                            envs,
                            global_step,
                            episodes_ended,
                            run_timestamp,
                        ),
                        metrics=to_json_serializable(
                            {
                                k.removeprefix("charts/"): v
                                for k, v in eval_metrics.items()
                            }
                        ),
                    )
                    print("- Saved Model")

            # Logging
            print(logs)
            sps = global_step / (time.time() - start_time)
            print("- SPS: ", sps)
            if track:
                log({"charts/SPS": sps} | logs, step=global_step)

        eval_envs.close()
        del eval_envs

        return self


class RNNBasedMetaLearningAlgorithm(
    MetaLearningAlgorithm[
        AlgorithmConfigType, RNNBasedMetaLearningTrainingConfig, Rollout
    ],
    Generic[AlgorithmConfigType],
):
    @abc.abstractmethod
    def sample_action_and_aux(
        self, state: RNNState, observation: Observation
    ) -> tuple[Self, RNNState, Action, AuxPolicyOutputs]: ...

    def spawn_rollout_buffer(
        self,
        env_config: EnvConfig,
        training_config: RNNBasedMetaLearningTrainingConfig,
        example_state: RNNState,
        seed: int | None = None,
    ) -> MultiTaskRolloutBuffer:
        return MultiTaskRolloutBuffer(
            num_tasks=training_config.meta_batch_size,
            num_rollout_steps=training_config.rollouts_per_task
            * env_config.max_episode_steps,
            env_obs_space=env_config.observation_space,
            env_action_space=env_config.action_space,
            rnn_state_dim=example_state.shape[-1],
            seed=seed,
        )

    @abc.abstractmethod
    def init_recurrent_state(self, batch_size: int) -> tuple[Self, RNNState]: ...

    @abc.abstractmethod
    def reset_recurrent_state(
        self, current_state: RNNState, reset_mask: npt.NDArray[np.bool_]
    ) -> tuple[Self, RNNState]: ...

    @override
    def train(
        self,
        config: RNNBasedMetaLearningTrainingConfig,
        envs: GymVectorEnv,
        env_config: MetaLearningEnvConfig,
        run_timestamp: str | None = None,
        seed: int = 1,
        track: bool = True,
        checkpoint_manager: ocp.CheckpointManager | None = None,
        checkpoint_metadata: CheckpointMetadata | None = None,
        buffer_checkpoint: ReplayBufferCheckpoint | None = None,
    ) -> Self:
        global_episodic_return: Deque[float] = deque([], maxlen=20 * self.num_tasks)
        global_episodic_length: Deque[int] = deque([], maxlen=20 * self.num_tasks)
        start_step, episodes_ended = 0, 0

        if checkpoint_metadata is not None:
            start_step = checkpoint_metadata["step"]
            episodes_ended = checkpoint_metadata["episodes_ended"]

        _, example_state = self.init_recurrent_state(config.meta_batch_size)
        rollout_buffer = self.spawn_rollout_buffer(
            env_config, config, example_state, seed
        )

        # NOTE: We assume that eval evns are deterministically initialised and there's no state
        # that needs to be carried over when they're used.
        eval_envs = env_config.spawn_test(seed)

        start_time = time.time()

        steps_per_iter = (
            config.meta_batch_size
            * config.rollouts_per_task
            * env_config.max_episode_steps
        )

        for _iter in range(
            start_step, config.total_steps // steps_per_iter
        ):  # Outer step
            global_step = _iter * steps_per_iter
            print(f"Iteration {_iter}, Global num of steps {global_step}")

            envs.call("sample_tasks")
            self, states = self.init_recurrent_state(config.meta_batch_size)
            obs, _ = envs.reset()
            rollout_buffer.reset()
            episode_started = np.ones((envs.num_envs,))

            while not rollout_buffer.ready:
                self, next_states, actions, aux_policy_outs = (
                    self.sample_action_and_aux(states, obs)
                )

                next_obs, rewards, terminations, truncations, infos = envs.step(actions)

                rollout_buffer.add(
                    obs,
                    actions,
                    rewards,
                    episode_started,
                    value=aux_policy_outs.get("value"),
                    log_prob=aux_policy_outs.get("log_prob"),
                    mean=aux_policy_outs.get("mean"),
                    std=aux_policy_outs.get("std"),
                    rnn_state=states,
                )

                episode_started = np.logical_or(terminations, truncations)
                obs = next_obs
                states = next_states

                for i, env_ended in enumerate(episode_started):
                    if env_ended:
                        global_episodic_return.append(
                            infos["final_info"]["episode"]["r"][i]
                        )
                        global_episodic_length.append(
                            infos["final_info"]["episode"]["l"][i]
                        )

            rollouts = rollout_buffer.get()

            mean_episodic_return = np.mean(list(global_episodic_return))
            print("- Mean episodic return: ", mean_episodic_return)
            if track:
                log(
                    {"charts/mean_episodic_returns": mean_episodic_return},
                    step=global_step,
                )

            # Outer policy update
            print("- Computing update")
            self, logs = self.update(rollouts)

            # Evaluation
            if global_step % config.evaluation_frequency == 0 and global_step > 0:
                print("- Evaluating on the test set...")
                mean_success_rate, mean_returns, mean_success_per_task = (
                    env_config.evaluate_metalearning(eval_envs, self.wrap())
                )

                eval_metrics = {
                    "charts/mean_success_rate": float(mean_success_rate),
                    "charts/mean_evaluation_return": float(mean_returns),
                } | {
                    f"charts/{task_name}_success_rate": float(success_rate)
                    for task_name, success_rate in mean_success_per_task.items()
                }

                if config.evaluate_on_train:
                    print("- Evaluating on the train set...")
                    _, _, eval_success_rate_per_train_task = (
                        env_config.evaluate_metalearning_on_train(
                            envs=envs,
                            agent=self.wrap(),
                        )
                    )
                    for (
                        task_name,
                        success_rate,
                    ) in eval_success_rate_per_train_task.items():
                        eval_metrics[f"charts/{task_name}_train_success_rate"] = float(
                            success_rate
                        )

                print(
                    f"Mean evaluation success rate: {mean_success_rate:.4f}"
                    + f" return: {mean_returns:.4f}"
                )

                if track:
                    log(eval_metrics, step=global_step)

                if checkpoint_manager is not None:
                    checkpoint_manager.save(
                        global_step,
                        args=get_checkpoint_save_args(
                            self,
                            envs,
                            global_step,
                            episodes_ended,
                            run_timestamp,
                        ),
                        metrics={
                            k.removeprefix("charts/"): v
                            for k, v in eval_metrics.items()
                        },
                    )
                    print("- Saved Model")

            # Logging
            print(
                {
                    k: v
                    for k, v in logs.items()
                    if not (k.startswith("nn") or k.startswith("data"))
                }
            )
            sps = global_step / (time.time() - start_time)
            print("- SPS: ", sps)
            if track:
                log({"charts/SPS": sps} | logs, step=global_step)

        eval_envs.close()
        del eval_envs

        return self


class OffPolicyAlgorithm(
    Algorithm[
        AlgorithmConfigType, OffPolicyTrainingConfig, EnvConfig, ReplayBufferSamples
    ],
    Generic[AlgorithmConfigType],
):
    @abc.abstractmethod
    def spawn_replay_buffer(
        self, env_config: EnvConfig, config: OffPolicyTrainingConfig, seed: int = 1
    ) -> AbstractReplayBuffer: ...

    @abc.abstractmethod
    def update(
        self, data: ReplayBufferSamples, log_task_metrics: bool = False
    ) -> tuple[Self, LogDict]: ...

    @abc.abstractmethod
    def sample_action(self, observation: Observation) -> tuple[Self, Action]: ...

    @abc.abstractmethod
    def eval_action(self, observations: Observation) -> Action: ...

    def reset(self, env_mask: npt.NDArray[np.bool_]) -> None:
        del env_mask
        pass  # For evaluation interface compatibility

    def maybe_parameter_reset(self, total_steps: int) -> tuple[Self, LogDict]:
        del total_steps
        return self, {}

    def maybe_single_task_focus_switch(
        self, total_steps: int
    ) -> tuple[Self, LogDict, bool]:
        del total_steps
        return self, {}, False

    def spawn_success_buffer(
        self, env_config: EnvConfig, config: OffPolicyTrainingConfig, seed: int = 1
    ) -> ReplayBuffer | None:
        del env_config, config, seed
        return None

    def update_with_success_buffer(
        self,
        data: ReplayBufferSamples,
        success_buffer: ReplayBuffer | None,
        replay_buffer: AbstractReplayBuffer | None = None,
        log_task_metrics: bool = False,
    ) -> tuple[Self, LogDict]:
        del success_buffer, replay_buffer
        return self.update(data, log_task_metrics)

    def update_task_solved_status(
        self,
        mean_success_per_task: dict[str, float],
        task_names: list[str],
        total_steps: int,
    ) -> tuple[Self, LogDict]:
        del mean_success_per_task, task_names, total_steps
        return self, {}

    def get_task_solved_mask(self) -> npt.NDArray[np.bool_] | None:
        return None

    def get_replay_sampling_task_mask(self) -> npt.NDArray[np.bool_] | None:
        return None

    def get_online_replay_task_mask(self) -> npt.NDArray[np.bool_] | None:
        return None

    def register_successful_tasks(
        self, task_indices: npt.NDArray[np.int_]
    ) -> tuple[Self, LogDict]:
        del task_indices
        return self, {}

    def update_train_task_metrics(
        self,
        mean_train_return_per_task: dict[str, float],
        task_names: list[str],
        total_steps: int,
    ) -> tuple[Self, LogDict]:
        del mean_train_return_per_task, task_names, total_steps
        return self, {}

    def get_replay_sampling_task_distribution(
        self, task_indices: npt.NDArray[np.int_]
    ) -> tuple[npt.NDArray[np.float32] | None, LogDict]:
        del task_indices
        return None, {}

    def uses_trajectory_return_weighted_sampling(self) -> bool:
        return False

    def get_transition_sampling_options(
        self,
        total_steps: int,
        replay_buffer: AbstractReplayBuffer | None = None,
    ) -> tuple[dict[str, object], LogDict]:
        del total_steps, replay_buffer
        return {}, {}

    def get_diagnostic_metrics(
        self,
        replay_buffer: AbstractReplayBuffer | None,
        task_names: list[str],
    ) -> dict[str, float]:
        del replay_buffer, task_names
        return {}

    @override
    def train(
        self,
        config: OffPolicyTrainingConfig,
        envs: GymVectorEnv,
        env_config: EnvConfig,
        run_timestamp: str | None = None,
        seed: int = 1,
        track: bool = True,
        checkpoint_manager: ocp.CheckpointManager | None = None,
        checkpoint_metadata: CheckpointMetadata | None = None,
        buffer_checkpoint: ReplayBufferCheckpoint | None = None,
    ) -> Self:
        global_episodic_return: Deque[float] = deque([], maxlen=20 * self.num_tasks)
        global_episodic_length: Deque[int] = deque([], maxlen=20 * self.num_tasks)
        try:
            task_names = list(envs.get_attr("task_name"))
        except (AttributeError, KeyError):
            task_names = [f"task_{task_idx}" for task_idx in range(self.num_tasks)]
        task_episodic_return = {
            task_name: deque([], maxlen=20) for task_name in task_names
        }

        obs, _ = envs.reset()

        done = np.full((envs.num_envs,), False)
        start_step, episodes_ended = 0, 0

        if checkpoint_metadata is not None:
            start_step = checkpoint_metadata["step"]
            episodes_ended = checkpoint_metadata["episodes_ended"]

        replay_buffer = self.spawn_replay_buffer(env_config, config, seed)
        if buffer_checkpoint is not None:
            replay_buffer.load_checkpoint(buffer_checkpoint)
        success_buffer = self.spawn_success_buffer(env_config, config, seed)
        episode_trajectories = [
            {
                "obs": [],
                "next_obs": [],
                "actions": [],
                "rewards": [],
                "dones": [],
                "buffer_rows": [],
                "task_ids": [],
            }
            for _ in range(envs.num_envs)
        ]
        episode_success = np.zeros((envs.num_envs,), dtype=bool)
        track_replay_trajectory_returns = isinstance(
            replay_buffer, MultiTaskReplayBuffer
        ) and self.uses_trajectory_return_weighted_sampling()

        start_time = time.time()

        for global_step in range(start_step, config.total_steps // envs.num_envs):
            total_steps = global_step * envs.num_envs

            self, reset_logs = self.maybe_parameter_reset(total_steps)
            if reset_logs:
                print(f"total_steps={total_steps}, parameter reset triggered")
                if track:
                    log(reset_logs, step=total_steps)

            self, focus_logs, clear_replay_buffers = self.maybe_single_task_focus_switch(
                total_steps
            )
            if clear_replay_buffers:
                replay_buffer.reset()
                if success_buffer is not None:
                    success_buffer.reset()
                for trajectory in episode_trajectories:
                    for key in trajectory:
                        trajectory[key].clear()
                episode_success.fill(False)
            if focus_logs and track:
                log(focus_logs, step=total_steps)

            if global_step < config.warmstart_steps:
                actions = envs.action_space.sample()
            else:
                self, actions = self.sample_action(obs)

            next_obs, rewards, terminations, truncations, infos = envs.step(actions)
            done = np.logical_or(terminations, truncations)

            buffer_obs = next_obs
            if "final_obs" in infos:
                buffer_obs = np.where(
                    done[:, None], np.stack(infos["final_obs"]), next_obs
                )
            task_ids = None
            if success_buffer is not None or track_replay_trajectory_returns:
                task_ids = np.argmax(obs[:, -self.num_tasks :], axis=1)
            replay_add_task_mask = None
            if isinstance(replay_buffer, MultiTaskReplayBuffer):
                replay_add_task_mask = self.get_online_replay_task_mask()
                replay_row_idx = replay_buffer.pos
            else:
                replay_row_idx = None

            if (
                replay_add_task_mask is not None
                and isinstance(replay_buffer, MultiTaskReplayBuffer)
            ):
                replay_buffer.add_with_task_mask(
                    obs,
                    buffer_obs,
                    actions,
                    rewards,
                    done,
                    replay_add_task_mask,
                )
            else:
                replay_buffer.add(obs, buffer_obs, actions, rewards, done)

            if success_buffer is not None or track_replay_trajectory_returns:
                success = np.asarray(
                    infos.get("success", np.zeros((envs.num_envs,), dtype=np.float32))
                )
                success_mask = success > 0.5
                successful_task_indices: list[int] = []

                for env_idx in range(envs.num_envs):
                    trajectory = episode_trajectories[env_idx]
                    trajectory["obs"].append(obs[env_idx].copy())
                    trajectory["next_obs"].append(buffer_obs[env_idx].copy())
                    trajectory["actions"].append(actions[env_idx].copy())
                    trajectory["rewards"].append(np.array(rewards[env_idx], copy=True))
                    trajectory["dones"].append(np.array(done[env_idx], copy=True))
                    if replay_row_idx is not None:
                        trajectory["buffer_rows"].append(int(replay_row_idx))
                    if task_ids is not None:
                        trajectory["task_ids"].append(int(task_ids[env_idx]))
                    episode_success[env_idx] = (
                        episode_success[env_idx] or success_mask[env_idx]
                    )

                    if done[env_idx]:
                        episode_return = infos["final_info"]["episode"]["r"][env_idx]
                        trajectory_task_idx = (
                            trajectory["task_ids"][-1]
                            if trajectory["task_ids"]
                            else int(env_idx)
                        )
                        if (
                            track_replay_trajectory_returns
                            and isinstance(replay_buffer, MultiTaskReplayBuffer)
                        ):
                            replay_buffer.annotate_task_trajectory(
                                trajectory_task_idx,
                                trajectory["buffer_rows"],
                                float(episode_return),
                            )
                        if success_buffer is not None and episode_success[env_idx]:
                            success_buffer.add(
                                np.asarray(trajectory["obs"], dtype=np.float32),
                                np.asarray(trajectory["next_obs"], dtype=np.float32),
                                np.asarray(trajectory["actions"], dtype=np.float32),
                                np.asarray(trajectory["rewards"], dtype=np.float32),
                                np.asarray(trajectory["dones"], dtype=np.float32),
                            )
                            successful_task_indices.append(int(task_ids[env_idx]))

                        for key in trajectory:
                            trajectory[key].clear()
                        episode_success[env_idx] = False

                if successful_task_indices:
                    self, success_logs = self.register_successful_tasks(
                        np.asarray(successful_task_indices, dtype=np.int32)
                    )
                    if track and success_logs:
                        log(success_logs, step=total_steps)

            obs = next_obs

            for i, env_ended in enumerate(done):
                if env_ended:
                    episode_return = infos["final_info"]["episode"]["r"][i]
                    global_episodic_return.append(episode_return)
                    global_episodic_length.append(
                        infos["final_info"]["episode"]["l"][i]
                    )
                    task_episodic_return[task_names[i]].append(episode_return)
                    episodes_ended += 1

            if global_step % 500 == 0 and global_episodic_return:
                mean_train_return_per_task = {
                    task_name: float(np.mean(list(task_returns)))
                    for task_name, task_returns in task_episodic_return.items()
                    if task_returns
                }
                self, train_task_logs = self.update_train_task_metrics(
                    mean_train_return_per_task,
                    task_names,
                    total_steps,
                )
                print(
                    f"global_step={total_steps}, mean_episodic_return={np.mean(list(global_episodic_return))}"
                )
                if track:
                    train_metrics = {
                        "charts/mean_episodic_return": np.mean(
                            list(global_episodic_return)
                        ),
                        "charts/mean_episodic_length": np.mean(
                            list(global_episodic_length)
                        ),
                    } | {
                        f"charts/{task_name}_train_return": float(
                            np.mean(list(task_returns))
                        )
                        for task_name, task_returns in task_episodic_return.items()
                        if task_returns
                    }
                    train_metrics |= train_task_logs
                    log(train_metrics, step=total_steps)

            if global_step > config.warmstart_steps:
                # Update the agent with data
                active_rl_task_count = None
                replay_sampling_logs: LogDict = {}
                transition_sampling_options, transition_sampling_logs = (
                    self.get_transition_sampling_options(total_steps, replay_buffer)
                )
                sampled_task_indices_for_log: npt.NDArray[np.int_] | None = None
                sampling_probs_for_log: npt.NDArray[np.float32] | None = None
                if isinstance(replay_buffer, MultiTaskReplayBuffer):
                    replay_sampling_task_mask = self.get_replay_sampling_task_mask()
                    if replay_sampling_task_mask is not None:
                        active_rl_task_indices = np.flatnonzero(replay_sampling_task_mask)
                        active_rl_task_count = int(active_rl_task_indices.size)
                        if active_rl_task_indices.size == 0:
                            if global_step % 100 == 0 and track:
                                log(
                                    {
                                        "scheduler/num_active_rl_tasks_current": 0.0,
                                        "scheduler/no_active_rl_tasks": 1.0,
                                    },
                                    step=total_steps,
                                )
                            continue
                        sampling_probs, replay_sampling_logs = (
                            self.get_replay_sampling_task_distribution(
                                active_rl_task_indices.astype(np.int64)
                            )
                        )
                        if sampling_probs is not None:
                            sampled_task_indices_for_log = active_rl_task_indices.astype(
                                np.int64
                            )
                            sampling_probs_for_log = np.asarray(
                                sampling_probs, dtype=np.float32
                            )
                            data = replay_buffer.sample_from_tasks_with_probs(
                                active_rl_task_indices.tolist(),
                                sampling_probs,
                                config.batch_size,
                                **transition_sampling_options,
                            )
                        else:
                            sampled_task_indices_for_log = active_rl_task_indices.astype(
                                np.int64
                            )
                            sampling_probs_for_log = np.full(
                                active_rl_task_indices.size,
                                1.0 / max(active_rl_task_indices.size, 1),
                                dtype=np.float32,
                            )
                            data = replay_buffer.sample_from_tasks(
                                active_rl_task_indices.tolist(),
                                config.batch_size,
                                **transition_sampling_options,
                            )
                    else:
                        all_task_indices = np.arange(self.num_tasks, dtype=np.int64)
                        sampling_probs, replay_sampling_logs = (
                            self.get_replay_sampling_task_distribution(
                                all_task_indices
                            )
                        )
                        if sampling_probs is not None:
                            sampled_task_indices_for_log = all_task_indices
                            sampling_probs_for_log = np.asarray(
                                sampling_probs, dtype=np.float32
                            )
                            data = replay_buffer.sample_from_tasks_with_probs(
                                all_task_indices.tolist(),
                                sampling_probs,
                                config.batch_size,
                                **transition_sampling_options,
                            )
                        else:
                            sampled_task_indices_for_log = all_task_indices
                            sampling_probs_for_log = np.full(
                                all_task_indices.size,
                                1.0 / max(all_task_indices.size, 1),
                                dtype=np.float32,
                            )
                            data = replay_buffer.sample_from_tasks(
                                all_task_indices.tolist(),
                                config.batch_size,
                                **transition_sampling_options,
                            )
                else:
                    data = replay_buffer.sample(config.batch_size)

                self, logs = self.update_with_success_buffer(
                    data,
                    success_buffer,
                    replay_buffer,
                    log_task_metrics=(global_step % 100 == 0),
                )
                if active_rl_task_count is not None:
                    logs["scheduler/num_active_rl_tasks_current"] = float(
                        active_rl_task_count
                    )
                if replay_add_task_mask is not None:
                    logs["scheduler/num_online_rl_tasks_current"] = float(
                        np.asarray(replay_add_task_mask, dtype=np.float32).sum()
                    )
                logs |= replay_sampling_logs
                logs |= transition_sampling_logs
                if (
                    sampled_task_indices_for_log is not None
                    and sampling_probs_for_log is not None
                ):
                    for task_idx, prob in zip(
                        sampled_task_indices_for_log, sampling_probs_for_log
                    ):
                        if int(task_idx) < len(task_names):
                            logs[
                                f"train/task_sampling_prob/{task_names[int(task_idx)]}"
                            ] = float(prob)
                task_named_prefixes = {
                    "xtd/positive_ratio_task_": "xtd/positive_ratio/",
                    "xtd/dispersion_task_": "xtd/dispersion/",
                    "xtd/peak_revisit_task_": "xtd/peak_revisit/",
                    "xtd/activity_score_task_": "xtd/activity_score/",
                    "xtd/dead_score_task_": "xtd/dead_score/",
                    "quadrant/id_task_": "quadrant/id/",
                    "quadrant/performance_score_task_": "quadrant/performance_score/",
                    "quadrant/signal_score_task_": "quadrant/signal_score/",
                    "loss/recover_actor_task_": "loss/recover_actor/",
                    "recover/lambda_task_": "recover/lambda/",
                    "recover/kl_to_old_policy_task_": "recover/kl_to_old_policy/",
                    "recover/action_shift_task_": "recover/action_shift/",
                }
                for prefix, named_prefix in task_named_prefixes.items():
                    for task_idx, task_name in enumerate(task_names):
                        key = f"{prefix}{task_idx}"
                        if key in logs:
                            logs[f"{named_prefix}{task_name}"] = logs[key]

                # Logging
                if global_step % 100 == 0:
                    sps_steps = (global_step - start_step) * envs.num_envs
                    sps = int(sps_steps / (time.time() - start_time))
                    print("SPS:", sps)

                    if track:
                        log({"charts/SPS": sps} | logs, step=total_steps)

                # Evaluation
                if (
                    config.evaluation_frequency > 0
                    and episodes_ended % config.evaluation_frequency == 0
                    and done.any()
                    and global_step > 0
                ):
                    (
                        mean_success_rate,
                        mean_returns,
                        mean_success_per_task,
                        evaluation_returns_per_task,
                    ) = env_config.evaluate(envs, self)
                    eval_metrics = build_eval_metrics(
                        mean_success_rate,
                        mean_returns,
                        mean_success_per_task,
                        evaluation_returns_per_task,
                    )
                    self, solved_logs = self.update_task_solved_status(
                        mean_success_per_task,
                        task_names,
                        total_steps,
                    )
                    eval_metrics |= solved_logs
                    eval_metrics |= self.get_diagnostic_metrics(
                        replay_buffer,
                        task_names,
                    )
                    print(
                        f"total_steps={total_steps}, mean evaluation success rate: {mean_success_rate:.4f}"
                        + f" return: {mean_returns:.4f}"
                    )

                    if track:
                        log(eval_metrics, step=total_steps)

                    # Checkpointing
                    if checkpoint_manager is not None:
                        if not done.all():
                            raise NotImplementedError(
                                "Checkpointing currently doesn't work for the case where evaluation is run before all envs have finished their episodes / are about to be reset."
                            )

                        checkpoint_manager.save(
                            total_steps,
                            args=get_checkpoint_save_args(
                                self,
                                envs,
                                global_step,
                                episodes_ended,
                                run_timestamp,
                                buffer=replay_buffer,
                            ),
                            metrics=to_json_serializable(
                                {
                                    k.removeprefix("charts/"): v
                                    for k, v in eval_metrics.items()
                                }
                            ),
                        )

                    # Reset envs again to exit eval mode
                    obs, _ = envs.reset()
                    if success_buffer is not None:
                        for trajectory in episode_trajectories:
                            for key in trajectory:
                                trajectory[key].clear()
                        episode_success.fill(False)

        return self


class OnPolicyAlgorithm(
    Algorithm[AlgorithmConfigType, OnPolicyTrainingConfig, EnvConfig, Rollout],
    Generic[AlgorithmConfigType],
):
    @abc.abstractmethod
    def sample_action_and_aux(
        self, observation: Observation
    ) -> tuple[Self, Action, AuxPolicyOutputs]: ...

    @abc.abstractmethod
    def sample_action(self, observation: Observation) -> tuple[Self, Action]: ...

    @abc.abstractmethod
    def eval_action(self, observations: Observation) -> Action: ...

    def reset(self, env_mask: npt.NDArray[np.bool_]) -> None:
        del env_mask
        pass  # For evaluation interface compatibility

    @abc.abstractmethod
    def update(
        self,
        data: Rollout,
        dones: Float[npt.NDArray, "task 1"],
        next_obs: Float[Observation, " task"] | None = None,
    ) -> tuple[Self, LogDict]: ...

    def spawn_rollout_buffer(
        self,
        env_config: EnvConfig,
        training_config: OnPolicyTrainingConfig,
        seed: int | None = None,
    ) -> MultiTaskRolloutBuffer:
        return MultiTaskRolloutBuffer(
            training_config.rollout_steps,
            self.num_tasks,
            env_config.observation_space,
            env_config.action_space,
            seed,
        )

    @override
    def train(
        self,
        config: OnPolicyTrainingConfig,
        envs: GymVectorEnv,
        env_config: EnvConfig,
        run_timestamp: str | None = None,
        seed: int = 1,
        track: bool = True,
        checkpoint_manager: ocp.CheckpointManager | None = None,
        checkpoint_metadata: CheckpointMetadata | None = None,
        buffer_checkpoint: ReplayBufferCheckpoint | None = None,
    ) -> Self:
        global_episodic_return: Deque[float] = deque([], maxlen=20 * self.num_tasks)
        global_episodic_length: Deque[int] = deque([], maxlen=20 * self.num_tasks)

        obs, _ = envs.reset()

        episode_started = np.ones((envs.num_envs,))
        start_step, episodes_ended = 0, 0

        if checkpoint_metadata is not None:
            start_step = checkpoint_metadata["step"]
            episodes_ended = checkpoint_metadata["episodes_ended"]

        rollout_buffer = self.spawn_rollout_buffer(env_config, config, seed)

        start_time = time.time()

        for global_step in range(start_step, config.total_steps // envs.num_envs):
            total_steps = global_step * envs.num_envs

            self, actions, aux_policy_outs = self.sample_action_and_aux(obs)
            next_obs, rewards, terminations, truncations, infos = envs.step(actions)

            rollout_buffer.add(
                obs,
                actions,
                rewards,
                episode_started,
                value=aux_policy_outs.get("value"),
                log_prob=aux_policy_outs.get("log_prob"),
                mean=aux_policy_outs.get("mean"),
                std=aux_policy_outs.get("std"),
            )

            episode_started = np.logical_or(terminations, truncations)
            obs = next_obs

            for i, env_ended in enumerate(episode_started):
                if env_ended:
                    global_episodic_return.append(
                        infos["final_info"]["episode"]["r"][i]
                    )
                    global_episodic_length.append(
                        infos["final_info"]["episode"]["l"][i]
                    )
                    episodes_ended += 1

            if global_step % 500 == 0 and global_episodic_return:
                print(
                    f"global_step={total_steps}, mean_episodic_return={np.mean(list(global_episodic_return))}"
                )
                if track:
                    log(
                        {
                            "charts/mean_episodic_return": np.mean(
                                list(global_episodic_return)
                            ),
                            "charts/mean_episodic_length": np.mean(
                                list(global_episodic_length)
                            ),
                        },
                        step=total_steps,
                    )

            # Logging
            if global_step % 1_000 == 0:
                sps_steps = (global_step - start_step) * envs.num_envs
                sps = int(sps_steps / (time.time() - start_time))
                print("SPS:", sps)

                if track:
                    log({"charts/SPS": sps}, step=total_steps)

            if rollout_buffer.ready:
                rollouts = rollout_buffer.get()
                self, logs = self.update(
                    rollouts,
                    dones=terminations,
                    next_obs=np.where(
                        episode_started[:, None], np.stack(infos["final_obs"]), next_obs
                    ),
                )
                rollout_buffer.reset()

                if track:
                    log(logs, step=total_steps)

                # Evaluation
                if (
                    config.evaluation_frequency > 0
                    and episodes_ended % config.evaluation_frequency == 0
                    and episode_started.any()
                    and global_step > 0
                ):
                    (
                        mean_success_rate,
                        mean_returns,
                        mean_success_per_task,
                        evaluation_returns_per_task,
                    ) = env_config.evaluate(envs, self)
                    eval_metrics = build_eval_metrics(
                        mean_success_rate,
                        mean_returns,
                        mean_success_per_task,
                        evaluation_returns_per_task,
                    )
                    print(
                        f"total_steps={total_steps}, mean evaluation success rate: {mean_success_rate:.4f}"
                        + f" return: {mean_returns:.4f}"
                    )

                    if track:
                        log(eval_metrics, step=total_steps)

                    # Checkpointing
                    if checkpoint_manager is not None:
                        if not episode_started.all():
                            raise NotImplementedError(
                                "Checkpointing currently doesn't work for the case where evaluation is run before all envs have finished their episodes / are about to be reset."
                            )

                        checkpoint_manager.save(
                            total_steps,
                            args=get_checkpoint_save_args(
                                self,
                                envs,
                                global_step,
                                episodes_ended,
                                run_timestamp,
                            ),
                            metrics=to_json_serializable(
                                {
                                    k.removeprefix("charts/"): v
                                    for k, v in eval_metrics.items()
                                }
                            ),
                        )

                    # Reset envs again to exit eval mode
                    obs, _ = envs.reset()
                    episode_started = np.ones((envs.num_envs,))

        return self
