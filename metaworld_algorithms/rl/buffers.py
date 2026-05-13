import abc
from typing import override

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from jaxtyping import Float

from metaworld_algorithms.types import (
    Action,
    Observation,
    RNNState,
    ReplayBufferCheckpoint,
    ReplayBufferSamples,
    Rollout,
)


class AbstractReplayBuffer(abc.ABC):
    """Replay buffer for the single-task environments.

    Each sampling step, it samples a batch for each task, returning a batch of shape (batch_size,).
    When pushing samples to the buffer, the buffer accepts inputs of arbitrary batch dimensions.
    """

    obs: Float[Observation, " buffer_size"]
    actions: Float[Action, " buffer_size"]
    rewards: Float[npt.NDArray, "buffer_size 1"]
    next_obs: Float[Observation, " buffer_size"]
    dones: Float[npt.NDArray, "buffer_size 1"]
    pos: int

    @abc.abstractmethod
    def __init__(
        self,
        capacity: int,
        env_obs_space: gym.Space,
        env_action_space: gym.Space,
        seed: int | None = None,
    ) -> None: ...

    @abc.abstractmethod
    def reset(self) -> None: ...

    @abc.abstractmethod
    def checkpoint(self) -> ReplayBufferCheckpoint: ...

    @abc.abstractmethod
    def load_checkpoint(self, ckpt: ReplayBufferCheckpoint) -> None: ...

    @abc.abstractmethod
    def add(
        self,
        obs: Observation,
        next_obs: Observation,
        action: Action,
        reward: Float[npt.NDArray, " *batch"],
        done: Float[npt.NDArray, " *batch"],
    ) -> None:
        """Add a batch of samples to the buffer."""
        ...

    @abc.abstractmethod
    def sample(self, batch_size: int) -> ReplayBufferSamples: ...

    def add_with_task_mask(
        self,
        obs: Observation,
        next_obs: Observation,
        action: Action,
        reward: Float[npt.NDArray, " *batch"],
        done: Float[npt.NDArray, " *batch"],
        task_mask: npt.NDArray[np.bool_],
    ) -> None:
        del task_mask
        self.add(obs, next_obs, action, reward, done)


class ReplayBuffer(AbstractReplayBuffer):
    """Replay buffer for the single-task environments.

    Each sampling step, it samples a batch for each task, returning a batch of shape (batch_size,).
    When pushing samples to the buffer, the buffer accepts inputs of arbitrary batch dimensions.
    """

    obs: Float[Observation, " buffer_size"]
    actions: Float[Action, " buffer_size"]
    rewards: Float[npt.NDArray, "buffer_size 1"]
    next_obs: Float[Observation, " buffer_size"]
    dones: Float[npt.NDArray, "buffer_size 1"]
    pos: int

    def __init__(
        self,
        capacity: int,
        env_obs_space: gym.Space,
        env_action_space: gym.Space,
        seed: int | None = None,
    ) -> None:
        self.capacity = capacity
        self._rng = np.random.default_rng(seed)
        self._obs_shape = np.array(env_obs_space.shape).prod()
        self._action_shape = np.array(env_action_space.shape).prod()
        self.full = False

        self.reset()  # Init buffer

    @override
    def reset(self):
        """Reinitialize the buffer."""
        self.obs = np.zeros((self.capacity, self._obs_shape), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self._action_shape), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self._obs_shape), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)
        self.pos = 0

    @override
    def checkpoint(self) -> ReplayBufferCheckpoint:
        return {
            "data": {
                "obs": self.obs,
                "actions": self.actions,
                "rewards": self.rewards,
                "next_obs": self.next_obs,
                "dones": self.dones,
                "pos": self.pos,
                "full": self.full,
            },
            "rng_state": self._rng.bit_generator.state,
        }

    @override
    def load_checkpoint(self, ckpt: ReplayBufferCheckpoint) -> None:
        for key in ["data", "rng_state"]:
            assert key in ckpt

        for key in ["obs", "actions", "rewards", "next_obs", "dones", "pos", "full"]:
            assert key in ckpt["data"]
            setattr(self, key, ckpt["data"][key])

        self._rng.bit_generator.state = ckpt["rng_state"]

    @override
    def add(
        self,
        obs: Observation,
        next_obs: Observation,
        action: Action,
        reward: Float[npt.NDArray, " *batch"],
        done: Float[npt.NDArray, " *batch"],
    ) -> None:
        """Add a batch of samples to the buffer."""
        if obs.ndim >= 2:
            assert (
                obs.shape[0] == action.shape[0] == reward.shape[0] == done.shape[0]
            ), "Batch size must be the same for all transition data."

            # Flatten any batch dims
            flat_obs = obs.reshape(-1, obs.shape[-1])
            flat_next_obs = next_obs.reshape(-1, next_obs.shape[-1])
            flat_action = action.reshape(-1, action.shape[-1])
            flat_reward = reward.reshape(
                -1, 1
            )  # Keep the last dim as 1 for consistency
            flat_done = done.reshape(-1, 1)  # Keep the last dim as 1 for consistency

            # Calculate number of new transitions
            n_transitions = len(flat_obs)

            # Handle buffer wraparound
            indices = np.arange(self.pos, self.pos + n_transitions) % self.capacity

            # Store the transitions
            self.obs[indices] = flat_obs
            self.next_obs[indices] = flat_next_obs
            self.actions[indices] = flat_action
            self.rewards[indices] = flat_reward
            self.dones[indices] = flat_done

            self.pos = (self.pos + n_transitions) % self.capacity
            if self.pos > self.capacity and not self.full:
                self.full = True
        else:
            self.obs[self.pos] = obs.copy()
            self.actions[self.pos] = action.copy()
            self.next_obs[self.pos] = next_obs.copy()
            self.dones[self.pos] = done.copy().reshape(-1, 1)
            self.rewards[self.pos] = reward.copy().reshape(-1, 1)

            self.pos += 1

        if self.pos > self.capacity and not self.full:
            self.full = True
        self.pos %= self.capacity

    @override
    def sample(self, batch_size: int) -> ReplayBufferSamples:
        sample_idx = self._rng.integers(
            low=0,
            high=max(self.pos if not self.full else self.capacity, batch_size),
            size=(batch_size,),
        )

        batch = (
            self.obs[sample_idx],
            self.actions[sample_idx],
            self.next_obs[sample_idx],
            self.dones[sample_idx],
            self.rewards[sample_idx],
        )

        return ReplayBufferSamples(*batch)


class MultiTaskReplayBuffer(AbstractReplayBuffer):
    """Replay buffer for the multi-task benchmarks.

    Each sampling step, it samples a batch for each task, returning a batch of shape (batch_size, num_tasks,).
    When pushing samples to the buffer, the buffer only accepts inputs with batch shape (num_tasks,).
    """

    obs: Float[Observation, "buffer_size task"]
    actions: Float[Action, "buffer_size task"]
    rewards: Float[npt.NDArray, "buffer_size task 1"]
    next_obs: Float[Observation, "buffer_size task"]
    dones: Float[npt.NDArray, "buffer_size task 1"]
    trajectory_returns: Float[npt.NDArray, "buffer_size task 1"]
    trajectory_lengths: Float[npt.NDArray, "buffer_size task 1"]
    trajectory_ready: npt.NDArray[np.bool_]
    pos: int

    def __init__(
        self,
        total_capacity: int,
        num_tasks: int,
        env_obs_space: gym.Space,
        env_action_space: gym.Space,
        seed: int | None = None,
        max_steps: int = 500,
    ) -> None:
        assert total_capacity % num_tasks == 0, (
            "Total capacity must be divisible by the number of tasks."
        )
        self.capacity = total_capacity // num_tasks
        self.num_tasks = num_tasks
        self._rng = np.random.default_rng(seed)
        self._obs_shape = np.array(env_obs_space.shape).prod()
        self._action_shape = np.array(env_action_space.shape).prod()
        self.full = False

        # all needed for reward smoothing --> Reggie's original idea about scale and smoothness mattering
        self.max_steps = max_steps
        self.current_trajectory_start = 0

        self.reset(save_rewards=False)  # Init buffer

    @override
    def reset(self, save_rewards=False):
        """Reinitialize the buffer."""
        self.obs = np.zeros(
            (self.capacity, self.num_tasks, self._obs_shape), dtype=np.float32
        )
        self.actions = np.zeros(
            (self.capacity, self.num_tasks, self._action_shape), dtype=np.float32
        )
        self.rewards = np.zeros((self.capacity, self.num_tasks, 1), dtype=np.float32)
        self.next_obs = np.zeros(
            (self.capacity, self.num_tasks, self._obs_shape), dtype=np.float32
        )
        self.dones = np.zeros((self.capacity, self.num_tasks, 1), dtype=np.float32)
        self.trajectory_returns = np.zeros(
            (self.capacity, self.num_tasks, 1), dtype=np.float32
        )
        self.trajectory_lengths = np.ones(
            (self.capacity, self.num_tasks, 1), dtype=np.float32
        )
        self.trajectory_ready = np.zeros((self.capacity, self.num_tasks), dtype=bool)
        self.valid = np.ones((self.capacity, self.num_tasks), dtype=bool)
        self.pos = 0

        if save_rewards:
            self.org_rewards = np.zeros(
                (self.capacity, self.num_tasks, 1), dtype=np.float32
            )
            self.traj_start = 0

    @override
    def checkpoint(self) -> ReplayBufferCheckpoint:
        return {
            "data": {
                "obs": self.obs,
                "actions": self.actions,
                "rewards": self.rewards,
                "next_obs": self.next_obs,
                "dones": self.dones,
                "trajectory_returns": self.trajectory_returns,
                "trajectory_lengths": self.trajectory_lengths,
                "trajectory_ready": self.trajectory_ready,
                "valid": self.valid,
                "pos": self.pos,
                "full": self.full,
            },
            "rng_state": self._rng.bit_generator.state,
        }

    @override
    def load_checkpoint(self, ckpt: ReplayBufferCheckpoint) -> None:
        for key in ["data", "rng_state"]:
            assert key in ckpt

        for key in [
            "obs",
            "actions",
            "rewards",
            "next_obs",
            "dones",
            "pos",
            "full",
        ]:
            assert key in ckpt["data"]
            setattr(self, key, ckpt["data"][key])

        if "valid" in ckpt["data"]:
            self.valid = ckpt["data"]["valid"]
        else:
            self.valid = np.ones((self.capacity, self.num_tasks), dtype=bool)
        if "trajectory_returns" in ckpt["data"]:
            self.trajectory_returns = ckpt["data"]["trajectory_returns"]
        else:
            self.trajectory_returns = np.zeros(
                (self.capacity, self.num_tasks, 1), dtype=np.float32
            )
        if "trajectory_lengths" in ckpt["data"]:
            self.trajectory_lengths = ckpt["data"]["trajectory_lengths"]
        else:
            self.trajectory_lengths = np.ones(
                (self.capacity, self.num_tasks, 1), dtype=np.float32
            )
        if "trajectory_ready" in ckpt["data"]:
            self.trajectory_ready = ckpt["data"]["trajectory_ready"]
        else:
            self.trajectory_ready = np.zeros((self.capacity, self.num_tasks), dtype=bool)

        self._rng.bit_generator.state = ckpt["rng_state"]

    @override
    def add(
        self,
        obs: Float[Observation, " task"],
        next_obs: Float[Observation, " task"],
        action: Float[Action, " task"],
        reward: Float[npt.NDArray, " task"],
        done: Float[npt.NDArray, " task"],
    ) -> None:
        """Add a batch of samples to the buffer."""
        # NOTE: assuming batch dim = task dim
        assert (
            obs.ndim == 2 and action.ndim == 2 and reward.ndim <= 2 and done.ndim <= 2
        )
        assert (
            obs.shape[0]
            == action.shape[0]
            == reward.shape[0]
            == done.shape[0]
            == self.num_tasks
        )

        self.trajectory_returns[self.pos] = 0.0
        self.trajectory_lengths[self.pos] = 1.0
        self.trajectory_ready[self.pos] = False
        self.obs[self.pos] = obs.copy()
        self.actions[self.pos] = action.copy()
        self.next_obs[self.pos] = next_obs.copy()
        self.dones[self.pos] = done.copy().reshape(-1, 1)
        self.rewards[self.pos] = reward.reshape(-1, 1).copy()
        self.valid[self.pos] = True

        self.pos = self.pos + 1
        if self.pos == self.capacity:
            self.full = True

        self.pos = self.pos % self.capacity

    @override
    def add_with_task_mask(
        self,
        obs: Float[Observation, " task"],
        next_obs: Float[Observation, " task"],
        action: Float[Action, " task"],
        reward: Float[npt.NDArray, " task"],
        done: Float[npt.NDArray, " task"],
        task_mask: npt.NDArray[np.bool_],
    ) -> None:
        assert task_mask.shape[0] == self.num_tasks
        self.trajectory_returns[self.pos] = 0.0
        self.trajectory_lengths[self.pos] = 1.0
        self.trajectory_ready[self.pos] = False
        self.obs[self.pos] = obs.copy()
        self.actions[self.pos] = action.copy()
        self.next_obs[self.pos] = next_obs.copy()
        self.dones[self.pos] = done.copy().reshape(-1, 1)
        self.rewards[self.pos] = reward.reshape(-1, 1).copy()
        self.valid[self.pos] = np.asarray(task_mask, dtype=bool)

        self.pos = self.pos + 1
        if self.pos == self.capacity:
            self.full = True

        self.pos = self.pos % self.capacity

    def annotate_task_trajectory(
        self,
        task_idx: int,
        buffer_rows: npt.NDArray[np.int_] | list[int],
        trajectory_return: float,
    ) -> None:
        assert task_idx < self.num_tasks, "Task index out of bounds."
        rows = np.asarray(buffer_rows, dtype=np.int64).reshape(-1)
        if rows.size == 0:
            return
        rows = np.mod(rows, self.capacity)
        traj_length = float(rows.size)
        self.trajectory_returns[rows, task_idx, 0] = np.float32(trajectory_return)
        self.trajectory_lengths[rows, task_idx, 0] = np.float32(traj_length)
        self.trajectory_ready[rows, task_idx] = True

    def _get_task_transition_sampling_probs(
        self,
        task_idx: int,
        valid_indices: npt.NDArray[np.int_],
        trajectory_return_weighted: bool = False,
        trajectory_return_weight_beta: float = 1.0,
        trajectory_return_min_score: float = 1e-2,
        trajectory_return_candidate_size: int = 0,
        trajectory_return_weighted_task_indices: list[int] | npt.NDArray[np.int_] | None = None,
        trajectory_return_mix_by_task: dict[int, float]
        | npt.NDArray[np.float32]
        | npt.NDArray[np.float64]
        | None = None,
    ) -> npt.NDArray[np.float64] | None:
        if not trajectory_return_weighted:
            return None
        if trajectory_return_weighted_task_indices is not None:
            enabled_task_indices = np.asarray(
                trajectory_return_weighted_task_indices, dtype=np.int64
            ).reshape(-1)
            if enabled_task_indices.size == 0 or not np.any(enabled_task_indices == task_idx):
                return None
        if valid_indices.size == 0:
            return None

        weights = np.ones((valid_indices.size,), dtype=np.float64)
        ready_mask = self.trajectory_ready[valid_indices, task_idx]
        if ready_mask.any():
            ready_returns = np.maximum(
                self.trajectory_returns[valid_indices, task_idx, 0][ready_mask],
                0.0,
            )
            ready_lengths = np.maximum(
                self.trajectory_lengths[valid_indices, task_idx, 0][ready_mask],
                1.0,
            )
            ready_scores = ready_returns + trajectory_return_min_score
            if trajectory_return_weight_beta != 1.0:
                ready_scores = ready_scores**trajectory_return_weight_beta
            weights[ready_mask] = ready_scores / ready_lengths

        weights = np.maximum(weights, trajectory_return_min_score)
        total_weight = weights.sum()
        if not np.isfinite(total_weight) or total_weight <= 0.0:
            return None
        weighted_probs = weights / total_weight

        mix = 1.0
        if trajectory_return_mix_by_task is not None:
            if isinstance(trajectory_return_mix_by_task, dict):
                mix = float(trajectory_return_mix_by_task.get(int(task_idx), 1.0))
            else:
                mix_array = np.asarray(
                    trajectory_return_mix_by_task, dtype=np.float64
                ).reshape(-1)
                if task_idx < mix_array.size:
                    mix = float(mix_array[task_idx])
            mix = float(np.clip(mix, 0.0, 1.0))
        if mix <= 0.0:
            return None
        if mix >= 1.0:
            return weighted_probs

        uniform_probs = np.full_like(
            weighted_probs,
            1.0 / max(weighted_probs.size, 1),
            dtype=np.float64,
        )
        mixed_probs = (1.0 - mix) * uniform_probs + mix * weighted_probs
        mixed_total = mixed_probs.sum()
        if not np.isfinite(mixed_total) or mixed_total <= 0.0:
            return None
        return mixed_probs / mixed_total

    def _sample_task_candidate_indices_fast(
        self,
        task_idx: int,
        current_size: int,
        target_size: int,
    ) -> npt.NDArray[np.int_]:
        """Approximate valid candidate sampling without a full-buffer scan.

        Trajectory-return weighting only needs a representative candidate subset,
        so we can avoid `flatnonzero(self.valid[:current_size, task_idx])` over the
        whole buffer on every update. If the task is too sparse to gather enough
        candidates after a few proposal rounds, we fall back to the exact scan.
        """
        assert target_size > 0

        if current_size <= 0:
            return np.empty((0,), dtype=np.int64)

        proposal_multiplier = max(4, self.num_tasks * 2)
        min_proposal_size = max(4096, target_size * proposal_multiplier)
        max_attempts = 4
        collected = np.empty((0,), dtype=np.int64)

        for _ in range(max_attempts):
            remaining = max(target_size - collected.size, 0)
            proposal_size = min(
                current_size,
                max(min_proposal_size, remaining * proposal_multiplier),
            )
            proposal = self._rng.choice(current_size, size=(proposal_size,), replace=False)
            proposal = proposal[self.valid[proposal, task_idx]]
            if proposal.size == 0:
                continue
            if collected.size == 0:
                collected = proposal
            else:
                collected = np.unique(np.concatenate((collected, proposal)))
            if collected.size >= target_size:
                break

        if collected.size == 0:
            return collected
        if collected.size < target_size:
            exact_valid_indices = np.flatnonzero(self.valid[:current_size, task_idx])
            return exact_valid_indices
        if collected.size > target_size:
            collected = self._rng.choice(collected, size=(target_size,), replace=False)
        return np.asarray(collected, dtype=np.int64)

    def get_task_candidate_indices(
        self,
        task_idx: int,
        candidate_size: int = 0,
    ) -> npt.NDArray[np.int_]:
        current_size = self.capacity if self.full else self.pos
        valid_indices = np.flatnonzero(self.valid[:current_size, task_idx])
        assert valid_indices.size > 0, f"No valid samples available for task {task_idx}."
        if candidate_size <= 0:
            return np.asarray(valid_indices, dtype=np.int64)

        if valid_indices.size <= candidate_size:
            return self._rng.choice(
                valid_indices,
                size=(candidate_size,),
                replace=valid_indices.size < candidate_size,
            ).astype(np.int64)

        fast_candidates = self._sample_task_candidate_indices_fast(
            task_idx=task_idx,
            current_size=current_size,
            target_size=candidate_size,
        )
        if fast_candidates.size >= candidate_size:
            return np.asarray(fast_candidates, dtype=np.int64)
        return self._rng.choice(
            valid_indices,
            size=(candidate_size,),
            replace=False,
        ).astype(np.int64)

    def get_task_transitions(
        self,
        task_idx: int,
        indices: npt.NDArray[np.int_],
    ) -> ReplayBufferSamples:
        sample_idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        batch = (
            self.obs[sample_idx, task_idx],
            self.actions[sample_idx, task_idx],
            self.next_obs[sample_idx, task_idx],
            self.dones[sample_idx, task_idx],
            self.rewards[sample_idx, task_idx],
        )
        return ReplayBufferSamples(*batch)

    def get_task_candidate_batch(
        self,
        task_indices: list[int] | npt.NDArray[np.int_],
        candidate_size: int,
    ) -> tuple[dict[int, npt.NDArray[np.int_]], ReplayBufferSamples]:
        task_indices_array = np.asarray(task_indices, dtype=np.int64).reshape(-1)
        assert task_indices_array.size > 0, "At least one task index must be provided."
        candidate_map: dict[int, npt.NDArray[np.int_]] = {}
        observations = []
        actions = []
        next_observations = []
        dones = []
        rewards = []

        for task_idx in task_indices_array:
            candidate_indices = self.get_task_candidate_indices(
                int(task_idx), candidate_size=candidate_size
            )
            candidate_map[int(task_idx)] = candidate_indices
            batch = self.get_task_transitions(int(task_idx), candidate_indices)
            observations.append(batch.observations)
            actions.append(batch.actions)
            next_observations.append(batch.next_observations)
            dones.append(batch.dones)
            rewards.append(batch.rewards)

        stacked_batch = ReplayBufferSamples(
            np.stack(observations, axis=0),
            np.stack(actions, axis=0),
            np.stack(next_observations, axis=0),
            np.stack(dones, axis=0),
            np.stack(rewards, axis=0),
        )
        return candidate_map, stacked_batch

    def single_task_sample(
        self,
        task_idx: int,
        batch_size: int,
        trajectory_return_weighted: bool = False,
        trajectory_return_weight_beta: float = 1.0,
        trajectory_return_min_score: float = 1e-2,
        trajectory_return_candidate_size: int = 0,
        trajectory_return_weighted_task_indices: list[int] | npt.NDArray[np.int_] | None = None,
        trajectory_return_mix_by_task: dict[int, float]
        | npt.NDArray[np.float32]
        | npt.NDArray[np.float64]
        | None = None,
        td_priority_candidate_indices_by_task: dict[int, npt.NDArray[np.int_]] | None = None,
        td_priority_sample_probs_by_task: dict[int, npt.NDArray[np.float64]] | None = None,
    ) -> ReplayBufferSamples:
        assert task_idx < self.num_tasks, "Task index out of bounds."
        priority_candidate_indices = None
        if td_priority_candidate_indices_by_task is not None:
            priority_candidate_indices = td_priority_candidate_indices_by_task.get(
                int(task_idx)
            )
        if priority_candidate_indices is not None:
            candidate_indices = np.asarray(priority_candidate_indices, dtype=np.int64)
        elif trajectory_return_weighted and trajectory_return_candidate_size > 0:
            candidate_indices = self.get_task_candidate_indices(
                task_idx=task_idx,
                candidate_size=trajectory_return_candidate_size,
            )
        else:
            candidate_indices = self.get_task_candidate_indices(task_idx=task_idx)
        assert candidate_indices.size > 0, f"No valid samples available for task {task_idx}."
        sample_probs = None
        if td_priority_sample_probs_by_task is not None:
            task_priority_probs = td_priority_sample_probs_by_task.get(int(task_idx))
            if task_priority_probs is not None:
                sample_probs = np.asarray(task_priority_probs, dtype=np.float64).reshape(-1)
                if sample_probs.size != candidate_indices.size:
                    raise ValueError(
                        "Priority sample probs must match candidate indices size."
                    )
                total_priority_prob = sample_probs.sum()
                if not np.isfinite(total_priority_prob) or total_priority_prob <= 0.0:
                    sample_probs = None
                else:
                    sample_probs = sample_probs / total_priority_prob
        transition_probs = self._get_task_transition_sampling_probs(
            task_idx,
            candidate_indices,
            trajectory_return_weighted=trajectory_return_weighted,
            trajectory_return_weight_beta=trajectory_return_weight_beta,
            trajectory_return_min_score=trajectory_return_min_score,
            trajectory_return_candidate_size=trajectory_return_candidate_size,
            trajectory_return_weighted_task_indices=trajectory_return_weighted_task_indices,
            trajectory_return_mix_by_task=trajectory_return_mix_by_task,
        )
        if sample_probs is None:
            sample_probs = transition_probs
        elif transition_probs is not None:
            sample_probs = sample_probs * transition_probs
            total_prob = sample_probs.sum()
            if not np.isfinite(total_prob) or total_prob <= 0.0:
                sample_probs = None
            else:
                sample_probs = sample_probs / total_prob
        sample_idx = self._rng.choice(
            candidate_indices,
            size=(batch_size,),
            replace=candidate_indices.size < batch_size,
            p=sample_probs,
        )

        batch = (
            self.obs[sample_idx, task_idx],
            self.actions[sample_idx, task_idx],
            self.next_obs[sample_idx, task_idx],
            self.dones[sample_idx, task_idx],
            self.rewards[sample_idx, task_idx],
        )

        return ReplayBufferSamples(*batch)

    def single_task_top_reward_sample(
        self,
        task_idx: int,
        batch_size: int,
        top_quantile: float = 0.2,
    ) -> ReplayBufferSamples:
        assert 0.0 < top_quantile <= 1.0, "top_quantile must be in (0, 1]."
        assert task_idx < self.num_tasks, "Task index out of bounds."

        current_size = self.capacity if self.full else self.pos
        valid_indices = np.flatnonzero(self.valid[:current_size, task_idx])
        assert valid_indices.size > 0, f"No valid samples available for task {task_idx}."

        task_rewards = self.rewards[valid_indices, task_idx, 0]
        reward_threshold = np.quantile(task_rewards, 1.0 - top_quantile)
        candidate_indices = valid_indices[task_rewards >= reward_threshold]
        if candidate_indices.size == 0:
            candidate_indices = valid_indices

        sample_idx = self._rng.choice(
            candidate_indices,
            size=(batch_size,),
            replace=candidate_indices.size < batch_size,
        )

        batch = (
            self.obs[sample_idx, task_idx],
            self.actions[sample_idx, task_idx],
            self.next_obs[sample_idx, task_idx],
            self.dones[sample_idx, task_idx],
            self.rewards[sample_idx, task_idx],
        )
        return ReplayBufferSamples(*batch)

    def sample_from_tasks(
        self,
        task_indices: list[int] | npt.NDArray[np.int_],
        batch_size: int,
        trajectory_return_weighted: bool = False,
        trajectory_return_weight_beta: float = 1.0,
        trajectory_return_min_score: float = 1e-2,
        trajectory_return_candidate_size: int = 0,
        trajectory_return_weighted_task_indices: list[int] | npt.NDArray[np.int_] | None = None,
        trajectory_return_mix_by_task: dict[int, float]
        | npt.NDArray[np.float32]
        | npt.NDArray[np.float64]
        | None = None,
        td_priority_candidate_indices_by_task: dict[int, npt.NDArray[np.int_]] | None = None,
        td_priority_sample_probs_by_task: dict[int, npt.NDArray[np.float64]] | None = None,
    ) -> ReplayBufferSamples:
        task_indices_array = np.asarray(task_indices, dtype=np.int64)
        assert task_indices_array.size > 0, "At least one task index must be provided."
        assert np.all(task_indices_array < self.num_tasks), "Task index out of bounds."

        base_batch_size = batch_size // task_indices_array.size
        remainder = batch_size % task_indices_array.size

        observations = []
        actions = []
        next_observations = []
        dones = []
        rewards = []

        for offset, task_idx in enumerate(task_indices_array):
            task_batch_size = base_batch_size + int(offset < remainder)
            if task_batch_size <= 0:
                continue
            batch = self.single_task_sample(
                int(task_idx),
                task_batch_size,
                trajectory_return_weighted=trajectory_return_weighted,
                trajectory_return_weight_beta=trajectory_return_weight_beta,
                trajectory_return_min_score=trajectory_return_min_score,
                trajectory_return_candidate_size=trajectory_return_candidate_size,
                trajectory_return_weighted_task_indices=trajectory_return_weighted_task_indices,
                trajectory_return_mix_by_task=trajectory_return_mix_by_task,
                td_priority_candidate_indices_by_task=td_priority_candidate_indices_by_task,
                td_priority_sample_probs_by_task=td_priority_sample_probs_by_task,
            )
            observations.append(batch.observations)
            actions.append(batch.actions)
            next_observations.append(batch.next_observations)
            dones.append(batch.dones)
            rewards.append(batch.rewards)

        return ReplayBufferSamples(
            np.concatenate(observations, axis=0),
            np.concatenate(actions, axis=0),
            np.concatenate(next_observations, axis=0),
            np.concatenate(dones, axis=0),
            np.concatenate(rewards, axis=0),
        )

    def sample_from_tasks_with_probs(
        self,
        task_indices: list[int] | npt.NDArray[np.int_],
        task_probs: list[float] | npt.NDArray[np.float64],
        batch_size: int,
        trajectory_return_weighted: bool = False,
        trajectory_return_weight_beta: float = 1.0,
        trajectory_return_min_score: float = 1e-2,
        trajectory_return_candidate_size: int = 0,
        trajectory_return_weighted_task_indices: list[int] | npt.NDArray[np.int_] | None = None,
        td_priority_candidate_indices_by_task: dict[int, npt.NDArray[np.int_]] | None = None,
        td_priority_sample_probs_by_task: dict[int, npt.NDArray[np.float64]] | None = None,
    ) -> ReplayBufferSamples:
        task_indices_array = np.asarray(task_indices, dtype=np.int64)
        task_probs_array = np.asarray(task_probs, dtype=np.float64).reshape(-1)
        assert task_indices_array.size > 0, "At least one task index must be provided."
        assert np.all(task_indices_array < self.num_tasks), "Task index out of bounds."
        assert task_indices_array.size == task_probs_array.size, (
            "task_indices and task_probs must have the same length."
        )

        safe_probs = np.maximum(task_probs_array, 0.0)
        if not np.any(safe_probs > 0.0):
            safe_probs = np.ones_like(safe_probs)
        safe_probs = safe_probs / safe_probs.sum()

        task_batch_sizes = np.zeros(task_indices_array.size, dtype=np.int64)
        covered_tasks = min(batch_size, task_indices_array.size)
        if covered_tasks > 0:
            task_batch_sizes[:covered_tasks] = 1
        remaining_batch_size = batch_size - int(task_batch_sizes.sum())

        if remaining_batch_size > 0:
            expected_counts = safe_probs * remaining_batch_size
            base_counts = np.floor(expected_counts).astype(np.int64)
            task_batch_sizes += base_counts
            remainder = remaining_batch_size - int(base_counts.sum())
            if remainder > 0:
                fractional_counts = expected_counts - base_counts
                top_indices = np.argsort(-fractional_counts)[:remainder]
                task_batch_sizes[top_indices] += 1

        observations = []
        actions = []
        next_observations = []
        dones = []
        rewards = []

        for task_idx, task_batch_size in zip(task_indices_array, task_batch_sizes):
            if task_batch_size <= 0:
                continue
            batch = self.single_task_sample(
                int(task_idx),
                int(task_batch_size),
                trajectory_return_weighted=trajectory_return_weighted,
                trajectory_return_weight_beta=trajectory_return_weight_beta,
                trajectory_return_min_score=trajectory_return_min_score,
                trajectory_return_candidate_size=trajectory_return_candidate_size,
                trajectory_return_weighted_task_indices=trajectory_return_weighted_task_indices,
                td_priority_candidate_indices_by_task=td_priority_candidate_indices_by_task,
                td_priority_sample_probs_by_task=td_priority_sample_probs_by_task,
            )
            observations.append(batch.observations)
            actions.append(batch.actions)
            next_observations.append(batch.next_observations)
            dones.append(batch.dones)
            rewards.append(batch.rewards)

        return ReplayBufferSamples(
            np.concatenate(observations, axis=0),
            np.concatenate(actions, axis=0),
            np.concatenate(next_observations, axis=0),
            np.concatenate(dones, axis=0),
            np.concatenate(rewards, axis=0),
        )

    def sample_top_reward_from_tasks(
        self,
        task_indices: list[int] | npt.NDArray[np.int_],
        batch_size: int,
        top_quantile: float = 0.2,
    ) -> ReplayBufferSamples:
        task_indices_array = np.asarray(task_indices, dtype=np.int64)
        assert task_indices_array.size > 0, "At least one task index must be provided."
        assert np.all(task_indices_array < self.num_tasks), "Task index out of bounds."

        base_batch_size = batch_size // task_indices_array.size
        remainder = batch_size % task_indices_array.size

        observations = []
        actions = []
        next_observations = []
        dones = []
        rewards = []

        for offset, task_idx in enumerate(task_indices_array):
            task_batch_size = base_batch_size + int(offset < remainder)
            if task_batch_size <= 0:
                continue
            batch = self.single_task_top_reward_sample(
                int(task_idx),
                task_batch_size,
                top_quantile=top_quantile,
            )
            observations.append(batch.observations)
            actions.append(batch.actions)
            next_observations.append(batch.next_observations)
            dones.append(batch.dones)
            rewards.append(batch.rewards)

        return ReplayBufferSamples(
            np.concatenate(observations, axis=0),
            np.concatenate(actions, axis=0),
            np.concatenate(next_observations, axis=0),
            np.concatenate(dones, axis=0),
            np.concatenate(rewards, axis=0),
        )

    @override
    def sample(self, batch_size: int) -> ReplayBufferSamples:
        """Sample a batch of size `single_task_batch_size` for each task.

        Args:
            batch_size (int): The total batch size. Must be divisible by number of tasks

        Returns:
            ReplayBufferSamples: A batch of samples of batch shape (batch_size,).
        """
        assert batch_size % self.num_tasks == 0, (
            "Batch size must be divisible by the number of tasks."
        )
        single_task_batch_size = batch_size // self.num_tasks

        return self.sample_from_tasks(list(range(self.num_tasks)), batch_size)


class MultiTaskRolloutBuffer:
    num_rollout_steps: int
    num_tasks: int
    pos: int

    observations: Float[Observation, "timestep task"]
    actions: Float[Action, "timestep task"]
    rewards: Float[npt.NDArray, "timestep task 1"]
    dones: Float[npt.NDArray, "timestep task 1"]

    values: Float[npt.NDArray, "timestep task 1"]
    log_probs: Float[npt.NDArray, "timestep task 1"]
    means: Float[Action, "timestep task"]
    stds: Float[Action, "timestep task"]
    rnn_states: Float[RNNState, "timestep task"] | None = None

    def __init__(
        self,
        num_rollout_steps: int,
        num_tasks: int,
        env_obs_space: gym.Space,
        env_action_space: gym.Space,
        rnn_state_dim: int | None = None,
        dtype: npt.DTypeLike = np.float32,
        seed: int | None = None,
    ) -> None:
        self.num_rollout_steps = num_rollout_steps
        self.num_tasks = num_tasks
        self._rng = np.random.default_rng(seed)
        self._obs_shape = np.array(env_obs_space.shape).prod()
        self._action_shape = np.array(env_action_space.shape).prod()
        self._rnn_state_dim = rnn_state_dim
        self.dtype = dtype
        self.reset()  # Init buffer

    def reset(self) -> None:
        """Reinitialize the buffer."""
        self.observations = np.zeros(
            (self.num_rollout_steps, self.num_tasks, self._obs_shape), dtype=self.dtype
        )
        self.actions = np.zeros(
            (self.num_rollout_steps, self.num_tasks, self._action_shape),
            dtype=self.dtype,
        )
        self.rewards = np.zeros(
            (self.num_rollout_steps, self.num_tasks, 1), dtype=self.dtype
        )
        self.dones = np.zeros(
            (self.num_rollout_steps, self.num_tasks, 1), dtype=self.dtype
        )

        self.log_probs = np.zeros(
            (self.num_rollout_steps, self.num_tasks, 1), dtype=self.dtype
        )
        self.values = np.zeros_like(self.rewards)
        self.means = np.zeros_like(self.actions)
        self.stds = np.zeros_like(self.actions)

        if self._rnn_state_dim is not None:
            self.rnn_states = np.zeros(
                (self.num_rollout_steps, self.num_tasks, self._rnn_state_dim),
                dtype=self.dtype,
            )

        self.pos = 0

    @property
    def ready(self) -> bool:
        return self.pos == self.num_rollout_steps

    def add(
        self,
        obs: Float[Observation, " task"],
        action: Float[Action, " task"],
        reward: Float[npt.NDArray, " task"],
        done: Float[npt.NDArray, " task"],
        value: Float[npt.NDArray, " task"] | None = None,
        log_prob: Float[npt.NDArray, " task"] | None = None,
        mean: Float[Action, " task"] | None = None,
        std: Float[Action, " task"] | None = None,
        rnn_state: Float[RNNState, " task"] | None = None,
    ):
        # NOTE: assuming batch dim = task dim
        assert (
            obs.ndim == 2 and action.ndim == 2 and reward.ndim <= 2 and done.ndim <= 2
        )
        assert (
            obs.shape[0]
            == action.shape[0]
            == reward.shape[0]
            == done.shape[0]
            == self.num_tasks
        )

        self.observations[self.pos] = obs.copy()
        self.actions[self.pos] = action.copy()
        self.rewards[self.pos] = reward.copy().reshape(-1, 1)
        self.dones[self.pos] = done.copy().reshape(-1, 1)

        if value is not None:
            self.values[self.pos] = value.copy()
        if log_prob is not None:
            self.log_probs[self.pos] = log_prob.reshape(-1, 1).copy()
        if mean is not None:
            self.means[self.pos] = mean.copy()
        if std is not None:
            self.stds[self.pos] = std.copy()
        if rnn_state is not None:
            assert self.rnn_states is not None
            self.rnn_states[self.pos] = rnn_state.copy()

        self.pos += 1

    def get(
        self,
    ) -> Rollout:
        return Rollout(
            self.observations,
            self.actions,
            self.rewards,
            self.dones,
            self.log_probs,
            self.means,
            self.stds,
            self.values,
            self.rnn_states,
        )
