"""A masked neural policy trained with episodic REINFORCE."""

from math import isfinite

import numpy as np
from numpy.typing import NDArray

from stackopt.algorithms import Move, solve
from stackopt.warehouse import Warehouse


class NeuralPolicy:
    """Learn a destination policy for a fixed number and height of stacks."""

    def __init__(self, n_stacks: int, max_height: int, *, seed: int = 0):
        if n_stacks < 2 or max_height < 1:
            raise ValueError("Use at least two stacks and a positive stack height.")
        self.n_stacks = n_stacks
        self.max_height = max_height
        self.rng = np.random.default_rng(seed)
        n_inputs = n_stacks * max_height
        hidden_size = 32
        self.input_weights = self.rng.normal(0, n_inputs**-0.5, (n_inputs, hidden_size))
        self.hidden_bias = np.zeros(hidden_size)
        self.output_weights = self.rng.normal(0, hidden_size**-0.5, (hidden_size, n_stacks))
        self.output_bias = np.zeros(n_stacks)
        self.baseline: dict[int, float] = {}

    def _forward(self, warehouse: Warehouse, moves: list[Move]):
        if (warehouse.n_stacks, warehouse.max_height) != (self.n_stacks, self.max_height):
            raise ValueError("Warehouse dimensions must match the policy.")
        ranks = {
            box: rank
            for rank, box in enumerate(sorted(box for stack in warehouse.stacks for box in stack), 1)
        }
        features = np.zeros((self.n_stacks, self.max_height))
        for index, stack in enumerate(warehouse.stacks):
            features[index, : len(stack)] = [ranks[box] / warehouse.capacity for box in stack]
        features = features.ravel()
        hidden = np.tanh(features @ self.input_weights + self.hidden_bias)
        destinations = [destination for _, destination in moves]
        logits = hidden @ self.output_weights[:, destinations] + self.output_bias[destinations]
        weights = np.exp(logits - logits.max())
        return features, hidden, destinations, weights / weights.sum()

    def __call__(self, warehouse: Warehouse, moves: list[Move]) -> Move:
        """Choose the highest-probability legal move for evaluation."""
        _, _, _, probabilities = self._forward(warehouse, moves)
        return moves[int(probabilities.argmax())]

    def train_episode(self, initial: Warehouse, *, learning_rate: float = 0.003) -> int:
        """Sample one trajectory and update the policy using relocation costs."""
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive.")
        trajectory: list[tuple[int, NDArray, NDArray, NDArray]] = []

        def sample(warehouse: Warehouse, moves: list[Move]) -> Move:
            features, hidden, destinations, probabilities = self._forward(warehouse, moves)
            action = int(self.rng.choice(len(moves), p=probabilities))
            log_gradient = np.zeros(self.n_stacks)
            log_gradient[destinations] = -probabilities
            log_gradient[destinations[action]] += 1
            trajectory.append((warehouse.n_boxes, features, hidden, log_gradient))
            return moves[action]

        result = solve(initial, sample)
        input_grad = np.zeros_like(self.input_weights)
        hidden_bias_grad = np.zeros_like(self.hidden_bias)
        output_grad = np.zeros_like(self.output_weights)
        output_bias_grad = np.zeros_like(self.output_bias)
        returns: dict[int, list[int]] = {}
        for step, (n_boxes, features, hidden, log_gradient) in enumerate(trajectory):
            reward_to_go = step - len(trajectory)
            advantage = reward_to_go - self.baseline.get(n_boxes, 0.0)
            output_signal = advantage * log_gradient
            hidden_signal = (self.output_weights @ output_signal) * (1 - hidden**2)
            input_grad += np.outer(features, hidden_signal)
            hidden_bias_grad += hidden_signal
            output_grad += np.outer(hidden, output_signal)
            output_bias_grad += output_signal
            returns.setdefault(n_boxes, []).append(reward_to_go)

        self.input_weights += learning_rate * input_grad
        self.hidden_bias += learning_rate * hidden_bias_grad
        self.output_weights += learning_rate * output_grad
        self.output_bias += learning_rate * output_bias_grad
        for n_boxes, rewards in returns.items():
            previous = self.baseline.get(n_boxes, 0.0)
            self.baseline[n_boxes] = 0.9 * previous + 0.1 * sum(rewards) / len(rewards)
        return result.relocations - initial.relocations
