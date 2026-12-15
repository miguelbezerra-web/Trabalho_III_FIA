"""Solucionador LBM para Sudoku 4x4 (raciocínio por amostragem)."""
from __future__ import annotations
import math
import numpy as np
from typing import List
from .kb import Clause, var_index, N


def _as_rng(rng) -> np.random.Generator:
    """Garante um gerador aleatório NumPy válido."""
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


class LogicalBoltzmannMachine:
    def __init__(self, clauses: List[Clause], lam: float = 10.0):
        self.clauses = clauses
        self.lam = lam
        self._clause_idx = self._precompute()

        # Índice invertido: variável (0..63) -> índices das cláusulas onde aparece
        self._var_to_clauses: List[List[int]] = [[] for _ in range(N * N * N)]
        for ci, cl in enumerate(self._clause_idx):
            for idx0, _ in cl:
                self._var_to_clauses[idx0].append(ci)

    def _precompute(self):
        """Para cada cláusula, lista de (idx0, sign)."""
        return [
            [(var_index(r, c, k) - 1, sign) for (r, c, k, sign) in cl]
            for cl in self.clauses
        ]

    def clause_violation(self, x: np.ndarray, i: int) -> float:
        """phi_i(x) = PROD (1 - val_x(l))."""
        prod = 1.0
        for idx0, sign in self._clause_idx[i]:
            val = float(x[idx0]) if sign == +1 else (1.0 - float(x[idx0]))
            prod *= (1.0 - val)
        return prod

    def energy(self, x: np.ndarray) -> float:
        """E(x) = lambda * SUM_i phi_i(x)."""
        return self.lam * sum(
            self.clause_violation(x, i) for i in range(len(self.clauses))
        )

    def n_violations(self, x: np.ndarray) -> int:
        """Número de cláusulas violadas."""
        return sum(
            1 for i in range(len(self.clauses)) if self.clause_violation(x, i) > 1e-9
        )

    def sample(self, x_init, n_steps=20_000, tau_init=5.0, tau_final=0.05,
               rng=None):
        """SA com Metropolis-Hastings. Retorna (best_x, best_energy, trace).
        O trace é lista de (step, energy, n_viol)."""
        gen = _as_rng(rng)
        x = np.array(x_init, dtype=np.int8).copy()

        n_clauses = len(self.clauses)
        phis = np.array(
            [self.clause_violation(x, i) for i in range(n_clauses)],
            dtype=np.float64,
        )
        curr_viol = int(np.sum(phis > 1e-9))
        curr_energy = self.lam * float(np.sum(phis))

        best_x = x.copy()
        best_energy = curr_energy
        best_viol = curr_viol

        tau = float(tau_init)
        rho = (tau_final / tau_init) ** (1.0 / max(n_steps, 1))
        log_every = max(1, n_steps // 10)
        trace = [(0, float(curr_energy), int(curr_viol))]

        for step in range(1, n_steps + 1):
            if best_energy <= 1e-12:
                if trace[-1][0] != step - 1:
                    trace.append((step - 1, 0.0, 0))
                break

            idx = int(gen.integers(0, len(x)))
            old_bit = x[idx]
            x[idx] = 1 - old_bit

            affected = self._var_to_clauses[idx]
            old_sub_phi = float(np.sum(phis[affected]))
            new_sub = np.array(
                [self.clause_violation(x, ci) for ci in affected],
                dtype=np.float64,
            )
            new_sub_phi = float(np.sum(new_sub))
            delta_e = self.lam * (new_sub_phi - old_sub_phi)

            if delta_e <= 0.0 or gen.random() < math.exp(-delta_e / tau):
                old_sub_v = int(np.sum(phis[affected] > 1e-9))
                new_sub_v = int(np.sum(new_sub > 1e-9))
                phis[affected] = new_sub
                curr_energy += delta_e
                curr_viol += (new_sub_v - old_sub_v)

                if curr_energy < best_energy:
                    best_energy = curr_energy
                    best_viol = curr_viol
                    best_x = x.copy()
            else:
                x[idx] = old_bit

            if step % log_every == 0 or step == n_steps:
                trace.append((step, float(best_energy), int(best_viol)))

            tau = max(tau_final, rho * tau)

        return best_x, float(best_energy), trace

    def solve(self, board, n_restarts=3, n_steps=20_000, seed=0) -> dict:
        """Retorna dict com 'x', 'board', 'energy', 'n_viol', 'trace'."""
        gen = _as_rng(seed)
        is_empty = all(board[r][c] == 0 for r in range(N) for c in range(N))
        noise = 0.25 if is_empty else 0.1

        tau_i = max(5.0, self.lam * 1.2)
        tau_f = max(0.05, self.lam * 0.05)

        best_x = None
        best_energy = float("inf")
        best_trace = []

        for _ in range(n_restarts):
            x_init = board_to_state(board, noise=noise, rng=gen)
            cand_x, cand_energy, cand_trace = self.sample(
                x_init, n_steps=n_steps, tau_init=tau_i, tau_final=tau_f, rng=gen
            )
            if cand_energy < best_energy:
                best_x = cand_x
                best_energy = cand_energy
                best_trace = cand_trace
            if best_energy <= 1e-12:
                break

        sol_board = state_to_board(best_x, board)
        n_viol = self.n_violations(best_x)
        return {
            "x": best_x,
            "board": sol_board,
            "energy": float(best_energy),
            "n_viol": int(n_viol),
            "trace": best_trace,
        }


def board_to_state(board, noise=0.1, rng=None):
    """Tabuleiro 4x4 -> x (64,) com ruído Bernoulli."""
    gen = _as_rng(rng)
    x = np.zeros(N * N * N, dtype=np.int8)

    for r in range(1, N + 1):
        for c in range(1, N + 1):
            val = int(board[r - 1][c - 1])
            if val != 0:
                x[var_index(r, c, val) - 1] = 1
            else:
                rand_k = int(gen.integers(1, N + 1))
                x[var_index(r, c, rand_k) - 1] = 1

    if noise > 0.0:
        flips = (gen.random(N * N * N) < noise).astype(np.int8)
        x = np.bitwise_xor(x, flips)

    return x


def state_to_board(x, original):
    """x (64,) -> tabuleiro 4x4 preservando fixas."""
    board = [[0] * N for _ in range(N)]
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            if original[r - 1][c - 1] != 0:
                board[r - 1][c - 1] = int(original[r - 1][c - 1])
            else:
                vals = [x[var_index(r, c, k) - 1] for k in range(1, N + 1)]
                board[r - 1][c - 1] = int(np.argmax(vals)) + 1
    return board
