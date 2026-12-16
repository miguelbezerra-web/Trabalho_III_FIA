"""Solucionador LBM para Sudoku 9x9 (raciocínio por amostragem)."""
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
        # índice invertido: 729 variáveis -> cláusulas em que aparece
        self._var_clauses = [[] for _ in range(N ** 3)]
        for i, lits in enumerate(self._clause_idx):
            for idx, _ in lits:
                self._var_clauses[idx].append(i)

    def _precompute(self):
        """Para cada cláusula, lista de (idx0, sign)."""
        return [[(var_index(r, c, k) - 1, sign) for (r, c, k, sign) in cl]
                for cl in self.clauses]

    def clause_violation(self, x: np.ndarray, i: int) -> float:
        """phi_i(x) = PROD_l (1 - val_x(l)); val(x_j)=x_j, val(NOT x_j)=1-x_j."""
        phi = 1.0
        for idx, sign in self._clause_idx[i]:
            val = x[idx] if sign > 0 else 1.0 - x[idx]
            phi *= 1.0 - val
        return phi

    def energy(self, x: np.ndarray) -> float:
        """E(x) = lambda * SUM_i phi_i(x)."""
        return self.lam * sum(self.clause_violation(x, i)
                              for i in range(len(self.clauses)))

    def n_violations(self, x: np.ndarray) -> int:
        """Número de cláusulas com phi_i > 0 (violadas)."""
        return sum(1 for i in range(len(self.clauses))
                   if self.clause_violation(x, i) > 1e-9)

    def sample(self, x_init, n_steps=15_000, tau_init=6.0, tau_final=1.0,
               rng=None, trace_every=500, p_cell=0.9):
        """SA com Metropolis-Hastings escalado para 9x9 (729 variáveis)."""
        rng = _as_rng(rng)
        x = [int(v) for v in x_init]
        ci, vc = self._clause_idx, self._var_clauses

        def phi(j):
            for idx, s in ci[j]:
                if (x[idx] == 1) == (s > 0):
                    return 0
            return 1

        phis = [phi(j) for j in range(len(ci))]
        n_viol = sum(phis)
        E = self.lam * n_viol
        best_x, best_E = list(x), E
        rho = (tau_final / tau_init) ** (1.0 / max(1, n_steps))
        tau = tau_init

        clue_cells = {(cl[0][0], cl[0][1]) for cl in self.clauses if len(cl) == 1}
        free = [(r - 1) * N + (c - 1) for r in range(1, N + 1)
                for c in range(1, N + 1) if (r, c) not in clue_cells]
        if not free:
            p_cell = 0.0
            free = [0]
        kinds = rng.random(n_steps) < p_cell
        bits = rng.integers(0, len(x), size=n_steps)
        cells = np.array(free)[rng.integers(0, len(free), size=n_steps)]
        vals = rng.integers(0, N, size=n_steps)
        us = rng.random(n_steps)
        trace = [(0, E, n_viol)]
        for t in range(1, n_steps + 1):
            if kinds[t - 1]:
                base = int(cells[t - 1]) * N
                flips = [base + k for k in range(N)
                         if x[base + k] != (1 if k == vals[t - 1] else 0)]
            else:
                flips = [int(bits[t - 1])]
            if flips:
                for i in flips:
                    x[i] ^= 1
                touched = {j for i in flips for j in vc[i]}
                new = [(j, phi(j)) for j in touched]
                d_viol = sum(p - phis[j] for j, p in new)
                dE = self.lam * d_viol
                if dE <= 0 or us[t - 1] < math.exp(-dE / tau):
                    for j, p in new:
                        phis[j] = p
                    n_viol += d_viol
                    E += dE
                    if E < best_E:
                        best_x, best_E = list(x), E
                else:
                    for i in flips:
                        x[i] ^= 1
            tau = max(tau_final, rho * tau)
            if t % trace_every == 0:
                trace.append((t, E, n_viol))
            if best_E <= 0:
                if trace[-1][0] != t:
                    trace.append((t, E, n_viol))
                break
        return np.array(best_x), best_E, trace

    def solve(self, board, n_restarts=40, n_steps=15_000, seed=0) -> dict:
        """Executa reinícios de SA sobre o tabuleiro 9x9."""
        rng = np.random.default_rng(seed)
        best = None
        for rs in range(n_restarts):
            x0 = board_to_state(board, rng=rng)
            x, E, tr = self.sample(x0, n_steps=n_steps, rng=rng)
            if best is None or E < best["energy"]:
                best = {"x": x, "energy": E, "trace": tr, "restart": rs}
            if best["energy"] <= 0:
                break
        best["board"] = state_to_board(best["x"], board)
        best["n_viol"] = self.n_violations(best["x"])
        best["n_restarts_used"] = best["restart"] + 1
        return best


def board_to_state(board, noise=0.05, rng=None):
    """Tabuleiro 9x9 -> x (729,): one-hot das pistas + ruído Bernoulli(noise)."""
    rng = _as_rng(rng)
    x = np.zeros(N ** 3, dtype=int)
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            if board[r - 1][c - 1] != 0:
                x[var_index(r, c, board[r - 1][c - 1]) - 1] = 1
    flip = rng.random(x.size) < noise
    x[flip] = 1 - x[flip]
    return x


def state_to_board(x, original):
    """x (729,) -> tabuleiro 9x9. Pistas originais são preservadas."""
    board = [[0] * N for _ in range(N)]
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            if original[r - 1][c - 1] != 0:
                board[r - 1][c - 1] = original[r - 1][c - 1]
                continue
            for k in range(1, N + 1):
                if x[var_index(r, c, k) - 1] > 0.5:
                    board[r - 1][c - 1] = k
                    break
    return board
