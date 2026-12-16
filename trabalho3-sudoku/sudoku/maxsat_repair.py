"""Laço de reparo inspirado em MaxSAT (raciocínio simbólico sobre a KB).

Uso:
    from .maxsat_repair import repair
    result = repair(
        board     = [[1,0,0,0],[0,0,4,0],[0,3,0,0],[0,0,0,2]],
        solver_fn = lambda b: ltn_solve(b, max_iter=500),
        clauses   = build_kb(board),
        heuristic = 'degree',    # 'degree' | 'random' | 'greedy'
        max_iter  = 10,
    )

Modelo MaxSAT: R1-R4 são hard clauses; as pistas R5 (cláusulas unitárias)
são soft clauses. Relaxar uma pista = resetar a célula no tabuleiro de entrada
e remover a cláusula unitária correspondente da KB ativa.
"""
from __future__ import annotations
import copy
import random
from collections import Counter
from typing import Callable, Dict, List, Tuple
from .kb import Clause, build_kb, N


def _eval_literal(board, lit):
    r, c, k, sign = lit
    cell = board[r - 1][c - 1]
    if cell == 0:
        return 0
    is_true = (cell == k)
    return int(is_true) if sign == +1 else int(not is_true)


def clause_satisfied(board, clause) -> bool:
    return any(_eval_literal(board, lit) for lit in clause)


def count_violations(board, clauses) -> int:
    return sum(1 for cl in clauses if not clause_satisfied(board, cl))


def violated_clauses(board, clauses) -> List[int]:
    return [i for i, cl in enumerate(clauses)
            if not clause_satisfied(board, cl)]


def _cells_of_clause(clause):
    seen = set()
    cells = []
    for (r, c, _, _) in clause:
        if (r, c) not in seen:
            seen.add((r, c))
            cells.append((r, c))
    return cells


def _clue_cells(clauses) -> set:
    """Pistas ativas = células com cláusula unitária (R5) ainda na KB.
    Só elas podem ser relaxadas: resetar uma célula livre não muda nada."""
    return {cl[0][:2] for cl in clauses if len(cl) == 1}


def _candidate_cells(clauses, violadas) -> List[Tuple[int, int]]:
    """Pistas (células resetáveis) envolvidas nas cláusulas violadas."""
    clues = _clue_cells(clauses)
    seen = set()
    cells = []
    for idx in violadas:
        for cell in _cells_of_clause(clauses[idx]):
            if cell in clues and cell not in seen:
                seen.add(cell)
                cells.append(cell)
    return cells


# Heurísticas
def heuristic_degree(board, clauses, violadas, k=1) -> List[Tuple[int, int]]:
    """Reseta as k pistas que aparecem em mais cláusulas violadas."""
    if not violadas:
        return []
    clues = _clue_cells(clauses)
    counts = Counter()
    for idx in violadas:
        for cell in _cells_of_clause(clauses[idx]):
            if cell in clues:
                counts[cell] += 1
    ranked = sorted(counts.keys(), key=lambda cell: (-counts[cell], cell[0], cell[1]))
    return ranked[:k]


def heuristic_random(board, clauses, violadas, k=1, rng=None) -> List[Tuple[int, int]]:
    """Escolhe k pistas aleatórias entre as envolvidas nas cláusulas violadas."""
    candidates = _candidate_cells(clauses, violadas)
    if not candidates:
        return []
    sampler = rng if rng is not None else random
    sample_size = min(k, len(candidates))
    return sampler.sample(candidates, sample_size)


def heuristic_greedy(board, clauses, violadas, k=1) -> List[Tuple[int, int]]:
    """Para cada pista candidata, testa o reset (zera a célula e remove a
    pista da KB) e conta as violações restantes; escolhe as k que mais reduzem."""
    candidates = _candidate_cells(clauses, violadas)
    if not candidates:
        return []

    scored = []
    for (r, c) in candidates:
        test_board = copy.deepcopy(board)
        test_board[r - 1][c - 1] = 0
        remaining_clauses = [cl for cl in clauses
                             if not (len(cl) == 1 and cl[0][:2] == (r, c))]
        v_rem = count_violations(test_board, remaining_clauses)
        scored.append((v_rem, r, c))

    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return [(r, c) for (_, r, c) in scored[:k]]


HEURISTICS = {
    'degree': heuristic_degree,
    'random': heuristic_random,
    'greedy': heuristic_greedy,
}


def _extract_board_from_solver_out(out) -> List[List[int]]:
    """Aceita tanto retorno dict ({'board': ...}) quanto matriz 4x4 direta."""
    if isinstance(out, dict):
        return copy.deepcopy(out["board"])
    return copy.deepcopy(out)


def _filter_clauses_without_cells(clauses: List[Clause], reset_cells: List[Tuple[int, int]]) -> List[Clause]:
    """Remove cláusulas unitárias (R5) referentes às células que foram relaxadas."""
    reset_set = set(reset_cells)
    filtered = []
    for cl in clauses:
        if len(cl) == 1:
            r, c, _, _ = cl[0]
            if (r, c) in reset_set:
                continue
        filtered.append(cl)
    return filtered


# Laço principal
def repair(board, solver_fn, clauses=None, heuristic="degree",
           max_iter=10, k_reset=1, seed=0, verbose=True) -> Dict:
    """Laço de reparo estilo MaxSAT.

    Retorna dict: 'solved', 'board', 'n_repairs', 'history'.
    O 'history' é lista de dicts com 'iter', 'n_viol', 'reset_cells', 'board'.
    'n_repairs' = número de células (pistas) relaxadas no total.
    O laço para se não houver nenhuma pista a relaxar.
    """
    if heuristic not in HEURISTICS:
        raise ValueError(f"Heurística desconhecida: '{heuristic}'. Use uma de {list(HEURISTICS.keys())}.")

    rng = random.Random(seed)
    cur_board = copy.deepcopy(board)
    active_clauses = copy.deepcopy(clauses) if clauses is not None else build_kb(cur_board)
    heur_fn = HEURISTICS[heuristic]

    history = []
    n_repairs = 0
    best_board = copy.deepcopy(cur_board)
    best_viol = float("inf")

    for it in range(max_iter + 1):
        solver_out = solver_fn(copy.deepcopy(cur_board))
        sol_board = _extract_board_from_solver_out(solver_out)

        violadas = violated_clauses(sol_board, active_clauses)
        n_viol = len(violadas)

        if n_viol < best_viol:
            best_viol = n_viol
            best_board = copy.deepcopy(sol_board)

        if n_viol == 0:
            history.append({
                "iter": it,
                "n_viol": 0,
                "reset_cells": [],
                "board": copy.deepcopy(sol_board),
            })
            if verbose:
                print(f"[MaxSAT-{heuristic}] Iter {it}: resolvido (0 violações).")
            return {
                "solved": True,
                "board": sol_board,
                "n_repairs": n_repairs,
                "history": history,
            }

        if it == max_iter:
            history.append({
                "iter": it,
                "n_viol": n_viol,
                "reset_cells": [],
                "board": copy.deepcopy(sol_board),
            })
            break

        if heuristic == "random":
            reset_cells = heur_fn(sol_board, active_clauses, violadas, k=k_reset, rng=rng)
        else:
            reset_cells = heur_fn(sol_board, active_clauses, violadas, k=k_reset)

        history.append({
            "iter": it,
            "n_viol": n_viol,
            "reset_cells": list(reset_cells),
            "board": copy.deepcopy(sol_board),
        })

        if verbose:
            print(f"[MaxSAT-{heuristic}] Iter {it}: {n_viol} violações -> resetando {reset_cells}")

        if not reset_cells:
            break

        for (r, c) in reset_cells:
            cur_board[r - 1][c - 1] = 0
        active_clauses = _filter_clauses_without_cells(active_clauses, reset_cells)
        n_repairs += len(reset_cells)

    return {
        "solved": False,
        "board": best_board,
        "n_repairs": n_repairs,
        "history": history,
    }
