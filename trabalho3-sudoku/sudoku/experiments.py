"""Experimentos do Trabalho 3.

Uso:
    python -m sudoku.experiments --benchmark data/sample_boards.csv --out out.csv
"""
from __future__ import annotations
import argparse
import ast
import time
from pathlib import Path
import pandas as pd
from .kb import build_kb, N
from .ltn_solver import solve as solve_ltn
from .lbm_solver import LogicalBoltzmannMachine
from .maxsat_repair import repair, count_violations


def _parse_board_row(row, cols) -> list[list[int]]:
    if "board" in cols and isinstance(row["board"], str):
        val = row["board"].strip()
        if val.startswith("["):
            return ast.literal_eval(val)
        digits = [int(ch) for ch in val if ch.isdigit()]
        if len(digits) == N * N:
            return [digits[r * N:(r + 1) * N] for r in range(N)]

    cell_cols = [c for c in cols if c not in ("difficulty", "id", "board_idx", "name")]
    if len(cell_cols) >= N * N:
        vals = [int(row[c]) for c in cell_cols[:N * N]]
        return [vals[r * N:(r + 1) * N] for r in range(N)]

    raise ValueError(f"Formato de CSV não reconhecido. Colunas: {list(cols)}")


def load_benchmark(path: Path) -> pd.DataFrame:
    """CSV com 16 inteiros + rótulo de dificuldade. Retorna DataFrame."""
    raw = pd.read_csv(path)
    boards = [_parse_board_row(row, raw.columns) for _, row in raw.iterrows()]
    difficulties = raw["difficulty"].tolist() if "difficulty" in raw.columns else ["unknown"] * len(boards)
    return pd.DataFrame({"board": boards, "difficulty": difficulties})


def run_one(board, method, timeout=120.0, seed=0) -> dict:
    """Roda um método ('ltn'|'lbm'|'ltn+maxsat'|'lbm+maxsat').
    Retorna dict: method, solved, time, n_viol, n_repairs."""
    clauses = build_kb(board)
    t0 = time.perf_counter()
    n_repairs = 0

    if method == "ltn":
        out = solve_ltn(board, max_iter=500, lr=0.1, seed=seed)
        sol_board = out["board"]
        n_viol = count_violations(sol_board, clauses)
        solved = (n_viol == 0)

    elif method == "lbm":
        lbm = LogicalBoltzmannMachine(clauses, lam=10.0)
        out = lbm.solve(board, n_restarts=30, n_steps=3000, seed=seed)
        sol_board = out["board"]
        n_viol = count_violations(sol_board, clauses)
        solved = (n_viol == 0)

    elif method == "ltn+maxsat":
        def ltn_fn(b):
            return solve_ltn(b, max_iter=500, lr=0.1, seed=seed)
        rep = repair(board, ltn_fn, clauses=clauses, heuristic="degree",
                     max_iter=6, seed=seed, verbose=False)
        sol_board = rep["board"]
        n_repairs = rep["n_repairs"]
        remaining_clauses = build_kb(sol_board) if rep["solved"] else clauses
        n_viol = count_violations(sol_board, remaining_clauses)
        solved = bool(rep["solved"])

    elif method == "lbm+maxsat":
        def lbm_fn(b):
            lbm = LogicalBoltzmannMachine(build_kb(b), lam=10.0)
            return lbm.solve(b, n_restarts=20, n_steps=2500, seed=seed)
        rep = repair(board, lbm_fn, clauses=clauses, heuristic="degree",
                     max_iter=6, seed=seed, verbose=False)
        sol_board = rep["board"]
        n_repairs = rep["n_repairs"]
        remaining_clauses = build_kb(sol_board) if rep["solved"] else clauses
        n_viol = count_violations(sol_board, remaining_clauses)
        solved = bool(rep["solved"])

    else:
        raise ValueError(f"Método desconhecido: {method}")

    elapsed = time.perf_counter() - t0
    if elapsed > timeout:
        solved = False

    return {
        "method": method,
        "solved": solved,
        "time": round(elapsed, 4),
        "n_viol": n_viol,
        "n_repairs": n_repairs,
    }


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Agrupa por (method, difficulty) e calcula médias."""
    return (
        df.groupby(["method", "difficulty"], as_index=False)
        .agg(
            solve_rate=("solved", "mean"),
            avg_time=("time", "mean"),
            avg_viol=("n_viol", "mean"),
            avg_repairs=("n_repairs", "mean"),
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--methods", nargs="+",
                    default=["ltn", "lbm", "ltn+maxsat", "lbm+maxsat"])
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    bench = load_benchmark(args.benchmark)
    rows = []
    for i, row in bench.iterrows():
        for m in args.methods:
            r = run_one(row["board"], m, timeout=args.timeout, seed=args.seed)
            r["difficulty"] = row["difficulty"]
            r["board_idx"] = i
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print("\n=== Resumo ===")
    print(summarize(df).to_string(index=False))


if __name__ == "__main__":
    main()
