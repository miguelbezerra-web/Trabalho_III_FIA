import random
import time
import pandas as pd
from sudoku.kb import build_kb, N
from sudoku.ltn_solver import solve as solve_ltn
from sudoku.lbm_solver import LogicalBoltzmannMachine
from sudoku.maxsat_repair import repair, count_violations

# Soluções latinas válidas 4x4 para gerar instâncias controladas
BASE_SOLS = [
    [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]],
    [[2, 1, 4, 3], [4, 3, 2, 1], [1, 2, 3, 4], [3, 4, 1, 2]],
    [[3, 4, 1, 2], [1, 2, 3, 4], [4, 3, 2, 1], [2, 1, 4, 3]],
    [[4, 3, 2, 1], [2, 1, 4, 3], [3, 4, 1, 2], [1, 2, 3, 4]],
    [[1, 4, 2, 3], [3, 2, 4, 1], [2, 3, 1, 4], [4, 1, 3, 2]],
]

def make_puzzle(sol, n_clues, rng):
    board = [row[:] for row in sol]
    cells = [(r, c) for r in range(N) for c in range(N)]
    to_zero = rng.sample(cells, N * N - n_clues)
    for r, c in to_zero:
        board[r][c] = 0
    return board

def make_inconsistent(sol, n_clues, rng):
    board = make_puzzle(sol, n_clues, rng)
    # Injeta 1 pista conflitante em uma célula vazia
    empties = [(r, c) for r in range(N) for c in range(N) if board[r][c] == 0]
    r, c = rng.choice(empties)
    wrong_val = (sol[r][c] % N) + 1
    board[r][c] = wrong_val
    return board

rng = random.Random(42)
instances = []
for diff, clues in [("Easy", 10), ("Medium", 7), ("Hard", 4)]:
    for idx in range(10):
        b = make_puzzle(BASE_SOLS[idx % len(BASE_SOLS)], clues, rng)
        instances.append((diff, idx, b))

inconsistent_instances = []
for idx in range(5):
    b = make_inconsistent(BASE_SOLS[idx % len(BASE_SOLS)], 7, rng)
    inconsistent_instances.append(("Inconsistent", idx, b))

# Salva benchmark_30.csv
csv_rows = []
for diff, idx, b in instances + inconsistent_instances:
    flat = [b[r][c] for r in range(N) for c in range(N)]
    csv_rows.append({"difficulty": diff, **{f"c{i}": v for i, v in enumerate(flat)}})
pd.DataFrame(csv_rows).to_csv("data/benchmark_30.csv", index=False)

def eval_method(board, method, seed):
    clauses = build_kb(board)
    t0 = time.perf_counter()
    n_rep = 0
    if method == "ltn":
        out = solve_ltn(board, max_iter=250, lr=0.1, seed=seed)
        sol_b = out["board"]
        n_v = count_violations(sol_b, clauses)
        solved = (n_v == 0)
    elif method == "lbm":
        lbm = LogicalBoltzmannMachine(clauses, lam=10.0)
        out = lbm.solve(board, n_restarts=15, n_steps=1500, seed=seed)
        sol_b = out["board"]
        n_v = count_violations(sol_b, clauses)
        solved = (n_v == 0)
    elif method == "ltn+maxsat":
        def ltn_fn(b):
            return solve_ltn(b, max_iter=200, lr=0.1, seed=seed)
        rep = repair(board, ltn_fn, clauses=clauses, heuristic="degree", max_iter=4, seed=seed, verbose=False)
        sol_b = rep["board"]
        n_rep = rep["n_repairs"]
        n_v = count_violations(sol_b, build_kb(sol_b) if rep["solved"] else clauses)
        solved = bool(rep["solved"])
    elif method == "lbm+maxsat":
        def lbm_fn(b):
            lbm = LogicalBoltzmannMachine(build_kb(b), lam=10.0)
            return lbm.solve(b, n_restarts=15, n_steps=1500, seed=seed)
        rep = repair(board, lbm_fn, clauses=clauses, heuristic="degree", max_iter=4, seed=seed, verbose=False)
        sol_b = rep["board"]
        n_rep = rep["n_repairs"]
        n_v = count_violations(sol_b, build_kb(sol_b) if rep["solved"] else clauses)
        solved = bool(rep["solved"])
    return solved, time.perf_counter() - t0, n_v, n_rep

rows = []
for diff, idx, b in instances + inconsistent_instances:
    for seed in [0, 1, 2]:
        for m in ["ltn", "lbm", "ltn+maxsat", "lbm+maxsat"]:
            solved, dt, nv, nr = eval_method(b, m, seed)
            rows.append({"difficulty": diff, "idx": idx, "seed": seed, "method": m,
                         "solved": solved, "time": dt, "n_viol": nv, "n_repairs": nr})

df = pd.DataFrame(rows)
df.to_csv("results_full.csv", index=False)

print("=== TABELA 2.1: COMPARACAO ENTRE METODOS (30 INSTANCIAS x 3 SEMENTES + INCONSISTENTES) ===")
summary = df.groupby(["difficulty", "method"], as_index=False).agg(
    solve_rate=("solved", lambda s: round(100 * s.mean(), 1)),
    avg_viol=("n_viol", lambda s: round(s.mean(), 2)),
    avg_time=("time", lambda s: round(s.mean(), 4)),
    avg_repairs=("n_repairs", lambda s: round(s.mean(), 2)),
)
print(summary.to_string(index=False))

print("\n=== TABELA 3: COMPARACAO ENTRE HEURISTICAS MAXSAT (LBM+MAXSAT NAS 5 INCONSISTENTES x 3 SEMENTES) ===")
h_rows = []
for h in ["degree", "random", "greedy"]:
    for diff, idx, b in inconsistent_instances:
        for seed in [0, 1, 2]:
            t0 = time.perf_counter()
            def lbm_fn(tb):
                lbm = LogicalBoltzmannMachine(build_kb(tb), lam=10.0)
                return lbm.solve(tb, n_restarts=15, n_steps=1500, seed=seed)
            rep = repair(b, lbm_fn, heuristic=h, max_iter=5, seed=seed, verbose=False)
            dt = time.perf_counter() - t0
            h_rows.append({"heuristic": h, "solved": rep["solved"], "n_repairs": rep["n_repairs"],
                           "iters": len(rep["history"]) - 1, "time": dt})
hdf = pd.DataFrame(h_rows)
hsum = hdf.groupby("heuristic", as_index=False).agg(
    solve_rate=("solved", lambda s: round(100 * s.mean(), 1)),
    avg_repairs=("n_repairs", lambda s: round(s.mean(), 2)),
    avg_iters=("iters", lambda s: round(s.mean(), 2)),
    avg_time=("time", lambda s: round(s.mean(), 4)),
)
print(hsum.to_string(index=False))

print("\n=== TRACE EXEMPLO LBM+MAXSAT (INSTANCIA INCONSISTENTE 0) ===")
b0 = inconsistent_instances[0][2]
print("Tabuleiro inicial:", b0)
def lbm_fn0(tb):
    lbm = LogicalBoltzmannMachine(build_kb(tb), lam=10.0)
    return lbm.solve(tb, n_restarts=15, n_steps=1500, seed=0)
rep0 = repair(b0, lbm_fn0, heuristic="degree", max_iter=5, seed=0, verbose=True)
print("Tabuleiro final:", rep0["board"])
