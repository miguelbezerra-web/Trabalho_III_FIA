"""Diagnóstico do LTN: testa combinações de hiperparâmetros em 2 tabuleiros.

Rode da pasta trabalho3-sudoku (com o ambiente ltn_env ativo):
    python3 tune_ltn.py

Cole a saída no chat para ajustarmos o LTN.
"""
import itertools
import time
from sudoku.ltn_solver import solve

A = [[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]
B = [[0, 0, 3, 4], [0, 0, 1, 0], [2, 0, 0, 0], [0, 3, 0, 0]]

print("lr   lam  init_std | tab  viol   sat    tempo")
for lr, lam, std in itertools.product([0.1, 0.5, 1.0], [1.0, 10.0], [0.1, 1.0]):
    for nome, b in (("A", A), ("B", B)):
        t = time.time()
        r = solve(b, max_iter=300, lr=lr, lambda_prefilled=lam,
                  init_std=std, seed=0)
        print(f"{lr:<4} {lam:<4} {std:<8} | {nome}    {r['n_viol']:<5}  "
              f"{r['sat']:.3f}  {time.time() - t:.1f}s")
