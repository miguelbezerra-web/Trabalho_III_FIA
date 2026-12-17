"""Solucionador LTN para Sudoku 4x4 (raciocínio por diferenciação)."""
from __future__ import annotations
import torch
import ltn
from typing import List
from .kb import N

class _LambdaPred(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
    def forward(self, *args):
        return self.fn(*args)

if not hasattr(ltn, "Not"):
    ltn.Not     = ltn.Connective(ltn.fuzzy_ops.NotStandard())
    ltn.And     = ltn.Connective(ltn.fuzzy_ops.AndProd())
    ltn.Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())
    ltn.Exists  = ltn.Quantifier(ltn.fuzzy_ops.AggregPMean(p=2), quantifier="e")
    ltn.Forall  = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier="f")
    ltn.eq      = ltn.Predicate(_LambdaPred(lambda a, b: (a == b).float()))


class LTNSudoku(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.x_tensor = torch.nn.Parameter(torch.zeros(N, N, N))

    def x(self, r, c, k):
        return torch.sigmoid(self.x_tensor[r.long(), c.long(), k.long()])

    def x_block(self, b, dr, dc, k):
        xb = (self.x_tensor
              .reshape(2, 2, 2, 2, N)
              .permute(0, 2, 1, 3, 4)
              .reshape(4, 2, 2, N))
        return torch.sigmoid(xb[b.long(), dr.long(), dc.long(), k.long()])


def compute_R1(x_fn, r, c, k, k1, k2) -> torch.Tensor:
    """R1: cada célula tem exatamente um número (FORNECIDO como referência)."""
    at_least = ltn.Exists(k, x_fn(r, c, k))
    neq      = ltn.Not(ltn.eq(k1, k2))
    both     = ltn.And(x_fn(r, c, k1), x_fn(r, c, k2))
    at_most  = ltn.Forall(k1, ltn.Forall(k2, ltn.Implies(neq, ltn.Not(both))))
    return ltn.Forall(r, ltn.Forall(c, ltn.And(at_least, at_most)))


def compute_R2(x_fn, r, c, k, c1, c2) -> torch.Tensor:
    """R2: cada número 1x por linha."""
    at_least = ltn.Exists(c, x_fn(r, c, k))
    neq      = ltn.Not(ltn.eq(c1, c2))
    both     = ltn.And(x_fn(r, c1, k), x_fn(r, c2, k))
    at_most  = ltn.Forall(c1, ltn.Forall(c2, ltn.Implies(neq, ltn.Not(both))))
    return ltn.Forall(r, ltn.Forall(k, ltn.And(at_least, at_most)))


def compute_R3(x_fn, r, c, k, r1, r2) -> torch.Tensor:
    """R3: cada número 1x por coluna."""
    at_least = ltn.Exists(r, x_fn(r, c, k))
    neq      = ltn.Not(ltn.eq(r1, r2))
    both     = ltn.And(x_fn(r1, c, k), x_fn(r2, c, k))
    at_most  = ltn.Forall(r1, ltn.Forall(r2, ltn.Implies(neq, ltn.Not(both))))
    return ltn.Forall(c, ltn.Forall(k, ltn.And(at_least, at_most)))


def compute_R4(x_fn_block, b, k, dr, dc, dr1, dc1, dr2, dc2) -> torch.Tensor:
    """R4: cada número 1x por bloco 2x2."""
    at_least = ltn.Exists([dr, dc], x_fn_block(b, dr, dc, k))
    neq      = ltn.Not(ltn.And(ltn.eq(dr1, dr2), ltn.eq(dc1, dc2)))
    both     = ltn.And(x_fn_block(b, dr1, dc1, k), x_fn_block(b, dr2, dc2, k))
    at_most  = ltn.Forall(
        [dr1, dc1, dr2, dc2],
        ltn.Implies(neq, ltn.Not(both))
    )
    return ltn.Forall(b, ltn.Forall(k, ltn.And(at_least, at_most)))


def prefilled_loss(x_tensor, board):
    mask = torch.zeros(N, N, N)
    for r in range(N):
        for c in range(N):
            k = board[r][c]
            if k > 0:
                mask[r, c, k - 1] = 1.0
    probs = torch.sigmoid(x_tensor)
    return ((1.0 - probs) * mask).pow(2).sum()


def ltn_loss(model, board, lambda_prefilled=10.0):
    """L = (1 - SatAgg(R1,R2,R3,R4)) + lambda * prefilled_loss."""
    vals = torch.arange(N, dtype=torch.float32)
    b_vals = torch.arange(2, dtype=torch.float32)

    r  = ltn.Variable("r", vals)
    c  = ltn.Variable("c", vals)
    k  = ltn.Variable("k", vals)
    k1 = ltn.Variable("k1", vals)
    k2 = ltn.Variable("k2", vals)
    c1 = ltn.Variable("c1", vals)
    c2 = ltn.Variable("c2", vals)
    r1 = ltn.Variable("r1", vals)
    r2 = ltn.Variable("r2", vals)

    b   = ltn.Variable("b", vals)
    dr  = ltn.Variable("dr", b_vals)
    dc  = ltn.Variable("dc", b_vals)
    dr1 = ltn.Variable("dr1", b_vals)
    dc1 = ltn.Variable("dc1", b_vals)
    dr2 = ltn.Variable("dr2", b_vals)
    dc2 = ltn.Variable("dc2", b_vals)

    x_fn       = ltn.Predicate(_LambdaPred(model.x))
    x_fn_block = ltn.Predicate(_LambdaPred(model.x_block))

    R1 = compute_R1(x_fn, r, c, k, k1, k2)
    R2 = compute_R2(x_fn, r, c, k, c1, c2)
    R3 = compute_R3(x_fn, r, c, k, r1, r2)
    R4 = compute_R4(x_fn_block, b, k, dr, dc, dr1, dc1, dr2, dc2)

    sat_agg = ltn.fuzzy_ops.SatAgg()(R1, R2, R3, R4)
    p_loss = prefilled_loss(model.x_tensor, board)
    loss = (1.0 - sat_agg) + lambda_prefilled * p_loss
    return loss, sat_agg


def solve(board, max_iter=2000, lr=1e-2, lambda_prefilled=10.0, seed=0) -> dict:
    """Loop de treino com Adam. Retorna dict com 'board', 'sat', 'iters',
    'converged', 'trace'."""
    torch.manual_seed(seed)
    model = LTNSudoku()
    with torch.no_grad():
        model.x_tensor.add_(torch.randn_like(model.x_tensor) * 0.05)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    trace: List[float] = []
    converged = False
    sat_val = 0.0
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        optimizer.zero_grad()
        loss, sat_agg = ltn_loss(model, board, lambda_prefilled=lambda_prefilled)
        loss.backward()
        optimizer.step()

        sat_val = float(sat_agg.item())
        loss_val = float(loss.item())
        trace.append(loss_val)

        if sat_val >= 0.499 and (loss_val - (1.0 - sat_val)) <= 1e-3:
            converged = True
            break

    solved_board = extract_solution(model, board)
    return {
        "board": solved_board,
        "sat": sat_val,
        "iters": iters,
        "converged": converged,
        "trace": trace,
    }


def extract_solution(model, board):
    """argmax_k sigmoid(x_tensor[r,c,k]); preserva fixas."""
    with torch.no_grad():
        probs = torch.sigmoid(model.x_tensor)
        preds = torch.argmax(probs, dim=-1) + 1
        solution = preds.tolist()

    for r in range(N):
        for c in range(N):
            if board[r][c] > 0:
                solution[r][c] = board[r][c]

    return solution
