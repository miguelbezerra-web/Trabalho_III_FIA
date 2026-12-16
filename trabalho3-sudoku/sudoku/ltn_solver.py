"""Solucionador LTN para Sudoku 4x4 (raciocínio por diferenciação)."""
from __future__ import annotations
import copy
import functools
import torch
import ltn
from typing import List
from .kb import N, build_kb
from .maxsat_repair import count_violations


@functools.lru_cache(maxsize=1)
def _get_ops():
    """Obtém quantificadores e conectivos do LTNtorch instalado.

    O LTNtorch NÃO exporta ltn.Not/ltn.Forall prontos: os operadores de
    fuzzy_ops precisam ser embrulhados (Connective/Quantifier em versões
    antigas, Wrapper_Connective/Wrapper_Quantifier nas novas) para aceitar
    variáveis LTN. Esta função tenta os dois nomes e as duas assinaturas.
    """
    fops = ltn.fuzzy_ops
    Conn = getattr(ltn, "Wrapper_Connective", None) or getattr(ltn, "Connective")
    Quant = getattr(ltn, "Wrapper_Quantifier", None) or getattr(ltn, "Quantifier")

    Not = Conn(fops.NotStandard())
    And = Conn(fops.AndProd())
    Implies = Conn(fops.ImpliesReichenbach())
    try:                                   # API nova
        Forall = Quant(fops.AggregPMeanError(p=2), semantics="forall")
        Exists = Quant(fops.AggregPMean(p=2), semantics="exists")
    except TypeError:                      # API antiga
        Forall = Quant(fops.AggregPMeanError(p=2), quantifier="f")
        Exists = Quant(fops.AggregPMean(p=2), quantifier="e")
    SatAgg = fops.SatAgg()

    # igualdade (similaridade) entre índices: exp(-||a-b||^2)
    class _EqMod(torch.nn.Module):
        def forward(self, a, b):
            return torch.exp(-torch.sum((a - b) ** 2, dim=-1))
    eq_fn = ltn.Predicate(_EqMod())

    return Not, And, Implies, Forall, Exists, eq_fn, SatAgg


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


class _CellPred(torch.nn.Module):
    def __init__(self, base: LTNSudoku):
        super().__init__()
        self.base = base

    def forward(self, r, c, k):
        return self.base.x(r, c, k)


class _BlockPred(torch.nn.Module):
    def __init__(self, base: LTNSudoku):
        super().__init__()
        self.base = base

    def forward(self, b, dr, dc, k):
        return self.base.x_block(b, dr, dc, k)


def compute_R1(x_fn, r, c, k, k1, k2) -> torch.Tensor:
    """R1: cada célula tem exatamente um número."""
    Not, And, Implies, Forall, Exists, eq_fn, _ = _get_ops()
    at_least = Exists(k, x_fn(r, c, k))
    neq      = Not(eq_fn(k1, k2))
    both     = And(x_fn(r, c, k1), x_fn(r, c, k2))
    at_most  = Forall(k1, Forall(k2, Implies(neq, Not(both))))
    return Forall(r, Forall(c, And(at_least, at_most)))


def compute_R2(x_fn, r, c, k, c1, c2) -> torch.Tensor:
    """R2: cada número 1x por linha."""
    Not, And, Implies, Forall, Exists, eq_fn, _ = _get_ops()
    at_least = Exists(c, x_fn(r, c, k))
    neq      = Not(eq_fn(c1, c2))
    both     = And(x_fn(r, c1, k), x_fn(r, c2, k))
    at_most  = Forall(c1, Forall(c2, Implies(neq, Not(both))))
    return Forall(r, Forall(k, And(at_least, at_most)))


def compute_R3(x_fn, r, c, k, r1, r2) -> torch.Tensor:
    """R3: cada número 1x por coluna."""
    Not, And, Implies, Forall, Exists, eq_fn, _ = _get_ops()
    at_least = Exists(r, x_fn(r, c, k))
    neq      = Not(eq_fn(r1, r2))
    both     = And(x_fn(r1, c, k), x_fn(r2, c, k))
    at_most  = Forall(r1, Forall(r2, Implies(neq, Not(both))))
    return Forall(c, Forall(k, And(at_least, at_most)))


def compute_R4(x_fn_block, b, k, dr, dc, dr1, dc1, dr2, dc2) -> torch.Tensor:
    """R4: cada número 1x por bloco 2x2."""
    Not, And, Implies, Forall, Exists, eq_fn, _ = _get_ops()
    at_least = Exists([dr, dc], x_fn_block(b, dr, dc, k))
    same_pos = And(eq_fn(dr1, dr2), eq_fn(dc1, dc2))
    neq      = Not(same_pos)
    both     = And(x_fn_block(b, dr1, dc1, k), x_fn_block(b, dr2, dc2, k))
    at_most  = Forall(
        [dr1, dc1],
        Forall([dr2, dc2], Implies(neq, Not(both)))
    )
    return Forall(b, Forall(k, And(at_least, at_most)))


def prefilled_loss(x_tensor, board):
    mask = torch.zeros(N, N, N, device=x_tensor.device)
    for r in range(N):
        for c in range(N):
            k = board[r][c]
            if k > 0:
                mask[r, c, k - 1] = 1.0
    probs = torch.sigmoid(x_tensor)
    return ((1.0 - probs) * mask).pow(2).sum()


def _make_ltn_vars(device):
    idx4 = torch.arange(N, dtype=torch.float32, device=device)
    idx2 = torch.arange(2, dtype=torch.float32, device=device)

    r   = ltn.Variable("r", idx4)
    c   = ltn.Variable("c", idx4)
    k   = ltn.Variable("k", idx4)
    b   = ltn.Variable("b", idx4)
    k1  = ltn.Variable("k1", idx4)
    k2  = ltn.Variable("k2", idx4)
    c1  = ltn.Variable("c1", idx4)
    c2  = ltn.Variable("c2", idx4)
    r1  = ltn.Variable("r1", idx4)
    r2  = ltn.Variable("r2", idx4)
    dr  = ltn.Variable("dr", idx2)
    dc  = ltn.Variable("dc", idx2)
    dr1 = ltn.Variable("dr1", idx2)
    dc1 = ltn.Variable("dc1", idx2)
    dr2 = ltn.Variable("dr2", idx2)
    dc2 = ltn.Variable("dc2", idx2)
    return (r, c, k, b, k1, k2, c1, c2, r1, r2, dr, dc, dr1, dc1, dr2, dc2)


def ltn_loss(model, board, lambda_prefilled=10.0):
    """L = (1 - SatAgg(R1,R2,R3,R4)) + lambda * prefilled_loss.
    Retorna (loss, sat)."""
    _, _, _, _, _, _, sat_agg = _get_ops()
    (r, c, k, b, k1, k2, c1, c2, r1, r2,
     dr, dc, dr1, dc1, dr2, dc2) = _make_ltn_vars(model.x_tensor.device)

    x_fn       = ltn.Predicate(_CellPred(model))
    x_fn_block = ltn.Predicate(_BlockPred(model))

    R1 = compute_R1(x_fn, r, c, k, k1, k2)
    R2 = compute_R2(x_fn, r, c, k, c1, c2)
    R3 = compute_R3(x_fn, r, c, k, r1, r2)
    R4 = compute_R4(x_fn_block, b, k, dr, dc, dr1, dc1, dr2, dc2)

    sat = sat_agg(R1, R2, R3, R4)
    loss = (1.0 - sat) + lambda_prefilled * prefilled_loss(model.x_tensor, board)
    return loss, sat


def extract_board(x_tensor) -> List[List[int]]:
    """k* = argmax_k sigmoid(x[r,c,k]) para cada célula (valores 1..4)."""
    probs = torch.sigmoid(x_tensor.detach())
    ks = probs.argmax(dim=-1) + 1
    return [[int(ks[r, c]) for c in range(N)] for r in range(N)]


def solve(board, max_iter=500, lr=0.1, lambda_prefilled=10.0, seed=0,
          init_std=0.1, log_every=50, verbose=False, device="cpu") -> dict:
    """Resolve o tabuleiro por gradiente (Adam).

    Retorna dict: 'board', 'n_viol' (contra a KB com as pistas), 'sat',
    'loss', 'x' (tensor numpy) e 'trace' = [(iter, loss, sat, n_viol)].
    Compatível com maxsat_repair.repair (aceita dict com 'board') e com
    experiments.run_one (aceita o argumento 'seed').
    """
    torch.manual_seed(seed)
    model = LTNSudoku().to(device)
    with torch.no_grad():                  # quebra a simetria entre os valores
        model.x_tensor.add_(init_std * torch.randn_like(model.x_tensor))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    kb = build_kb(board)

    trace = []
    sol = extract_board(model.x_tensor)
    loss_val, sat_val = float("nan"), float("nan")
    for it in range(max_iter + 1):
        opt.zero_grad()
        loss, sat = ltn_loss(model, board, lambda_prefilled)
        loss_val, sat_val = float(loss), float(sat)
        sol = extract_board(model.x_tensor)
        n_viol = count_violations(sol, kb)
        if it % log_every == 0 or n_viol == 0 or it == max_iter:
            trace.append((it, loss_val, sat_val, n_viol))
            if verbose:
                print(f"[LTN] it={it:4d} loss={loss_val:.4f} sat={sat_val:.4f} viol={n_viol}")
        if n_viol == 0 or it == max_iter:
            break
        loss.backward()
        opt.step()

    return {"board": sol, "n_viol": count_violations(sol, kb),
            "sat": sat_val, "loss": loss_val,
            "x": model.x_tensor.detach().cpu().numpy(), "trace": trace}
