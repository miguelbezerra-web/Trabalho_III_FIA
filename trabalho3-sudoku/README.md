# Trabalho 3 — Sudoku $4 \times 4$ com IA Neuro-Simbólica (LTN, LBM e MaxSAT)

**Equipe:** Maria Eduarda C. Penha e Miguel N. A. Bezerra  
**Instituição:** Instituto de Computação — Universidade Federal do Amazonas (ICOMP/UFAM)  
**Disciplina:** Fundamentos de Inteligência Artificial (FIA)

---

## Visão Geral

Este repositório implementa e compara três paradigmas de **Inteligência Artificial Neuro-Simbólica (NeSy AI)** aplicados à resolução e ao reparo de tabuleiros de **Sudoku $4 \times 4$** a partir de uma única base de conhecimento proposicional (R1–R5, $448$ cláusulas estruturais em CNF):

1. **Logic Tensor Networks (`sudoku/ltn_solver.py`):** raciocínio por diferenciação automática em *Real Logic* (`LTNtorch`), minimizando a insatisfação fuzzy agregada (`SatAgg`) combinada à penalização sobre as pistas iniciais.
2. **Logical Boltzmann Machines (`sudoku/lbm_solver.py`):** modelo baseado em energia que converte cláusulas CNF em potenciais de violação e amostra configurações válidas via *Simulated Annealing* (Metropolis-Hastings).
3. **Reparo Simbólico com MaxSAT (`sudoku/maxsat_repair.py`):** diagnóstico de conflitos e relaxamento iterativo de pistas inconsistentes (`degree`, `greedy`, `random` e `RC2`/PySAT) acoplado aos solucionadores sub-simbólicos (`ltn+maxsat` e `lbm+maxsat`).

---

## Estrutura do Repositório

* `sudoku/kb.py` — Base de conhecimento proposicional R1–R5 ($448$ cláusulas CNF)
* `sudoku/ltn_solver.py` — Solucionador contínuo via Logic Tensor Networks (`LTNtorch`)
* `sudoku/lbm_solver.py` — Solucionador estocástico via Logical Boltzmann Machine
* `sudoku/maxsat_repair.py` — Reparo simbólico iterativo (`degree`, `greedy`, `random`) e MaxSAT
* `sudoku/experiments.py` — Pipeline de avaliação comparativa e geração de métricas
* `data/sample_boards.csv` e `data/benchmark_30.csv` — Tabuleiros de exemplo e benchmark completo ($30$ instâncias + $5$ inconsistentes)
* `docs/ANALISE.md` — Análise técnica completa, traces e discussão NeSy AI
* `results.csv` e `results_full.csv` — Resultados experimentais consolidados
* `tune_ltn.py` e `run_full_benchmark.py` — Scripts de diagnóstico e reprodução
* `relatorio.pdf` — Relatório técnico em formato SBC

---

## Como Executar

1. **Ativar ambiente e instalar dependências:** `python3 -m venv ltn_env && source ltn_env/bin/activate && pip install -r requirements.txt`
2. **Executar pipeline principal:** `python3 -m sudoku.experiments --benchmark data/benchmark_30.csv --out results.csv`
3. **Reproduzir bateria completa ($30$ instâncias $\times$ $3$ sementes + heurísticas):** `python3 run_full_benchmark.py`

---

## Resumo dos Resultados Experimentais

| Dificuldade | `ltn` | `ltn+maxsat` | `lbm` | `lbm+maxsat` |
| :--- | :---: | :---: | :---: | :---: |
| **`Easy` ($10$ pistas)** | $40.0\%$ | $50.0\%$ | **$100.0\%$** | **$100.0\%$** |
| **`Medium` ($7$ pistas)** | $10.0\%$ | $10.0\%$ | $96.7\%$ | **$100.0\%$** |
| **`Hard` ($4$ pistas)** | $0.0\%$ | $0.0\%$ | $93.3\%$ | **$100.0\%$** |
| **`Inconsistent` (com contradição)** | $0.0\%$ | $13.3\%$ | $0.0\%$ | **$100.0\%$** |

* **Heurísticas MaxSAT (`lbm+maxsat` em instâncias inconsistentes):** `degree` e `greedy` alcançaram **$100.0\%$ de resolução** com média de **$1.13$ pistas relaxadas** ($\approx 0.16\text{ s}$), superando `random` ($93.3\%$, $2.20$ pistas relaxadas, $0.31\text{ s}$).
* Consulte [`docs/ANALISE.md`](docs/ANALISE.md) para os *traces* completos e a fundamentação matemática detalhada.
