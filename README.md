# Trabalho 3: Raciocínio em NeSy AI — Sudoku 4×4 com LTN, LBM e MaxSAT

**Disciplina:** Fundamentos de Inteligência Artificial (ICOMP/UFAM — 2026)  
**Professor:** Edjard Mota  
**Entrega:** Até 17 de dezembro de 2026 via GitHub  

---

## 👥 Equipe e Divisão de Tarefas

| Membro | Matrícula | Responsabilidade Principal |
| :--- | :--- | :--- |
| **[Nome do Membro 1]** | `[Matrícula]` | **Parte 1 — LTN:** Regras fuzzy (R2–R4), treino por gradiente, benchmark e análise de erros. |
| **[Nome do Membro 2]** | `[Matrícula]` | **Parte 2 — LBM:** Função de energia $E_{LBM}(x)$, *Simulated Annealing* (Metropolis-Hastings), benchmark e análise teórica. |
| **[Nome do Membro 3]** | `[Matrícula]` | **Parte 3 — MaxSAT:** Laço de reparo, heurísticas (`degree`, `random`, `greedy`) e geração dos 3 *traces* completos. |
| **Todos os Membros** | — | Codificação inicial da Base de Conhecimento (R1–R5), comparação direta LTN × LBM e revisão final. |

---

## 📋 Visão Geral do Projeto

Este repositório implementa e compara três paradigmas de raciocínio Neuro-Simbólico (NeSy AI) aplicados à resolução do **Sudoku 4×4** sobre uma mesma Base de Conhecimento proposicional (64 variáveis booleanas e 448 cláusulas estruturais + pistas iniciais):

1. **LTN (*Logic Tensor Networks*):** Raciocínio contínuo por diferenciação (otimização via gradiente sobre graus de verdade *fuzzy*).
2. **LBM (*Logical Boltzmann Machines*):** Raciocínio generativo por amostragem via *Simulated Annealing* (Metropolis-Hastings) sobre uma distribuição de energia enviesada pelas cláusulas lógicas.
3. **MaxSAT Repair:** Raciocínio simbólico de reparo que identifica cláusulas violadas e relaxa pistas inconsistentes usando as heurísticas `degree`, `random` e `greedy`.

---

## 📂 Estrutura do Repositório

```text
.
├── docs/
│   └── ANALISE.md           # Relatório analítico (>= 1200 palavras), traces e comparação direta (Seção 3.1)
├── data/                    # Instâncias de teste (Fácil, Médio, Difícil - 10 tabuleiros cada)
├── src/
│   ├── kb.py                # Codificação da Base de Conhecimento (Regras R1-R5)
│   ├── ltn_solver.py        # Implementação do solver via Logic Tensor Networks
│   ├── lbm_solver.py        # Implementação da energia LBM e Simulated Annealing
│   ├── maxsat_repair.py     # Laço de reparo MaxSAT e heurísticas (degree, random, greedy)
│   └── benchmark.py         # Script de execução do protocolo experimental
├── sudoku_9x9/              # [Opcional/Bônus] Extensão para Sudoku 9x9
├── relatorio.pdf            # [Opcional/Bônus] Relatório formatado no padrão SBC (<= 6 páginas)
├── requirements.txt         # Dependências do projeto (LTNtorch, numpy, etc.)
└── README.md
```

---

## ⚙️ Instalação e Configuração

1. Clone este repositório:
   ```bash
   git clone [https://github.com/](https://github.com/)[SEU-USUARIO]/[NOME-DO-REPO].git
   cd [NOME-DO-REPO]
   ```

2. Crie um ambiente virtual e instale as dependências:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/macOS
   # venv\Scripts\activate   # Windows

   pip install -r requirements.txt
   ```

---

## 🚀 Como Executar

### 1. Executar um Solver Individual
```bash
# Resolver instância usando LTN
python src/benchmark.py --solver ltn --difficulty facil --seed 42

# Resolver instância usando LBM (Simulated Annealing)
python src/benchmark.py --solver lbm --difficulty facil --seed 42
```

### 2. Executar Solver com Reparo MaxSAT
```bash
# Heurísticas disponíveis: degree, random, greedy
python src/benchmark.py --solver ltn --repair maxsat --heuristic degree --seed 42
python src/benchmark.py --solver lbm --repair maxsat --heuristic greedy --seed 42
```

### 3. Rodar o Protocolo Experimental Completo (30 instâncias × 3 sementes)
```bash
python src/benchmark.py --run-all --seeds 42 123 999
```

---

## 📊 Resultados Experimentais

*(Tabelas a serem preenchidas após a execução dos experimentos na Semana 3)*

### Desempenho Geral por Método e Dificuldade (10 instâncias por nível)

| Método / Heurística | Dificuldade | Taxa de Solução (%) | Tempo Médio (s) | Iterações Médias | Violações Residuais | Nº Médio de Reparos |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **LTN (Puro)** | Fácil | - | - | - | - | N/A |
| **LTN (Puro)** | Médio | - | - | - | - | N/A |
| **LTN (Puro)** | Difícil | - | - | - | - | N/A |
| **LBM (Puro)** | Fácil | - | - | - | - | N/A |
| **LBM (Puro)** | Médio | - | - | - | - | N/A |
| **LBM (Puro)** | Difícil | - | - | - | - | N/A |
| **MaxSAT (`degree`)** | Fácil / Médio / Difícil | - | - | - | - | - |
| **MaxSAT (`random`)** | Fácil / Médio / Difícil | - | - | - | - | - |
| **MaxSAT (`greedy`)** | Fácil / Médio / Difícil | - | - | - | - | - |

