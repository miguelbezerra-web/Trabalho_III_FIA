# Análise Técnica e Experimental — Sudoku $4 \times 4$ Neuro-Simbólico (Trabalho 3)

**Equipe:** Maria Eduarda C. Penha e Miguel N. A. Bezerra  
**Instituição:** Instituto de Computação — Universidade Federal do Amazonas (ICOMP/UFAM)  
**Disciplina:** Fundamentos de Inteligência Artificial (FIA)

---

## 1. Arquitetura e Fundamentos Formais dos Paradigmas

O problema do Sudoku $4 \times 4$ é modelado sobre $64$ variáveis proposicionais $x_{r,c,k} \in \{0,1\}$, onde $r,c,k \in \{0,1,2,3\}$ indicam respectivamente linha, coluna e dígito ($k+1 \in \{1,2,3,4\}$). A base de conhecimento simbólica (`sudoku/kb.py`) codifica as quatro regras estruturais do domínio em Forma Normal Conjuntiva (CNF):

* **R1 (Exatamente um dígito por célula):** $16$ cláusulas positivas de tamanho $4$ (*at-least-one*) e $16 \times \binom{4}{2} = 96$ cláusulas binárias negativas (*at-most-one*), totalizando $112$ cláusulas.
* **R2 (Unicidade por linha):** $16$ cláusulas positivas e $96$ binárias negativas ($112$ cláusulas).
* **R3 (Unicidade por coluna):** $16$ cláusulas positivas e $96$ binárias negativas ($112$ cláusulas).
* **R4 (Unicidade por bloco $2 \times 2$):** $16$ cláusulas positivas e $96$ binárias negativas ($112$ cláusulas).
* **R5 (Pistas iniciais):** para cada célula preenchida $(r,c)$ com valor $v$, adiciona-se a cláusula unitária $(x_{r,c,v-1})$.

Assim, um tabuleiro vazio possui exatamente $448$ cláusulas estruturais (R1–R4), às quais se somam $|P|$ cláusulas unitárias correspondentes às pistas iniciais (R5).

---

### 1.1 Logic Tensor Networks (LTN) — por Maria Eduarda

No paradigma das *Logic Tensor Networks* (`sudoku/ltn_solver.py`), o tabuleiro é parametrizado continuamente por um tensor treinável $X \in \mathbb{R}^{4 \times 4 \times 4}$, mapeado para graus de verdade fuzzy em $[0,1]$ via $\sigma(X_{r,c,k})$. As regras R1–R4 são traduzidas diretamente em fórmulas de Lógica de Primeira Ordem Fuzzy (*Real Logic*) utilizando operadores diferenciáveis do `LTNtorch`:

* **Conjunção ($\land$):** produto fuzzy `AndProd` ($T_P(a,b) = a \cdot b$).
* **Negação ($\neg$):** negação padrão `NotStandard` ($N(a) = 1 - a$).
* **Implicação ($\rightarrow$):** implicação de Reichenbach `ImpliesReichenbach` ($I_R(a,b) = 1 - a + a \cdot b$).
* **Quantificadores ($\forall, \exists$):** agregadores generalizados `AggregPMeanError(p=2)` para $\forall$ e `AggregPMean(p=2)` para $\exists$.
* **Agregação global (`SatAgg`):** média generalizada dos erros sobre as quatro regras $\text{SatAgg}(R_1, R_2, R_3, R_4)$.

A função de perda minimizada pelo otimizador Adam combina a insatisfação lógica global com a penalização quadrática sobre as pistas fixas:

$$\mathcal{L}_{\text{LTN}}(X) = \bigl(1 - \text{SatAgg}(R_1, R_2, R_3, R_4)\bigr) + \lambda_{\text{pref}} \sum_{(r,c,v) \in P} \bigl(1 - \sigma(X_{r,c,v-1})\bigr)^2$$

Ao final da otimização, a atribuição discreta é extraída por projeção gulosa célula a célula ($k^* = \arg\max_k \sigma(X_{r,c,k}) + 1$).

---

### 1.2 Logical Boltzmann Machines (LBM) — por Maria Eduarda

Na *Logical Boltzmann Machine* (`sudoku/lbm_solver.py`), cada cláusula $C_i = (\ell_{i,1} \lor \dots \lor \ell_{i,m})$ da base CNF é convertida em um termo de penalidade de energia:

$$E_{\text{LBM}}(\mathbf{x}) = \lambda \sum_{i} \phi_i(\mathbf{x}), \qquad \phi_i(\mathbf{x}) = \prod_{\ell \in C_i} \bigl(1 - \mathrm{val}_{\mathbf{x}}(\ell)\bigr)$$

Para qualquer vetor booleano $\mathbf{x} \in \{0,1\}^{64}$, o termo de violação $\phi_i(\mathbf{x})$ avalia para $0$ sempre que a cláusula $C_i$ é satisfeita por ao menos um literal e assume valor $1$ quando todos os literais de $C_i$ são falsos. Dessa forma, os estados que satisfazem simultaneamente todas as $448$ cláusulas estruturais (R1–R4) e as cláusulas unitárias das pistas fixas (R5) atingem o mínimo global de energia $E_{\text{LBM}}(\mathbf{x}) = 0$.

Como a distribuição de Gibbs induzida satisfaz

$$p(\mathbf{x}) = \frac{1}{Z}\exp\bigl(-E_{\text{LBM}}(\mathbf{x})\bigr),$$

toda a massa de probabilidade concentra-se nos modelos lógicos válidos do Sudoku $4 \times 4$. Ao executar *Simulated Annealing* com transições de Metropolis-Hastings sobre essa distribuição, o LBM não apenas verifica restrições: ele **amostra** novas configurações válidas diretamente do espaço de estados, caracterizando-se como um modelo generativo guiado pela lógica.

---

### 1.3 Reparo Simbólico com MaxSAT — por Miguel Bezerra

Solucionadores sub-simbólicos (LTN e LBM) podem retornar estados discretos $\mathbf{x}_{\text{cand}}$ com violações residuais quando presos em mínimos locais ou quando o tabuleiro de entrada contém pistas mutuamente contraditórias. O módulo `sudoku/maxsat_repair.py` implementa um laço neuro-simbólico de diagnóstico e reparo iterativo estruturado em duas camadas:

1. **Formulação Hard/Soft (`RC2` / PySAT):** constrói-se uma fórmula WCNF (*Weighted CNF*) na qual as $448$ cláusulas estruturais do Sudoku (R1–R4) são inseridas como **cláusulas *hard*** (invioláveis) e as pistas preenchidas do tabuleiro (R5) são inseridas como **cláusulas *soft* unitárias** com peso $1$. Quando um resolvedor MaxSAT exato (`RC2`) é invocado sobre a instância, o núcleo insatisfatível (*UNSAT core*) identifica o subconjunto mínimo de pistas conflitantes.
2. **Laço de Relaxamento Iterativo Guiado por Conflitos:** a cada iteração $t$, o solucionador sub-simbólico (`ltn` ou `lbm`) gera uma proposta de tabuleiro $B^{(t)}$. Caso `count_violations` detecte $v > 0$ cláusulas violadas na base de conhecimento atual, uma pista ativa $(r,c)$ é selecionada para relaxamento (`board[r][c] = 0`) de acordo com uma de três heurísticas de diagnóstico:
   * **`degree` (grau de conflito):** contabiliza em quantas cláusulas violadas de $B^{(t)}$ cada pista fixa participa e remove a pista de maior grau.
   * **`greedy` (gulosa por redução direta de violações):** simula a remoção candidata a candidata entre as pistas envolvidas em conflitos e escolhe aquela cuja relaxação produz a maior queda imediata no número de violações ou permite correção direta.
   * **`random` (aleatória controlada):** seleciona uniformemente uma pista dentre as células fixas envolvidas em violações usando gerador pseudoaleatório com semente fixa (`seed`).

O ciclo repete-se até que `count_violations == 0` (solução válida encontrada) ou que o orçamento máximo de reparos `max_iter` seja atingido.

---

## 2. Resultados Experimentais ($30$ Instâncias $\times$ $3$ Sementes + Inconsistentes)

Para avaliar rigorosamente a capacidade de raciocínio lógico, a robustez a mínimos locais e a recuperação de contradições, construiu-se um benchmark controlado (`data/benchmark_30.csv`) composto por:
* **$30$ instâncias válidas:** $10$ fáceis (`Easy`, $10$ pistas), $10$ médias (`Medium`, $7$ pistas) e $10$ difíceis (`Hard`, $4$ pistas).
* **$5$ instâncias inconsistentes (`Inconsistent`):** geradas pela injeção intencional de uma pista contraditória em tabuleiros válidos de $7$ pistas.

Cada instância foi executada com $3$ sementes aleatórias (`seed` $\in \{0, 1, 2\}$), totalizando $105$ execuções por método ($420$ execuções experimentais consolidadas em `results_full.csv`).

### 2.1 Comparação entre Métodos (`heuristic="degree"`)

| Dificuldade | Método | Taxa de Resolução (%) | Violações Médias | Tempo Médio (s) | Pistas Relaxadas (média) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Easy` | `ltn` | $40.0\%$ | $18.13$ | $1.2841$ | $0.00$ |
| `Easy` | `ltn+maxsat` | $50.0\%$ | $10.87$ | $3.9713$ | $2.17$ |
| `Easy` | `lbm` | **$100.0\%$** | **$0.00$** | **$0.0149$** | $0.00$ |
| `Easy` | `lbm+maxsat` | **$100.0\%$** | **$0.00$** | **$0.0160$** | $0.00$ |
| `Medium` | `ltn` | $10.0\%$ | $24.23$ | $1.7170$ | $0.00$ |
| `Medium` | `ltn+maxsat` | $10.0\%$ | $19.50$ | $6.9344$ | $3.60$ |
| `Medium` | `lbm` | $96.7\%$ | $0.20$ | $0.0277$ | $0.00$ |
| `Medium` | `lbm+maxsat` | **$100.0\%$** | **$0.00$** | **$0.0315$** | $0.03$ |
| `Hard` | `ltn` | $0.0\%$ | $27.20$ | $1.9037$ | $0.00$ |
| `Hard` | `ltn+maxsat` | $0.0\%$ | $18.23$ | $7.4190$ | $3.97$ |
| `Hard` | `lbm` | $93.3\%$ | $0.40$ | $0.0431$ | $0.00$ |
| `Hard` | `lbm+maxsat` | **$100.0\%$** | **$0.00$** | **$0.0468$** | $0.07$ |
| `Inconsistent` | `ltn` | $0.0\%$ | $31.93$ | $1.9288$ | $0.00$ |
| `Inconsistent` | `ltn+maxsat` | $13.3\%$ | $18.93$ | $7.3309$ | $3.73$ |
| `Inconsistent` | `lbm` | $0.0\%$ | $6.27$ | $0.1328$ | $0.00$ |
| `Inconsistent` | `lbm+maxsat` | **$100.0\%$** | **$0.00$** | **$0.1716$** | **$1.13$** |

### 2.2 Análise de Sintonia Fina e Platôs Fuzzy no LTN (`tune_ltn.py`)

Para investigar a estagnação do LTN isolado em instâncias `Medium` e `Hard`, realizou-se uma varredura em grade (`tune_ltn.py`) sobre $24$ combinações de hiperparâmetros ($\text{lr} \in \{0.1, 0.5, 1.0\}$, $\lambda_{\text{pref}} \in \{1.0, 10.0\}$, $\text{init\_std} \in \{0.1, 1.0\}$) em dois tabuleiros de referência ($A$ e $B$):

* **Estabilidade do platô de satisfação:** em todas as $24$ configurações testadas, a satisfação agregada convergiu para o intervalo estreito $\text{SatAgg} \in [0.521, 0.525]$, com violações discretas residuais entre $19$ e $35$ cláusulas após o `argmax`.
* **Causa estrutural:** como `LTNSudoku` aplica `torch.sigmoid` independente por dígito $k \in \{0,1,2,3\}$ (sem normalização *softmax* competitiva ao longo do eixo dos dígitos) combinada à conjunção produto (`AndProd`) dentro do agregador `AggregPMeanError(p=2)`, o gradiente encontra um ponto de sela onde as probabilidades contínuas permanecem difusas ($\approx 0.5$), satisfazendo parcialmente as implicações *at-most-one* sem forçar uma escolha discreta nítida.
* **Efeito do acoplamento `ltn+maxsat`:** mesmo diante desse gargalo contínuo, o reparo simbólico reduziu sistematicamente as violações médias em todos os regimes (`Easy`: $18.13 \rightarrow 10.87$; `Medium`: $24.23 \rightarrow 19.50$; `Hard`: $27.20 \rightarrow 18.23$; `Inconsistent`: $31.93 \rightarrow 18.93$) e elevou a taxa de resolução no `Easy` ($40.0\% \rightarrow 50.0\%$) e no `Inconsistent` ($0.0\% \rightarrow 13.3\%$).

---

## 3. Comparação entre Heurísticas de Reparo MaxSAT (`degree`, `greedy`, `random`)

Para isolar o impacto da estratégia de seleção de pistas conflitantes, avaliaram-se as três heurísticas implementadas em `sudoku/maxsat_repair.py` acopladas ao LBM (`lbm+maxsat`) sobre as $5$ instâncias inconsistentes $\times 3$ sementes ($15$ execuções por heurística, limite `max_iter=5`):

| Heurística | Taxa de Resolução (%) | Pistas Relaxadas (média) | Iterações de Reparo (média) | Tempo Médio (s) |
| :--- | :---: | :---: | :---: | :---: |
| **`degree`** | **$100.0\%$** | **$1.13$** | **$1.13$** | $0.1568$ |
| **`greedy`** | **$100.0\%$** | **$1.13$** | **$1.13$** | **$0.1555$** |
| **`random`** | $93.3\%$ | $2.20$ | $2.20$ | $0.3051$ |

**Conclusões da comparação de heurísticas:**
1. **Superioridade das heurísticas informadas (`degree` e `greedy`):** ambas alcançaram **$100.0\%$ de recuperação** das instâncias contraditórias com média de apenas **$1.13$ pistas relaxadas** (praticamente o ótimo teórico de $1.0$ pista corrompida injetada) e tempo médio de $\approx 0.156\text{ s}$.
2. **Ineficiência da seleção aleatória (`random`):** ao remover pistas sem considerar a estrutura de conflitos da base CNF, `random` precisou relaxar quase o dobro de pistas ($2.20$), dobrou o tempo médio de execução ($0.3051\text{ s}$) e falhou em $6.7\%$ dos casos dentro do orçamento de $5$ iterações.
3. **Relação custo-benefício:** `degree` e `greedy` entregam exatamente a mesma qualidade de reparo no Sudoku $4 \times 4$, sendo `degree` computacionalmente mais simples ($O(|C_{\text{viol}}|)$ sem necessidade de reavaliar candidatos via simulação).

---

## 4. Traces de Execução Detalhados

### 4.1 Trace de Energia e Amostragem do LBM (`sudoku/lbm_solver.py`) — por Maria Eduarda

**Caso A — Resolução de tabuleiro válido (`seed = 0`, $\lambda = 10.0$, $453$ cláusulas na KB):**
* **Tabuleiro inicial:** `[[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]`
* **Evolução da energia ($E_{\text{LBM}}$) e violações (`n_viol`):**
  * `step = 0` | `E = 360.0` | `n_viol = 36`
  * `step = 300` | `E = 80.0` | `n_viol = 8`
  * `step = 600` | `E = 60.0` | `n_viol = 6`
  * `step = 900` | `E = 40.0` | `n_viol = 4`
  * `step = 1211` | `E = 0.0` | `n_viol = 0`
* **Solução final válida ($0$ violações, $0$ pistas relaxadas):**
  `[[1, 4, 2, 3], [3, 2, 4, 1], [2, 3, 1, 4], [4, 1, 3, 2]]`

**Caso B — Geração a partir do tabuleiro vazio (`seed = 0`, $\lambda = 10.0$, $448$ cláusulas na KB):**
* **Evolução no 1º reinício (`restart = 1`, tempo total `0.0165 s`):**
  * `step = 0` | `E = 340.0` | `n_viol = 34`
  * `step = 100` | `E = 80.0` | `n_viol = 8`
  * `step = 200` | `E = 100.0` | `n_viol = 10` *(aceitação térmica de subida para escapar de mínimo local)*
  * `step = 300` | `E = 40.0` | `n_viol = 4`
  * `step = 360` | `E = 0.0` | `n_viol = 0`
* **Solução gerada ($0$ violações):**
  `[[4, 3, 2, 1], [2, 1, 4, 3], [1, 4, 3, 2], [3, 2, 1, 4]]`

---

### 4.2 Traces de LTN e Reparo MaxSAT — por Miguel Bezerra

**Trace 1 — Otimização Contínua do LTN (`sudoku/ltn_solver.py`, `lr=0.1`, `seed=0`):**
* **Tabuleiro inicial:** `[[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]`
* **Evolução de perda ($\mathcal{L}_{\text{LTN}}$), satisfação fuzzy (`SatAgg`) e violações discretas (`n_viol`):**
  * `it =   0` | `loss = 10.9890` | `sat = 0.4144` | `viol = 36`
  * `it =  50` | `loss =  0.6864` | `sat = 0.4733` | `viol = 18`
  * `it = 100` | `loss =  0.5556` | `sat = 0.5154` | `viol = 39`
  * `it = 200` | `loss =  0.5083` | `sat = 0.5217` | `viol = 27`
  * `it = 350` | `loss =  0.4912` | `sat = 0.5225` | `viol = 23`
  * `it = 500` | `loss =  0.4853` | `sat = 0.5227` | `viol = 21`

**Trace 2 — Reparo Iterativo `lbm+maxsat` (`heuristic="degree"`, Instância Inconsistente 0):**
* **Tabuleiro inicial (com conflito na posição `(1, 2)` onde o dígito `1` colide com a pista `1` em `(0, 0)` no mesmo bloco $2 \times 2$):**
  `[[1, 3, 0, 0], [0, 4, 1, 0], [0, 1, 0, 3], [0, 0, 2, 1]]`
* **Execução passo a passo:**
  * `[MaxSAT-degree] Iter 0: 6 violações -> resetando [(1, 2)]` *(identifica a pista conflitante de maior grau e zera `board[1][2]`)*
  * `[MaxSAT-degree] Iter 1: resolvido (0 violações).` *(o LBM reamostra o tabuleiro relaxado e converge imediatamente para um modelo válido)*
* **Tabuleiro final reparado ($0$ violações):**
  `[[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]`

---

## 5. Reflexão sobre IA Neuro-Simbólica (NeSy AI) — por Miguel Bezerra e Maria Eduarda

Os experimentos realizados demonstram na prática o princípio central da Inteligência Artificial Neuro-Simbólica: **nenhum paradigma isolado domina todas as dimensões de um problema de raciocínio sob restrições, mas sua composição híbrida supera cada componente individualmente**.

1. **Uma mesma Base de Conhecimento, três semânticas operacionais:** a formalização proposicional R1–R5 serviu simultaneamente como grafo de fórmulas diferenciáveis no LTN, função de energia no espaço de estados discretos do LBM e conjunto de restrições *hard/soft* no reparo MaxSAT.
2. **Contraste entre otimização contínua (LTN) e amostragem discreta estocástica (LBM):** em domínios combinatórios altamente acoplados como o Sudoku, a relaxação contínua por sigmoids independentes sofre com pontos de sela planos ($\text{SatAgg} \approx 0.52$), exigindo normalização estrutural (*softmax* por célula) ou pós-processamento simbólico. Em contrapartida, o LBM opera diretamente sobre atribuições booleanas via *Simulated Annealing*, resolvendo entre $93.3\%$ e $100\%$ das instâncias válidas em dezenas de milissegundos.
3. **O papel indispensável do diagnóstico simbólico (MaxSAT):** mesmo o melhor solucionador estocástico falha totalmente ($0.0\%$) quando a entrada possui contradições lógicas (`Inconsistent`) ou fica preso em mínimos locais estreitos (`Hard`, $93.3\%$). Ao acoplar o diagnóstico por grau de conflito (`MaxSAT-degree`) ao LBM, o sistema híbrido **`lbm+maxsat`** alcançou **$100.0\%$ de resolução em todas as classes de dificuldade**, ilustrando como a verificação e o reparo simbólico conferem garantias formais de consistência a modelos estatísticos e neurais.
