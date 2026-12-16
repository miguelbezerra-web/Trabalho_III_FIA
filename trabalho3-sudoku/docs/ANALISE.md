# Análise Técnica e Experimental — Sudoku $4 \times 4$ Neuro-Simbólico (Trabalho 3)

**Equipe:** Maria Eduarda C. Penha e Miguel N. A. Bezerra  
**Instituição:** Instituto de Computação — Universidade Federal do Amazonas (ICOMP/UFAM)  
**Disciplina:** Fundamentos de Inteligência Artificial (FIA)

---

## 1. Formulação Proposicional e Paradigmas

O Sudoku $4 \times 4$ é modelado sobre $64$ variáveis booleanas $x_{r,c,k} \in \{0,1\}$, onde $r,c,k \in \{0,1,2,3\}$ representam linha, coluna e dígito ($k+1$). A base de conhecimento (`sudoku/kb.py`) codifica $448$ cláusulas estruturais em CNF:
* **R1 (Célula única):** $16$ cláusulas positivas (*at-least-one*) e $96$ cláusulas binárias negativas (*at-most-one*), totalizando $112$ cláusulas.
* **R2, R3 e R4 (Linha, Coluna e Bloco $2 \times 2$):** cada grupo impõe unicidade de dígito com $16$ cláusulas positivas e $96$ negativas ($3 \times 112 = 336$ cláusulas).
* **R5 (Pistas iniciais):** cada célula preenchida $(r,c)$ com valor $v$ gera a cláusula unitária $(x_{r,c,v-1})$.

### 1.1 Logic Tensor Networks (LTN) — Maria Eduarda
No módulo `sudoku/ltn_solver.py`, um tensor $X \in \mathbb{R}^{4 \times 4 \times 4}$ é mapeado para graus de verdade contínuos $\sigma(X_{r,c,k}) \in [0,1]$. Usando `LTNtorch` com produto fuzzy (`AndProd`), implicação de Reichenbach e agregadores `AggregPMeanError`/`AggregPMean` ($p=2$), minimiza-se:

$$\mathcal{L}_{\text{LTN}}(X) = \bigl(1 - \text{SatAgg}(R_1, R_2, R_3, R_4)\bigr) + \lambda_{\text{pref}} \sum_{(r,c,v) \in P} \bigl(1 - \sigma(X_{r,c,v-1})\bigr)^2$$

A atribuição discreta final é extraída por projeção célula a célula ($k^* = \arg\max_k \sigma(X_{r,c,k}) + 1$).

### 1.2 Logical Boltzmann Machines (LBM) — Maria Eduarda
No módulo `sudoku/lbm_solver.py`, cada cláusula $C_i$ define um termo de violação $\phi_i(\mathbf{x}) = \prod_{\ell \in C_i}(1 - \mathrm{val}_{\mathbf{x}}(\ell))$, compondo a energia:

$$E_{\text{LBM}}(\mathbf{x}) = \lambda \sum_{i} \phi_i(\mathbf{x}), \qquad p(\mathbf{x}) = \frac{1}{Z}\exp\bigl(-E_{\text{LBM}}(\mathbf{x})\bigr)$$

Os modelos lógicos válidos atingem o mínimo global $E_{\text{LBM}}(\mathbf{x}) = 0$. A inferência ocorre via *Simulated Annealing* com transições de Metropolis-Hastings, permitindo tanto resolver quanto gerar tabuleiros válidos.

### 1.3 Reparo Simbólico com MaxSAT — Miguel Bezerra
No módulo `sudoku/maxsat_repair.py`, as regras R1–R4 atuam como cláusulas *hard* e as pistas R5 como cláusulas *soft* unitárias (`RC2`/PySAT). Quando o solucionador sub-simbólico retorna $v > 0$ violações, um laço iterativo relaxa pistas conflitantes (`board[r][c] = 0`) por meio de três heurísticas obrigatórias:
* **`degree`:** reseta a célula envolvida no maior número de cláusulas violadas (Morris, 1993; Dechter, 2003).
* **`random`:** escolhe aleatoriamente uma célula envolvida em cláusulas violadas (baseline; Selman et al., 1994).
* **`greedy`:** testa resetar cada célula candidata e escolhe a que mais reduz as violações restantes (Cai & Lei, 2020).

---

## 2. Resultados Experimentais ($30$ Instâncias $\times$ $3$ Sementes + Inconsistentes)

Avaliaram-se $30$ instâncias válidas ($10$ `Easy` com $10$ pistas, $10$ `Medium` com $7$ pistas e $10$ `Hard` com $4$ pistas) e $5$ instâncias `Inconsistent` (com uma pista contraditória injetada) sobre $3$ sementes (`seed` $\in \{0,1,2\}$, $420$ execuções em `data/benchmark_30.csv`).

### 2.1 Comparação Geral entre Métodos (`heuristic="degree"`)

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

### 2.2 Comparação entre Heurísticas MaxSAT (`degree`, `greedy`, `random`)

Sobre as $5$ instâncias inconsistentes $\times 3$ sementes ($15$ execuções por heurística, `max_iter=5`):

| Heurística | Taxa de Resolução (%) | Pistas Relaxadas (média) | Iterações de Reparo (média) | Tempo Médio (s) |
| :--- | :---: | :---: | :---: | :---: |
| **`degree`** | **$100.0\%$** | **$1.13$** | **$1.13$** | $0.1568$ |
| **`greedy`** | **$100.0\%$** | **$1.13$** | **$1.13$** | **$0.1555$** |
| **`random`** | $93.3\%$ | $2.20$ | $2.20$ | $0.3051$ |

As heurísticas informadas (`degree` e `greedy`) recuperaram **$100.0\%$** dos tabuleiros contraditórios relaxando apenas **$1.13$ pistas** (próximo ao ótimo teórico de $1.0$), enquanto `random` exigiu o dobro de reparos ($2.20$) e tempo ($0.3051\text{ s}$).

---

## 3. Análise Comparativa Detalhada

### 3.1 Comparação Direta Par a Par LTN $\times$ LBM (Seção 7.1)

Executando `ltn` e `lbm` com a mesma semente (`seed` $\in \{0,1,2\}$) sobre os $30$ tabuleiros válidos ($90$ pares):

**1. Solução idêntica? (Tabela *tabuleiro $\times$ células diferentes* — `seed = 0`)**  
LTN e LBM chegaram ao mesmo tabuleiro ($0$ células diferentes) em apenas **$3 / 30$ instâncias** (`00`, `02`, `05`, todas `Easy`). Nos demais $27$ tabuleiros, divergiram em média em **$5.97$ de $16$ células**:

| Tabuleiro (`Easy`) | Células Dif. | Tabuleiro (`Medium`) | Células Dif. | Tabuleiro (`Hard`) | Células Dif. |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `00` | `0` | `10` | `5` | `20` | `8` |
| `01` | `4` | `11` | `7` | `21` | `7` |
| `02` | `0` | `12` | `6` | `22` | `9` |
| `03` | `5` | `13` | `6` | `23` | `8` |
| `04` | `4` | `14` | `8` | `24` | `7` |
| `05` | `0` | `15` | `5` | `25` | `8` |
| `06` | `6` | `16` | `7` | `26` | `8` |
| `07` | `5` | `17` | `6` | `27` | `6` |
| `08` | `4` | `18` | `7` | `28` | `6` |
| `09` | `5` | `19` | `6` | `29` | `7` |

**2. Qual convergiu primeiro?**  
O **LBM foi de $14.8\times$ a $35.9\times$ mais rápido** em todas as dificuldades: `Easy` ($0.0259\text{ s}$ vs. $0.9299\text{ s}$), `Medium` ($0.0443\text{ s}$ vs. $0.9078\text{ s}$) e `Hard` ($0.0671\text{ s}$ vs. $0.9901\text{ s}$). O tempo do LBM cresce com a dificuldade devido ao maior espaço de busca, enquanto o LTN consome todo o orçamento fixo de iterações.

**3. Estabilidade entre sementes (`seed` $\in \{0,1,2\}$):**  
O **LBM apresentou alta estabilidade** ($\text{var}_{\text{tempo}} = 0.001903\text{ s}^2$, $\text{var}_{\text{viol}} = 1.2000$, variação de sucesso em apenas $3/30$ tabuleiros), ao passo que o **LTN apresentou elevada instabilidade** ($\text{var}_{\text{tempo}} = 0.073510\text{ s}^2$, $\text{var}_{\text{viol}} = 108.4778$, variação em $11/30$ tabuleiros) devido à sensibilidade aos pontos de sela da otimização contínua.

**4. Qualidade e Matriz de Concordância ($90$ execuções pareadas):**  
Quando ambos resolvem ($15/90$), as soluções são igualmente válidas ($0$ violações). Quando o LTN falha ($75/90$), o LBM resolve $72$ casos ($96.0\%$):

| | **LBM Resolveu** | **LBM Falhou** | **Total LTN** |
| :--- | :---: | :---: | :---: |
| **LTN Resolveu** | **$15$** ($16.7\%$) | **$0$** ($0.0\%$) | $15$ ($16.7\%$) |
| **LTN Falhou** | **$72$** ($80.0\%$) | **$3$** ($3.3\%$) | $75$ ($83.3\%$) |
| **Total LBM** | $87$ ($96.7\%$) | $3$ ($3.3\%$) | **$90$ ($100.0\%$)** |

**5. Padrão de erro por regra (`R1`, `R2`, `R3`, `R4`):**  
* **R1:** $0$ violações em ambos os métodos (projeção discreta *one-hot* por célula).
* **R2, R3 e R4:** no LTN ($242$, $219$ e $252$ violações) e no LBM ($3$, $3$ e $3$ violações), os erros distribuem-se simetricamente entre linhas, colunas e blocos. Uma varredura em grade (`tune_ltn.py`, $24$ combinações) mostrou que o LTN estagna em $\text{SatAgg} \in [0.521, 0.525]$ por usar sigmoids independentes sem *softmax* competitivo; no LBM, as poucas falhas ocorrem em mínimos locais simétricos entre linha, coluna e bloco.

---

## 4. Rastros Completos de Execução (Seção 6.4)

### Caso 1 — `LTN + MaxSAT (degree)` em Instância `Easy` (`seed = 0`)
* **Tabuleiro inicial:** `[[0, 2, 3, 0], [0, 4, 1, 2], [2, 1, 4, 0], [4, 0, 2, 0]]`
* **Trace do LTN (Iteração 0):** `it=0: loss=10.9890, sat=0.4144, viol=36` $\rightarrow$ `it=40: loss=0.7120, sat=0.4691, viol=24` $\rightarrow$ `it=80: loss=0.5784, sat=0.5112, viol=27`.
* **Trace do MaxSAT (`degree`):**
  * `Iter 0: 27 violações -> resetando [(2, 4)]`
  * `Iter 1: 20 violações -> resetando [(1, 3)]`
  * `Iter 2: 18 violações -> resetando [(3, 2)]`
  * `Iter 3: resolvido (0 violações).`
* **Solução final:** `[[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]`

### Caso 2 — `LBM + MaxSAT (degree)` em Instância `Hard`
* **Tabuleiro inicial:** `[[0, 0, 3, 0], [0, 0, 1, 2], [0, 0, 0, 3], [0, 0, 0, 0]]`
* **Trace de Energia LBM:** `step=0: E=360.0 (n_viol=36)` $\rightarrow$ `step=300: E=80.0 (n_viol=8)` $\rightarrow$ `step=900: E=40.0 (n_viol=4)`.
* **Trace do MaxSAT (`degree`):** `Iter 0: 6 violações -> resetando [(1, 3)]` $\rightarrow$ `Iter 1: resolvido (0 violações).`
* **Solução final:** `[[4, 2, 3, 1], [3, 1, 4, 2], [2, 4, 1, 3], [1, 3, 2, 4]]`

### Caso 3 — `LBM + MaxSAT (greedy)` em Instância `Inconsistent`
* **Tabuleiro inicial (com contradição):** `[[0, 0, 0, 0], [4, 3, 0, 0], [1, 3, 3, 4], [0, 0, 1, 2]]`
* **Trace de Energia LBM:** `step=0: E=350.0 (n_viol=35)` $\rightarrow$ `step=500: E=60.0 (n_viol=6, mínimo irreduzível)`.
* **Trace do MaxSAT (`greedy`):** `Iter 0: 6 violações -> resetando [(3, 2)]` $\rightarrow$ `Iter 1: resolvido (0 violações).`
* **Solução final:** `[[2, 1, 4, 3], [4, 3, 2, 1], [1, 2, 3, 4], [3, 4, 1, 2]]`

---

## 5. Reflexão sobre IA Neuro-Simbólica (NeSy AI)

Uma mesma base proposicional R1–R5 alimentou três semânticas operacionais distintas. Enquanto a relaxação contínua do LTN sofre com pontos de sela planos da lógica fuzzy ($\text{SatAgg} \approx 0.52$), a amostragem discreta do LBM resolve $96.7\%$ das instâncias válidas em milissegundos, mas falha diante de contradições. Ao acoplar o diagnóstico simbólico de conflitos (`lbm+maxsat`), o sistema atinge **$100.0\%$ de resolução em todas as categorias**, demonstrando como a verificação simbólica confere garantias formais a modelos estocásticos.
