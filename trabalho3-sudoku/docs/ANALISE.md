# Análise Crítica — Sudoku 4×4 com IA Neuro-Simbólica (LTN, LBM e MaxSAT)

**Equipe:** Miguel Bezerra e Maria Eduarda  
**Disciplina:** Inteligência Artificial (ICOMP/UFAM) — Prof. Edjard Mota  

---

## 1. Fundamentos e Formulação

### 1.1 Logic Tensor Networks (LTN) — por Miguel Bezerra
*(Preencher: como a base de conhecimento proposicional R1–R5 é relaxada para lógica fuzzy diferenciável com valores em $[0,1]$, papel de `SatAgg` e da perda $\mathcal{L} = 1 - \mathrm{SatAgg}(R_1,\dots,R_4) + \lambda\,\mathcal{L}_{\text{prefilled}}$, e extração discreta via $\arg\max_k$.)*

---

### 1.2 Logical Boltzmann Machine (LBM) como Modelo Generativo — por Maria Eduarda

Uma Máquina de Boltzmann Restrita (RBM) define uma distribuição de probabilidade sobre configurações binárias a partir de uma função de energia $E(\mathbf{x})$, atribuindo maior densidade de probabilidade a estados de menor energia. A *Logical Boltzmann Machine* (LBM) estende essa formulação ao incorporar diretamente as cláusulas da base de conhecimento proposicional na energia do sistema:

$$E_{\text{LBM}}(\mathbf{x}) = \lambda \sum_{i} \phi_i(\mathbf{x}), \qquad \phi_i(\mathbf{x}) = \prod_{\ell \in C_i} \bigl(1 - \mathrm{val}_{\mathbf{x}}(\ell)\bigr)$$

Para qualquer vetor booleano $\mathbf{x} \in \{0,1\}^{64}$, o termo de violação $\phi_i(\mathbf{x})$ avalia para $0$ sempre que a cláusula $C_i$ é satisfeita por ao menos um literal e assume valor $1$ quando todos os literais de $C_i$ são falsos. Dessa forma, os estados que satisfazem simultaneamente todas as 448 cláusulas estruturais (R1–R4) e as cláusulas unitárias das pistas fixas (R5) atingem o mínimo global de energia $E_{\text{LBM}}(\mathbf{x}) = 0$.

Como a distribuição de Gibbs induzida satisfaz

$$p(\mathbf{x}) = \frac{1}{Z}\exp\bigl(-E_{\text{LBM}}(\mathbf{x})\bigr),$$

toda a massa de probabilidade concentra-se nos modelos lógicos válidos do Sudoku $4 \times 4$. Ao executar *Simulated Annealing* com transições de Metropolis-Hastings sobre essa distribuição, o LBM não apenas verifica restrições: ele **amostra** novas configurações válidas diretamente do espaço de estados, caracterizando-se como um modelo generativo guiado pela lógica.

---

### 1.3 Reparo Simbólico com MaxSAT — por Miguel Bezerra
*(Preencher: formulação MaxSAT com cláusulas hard R1–R4 e cláusulas soft unitárias das pistas R5, uso de `RC2` do PySAT, e funcionamento das heurísticas `degree`, `random` e `greedy` para relaxamento iterativo.)*

---

## 2. Resultados Experimentais (30 Instâncias × 3 Sementes)

*(Preencher após executar `python -m sudoku.experiments` sobre as 30 instâncias: 10 fáceis, 10 médias e 10 difíceis, além das instâncias inconsistentes, com sementes `0, 1, 2`.)*

### 2.1 Comparação entre Métodos

| Dificuldade | Método | Taxa de Solução (%) | Violações Médias | Tempo Médio (s) | Pistas Relaxadas (média) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Easy | `ltn` | — | — | — | 0.0 |
| Easy | `lbm` | — | — | — | 0.0 |
| Easy | `ltn+maxsat` | — | — | — | — |
| Easy | `lbm+maxsat` | — | — | — | — |
| Medium | `ltn` | — | — | — | 0.0 |
| Medium | `lbm` | — | — | — | 0.0 |
| Medium | `ltn+maxsat` | — | — | — | — |
| Medium | `lbm+maxsat` | — | — | — | — |
| Hard | `ltn` | — | — | — | 0.0 |
| Hard | `lbm` | — | — | — | 0.0 |
| Hard | `ltn+maxsat` | — | — | — | — |
| Hard | `lbm+maxsat` | — | — | — | — |
| Inconsistent | `ltn+maxsat` | — | — | — | — |
| Inconsistent | `lbm+maxsat` | — | — | — | — |

### 2.2 Comparação das Heurísticas de Reparo MaxSAT

| Solver Base | Heurística | Taxa de Solução (%) | Pistas Relaxadas (média) | Iterações de Reparo | Tempo Médio (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `ltn` | `degree` | — | — | — | — |
| `ltn` | `random` | — | — | — | — |
| `ltn` | `greedy` | — | — | — | — |
| `lbm` | `degree` | — | — | — | — |
| `lbm` | `random` | — | — | — | — |
| `lbm` | `greedy` | — | — | — | — |

---

## 3. Análise Crítica

### 3.1 Estabilidade, Padrão de Erro e Estratégia de Amostragem do LBM — por Maria Eduarda

**Por que muitos reinícios curtos com proposta mista superam poucas execuções longas:**
Em uma formulação puramente baseada em inversão de 1 bit por passo (*single-bit flip*), trocar o dígito de uma célula exige duas transições sequenciais: desativar o bit ativo atual e ativar o novo bit. O estado intermediário viola a cláusula de existência da célula (R1a), criando uma barreira de energia $\Delta E = +\lambda$ que aprisiona cadeias longas em mínimos locais quando a temperatura $\tau$ diminui.

Para superar essa barreira mantendo a validade teórica do critério de Metropolis-Hastings, `LogicalBoltzmannMachine.sample` adota uma **proposta mista simétrica** com temperatura moderada ($\tau_{\text{init}} = 6.0 \to \tau_{\text{final}} = 2.0$):
* Com probabilidade $p_{\text{cell}} = 0.9$, sorteia-se uma célula livre (sem pista fixa em R5) e um novo dígito $k \in \{1..4\}$, atualizando os bits da célula diretamente em *one-hot* sem atravessar estados intermediários inválidos em R1;
* Com probabilidade $1 - p_{\text{cell}} = 0.1$, aplica-se o *flip* unitário de 1 bit sobre $\{0,1\}^{64}$, preservando a ergodicidade da cadeia de Markov sobre todo o espaço binário.

Combinada a **30 reinicializações curtas** (`n_restarts = 30`, `n_steps = 3000`) com interrupção antecipada assim que $E_{\text{LBM}}(\mathbf{x}) = 0$, essa estratégia evita desperdiçar orçamento computacional em trajetórias estagnadas e converge em frações de segundo ($0.006\text{ s}$ a $0.27\text{ s}$ nas instâncias consistentes testadas).

**Estabilidade entre sementes e padrão de erro:**
Nos tabuleiros consistentes, o LBM alcança alta estabilidade entre sementes (`seed = 0, 1, 2`), variando apenas no número de reinicializações necessárias até atingir $E = 0$ (por exemplo, $2$, $3$ e $5$ reinícios no tabuleiro difícil de 4 pistas). Quando a instância possui pistas conflitantes (insatisfatível) ou permanece com violações residuais após os 30 reinícios, o estado binário final estabiliza tipicamente com $1$ cláusula violada. Na decodificação `state_to_board`, as pistas originais são preservadas e células sem nenhum bit ativo recebem $0$, sinalizando explicitamente ao módulo MaxSAT (`lbm+maxsat`) quais restrições ou pistas precisam ser relaxadas.

*(Preencher por Miguel Bezerra: comparação par a par LTN × LBM nos 30 tabuleiros e análise das heurísticas `degree`, `random` e `greedy`.)*

---

### 3.2 Natureza Generativa do LBM (Geração a partir do Vazio) e Limitações — por Maria Eduarda

Para comprovar a capacidade generativa do LBM, o solver foi executado sobre um tabuleiro totalmente vazio ($T_{r,c} = 0$ para todo $r, c$, contendo apenas as 448 cláusulas estruturais R1–R4 na base de conhecimento) com $\lambda = 10.0$. Em três sementes distintas, o LBM convergiu para o mínimo global $E_{\text{LBM}}(\mathbf{x}) = 0.0$ ($0$ violações) logo na **1ª reinicialização**, gerando **três soluções válidas distintas** de Sudoku $4\times 4$:

* **`seed = 0` (convergiu no passo 360, tempo `0.0165 s`):** `[[4, 3, 2, 1], [2, 1, 4, 3], [1, 4, 3, 2], [3, 2, 1, 4]]`
* **`seed = 1` (convergiu no passo 195, tempo `0.0081 s`):** `[[4, 3, 1, 2], [2, 1, 3, 4], [3, 2, 4, 1], [1, 4, 2, 3]]`
* **`seed = 2` (convergiu no passo 127, tempo `0.0065 s`):** `[[1, 3, 4, 2], [4, 2, 1, 3], [3, 4, 2, 1], [2, 1, 3, 4]]`

Esse resultado ilustra empiricamente a propriedade central de um modelo baseado em energia: como $p(\mathbf{x}) \propto \exp\bigl(-E_{\text{LBM}}(\mathbf{x})\bigr)$ atribui probabilidade máxima e uniforme aos $288$ tabuleiros válidos de Sudoku $4 \times 4$, a amostragem estocástica a partir de estados ruidosos distintos explora múltiplos modos da distribuição sem exigir nenhum conjunto de treinamento.

Como limitações principais do LBM destacam-se: (i) a natureza estocástica da busca, que exige múltiplas reinicializações em tabuleiros muito restritos para escapar de mínimos locais; (ii) a ausência de garantias determinísticas de satisfatibilidade ou prova de inconsistência, tornando indispensável a integração com o reparo simbólico MaxSAT quando pistas conflitantes impedem $E = 0$; e (iii) o crescimento combinatório do espaço de estados e do número de cláusulas ao escalar para dimensões maiores (como Sudoku $9 \times 9$, com $729$ variáveis binárias).

---

## 4. Traces de Execução

### 4.1 Trace do LBM (Tabuleiro Parcial e Tabuleiro Vazio) — por Maria Eduarda

**Caso A — Tabuleiro parcial difícil (`seed = 0`, $\lambda = 10.0$, proposta mista $p_{\text{cell}} = 0.9$, $\tau: 6.0 \to 2.0$):**

* **Tabuleiro inicial $T$ (4 pistas, 452 cláusulas na KB):**

      [1, 0, 0, 0]
      [0, 0, 4, 0]
      [0, 3, 0, 0]
      [0, 0, 0, 2]

* **Evolução da energia e violações no reinício convergente (`restart = 2`, tempo total `0.0972 s`):**
  * `step = 0` | `E = 390.0` | `n_viol = 39`
  * `step = 100` | `E = 300.0` | `n_viol = 30`
  * `step = 200` | `E = 230.0` | `n_viol = 23`
  * `step = 300` | `E = 180.0` | `n_viol = 18`
  * `step = 500` | `E = 160.0` | `n_viol = 16`
  * `step = 800` | `E = 120.0` | `n_viol = 12`
  * `step = 900` | `E = 40.0` | `n_viol = 4`
  * `step = 1211` | `E = 0.0` | `n_viol = 0`
* **Solução final válida ($0$ violações, $0$ pistas relaxadas):**

      [1, 4, 2, 3]
      [3, 2, 4, 1]
      [2, 3, 1, 4]
      [4, 1, 3, 2]

**Caso B — Geração a partir do tabuleiro vazio (`seed = 0`, $\lambda = 10.0$, 448 cláusulas na KB):**

* **Evolução no 1º reinício (`restart = 1`, tempo total `0.0165 s`):**
  * `step = 0` | `E = 340.0` | `n_viol = 34`
  * `step = 100` | `E = 80.0` | `n_viol = 8`
  * `step = 200` | `E = 100.0` | `n_viol = 10` *(aceitação térmica de subida para escapar de mínimo local)*
  * `step = 300` | `E = 40.0` | `n_viol = 4`
  * `step = 360` | `E = 0.0` | `n_viol = 0`
* **Solução gerada ($0$ violações):**

      [4, 3, 2, 1]
      [2, 1, 4, 3]
      [1, 4, 3, 2]
      [3, 2, 1, 4]

### 4.2 Traces de LTN e Reparo MaxSAT — por Miguel Bezerra
*(Preencher: incluir ao menos um trace de otimização do LTN e um trace completo de reparo iterativo `ltn+maxsat` ou `lbm+maxsat` mostrando as pistas relaxadas a cada iteração.)*

---

## 5. Reflexão sobre IA Neuro-Simbólica (NeSy AI) — por Miguel Bezerra e Maria Eduarda

*(Preencher em dupla ao final dos experimentos: sintetizar como a mesma base de conhecimento proposicional R1–R5 foi acoplada a três paradigmas distintos — otimização contínua por gradiente no LTN, amostragem estocástica baseada em energia no LBM e diagnóstico/reparo exato no MaxSAT — e o papel complementar de raciocínio sub-simbólico e simbólico em sistemas híbridos.)*
