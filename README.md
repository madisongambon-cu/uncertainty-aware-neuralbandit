# Uncertainty-Aware Neural Contextual Bandits

**Reproducing and Extending the Neural Networks Committee with Monte Carlo Dropout**  
Deep Learning for Data Science — Final Research Project  
Columbia University | Fall 2026

## Overview

This project investigates whether predictive uncertainty improves exploration in neural contextual bandits. Building on *A Neural Networks Committee for the Contextual Bandit Problem* by Allesiardo, Féraud, and Bouneffouf, we implement NeuralBandit1, a reduced-scale EXP3-based NeuralBandit2 committee, and a Monte Carlo (MC) dropout extension.

**Research question:** Can MC dropout-based uncertainty estimates improve online reward, cumulative regret, or adaptation to changing rewards compared with fixed-exploration neural bandits?

Experiments use the UCI Covertype dataset, stationary and synthetic non-stationary rewards, three random seeds for the main comparisons, and a single-seed uncertainty-strength ablation. The uncertainty bonus did not consistently improve performance, and a dataset-informed majority-class reference outperformed all neural methods.

## 1. Background and Bandit Formulation

At round $t$, the agent observes a context $x_t$, selects an action $a_t$ from seven possible actions, and receives feedback only for the selected action. The true label $y_t$ is used by the experimental environment to compute the reward, but is not directly revealed to the learner.

For the classification-based reward environment:

```math
r_t = \mathbb{I}(a_t = y_t)
```

Cumulative reward and **oracle regret** are defined as:

```math
G_T = \sum_{t=1}^{T} r_t
```

```math
R_T = \sum_{t=1}^{T}(1-r_t) = T-G_T
```

This oracle regret counts incorrect actions relative to a hypothetical perfect-label oracle; it is **not** the same comparator-based regret used in every contextual-bandit study.

## 2. Proposed Extension: Monte Carlo Dropout

Standard neural reward estimates do not directly quantify predictive uncertainty. Our extension keeps dropout active at inference and performs $M=20$ stochastic forward passes per action, using dropout probability $p=0.2$.

For action $a$, the estimated reward mean is:

```math
\mu_a = \frac{1}{M}\sum_{m=1}^{M}\hat{r}_a^{(m)}
```

The estimated predictive standard deviation is:

```math
\sigma_a = \sqrt{\frac{1}{M}\sum_{m=1}^{M}\left(\hat{r}_a^{(m)}-\mu_a\right)^2}
```

The uncertainty-aware action score is:

```math
S(a) = \mu_a + \alpha\sigma_a
```

Here, $\alpha$ controls the uncertainty bonus. With probability $1-\epsilon$, the agent chooses the action with the highest score; with probability $\epsilon=0.05$, it explores uniformly at random. We evaluate $\alpha\in\{0,1,3,5\}$. Setting $\alpha=0$ provides a dropout-only control, **not** a no-dropout baseline.

The MC dropout standard deviation is a proxy for uncertainty, not a guaranteed calibrated posterior estimate.

## 3. Dataset and Preprocessing

The [UCI Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype) contains 581,012 observations, 54 original features, and seven forest-cover classes.

- Ten continuous cartographic features are discretized into five quantile-based bins each, producing 50 binary features.
- The original 44 binary indicators are retained, giving **94 processed features**.
- Class labels 1–7 are remapped to actions 0–6.
- The dataset has no missing values.

Each observation is used as an online contextual bandit interaction. The evaluation environment retains the correct label to determine whether the chosen action receives reward 1.

## 4. Implemented Algorithms

### NeuralBandit1

An action-specific neural reward estimator for each of the seven actions. Our implementation uses single-hidden-layer networks with sigmoid activation, online stochastic gradient descent (learning rate 0.001), gradient clipping (maximum norm 1.0), and $\epsilon$-greedy exploration ($\epsilon=0.05$).

### NeuralBandit2 (reduced committee)

A three-member committee of NeuralBandit1 configurations with hidden-layer widths **5, 25, and 50**. EXP3 selects among members with committee-level exploration coefficient 0.1. The implementation uses marginal action-selection probabilities for importance weighting. This is a **reduced-scale adaptation**, not an exact numerical reproduction of the published committee.

### MC Dropout NeuralBandit

An extension of the action-specific neural models using dropout probability 0.2, 20 stochastic forward passes per action, and the uncertainty-adjusted action score defined above. We compare $\alpha=1$ against the dropout-only control $\alpha=0$ and the other neural methods.

### Dataset-informed majority-class reference

A fixed-action policy always selects **action 1** (original Covertype class 2), the most frequent class in the overall dataset. For a given evaluation stream:

```math
r_t^{\mathrm{maj}} = \mathbb{I}(y_t = 1)
```

This policy does not use contextual features or train online. **Its action was chosen using full-dataset class information**, so it is a descriptive benchmark, not a fair competitor constrained to the same bandit feedback as the neural algorithms.

## 5. Experimental Setup

The experiments were developed in Python and PyTorch using Google Colab.

- **Stationary comparison:** 10,000 rounds per run; seeds 42, 123, and 2026; NeuralBandit1, reduced NeuralBandit2, MC dropout ($\alpha=0$), MC dropout ($\alpha=1$), and the dataset-informed majority-class reference.
- **Uncertainty-strength ablation:** 10,000 rounds for each $\alpha\in\{0,1,3,5\}$, using **one seed**.
- **Non-stationary comparison:** 10,000 rounds per run; three seeds; an abrupt change in rewarding action after round 5,000; NeuralBandit1 and MC dropout ($\alpha=0,1$).
- **Metrics:** online accuracy, cumulative oracle regret, final-1,000-round accuracy, and runtime for neural methods.

Online accuracy is:

```math
\mathrm{Accuracy} = \frac{1}{T}\sum_{t=1}^{T}r_t
```

For each stationary seed, the majority-class reference is evaluated on the **same shuffled 10,000-label sequence** as the neural methods.

## 6. Results

### Stationary multi-seed comparison

Mean performance across three seeds (accuracy SD expressed in percentage points):

| Method | Mean accuracy | Accuracy SD | Mean oracle regret | Mean runtime |
|---|---:|---:|---:|---:|
| **Majority-class reference** | **48.55%** | **0.27 pp** | **5,145.00** | Not measured |
| NeuralBandit1 | 42.39% | 1.91 pp | 5,761.00 | 14.81 s |
| NeuralBandit2 | 41.68% | 2.70 pp | 5,832.00 | 39.89 s |
| MC Dropout ($\alpha=0$) | 42.04% | 1.84 pp | 5,795.67 | 119.58 s |
| MC Dropout ($\alpha=1$) | 42.05% | 1.56 pp | 5,795.33 | 118.45 s |

**NeuralBandit1 is the best-performing neural method**, but the majority-class reference achieves 6.16 percentage points higher accuracy and 616 fewer errors on average. MC dropout with $\alpha=1$ is nearly indistinguishable from its dropout-only control in mean accuracy and takes approximately eight times as long as NeuralBandit1.

![Cumulative oracle regret including majority-class reference](results/multiseed_regret_with_majority.png)

*Mean cumulative oracle regret across three seeds. The dashed majority-class reference has lower regret than the neural methods. This figure does not display standard-deviation bands.*

### Uncertainty-strength ablation

| Uncertainty coefficient $\alpha$ | Online accuracy |
|---|---:|
| 0 | **43.37%** |
| 1 | 43.06% |
| 3 | 42.12% |
| 5 | 40.83% |

Accuracy decreased as the uncertainty bonus increased in this **single-seed** experiment. This pattern is suggestive, not evidence of a statistically established monotonic relationship.

![Uncertainty-strength ablation](results/uncertainty_strength_ablation.png)

*Online accuracy versus uncertainty coefficient over 10,000 rounds.*

### Non-stationary adaptation

After round 5,000, the rewarding action is rotated by one class:

```math
y'_t = (y_t+1)\bmod 7
```

| Method | Overall accuracy | Post-shift accuracy | Final 1,000 accuracy |
|---|---:|---:|---:|
| NeuralBandit1 | **39.69%** | 41.67% | 46.80% |
| MC Dropout ($\alpha=0$) | 39.54% | **42.05%** | 46.80% |
| MC Dropout ($\alpha=1$) | 39.37% | 41.74% | 46.83% |

All methods show an accuracy drop following the synthetic shift and then recover gradually. The uncertainty-aware variant does not show a consistent adaptation advantage.

![Adaptation to synthetic concept shift](results/nonstationary_adaptation.png)

*500-round trailing moving-average accuracy around the shift, averaged across three seeds with ±1 standard-deviation bands.*

### Computational trade-off

The $\alpha=1$ MC dropout method averaged **118.45 seconds** per 10,000-round stationary run versus **14.81 seconds** for NeuralBandit1—approximately **8.0×** the runtime—without improving mean accuracy or oracle regret.

## 7. Repository Structure

```text
uncertainty-aware-neuralbandit/
├── README.md
├── .gitignore
├── requirements.txt
├── notebooks/
│   ├── 01_neuralbandit_reproduction.ipynb
│   ├── 02_mc_dropout_extension.ipynb
│   └── 03_committee_and_final_experiments.ipynb
├── results/
│   ├── neuralbandit1_results.csv
│   ├── multiseed_results.csv
│   ├── multiseed_summary.csv
│   ├── reward_histories.npz
│   ├── multiseed_cumulative_regret.png
│   ├── majority_baseline_results.csv
│   ├── majority_baseline_summary.csv
│   ├── multiseed_regret_with_majority.png
│   ├── uncertainty_strength_results.csv
│   ├── uncertainty_strength_ablation.png
│   ├── nonstationary_results.csv
│   ├── nonstationary_summary.csv
│   └── nonstationary_adaptation.png
└── paper/
    ├── main.tex
    ├── references.bib
    └── final_paper.pdf
```

The tree describes the intended final repository contents. Ensure the three majority-class result files and final manuscript are committed; the uploaded copy of Notebook 3 should also be updated with the majority-class calculation cells if they are not already saved in the GitHub version.

## 8. Installation and Reproduction

Install the required packages:

```bash
pip install -r requirements.txt
```

Download the [UCI Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype). The Colab notebooks expect a manually uploaded archive named `forest_covertype_UCI.zip` containing `covtype.data.gz`; adapt the loading cells if your download has a different structure.

Run the notebooks in this order:

1. `notebooks/01_neuralbandit_reproduction.ipynb` — NeuralBandit1 implementation and initial tests.
2. `notebooks/02_mc_dropout_extension.ipynb` — MC dropout implementation and uncertainty-strength ablation.
3. `notebooks/03_committee_and_final_experiments.ipynb` — Reduced EXP3 committee, stationary multi-seed evaluation, synthetic non-stationarity, and (in the final saved version) majority-class comparison.

The majority-class calculation reconstructs each stationary evaluation sequence using the same seed-dependent permutation and counts matches to action 1. Results are exported to `results/majority_baseline_results.csv` and `results/majority_baseline_summary.csv`; the comparison figure is `results/multiseed_regret_with_majority.png`.

Runtime depends on hardware and software versions. Reproducing the experiments requires running the notebook cells in sequence.

## 9. Limitations

- **Reduced reproduction:** The three-member NeuralBandit2 committee and implementation choices differ from the original publication.
- **Few repetitions:** Three seeds for the main experiments and one seed for the ablation limit statistical conclusions.
- **Uncalibrated uncertainty:** MC dropout predictive standard deviation may not indicate which action is most valuable to explore.
- **Dataset-informed reference:** The majority-class policy uses full-dataset label frequencies to choose its action; it is not a feedback-equivalent online bandit learner.
- **Limited scope:** One dataset, a 10,000-round horizon, and a synthetic reward shift may not generalize to other environments.
- **Runtime overhead:** Twenty stochastic forward passes per action substantially increase computation.

A useful next benchmark would learn a constant-action policy **online from bandit feedback alone**, allowing a more comparable information setting.

## 10. Future Work

Future work could evaluate calibrated uncertainty methods, adaptive uncertainty coefficients, larger committees, more datasets and seeds, longer training horizons, and computationally cheaper exploration strategies. Testing a bandit-feedback-only constant-action baseline would help distinguish limitations of the neural architectures from limitations of the experimental environment.

## 11. Conclusion

MC dropout-based uncertainty bonuses did not consistently improve neural contextual bandit performance in these experiments. NeuralBandit1 achieved the highest mean accuracy **among neural methods** (42.39%), while a dataset-informed majority-class reference achieved 48.55%. Stronger uncertainty bonuses reduced accuracy in the single-seed ablation, and the uncertainty-aware model offered no consistent advantage after a synthetic reward shift. These findings emphasize the value of simple benchmarks and the need to consider uncertainty quality alongside computational cost.

## References

- Allesiardo, R., Féraud, R., and Bouneffouf, D. (2014). *A Neural Networks Committee for the Contextual Bandit Problem*. In *Neural Information Processing*, 374–381. https://doi.org/10.1007/978-3-319-12637-1_47
- Gal, Y., and Ghahramani, Z. (2016). *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning*. *Proceedings of the 33rd International Conference on Machine Learning*, 1050–1059.
- Auer, P., Cesa-Bianchi, N., Freund, Y., and Schapire, R. E. (2002). *The Nonstochastic Multiarmed Bandit Problem*. *SIAM Journal on Computing*, 32(1), 48–77.
- Blackard, J. (1998). *Covertype*. UCI Machine Learning Repository. https://doi.org/10.24432/C50K5N
