# Uncertainty-Aware Neural Contextual Bandits

**Reproducing and Extending the Neural Networks Committee with Monte Carlo Dropout**

Deep Learning for Data Science — Final Research Project  
Columbia University | Fall 2026

## Overview

This project investigates whether uncertainty-aware exploration can improve the performance and robustness of neural contextual bandit algorithms. Building on *A Neural Networks Committee for the Contextual Bandit Problem* by Robin Allesiardo, Raphaël Féraud, and Djallel Bouneffouf, we implement neural reward-estimation models, a reduced-scale neural-network committee using EXP3, and an extension that incorporates Monte Carlo (MC) dropout to estimate predictive uncertainty.

The central research question is:

**Can MC dropout-based uncertainty estimates improve online reward, learning efficiency, or adaptation to non-stationary environments compared with fixed-exploration neural contextual bandits?**

We evaluate these methods on the UCI Covertype dataset using stationary and synthetic non-stationary reward environments, multiple random seeds, and uncertainty-strength ablation studies.

Our results suggest that MC dropout uncertainty bonuses do not consistently improve performance under the tested conditions, despite introducing substantial computational overhead.

## 1. Background

### Contextual Bandits

A contextual bandit algorithm repeatedly observes a context, selects an action, and receives a reward associated with that action.

At each interaction round $t$:

1. The environment provides a context $x_t$.
2. The algorithm selects an action $a_t$.
3. The environment returns a reward $r_t$.
4. The algorithm updates its policy using the observed feedback.

Unlike supervised learning, the algorithm only observes the reward for the selected action.

The objective is to maximize cumulative reward while balancing exploration of uncertain actions and exploitation of actions predicted to perform well.

### Original Neural Networks Committee

Allesiardo et al. propose neural-network-based approaches to contextual bandit learning.

The methods motivating this project include:

- **NeuralBandit1:** Uses action-specific neural networks to estimate expected rewards and select actions with exploration.
- **NeuralBandit2:** Uses a committee of NeuralBandit1 configurations and an EXP3-based mechanism to adaptively select committee members.

This repository implements a reduced-scale approximation of NeuralBandit2 using three committee members with different hidden-layer widths.

## 2. Proposed Extension: MC Dropout

A limitation motivating this work is that fixed exploration does not explicitly account for uncertainty in neural reward predictions.

We investigate Monte Carlo dropout as a computationally accessible approach to approximate predictive uncertainty.

For each action, we perform $M=20$ stochastic forward passes with dropout enabled.

The predicted mean reward is

```math
\mu_a = \frac{1}{M}\sum_{m=1}^{M}\hat r_a^{(m)}
```

and the estimated uncertainty is

```math
\sigma_a =
\sqrt{
\frac{1}{M}
\sum_{m=1}^{M}
(\hat r_a^{(m)}-\mu_a)^2
}
```

Action scores incorporate an uncertainty bonus:

```math
S(a)=\mu_a+\alpha\sigma_a
```

where $\alpha$ controls the strength of uncertainty-guided exploration.

The method also retains a small probability of random exploration.

We evaluate $\alpha\in\{0,1,3,5\}$, with $\alpha=0$ serving as a dropout-only control.

## 3. Dataset and Preprocessing

We use the **UCI Covertype dataset**, which contains 581,012 observations describing cartographic characteristics associated with seven forest-cover types.

- Original feature count: 54
- Continuous features: 10
- Binary features: 44
- Number of actions/classes: 7
- Processed feature count: 94
- Missing values: 0

The ten continuous features are discretized into five quantile-based bins each, producing 50 binary features. These are combined with the original 44 binary features.

The resulting feature representation is used consistently across the experiments.

**Dataset source:** [UCI Machine Learning Repository — Covertype](https://archive.ics.uci.edu/dataset/31/covertype)

### Bandit Reward Definition

Each observation provides a context and an associated forest-cover label.

The reward is defined as

```math
r_t=\mathbb{1}(a_t=y_t)
```

where $a_t$ is the selected action and $y_t$ is the correct class.

The algorithm receives only the reward corresponding to its chosen action during training.

Cumulative oracle regret is calculated relative to a perfect-label oracle:

```math
R_T=\sum_{t=1}^{T}(1-r_t)
```

This evaluation metric should not be interpreted as identical to the regret benchmark used in the original publication.

## 4. Implemented Algorithms

### NeuralBandit1

A neural contextual bandit with one reward-estimation network per action.

Each network uses a single hidden layer with sigmoid activation, stochastic gradient descent, and gradient clipping.

The stabilized implementation uses a learning rate of 0.001 and random exploration probability of 0.05.

### NeuralBandit2

A reduced neural-network committee containing three members:

| Member | Hidden neurons | Learning rate |
|---|---:|---:|
| 1 | 5 | 0.001 |
| 2 | 25 | 0.001 |
| 3 | 50 | 0.001 |

EXP3 adaptively selects committee members using an exploration coefficient of 0.1.

The implementation uses a marginal action-selection probability for importance weighting. This is a modified reduced-scale implementation rather than an exact reproduction of the original paper.

### Uncertainty-Aware NeuralBandit

The proposed extension adds dropout with probability 0.2 to the reward-estimation networks.

During action selection, 20 stochastic forward passes estimate expected reward and predictive uncertainty.

Actions are selected using the uncertainty-adjusted score, together with random exploration probability 0.05.

## 5. Experimental Setup

Experiments were conducted using Python and PyTorch in Google Colab.

The main evaluation uses:

- 10,000 online interaction rounds per run
- Random seeds: 42, 123, and 2026
- Seven possible actions
- Fixed exploration probability: 0.05
- Gradient clipping with maximum norm 1.0
- Online reward, cumulative oracle regret, final-window accuracy, and runtime as evaluation metrics

We conduct three sets of experiments:

1. Stationary multi-seed comparison of NeuralBandit1, NeuralBandit2, and MC dropout variants.
2. Uncertainty-strength ablation over four values of $\alpha$.
3. Non-stationary evaluation with an abrupt synthetic reward-mapping change.

## 6. Results

### Stationary Multi-Seed Comparison

Results are averaged across three random seeds.

| Algorithm | Mean accuracy | Accuracy SD | Mean oracle regret | Mean runtime |
|---|---:|---:|---:|---:|
| NeuralBandit1 | **42.39%** | 1.91 pp | **5,761** | 14.81 s |
| NeuralBandit2 | 41.68% | 2.70 pp | 5,832 | 39.89 s |
| MC Dropout ($\alpha=0$) | 42.04% | 1.84 pp | 5,795.67 | 119.58 s |
| MC Dropout ($\alpha=1$) | 42.05% | 1.56 pp | 5,795.33 | 118.45 s |

NeuralBandit1 achieved the highest mean online accuracy and lowest mean oracle regret.

The MC dropout extension did not demonstrate a meaningful improvement over its dropout-only control and required approximately eight times the runtime of NeuralBandit1.

![Mean cumulative regret across three seeds](results/multiseed_cumulative_regret.png)

*Mean cumulative oracle regret over 10,000 rounds. Shaded regions represent ±1 standard deviation across three seeds.*

### Uncertainty-Strength Ablation

We evaluate the sensitivity of online accuracy to the uncertainty coefficient.

| Alpha | Online accuracy |
|---|---:|
| 0 | **43.37%** |
| 1 | 43.06% |
| 3 | 42.12% |
| 5 | 40.83% |

In this single-seed experiment, stronger uncertainty bonuses consistently reduced online accuracy.

![Uncertainty-strength ablation](results/uncertainty_strength_ablation.png)

*Online accuracy as a function of uncertainty coefficient, evaluated over 10,000 rounds with a single random seed.*

### Non-Stationary Evaluation

To test adaptation to changing reward conditions, we introduce a synthetic concept shift after 5,000 rounds.

Before the shift, the original class determines the rewarding action. After the shift, the rewarding action becomes

```math
y'_t=(y_t+1)\bmod 7
```

| Algorithm | Overall accuracy | Post-shift accuracy | Final 1,000 accuracy |
|---|---:|---:|---:|
| NeuralBandit1 | **39.69%** | 41.67% | 46.80% |
| MC Dropout ($\alpha=0$) | 39.54% | **42.05%** | 46.80% |
| MC Dropout ($\alpha=1$) | 39.37% | 41.74% | 46.83% |

All three methods experienced a substantial accuracy decline following the concept shift, followed by gradual recovery.

The uncertainty-aware extension did not demonstrate a consistent adaptation advantage.

![Adaptation to abrupt concept shift](results/nonstationary_adaptation.png)

*Moving-average accuracy around the synthetic concept shift at round 5,000, averaged across three seeds with ±1 standard deviation bands.*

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
│   ├── multiseed_results.csv
│   ├── multiseed_summary.csv
│   ├── multiseed_cumulative_regret.png
│   ├── neuralbandit1_results.csv
│   ├── nonstationary_results.csv
│   ├── nonstationary_summary.csv
│   ├── nonstationary_adaptation.png
│   ├── reward_histories.npz
│   ├── uncertainty_strength_results.csv
│   └── uncertainty_strength_ablation.png
└── paper/
    ├── main.tex
    ├── references.bib
    └── final_paper.pdf
```

The `paper/` directory will be added when the final manuscript is complete.

## 8. Installation and Reproduction

### Requirements

- Python 3
- PyTorch
- NumPy
- pandas
- scikit-learn
- Matplotlib
- tqdm

Install the dependencies using:

```bash
pip install -r requirements.txt
```

### Running the Experiments

The notebooks were developed in Google Colab.

**Step 1:** Clone or download this repository.

**Step 2:** Obtain the UCI Covertype dataset and prepare the ZIP archive expected by the notebook loading cells.

**Step 3:** Open the notebooks in Google Colab and run them in order:

1. `01_neuralbandit_reproduction.ipynb` — NeuralBandit1 implementation and initial experiments.
2. `02_mc_dropout_extension.ipynb` — MC dropout extension and uncertainty-strength ablations.
3. `03_committee_and_final_experiments.ipynb` — EXP3 committee, multi-seed comparisons, and non-stationary evaluation.

Each notebook loads and preprocesses the dataset independently.

The experiments use explicit random seeds to improve reproducibility. Exact runtime and some numerical outcomes may vary depending on software versions and execution environment.

### Reproducing the Figures

The `results/` directory contains exported numerical results and figures.

The multi-seed and non-stationary figures can be regenerated by executing the corresponding plotting cells in Notebook 3.

The uncertainty-strength ablation can be regenerated using Notebook 2.

## 9. Limitations

Several limitations should be considered when interpreting these results.

**Reduced-scale reproduction.** The NeuralBandit2 committee contains three configurations rather than the larger committee evaluated in the original paper. Optimization settings and implementation details also differ.

**Limited experimental repetitions.** The main comparisons use three random seeds, which provide preliminary estimates of variability but do not establish statistical significance.

**Approximate uncertainty estimation.** MC dropout standard deviation provides a proxy for predictive uncertainty but is not guaranteed to be calibrated.

**Computational overhead.** The proposed method performs 20 stochastic forward passes per action, substantially increasing runtime.

**Synthetic non-stationarity.** The abrupt reward-mapping change is artificial and does not necessarily reflect real-world distribution shifts.

**Limited benchmark coverage.** Experiments use a single dataset and a 10,000-round horizon. Results may differ across other datasets, reward structures, or longer training horizons.

## 10. Future Work

Potential extensions include:

- Evaluating calibrated uncertainty estimates and alternative exploration bonuses.
- Investigating adaptive rather than fixed uncertainty coefficients.
- Testing Bayesian neural networks and neural upper-confidence-bound methods.
- Expanding the NeuralBandit2 committee to the full configuration used in the original study.
- Evaluating additional contextual-bandit benchmarks.
- Studying gradual drift, recurring concept shifts, and delayed rewards.
- Reducing the computational cost of uncertainty estimation.

## 11. Conclusion

This project investigated whether MC dropout-based uncertainty-aware exploration improves neural contextual bandit learning.

Across stationary and synthetic non-stationary experiments, the proposed uncertainty bonus did not consistently outperform simpler fixed-exploration methods. Increasing uncertainty strength reduced accuracy in the single-seed ablation, while the multi-seed evaluation revealed negligible differences between uncertainty-aware exploration and the dropout-only control.

The results highlight an important practical consideration: incorporating predictive uncertainty into action selection does not necessarily improve exploration efficiency, particularly when the uncertainty estimates are not calibrated and computational overhead is substantial.

## References

Allesiardo, R., Féraud, R., and Bouneffouf, D. *A Neural Networks Committee for the Contextual Bandit Problem.*

Gal, Y., and Ghahramani, Z. (2016). *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning.* International Conference on Machine Learning.

Auer, P., Cesa-Bianchi, N., Freund, Y., and Schapire, R. E. (2002). *The Nonstochastic Multiarmed Bandit Problem.* SIAM Journal on Computing.

UCI Machine Learning Repository. *Covertype Dataset.*

---

**Project:** Deep Learning for Data Science  
**Institution:** Columbia University  
**Semester:** Fall 2026
