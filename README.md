# Q-SAFE

Code and results for the paper **"Q-SAFE: Defending variational quantum fraud classifiers against adversarial evasion and noise-injection attacks"** by Ahmet Altemur Özkök and Züleyha Arslan (Istanbul Technical University, BLG472E Computer Security, Fall 2026).

We train a 4-qubit variational quantum classifier (VQC) to flag fraudulent card transactions, attack it in two ways, and test a defense against both:

- **Evasion:** the attacker nudges the encoded angles of a fraud transaction (Q-FGSM, Q-PGD, Q-MIFGSM, random corner search, and an adaptive attack that knows the defense) so the model calls it legitimate.
- **Noise injection:** the attacker leaves the data alone and pushes the hardware toward depolarizing or amplitude-damping noise. With amplitude damping the undefended model goes quiet and lets frauds through (70% missed at γ = 0.3, all missed at γ = 0.5).

**Q-SAFE** has four parts:

1. a fail-safe readout (both readout coefficients are kept positive, so heavy noise pushes the model toward "review" and not "pass"),
2. minimax quantum adversarial training (ε_train = 0.3, 7-step PGD),
3. a SWAP-test fidelity gate that compares passed transactions with 16 legitimate prototypes,
4. a SWAP-test purity canary that detects injected noise.

All the numbers in the paper are the mean ± standard deviation over 5 seeds and come from the files in `results/`.

## Repository layout

| File | What it does |
|---|---|
| `qsim.py` | Exact JAX simulator for the 4-qubit angle-encoded circuit, as a state vector (noise-free) and a density matrix (with depolarizing and amplitude-damping channels). Also the closed-form product-state fidelity. |
| `qfraud.py` | Data loading and splits, the model and its training, the attacks (FGSM, PGD, MI-FGSM, random, adaptive), the fidelity gate, the certified-radius check and the metrics. |
| `run_experiments.py SEED` | Runs the full experiment grid for one seed (training, clean metrics, evasion, noise injection, interplay, canary, ablation) and writes `results/seedN.json`. |
| `gate_scores.py` | Fidelity-gate score distributions for seed 0, written to `results/gate_scores_seed0.json`. |
| `make_figures.py` | Combines the seeds into `results/summary.json` and draws `figs/fig_evasion.pdf` and `figs/fig_noise.pdf`. |
| `plot_gate.py` | Draws `figs/fig_gate.pdf` from the gate scores. |
| `tests/test_qsim.py` | Checks the simulator against PennyLane `default.qubit` / `default.mixed` on random circuits, plus the SWAP test and parameter-shift gradients. |
| `results/` | The raw per-seed results, the summary and the log of our run (`results_log.txt`). |
| `figs/` | The figures as they appear in the paper. |

## Data

We use the public credit card fraud data set from the ULB Machine Learning Group and Worldline (European cardholders, September 2013: 284,807 transactions, 492 of them fraud). The file is too large for GitHub, so download `creditcard.csv` from Kaggle (https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and put it at

    data/creditcard.csv

or point the `QFRAUD_DATA` environment variable to it.

## Running

Python 3.11 or newer.

    pip install -r requirements.txt
    python tests/test_qsim.py                               # simulator checks
    for s in 0 1 2 3 4; do python run_experiments.py $s; done
    python gate_scores.py
    python make_figures.py
    python plot_gate.py

One seed takes about 2 minutes on 2 CPU cores, so the whole thing is done in about 10 to 15 minutes. You don't need a GPU or quantum hardware; everything is simulated exactly. The figures can be redrawn from the saved `results/` without the data set.

## Main results (5 seeds)

| | |
|---|---|
| Clean baseline | recall 0.873, FPR 1.5%, ROC-AUC 0.965 |
| Evasion at ε ≤ 0.1 rad | 2.6% of detected frauds flipped, 96% certified unflippable |
| Amplitude damping, undefended | 70% of frauds missed at γ = 0.3, all missed at γ = 0.5 |
| Fidelity gate, ε = 0.5 | recall 0.718 under the adaptive attack vs 0.618 undefended |
| Purity canary | detects p ≥ 0.005 and γ ≥ 0.01 with 0.9% false alarms |

## Citation

    @misc{qsafe,
      author       = {{\"O}zk{\"o}k, Ahmet Altemur and Arslan, Z{\"u}leyha},
      title        = {{Q-SAFE}: code and results for defending variational quantum fraud classifiers},
      howpublished = {GitHub repository, \url{https://github.com/rumetla/q-safe}},
      year         = {2026}
    }

## Contact

Ahmet Altemur Özkök (ozkok22@itu.edu.tr), Züleyha Arslan (arslanzu22@itu.edu.tr)
