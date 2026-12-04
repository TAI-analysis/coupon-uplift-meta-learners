# Coupon Uplift Modeling with Meta-Learners

> Estimating the **causal effect** of a coupon on purchase behavior — and figuring out *who should actually receive one*.

Conventional response models predict who is *likely to buy*. That is not the same as who will buy **because of** a coupon. This project compares three meta-learners — **S-Learner**, **T-Learner**, and **X-Learner** — on a simulated e-commerce coupon experiment, evaluates them with **Qini curves**, and turns predicted uplift into a targeted marketing strategy.

The core quantity is the Individual Treatment Effect (ITE):

```
ITE(x) = P(Y = 1 | X = x, T = 1) - P(Y = 1 | X = x, T = 0)
```

where `T = 1` means the user received a coupon and `Y = 1` means a purchase.

## Why Uplift Modeling Instead of a Plain Classifier?

A random forest will happily tell you that a loyal customer has a high probability of purchasing — with or without a coupon. Sending them a coupon mostly spends budget on someone who would have bought anyway. Uplift modeling segments users by **responsiveness to the treatment**, not by purchase propensity:

| Segment | Dataset label | P(buy \| coupon) | P(buy \| no coupon) | Action |
|---|---|---|---|---|
| Sure Things | 铁杆粉丝 (Loyal Fans) | High | High | Do not waste a coupon |
| Persuadables | 等等党 (Wait-and-See) | High | Low | **Target these users** |
| Lost Causes | 高冷用户 (Cold Users) | Low | Low | Ignore |
| Sleeping Dogs | 逆反青年 (Rebellious Youth) | Low | Higher without coupon | Actively avoid |

The last group is the reason naive targeting can *hurt*: for these users, receiving a coupon reduces the chance of purchase.

## Dataset

`uplift_data.csv` contains the following fields:

- `user_id` — user identifier (excluded from features)
- `device` — `ios` / `android`, encoded as `is_ios`
- `group` — latent true segment (0–3), used only for post-hoc validation
- `T` — treatment indicator (1 = coupon, 0 = control)
- `Y` — outcome (1 = purchased, 0 = did not purchase)

The data is split into 70% training and 30% test sets with `random_state = 42` throughout for reproducibility.

## Methodology

### S-Learner

A **single model** is trained on all data with the treatment indicator added as an ordinary feature. The uplift for an individual is obtained by scoring the same user twice — once with `T = 1` and once with `T = 0` — and taking the difference:

```
uplift(x) = f(x, T = 1) - f(x, T = 0)
```

Simple to implement, but the model is optimized for outcome prediction overall, so the treatment effect tends to be under-fitted when treatment is only weakly informative.

### T-Learner

Two **separate models** are trained: model A on the treated group (learning `P(buy | coupon)`) and model B on the control group (learning `P(buy | no coupon)`). Uplift is their difference:

```
uplift(x) = M_A(x) - M_B(x)
```

More flexible than the S-Learner, but each model sees only half the data, and the difference accumulates the noise of both estimates — especially when treatment and control sizes are imbalanced.

### X-Learner

The X-Learner adds a second stage that learns the treatment effect more directly.

1. **Stage 1**: train base models `M_A` (treated) and `M_B` (control), as in the T-Learner.
2. **Stage 2**: construct pseudo-outcomes for the *counterfactual* effect:
   - Treated users: `D_1 = Y - M_B(X)` — observed purchase minus the predicted purchase had they *not* received a coupon.
   - Control users: `D_0 = M_A(X) - Y` — predicted purchase had they received a coupon minus the observed purchase.
3. Fit regression models `τ_1(X)` on `D_1` and `τ_0(X)` on `D_0`.
4. Combine them with a weight `g = P(T = 1)`:

```
uplift(x) = g * τ_0(x) + (1 - g) * τ_1(x)
```

The weighting gives more influence to the pseudo-outcome coming from the larger, more reliably estimated group. When both groups are the same size and model quality is comparable, `g = 0.5` and the combination reduces to a plain average.

## Evaluation: Qini Curves

Predicted uplift is evaluated with a **Qini curve**, which is the uplift analogue of a ROC curve for causal problems:

1. Sort all test users by predicted uplift in descending order.
2. Walk down the ranking and accumulate purchases in the treated and control groups separately.
3. Plot the cumulative incremental purchases against the fraction of users targeted.

The **Qini coefficient** is the area under this curve. A larger area means that targeting users in the predicted order captures more incremental purchases than random targeting (the diagonal baseline). All three learners are evaluated on the same held-out test set.

## Business Application

As a sanity check, test users are ranked by the X-Learner's predicted uplift and the top 20% are extracted. Their true segment distribution is then compared against the overall population: a useful model should concentrate **Persuadables** in the top 20% while filtering out Sure Things and Sleeping Dogs. This closes the loop from a causal estimate to an actionable campaign audience.

## Project Structure

```
coupon-uplift-meta-learners/
├── README.md
├── ecommerce.ipynb      # End-to-end analysis: modeling, evaluation, business analysis
└── uplift_data.csv      # Coupon experiment dataset
```

## Getting Started

```bash
git clone https://github.com/<your-username>/coupon-uplift-meta-learners.git
cd coupon-uplift-meta-learners
pip install pandas numpy matplotlib scikit-learn jupyter
jupyter notebook ecommerce.ipynb
```

## Tech Stack

Python · pandas · NumPy · scikit-learn (`RandomForestClassifier`, `RandomForestRegressor`) · matplotlib · Jupyter Notebook

## References

- Künzel, S. R., Jeliazkov, J., Sotelo, J., Shpitser, I., & Hirshberg, D. (2019). *Metalearners for estimating heterogeneous treatment effects using machine learning*. PNAS, 116(10), 4156–4165.
- Ascarza, E. (2018). *Retention Futility: Targeting High-Risk Customers Might Be Ineffective*. Journal of Marketing Research, 55(1), 80–98.
- Radcliffe, J., & Surry, Y. (2011). *Real-World Uplift Modelling with Significance-Based Uplift Trees*. Technical Report, Stochastic Solutions.
