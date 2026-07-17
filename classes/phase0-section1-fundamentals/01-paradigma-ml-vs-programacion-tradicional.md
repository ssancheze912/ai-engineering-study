# P1 - The Machine Learning paradigm vs. traditional programming

> **Phase 0 · Section I · Question 1** - Mode 1 (three-level explanation)
> **Status**: MASTERED - 2026-07-16
> **Workshop case**: cardiac arrhythmia detection from ECG signals (patient-to-patient variability breaks fixed rules).
> **Runnable code**: `01_paradigma_ml.py`

---

## Level 1 - The analogy (a developer's world)

Your whole career as a developer you've written code like this:

> **You define the rules -> the program produces the answer.**

`if user.age >= 18: return "adult"`. You know the rule, you write it, the machine runs it. The machine is dumb; you are the smart one.

The ECG arrhythmia case is exactly that: engineers wrote `if wave_amplitude > X: return "arrhythmia"`. **And it fails**, because every patient's heart beats differently. The threshold X that works for one is a false positive for another. No fixed rule survives real-world variability.

Machine Learning **flips the arrow**:

> **You give examples (data + answers) -> the machine discovers the rules.**

You show it 50,000 ECGs already labeled by cardiologists and the algorithm finds, on its own, the pattern that separates arrhythmia from normal - richer and more flexible than any hand-written `if`.

**Key table (memorize this):**

| | Input | Output |
|---|---|---|
| **Traditional programming** | Rules + Data | Answers |
| **Machine Learning** | Data + Answers | **Rules** (the model) |

A "trained model" is nothing more than rules the machine wrote for you.

**Vocab:** *threshold* = umbral · *rule-based* = basado en reglas · *to flip* = invertir.

---

## Level 2 - How it works technically

The model is a **function** `f` with adjustable parameters:

$$\hat{y} = f(x; \theta)$$

- **`x`** -> the input. For the ECG, the signal vector (amplitudes over time).
- **`θ`** (theta) -> the **parameters**: the internal numbers the model can move. *This is what it "learns".* In the traditional `if` you set the threshold by hand; here θ starts random and adjusts itself.
- **`ŷ`** (y-hat) -> the model's prediction.
- **`y`** (no hat) -> the real answer (the cardiologist's label).

"Learning" is an optimization loop:

1. The model predicts `ŷ` with its current θ (garbage/random at first).
2. Measure how wrong it was: `ŷ` vs. `y` -> the **loss function**.
3. Nudge θ a little in the direction that lowers the loss.
4. Repeat thousands of times.

Developer mindset: **it's a `while` loop that tweaks variables until it minimizes an error.** No magic - it's numerical optimization. The "intelligence" emerges because θ can hold millions of values, capturing patterns you could never hand-code.

**Why data and not rules:** the pattern that distinguishes an arrhythmia is too complex to spell out in `if`s, but it *is latent in the data*. ML is the tool that extracts rules that exist yet nobody knows how to write.

**Vocab:** *loss* = pérdida/error · *to nudge* = ajustar levemente · *latent* = latente/oculto.

---

## Level 3 - Code

Same problem solved both ways. Notice **who defines the rule**. Full runnable file: `01_paradigma_ml.py`.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

# --- Simulated data: a "signal" reduced to 1 feature (peak amplitude) ---
amplitudes = np.array([0.8, 1.2, 0.9, 2.1, 2.5, 1.1, 2.8, 0.7, 2.3, 1.0]).reshape(-1, 1)
labels = np.array([0, 0, 0, 1, 1, 0, 1, 0, 1, 0])  # 1 = arrhythmia

# ========== APPROACH 1: TRADITIONAL PROGRAMMING ==========
def traditional_classifier(amp):
    return 1 if amp > 1.5 else 0   # <-- the "knowledge" was hand-coded by me

preds_traditional = [traditional_classifier(a[0]) for a in amplitudes]

# ========== APPROACH 2: MACHINE LEARNING ==========
model = LogisticRegression()
model.fit(amplitudes, labels)      # <-- this is where it "learns" the parameters theta

# The machine found the boundary on its own. Print it to prove it, not me:
w = model.coef_[0][0]              # learned weight
b = model.intercept_[0]            # learned bias
learned_threshold = -b / w         # point where the probability crosses 0.5
print(f"Threshold the machine discovered on its own: {learned_threshold:.2f}")

preds_ml = model.predict(amplitudes)
assert preds_ml.tolist() == labels.tolist(), "the model did not learn the pattern"
```

Key line: `model.fit(...)`. You pass no rules - you pass data and answers, and out comes the computed threshold. **You never wrote the `1.5`.** That's the whole paradigm shift.

> We use `LogisticRegression` because it's the "hello world" of classification: fast, interpretable, and it lets us *print* the learned rule to prove the machine found it.

---

## When to use each in production

- **Traditional programming** when the rule is *known, stable, and simple*: validate an email, compute tax, role permissions. Using ML here is over-engineering.
- **Machine Learning** when the rule *exists but is too complex or variable to hand-write*: fraud, arrhythmias, recommendations, spam. And when you have quality labeled data.

Classic developer mistake: solving with `if`s something that screams ML (the ECG), or dropping a neural network on something that was a simple `if`.

---

## Reflection questions

1. Think of one feature you currently solve with `if`s/rules that you suspect breaks on edge cases. Is it an ML candidate? Why / why not?
2. In the code, what did `θ` concretely represent, and why is it different from the `1.5` I set by hand?

## Appendix - How `learned_threshold()` works (the 1.85)

```python
def learned_threshold(model):
    w = model.coef_[0][0]     # learned weight  (a theta value)
    b = model.intercept_[0]   # learned bias    (a theta value)
    return -b / w
```

**`w` and `b` are the two θ values** the model learned in `fit()` (the "dials"):
- `w` = **weight** (peso): how strongly the input `x` pushes the decision.
- `b` = **bias** (sesgo): a constant offset that shifts everything left/right.
- `.coef_[0][0]` / `.intercept_[0]` just extract them (the `[0]`s exist because sklearn stores them in arrays — usually there are many weights).

**Why the model doesn't output 1.85 directly.** LogisticRegression works in two steps:

1. **Linear score** (same shape as `y = mx + b`):
   $$z = w \cdot x + b$$
2. **Squash it into a probability** in [0, 1] with the **sigmoid**:
   $$p = \frac{1}{1 + e^{-z}}$$

So for any amplitude `x`, the model outputs a *probability* of arrhythmia, not a yes/no.

**Where 1.85 comes from.** The model predicts "arrhythmia" when `p > 0.5`. The sigmoid equals exactly 0.5 when its input `z = 0`. So the decision flips where `z = 0`; solve for `x`:

$$z = 0 \;\Rightarrow\; w \cdot x + b = 0 \;\Rightarrow\; x = \frac{-b}{w}$$

That `-b/w` is the amplitude where the model switches normal -> arrhythmia: the **decision boundary**, `1.85`.

```
   p (probability of arrhythmia)
 1 |                        _____------
   |                   ___--
0.5|- - - - - - - - -X- - - - - - - - -   <- decision line (p = 0.5)
   |          ___--- |
 0 |____----        |
   +----------------+------------------- x (amplitude)
                  1.85 = -b/w
```

**Takeaway:** the function reverse-engineers a human-readable threshold *out of* the raw parameters. The model thinks in `w` and `b` (θ) + the sigmoid; `1.85` is only for us. Reinforces Q2: **θ is what the model stores and reasons with; 1.85 is a value we derive from θ.**

**Vocab:** *weight* = peso · *bias* = sesgo · *sigmoid* = sigmoide (función en forma de S) · *to squash* = aplastar/comprimir · *to solve for x* = despejar x.

## Connections

- Next: [[02-datalake-vs-data-warehouse]] - where the data ML needs comes from.
- The "parameters θ" come back across the whole roadmap: they're literally what gets adjusted in neural networks and even in LLM fine-tuning.
