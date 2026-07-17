"""P1 - The Machine Learning paradigm vs. traditional programming.

Same problem (does the signal cross a threshold?) solved both ways.
The key thing: notice WHO defines the rule.

Run:      python 01_paradigma_ml.py   (use the project .venv)
Requires: pip install numpy scikit-learn
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

# --- Simulated data: a "signal" reduced to 1 feature (peak amplitude) ---
# In reality this would be hundreds of features per ECG; here 1 to keep it clear.
amplitudes = np.array([0.8, 1.2, 0.9, 2.1, 2.5, 1.1, 2.8, 0.7, 2.3, 1.0]).reshape(-1, 1)
labels = np.array([0, 0, 0, 1, 1, 0, 1, 0, 1, 0])  # 1 = arrhythmia


# ========== APPROACH 1: TRADITIONAL PROGRAMMING ==========
def traditional_classifier(amp):
    # I, the human, decide the rule and the threshold. Fragile: why 1.5 and not 1.6?
    return 1 if amp > 1.5 else 0  # <-- the "knowledge" was hand-coded by me


# ========== APPROACH 2: MACHINE LEARNING ==========
def train_model(X, y):
    # I do NOT tell it the threshold. I give it examples and let it discover one.
    model = LogisticRegression()
    model.fit(X, y)  # <-- this is where it "learns" the parameters theta
    return model


def learned_threshold(model):
    # Reconstruct the boundary the machine found on its own (where prob. crosses 0.5)
    w = model.coef_[0][0]  # learned weight
    b = model.intercept_[0]  # learned bias
    return -b / w


def demo():
    preds_traditional = [traditional_classifier(a[0]) for a in amplitudes]

    model = train_model(amplitudes, labels)
    preds_ml = model.predict(amplitudes)

    print(f"Threshold the machine discovered on its own: {learned_threshold(model):.2f}")
    print("Traditional (rule-based) predictions:", preds_traditional)
    print("ML (learned) predictions:            ", preds_ml.tolist())
    print("Expected (true) labels:              ", labels.tolist())

    # The model should reproduce the pattern we taught it in this trivial case.
    assert preds_ml.tolist() == labels.tolist(), "the model did not learn the pattern"
    print("OK: the model learned the pattern without us giving it the threshold.")


if __name__ == "__main__":
    demo()
