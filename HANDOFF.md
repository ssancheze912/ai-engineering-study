# HANDOFF — AI Engineering Study Roadmap

> Persistent context file across sessions. Every time we study something, update
> the **Progress log** (at the very bottom). When starting a session, read this
> file to resume without losing context.

---

## 1. Student profile

- **Who**: Systems Engineering student + developer with hands-on experience (APIs, solid programming).
- **New to**: AI/ML in a structured way (formal theory).
- **Edge**: Uses Claude daily → practical intuition about LLMs, though without the formal theory.
- **Goal**: Design, build, and **deploy** real AI applications — not just consume third-party APIs.
- **Learning style**: concrete → abstract. Analogy → technique → real code. No empty definitions.
- **Time**: irregular (student + work). Each session must be valuable on its own.
- **Language goal**: practicing **English** alongside ML (see Section 4c).

## 2. Study modes (quick reference)

1. Explain a concept (3 levels: analogy → technique → Python code)
2. Practice with exercises
3. Guided project
4. Quick question
5. Learning roadmap
6. Review and assessment

## 3. Target stack

`pandas · numpy · scikit-learn · matplotlib/seaborn · PyTorch · HuggingFace · LangChain · Anthropic/OpenAI APIs · SQL/PostgreSQL · vector DBs · MLflow · Docker · FastAPI`

---

## 4. The roadmap (7 phases)

Progression: **ML fundamentals → deep learning → LLMs → RAG → agents → production**.
Check `[x]` when you **master** a topic (not just read it — master = able to implement it).

### PHASE 0 — Classic ML fundamentals (THE WORKSHOP) ⬅️ CURRENT PRIORITY
Non-negotiable base. Everything else rests on this. Mapped 1:1 to review workshop #2.

**I. Methodology and diagnosis**
- [x] ML paradigm vs. traditional programming (why data > rules) — *P1* ✅ mastered
- [ ] Data lake vs. data warehouse and its effect on data wrangling — *P2*
- [ ] Data leakage — normalizing before the split — *P3*
- [ ] Overfitting: what happens to the decision boundary + how to detect it — *P4*
- [ ] Learning curves: diagnosing bias vs. variance — *P5*
- [ ] Bias-Variance tradeoff (the seesaw) — *P6*

**II. Supervised + hyperparameters**
- [ ] Linear vs. polynomial regression; danger of high degree — *P7*
- [ ] Multivariable regression and multicollinearity (Beta coefficients) — *P8*
- [ ] SVM: hard margin vs. soft margin — *P9*
- [ ] SVM: the C hyperparameter (C→∞) — *P10*
- [ ] SVM: the Kernel Trick (circle vs. ring) — *P11*
- [ ] MLP: why non-linear activations are mandatory — *P12*
- [ ] Network hyperparameters: learning rate, neurons, epochs — *P13*
- [ ] Case: polynomial regression vs. SVM-RBF (noisy data) — *P14*
- [ ] Case: Ridge/Lasso vs. deep network (explainability vs. black box) — *P15*
- [ ] L1 (Lasso) vs. L2 (Ridge) regularization; feature selection — *P16*
- [ ] Vanishing gradient (Sigmoid) and why ReLU mitigates it — *P17*
- [ ] Grid Search vs. Random Search — *P18*

**III. Unsupervised**
- [ ] K-Means: the Elbow Method (WCSS/inertia), why not K→inertia 0 — *P19*
- [ ] K-Means: sensitivity to scale and initialization; K-Means++ — *P20*
- [ ] Agglomerative hierarchical clustering + dendrogram; computational cost — *P21*
- [ ] DBSCAN: eps/min_samples, arbitrary shapes, native outliers — *P22*
- [ ] Apriori: Support, Confidence, Lift (Lift < 1) — *P23*
- [ ] Case: K-Means vs. DBSCAN (dengue outbreaks) — *P24*
- [ ] Linkage criteria: single/complete/Ward; chaining — *P25*

**IV. Metrics and evaluation**
- [ ] MAE vs. RMSE (why RMSE punishes outliers) — *P26*
- [ ] R²: interpreting variance; negative R² — *P27*
- [ ] MAE vs. RMSE with outliers (robustness) — *P28*
- [ ] Regression vs. classification metrics (confusion matrix, F1) — *P29*
- [ ] Integrated case: model selection by generalization — *P30*

### PHASE 1 — End-to-end Data Science toolkit
- [ ] pandas/numpy: manipulation, vectorization, groupby
- [ ] Full sklearn pipeline (fit/transform, `Pipeline`, `ColumnTransformer`)
- [ ] Preprocessing without leakage (fit on train only)
- [ ] EDA + visualization (matplotlib/seaborn)
- [ ] Cross-validation, `GridSearchCV`/`RandomizedSearchCV` in practice
- **Suggested project**: a complete classifier or regressor on a real dataset, properly evaluated.

### PHASE 2 — Deep Learning with PyTorch
- [ ] Tensors, autograd, the manual training loop
- [ ] MLP from scratch → layers, loss, optimizer (SGD, Adam)
- [ ] Modern regularization (dropout, batch norm, weight decay)
- [ ] Convolutional networks (vision) — intuition
- [ ] Overfitting/early stopping in real practice
- **Suggested project**: a PyTorch neural net for a workshop problem (e.g. fault classification).

### PHASE 3 — NLP, Transformers, and LLMs
- [ ] Embeddings and text representation
- [ ] Transformer architecture (attention) — solid intuition
- [ ] HuggingFace: using pretrained models
- [ ] Generation parameters (temperature, top-p, top-k)
- [ ] Fine-tuning (SFT) — when to and when not to
- [ ] Bi-encoders vs. cross-encoders (foundation for RAG)
- **Suggested project**: a text classifier with a fine-tuned HF model.

### PHASE 4 — RAG (Retrieval Augmented Generation)
- [ ] What problem RAG solves; RAG vs. fine-tuning
- [ ] Chunking, embeddings, retrieval
- [ ] Vector DBs (local ChromaDB → Pinecone/Weaviate)
- [ ] The main RAG architecture variants
- **Suggested project**: RAG over your own documents (e.g. these study notes).

### PHASE 5 — AI Agents, Function Calling, and MCP
- [ ] Function calling / tool use (foundation)
- [ ] Agent design and architecture
- [ ] Model Context Protocol (MCP): what it is and how to integrate it
- [ ] Multi-agent systems
- **Suggested project**: an agent with real tools (e.g. query an API + reasoning).

### PHASE 6 — MLOps / LLMOps and deployment
- [ ] Structure of a production-ready ML project
- [ ] MLflow: versioning experiments and models
- [ ] FastAPI: serving a model as an API
- [ ] Docker: packaging the service
- [ ] Monitoring and maintenance in production
- **Final project**: deploy one of the previous projects as a dockerized API.

---

## 4b. Study material (`classes/` folder)

Each topic is saved as a standalone `.md` in `classes/phaseX-sectionY-topic/`,
numbered in the workshop order. File structure:
analogy → technique → code → when to use it → reflection questions → connections `[[...]]`.

**LANGUAGE: lessons, code, and teaching in ENGLISH** (the student practices ML + English at once).
Each lesson includes a small technical vocabulary section EN↔ES.
Each topic's code lives in a separate runnable `.py` next to the `.md`.

**ENVIRONMENT: use the project `.venv/` (Python 3.12)**, NOT the global `python` (which is 3.6, no sklearn).
Run with: `./.venv/Scripts/python.exe <script>`. Already installed: numpy, scikit-learn, pandas.

**Phase 0 · Section I index:**
- [x] `classes/phase0-section1-fundamentals/01-paradigma-ml-vs-programacion-tradicional.md` — P1 ✅
- [x] `classes/phase0-section1-fundamentals/02-datalake-vs-data-warehouse.md` — P2 (seen)

## 4c. English learning (active support)

The student is learning English at the same time as ML. How we support it:
- **Teach in English**, plain and clear — flag any useful term.
- **Gently correct** the student's English in each message: quote what they wrote, give the natural version, explain the fix in one line. Keep it short so it never blocks the ML content.
- **Vocabulary**: every lesson ends with an EN↔ES vocab block; recurring/technical words also accumulate in `GLOSSARY.md`.
- **Confused-words focus**: track pairs the student mixes up (e.g. score/scope, nudge/adjust, can/cannot) — these go in `GLOSSARY.md` under "Confusables".
- Corrections are a feature, not an interruption: the student explicitly asked for MORE English help (2026-07-17).

## 5. Decisions and context notes

- Phase 0 = the workshop. **No imminent exam** → focus on deep mastery, not a rushed review.
- Ridge/Lasso, SVM, and clustering appear in the workshop but are deepened in Phase 1.
- PyTorch is the chosen framework (not TensorFlow), by student preference.
- Start RAG/agents only after a minimal Phase 2 — without an embeddings foundation, RAG is black magic.
- **GitHub**: public repo `ssancheze912/ai-engineering-study`. `.venv/` is gitignored. Push after each finished topic.

## 6. Progress log

> Format: `DATE — topic — mode — status (seen/practicing/mastered) — note`

- 2026-07-16 — Roadmap created and workshop mapped to Phase 0 — Mode 5 — initial setup.
- 2026-07-16 — No imminent exam → mastery focus. Starting Section I, P1 (ML paradigm) — Mode 1.
- 2026-07-16 — P1 MASTERED (theta=dials/params, ŷ=output, boundary). Switched to English. venv 3.12 ready. Starting P2 (Data lake).
- 2026-07-17 — P1 deep-dives: sigmoid, z (linear score), full train/predict workflow, convergence (saved in P1 appendix). P2 taught (seen), awaiting reflection answers. Public GitHub repo created. Handoff translated to English + English-learning support formalized.

## 7. Next step

- Answer P2's two reflection questions, then move to **P3 (Data Leakage)**.
- Work Phase 0 in thematic blocks, not question-by-question.
- Optional pending: save the training/prediction workflow diagram + convergence explanation as their own reference files.
