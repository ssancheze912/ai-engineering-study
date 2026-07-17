# HANDOFF — Ruta de estudio AI Engineering

> Archivo de contexto persistente entre sesiones. Cada vez que estudiemos algo,
> se actualiza el **Log de progreso** (abajo del todo). Al empezar una sesión,
> lee este archivo para retomar sin perder contexto.

---

## 1. Perfil del estudiante

- **Quién**: Estudiante de Ing. de Sistemas + developer con experiencia práctica (APIs, programación sólida).
- **Nuevo en**: IA/ML de forma estructurada (teoría formal).
- **Ventaja**: Usa Claude a diario → intuición práctica de LLMs, aunque sin base teórica.
- **Meta**: Diseñar, construir y **desplegar** aplicaciones reales con IA — no solo consumir APIs.
- **Estilo de aprendizaje**: concreto → abstracto. Analogía → técnica → código real. Nada de definiciones vacías.
- **Tiempo**: irregular (estudiante + trabajo). Cada sesión debe valer por sí sola.

## 2. Modos de estudio (referencia rápida)

1. Explicar concepto (3 niveles: analogía → técnica → código Python)
2. Práctica con ejercicios
3. Proyecto guiado
4. Pregunta rápida
5. Ruta de aprendizaje
6. Repaso y evaluación

## 3. Stack objetivo

`pandas · numpy · scikit-learn · matplotlib/seaborn · PyTorch · HuggingFace · LangChain · APIs Anthropic/OpenAI · SQL/PostgreSQL · vector DBs · MLflow · Docker · FastAPI`

---

## 4. La ruta (7 fases)

Progresión: **fundamentos ML → deep learning → LLMs → RAG → agentes → producción**.
Marca `[x]` cuando domines un tema (no solo cuando lo leas — dominar = poder implementarlo).

### FASE 0 — Fundamentos ML clásico (EL TALLER) ⬅️ PRIORIDAD ACTUAL
Base innegociable. Todo lo demás se apoya aquí. Mapeado 1:1 con el taller de repaso #2.

**I. Metodología y diagnóstico**
- [x] Paradigma ML vs. programación tradicional (por qué datos > reglas) — *P1* ✅ dominado
- [ ] Datalake vs. data warehouse y su efecto en data wrangling — *P2*
- [ ] Data leakage (fuga de datos) — normalizar antes de split — *P3*
- [ ] Overfitting: qué pasa con la frontera de decisión + cómo detectarlo — *P4*
- [ ] Curvas de aprendizaje: diagnóstico bias vs. varianza — *P5*
- [ ] Bias-Variance tradeoff (el balancín) — *P6*

**II. Supervisado + hiperparámetros**
- [ ] Regresión lineal vs. polinómica; peligro de grado alto — *P7*
- [ ] Regresión multivariable y multicolinealidad (coeficientes Beta) — *P8*
- [ ] SVM: margen duro vs. blando — *P9*
- [ ] SVM: hiperparámetro C (C→∞) — *P10*
- [ ] SVM: Kernel Trick (círculo vs. anillo) — *P11*
- [ ] MLP: por qué son obligatorias las activaciones no lineales — *P12*
- [ ] Hiperparámetros de red: learning rate, neuronas, epochs — *P13*
- [ ] Caso: Regresión polinómica vs. SVM-RBF (datos ruidosos) — *P14*
- [ ] Caso: Ridge/Lasso vs. red profunda (explicabilidad vs. caja negra) — *P15*
- [ ] Regularización L1 (Lasso) vs. L2 (Ridge); selección de variables — *P16*
- [ ] Vanishing gradient (Sigmoide) y por qué ReLU lo mitiga — *P17*
- [ ] Grid Search vs. Random Search — *P18*

**III. No supervisado**
- [ ] K-Means: método del codo (WCSS/inercia), por qué no K→inercia 0 — *P19*
- [ ] K-Means: sensibilidad a escala e inicialización; K-Means++ — *P20*
- [ ] Clustering jerárquico aglomerativo + dendrograma; costo computacional — *P21*
- [ ] DBSCAN: eps/min_samples, formas arbitrarias, outliers nativos — *P22*
- [ ] Apriori: Support, Confidence, Lift (Lift < 1) — *P23*
- [ ] Caso: K-Means vs. DBSCAN (brotes de dengue) — *P24*
- [ ] Criterios de linkage: single/complete/Ward; encadenamiento — *P25*

**IV. Métricas y evaluación**
- [ ] MAE vs. RMSE (por qué RMSE castiga outliers) — *P26*
- [ ] R²: interpretación de varianza; R² negativo — *P27*
- [ ] MAE vs. RMSE frente a outliers (robustez) — *P28*
- [ ] Métricas regresión vs. clasificación (matriz de confusión, F1) — *P29*
- [ ] Caso integral: selección de modelo por generalización — *P30*

### FASE 1 — Toolkit de Data Science end-to-end
- [ ] pandas/numpy: manipulación, vectorización, groupby
- [ ] Pipeline sklearn completo (fit/transform, `Pipeline`, `ColumnTransformer`)
- [ ] Preprocesamiento sin leakage (fit solo en train)
- [ ] EDA + visualización (matplotlib/seaborn)
- [ ] Cross-validation, `GridSearchCV`/`RandomizedSearchCV` en la práctica
- **Proyecto sugerido**: clasificador o regresor completo con dataset real, evaluado bien.

### FASE 2 — Deep Learning con PyTorch
- [ ] Tensores, autograd, el bucle de entrenamiento manual
- [ ] MLP desde cero → capas, loss, optimizer (SGD, Adam)
- [ ] Regularización moderna (dropout, batch norm, weight decay)
- [ ] Redes convolucionales (visión) — intuición
- [ ] Overfitting/early stopping en la práctica real
- **Proyecto sugerido**: red neuronal en PyTorch para un problema del taller (ej. clasificación de fallas).

### FASE 3 — NLP, Transformers y LLMs
- [ ] Embeddings y representación de texto
- [ ] Arquitectura Transformer (attention) — intuición sólida
- [ ] HuggingFace: usar modelos preentrenados
- [ ] Parámetros de generación (temperatura, top-p, top-k)
- [ ] Fine-tuning (SFT) — cuándo sí, cuándo no
- [ ] Bi-encoders vs. cross-encoders (base para RAG)
- **Proyecto sugerido**: clasificador de texto con un modelo HF fine-tuneado.

### FASE 4 — RAG (Retrieval Augmented Generation)
- [ ] Qué problema resuelve RAG; RAG vs. fine-tuning
- [ ] Chunking, embeddings, retrieval
- [ ] Vector DBs (ChromaDB local → Pinecone/Weaviate)
- [ ] Las variantes principales de arquitectura RAG
- **Proyecto sugerido**: RAG sobre tus propios documentos (ej. estos apuntes de estudio).

### FASE 5 — AI Agents, Function Calling y MCP
- [ ] Function calling / tool use (base)
- [ ] Diseño y arquitectura de un agente
- [ ] Model Context Protocol (MCP): qué es y cómo integrarlo
- [ ] Sistemas multi-agente
- **Proyecto sugerido**: agente con herramientas reales (ej. consulta a una API + razonamiento).

### FASE 6 — MLOps / LLMOps y despliegue
- [ ] Estructura de proyecto ML listo para producción
- [ ] MLflow: versionado de experimentos y modelos
- [ ] FastAPI: servir un modelo como API
- [ ] Docker: empaquetar el servicio
- [ ] Monitoreo y mantenimiento en producción
- **Proyecto final**: desplegar uno de los proyectos anteriores como API dockerizada.

---

## 4b. Material de estudio (carpeta `clases/`)

Cada tema se guarda como un `.md` independiente en `classes/phaseX-sectionY-tema/`,
numerado según el orden del taller. Estructura de cada archivo:
analogía → técnica → código → cuándo usarlo → preguntas de reflexión → conexiones `[[...]]`.

**IDIOMA: clases, código y enseñanza en INGLÉS** (el estudiante practica ML + inglés a la vez).
Cada clase incluye una mini sección de vocabulario técnico ES↔EN.
El código de cada tema va en un `.py` ejecutable aparte, junto al `.md`.

**ENTORNO: usar `.venv/` del proyecto (Python 3.12)**, NO el `python` global (que es 3.6 sin sklearn).
Ejecutar: `./.venv/Scripts/python.exe <script>`. Ya instalados: numpy, scikit-learn.

**Índice Fase 0 · Sección I:**
- [x] `classes/phase0-section1-fundamentals/01-paradigma-ml-vs-programacion-tradicional.md` — P1 ✅
- [x] `classes/phase0-section1-fundamentals/02-datalake-vs-data-warehouse.md` — P2 (visto)

## 5. Decisiones y notas de contexto

- La Fase 0 = el taller. **No hay examen inminente** → enfoque en dominio profundo, no repaso a las carreras.
- Ridge/Lasso, SVM y clustering ya aparecen en el taller pero se profundizan en Fase 1.
- PyTorch es el framework elegido (no TensorFlow) por preferencia del estudiante.
- Empezar RAG/agentes solo tras tener Fase 2 mínima — sin base de embeddings, RAG es magia negra.

## 6. Log de progreso

> Formato: `FECHA — tema — modo — estado (visto/en práctica/dominado) — nota`

- 2026-07-16 — Ruta creada y taller mapeado a Fase 0 — Modo 5 — setup inicial.
- 2026-07-16 — Sin examen inminente → enfoque dominio. Iniciando Sección I, P1 (paradigma ML) — Modo 1.
- 2026-07-16 — P1 DOMINADO (theta=dials/params, ŷ=output, boundary). Cambio a inglés. venv 3.12 listo. Iniciando P2 (Datalake).

## 7. Próximo paso

**Pendiente de confirmar**: fecha del parcial (define cuánto comprimimos la Fase 0).
Arrancar la Fase 0 por bloques temáticos, no pregunta por pregunta — empezando por
**Sección I** (metodología), que es el marco mental de todo lo demás.
