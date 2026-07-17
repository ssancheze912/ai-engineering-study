# Glossary — English + ML terms

Running list built as we study. Two parts: **technical terms** (ML vocabulary in EN↔ES)
and **confusables** (everyday English word-pairs the student has mixed up).

Review tip: cover the right column and try to recall it from the left.

---

## Technical terms (ML)

| English | Español | Note |
|---|---|---|
| machine learning | aprendizaje automático | learn rules from data instead of hand-coding them |
| rule-based | basado en reglas | the traditional `if/else` approach |
| threshold | umbral | the value where a decision flips |
| decision boundary | frontera de decisión | the line/surface separating classes |
| hyperplane | hiperplano | a boundary in many dimensions |
| feature | característica / variable de entrada | the input `x` |
| label | etiqueta | the true answer `y` |
| parameter | parámetro | `θ` — the "dials" the model learns |
| weight | peso | `w` — how strongly an input pushes the decision |
| bias | sesgo / término independiente | `b` — a constant offset |
| prediction | predicción | `ŷ` (y-hat) — the model's output/guess |
| loss (function) | pérdida / función de error | how wrong the prediction is |
| linear score | puntaje lineal | `z = w·x + b`, before the sigmoid (a.k.a. **logit**) |
| sigmoid | sigmoide | squashes `z` into a probability 0–1 |
| to squash | aplastar / comprimir | e.g. sigmoid squashes any number into [0,1] |
| inference | inferencia | using a trained model to predict |
| to converge | converger / estabilizarse | training stops meaningfully improving |
| plateau | meseta | the flat part of the loss curve |
| stopping criteria | criterios de parada | rules that end training (`tol`, `max_iter`) |
| learning rate | tasa de aprendizaje | how big each nudge to `θ` is |
| data warehouse | almacén de datos | structured DB, schema-on-write |
| data lake | lago de datos | raw storage, schema-on-read |
| schema-on-read / -write | esquema al leer / al escribir | when structure is imposed |
| data wrangling | preparación / limpieza de datos | parsing, joining, cleaning raw data |
| data swamp | pantano de datos | an ungoverned, unusable data lake |
| governance | gobernanza | rules/metadata keeping data usable |
| raw | crudo / sin procesar | data as it arrived, uncleaned |

## Confusables (everyday English)

| Words | Difference | ES |
|---|---|---|
| **score** vs **scope** | score = a number/rating · scope = reach/extent | puntaje vs alcance |
| **nudge** vs **adjust** | nudge = tiny gentle change · adjust = any change (neutral) | empujoncito vs ajustar |
| **can** vs **cannot** | opposite meaning — watch this in ML sentences! | puede vs no puede |
| **to tweak** | small careful adjustment (common: "tweak the hyperparameters") | ajustar finamente |

## Handy verbs you'll keep seeing

| English | Español |
|---|---|
| to plug in (a value) | sustituir / reemplazar un valor |
| to solve for x | despejar x |
| to fit (a model) | ajustar / entrenar un modelo |
| to deploy | desplegar (poner en producción) |
| to flip | invertir / cambiar |
| to defer | posponer |
