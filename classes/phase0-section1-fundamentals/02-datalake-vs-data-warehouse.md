# P2 - Data Lake vs. Data Warehouse (and its effect on data wrangling)

> **Phase 0 · Section I · Question 2** - Mode 1 (three-level explanation)
> **Status**: seen - 2026-07-16
> **Workshop case**: a retail multinational centralizes ALL its sources (web logs, in-store purchases, IoT inventory sensors, social media) into a corporate **data lake** before training demand-prediction models.
> **Runnable code**: `02_datalake.py`

---

## Level 1 - The analogy (a developer's world)

You already know the **data warehouse** even if not by name: it's basically a big, strict **relational database** (think PostgreSQL). Before you can insert anything, you must define the table schema — columns, types, constraints. Only clean, structured, tabular data gets in. Everything is organized *before* storage.

> **Analogy - the library vs. the warehouse:**
> - A **data warehouse** is a *library*: everything is a book, catalogued, indexed, on the right shelf. Beautifully organized — but it only accepts books. Try to store a video, a raw sensor stream, or a pile of tweets? Doesn't fit.
> - A **data lake** is a *giant warehouse*: you back the truck up and dump *everything* raw — books, videos, boxes, loose parts — in whatever format it arrives. You organize it later, *when* you actually need something.

The retail case has web logs (JSON), store sales (tables), IoT sensors (raw streams), social media (text/images). A warehouse would **reject or mangle** most of that. A lake **swallows it all, raw**.

**The one-line difference to memorize:**

| | Data Warehouse | Data Lake |
|---|---|---|
| When is structure defined? | **Before** storing (*schema-on-write*) | **When** reading (*schema-on-read*) |
| Data types | Structured only (tables) | Structured + semi-structured + unstructured (JSON, logs, images, video, audio) |
| Cost at scale | Higher | Cheaper (raw object storage) |
| Data kept | Cleaned/aggregated | **Raw**, full detail preserved |
| Best for | Business reports / BI | **AI/ML** and exploratory work |

**Vocab:** *warehouse* = bodega/almacén · *schema* = esquema · *raw* = crudo/sin procesar · *to dump* = volcar/tirar.

---

## Level 2 - How it works technically

Two acronyms capture the whole difference:

- **Data Warehouse = ETL** → *Extract, Transform, Load*. You **transform (clean/structure) BEFORE loading**. Structure is mandatory up front. This is **schema-on-write**.
- **Data Lake = ELT** → *Extract, Load, Transform*. You **load raw first, transform later** — only when a specific use needs it. This is **schema-on-read**.

Why schema-on-read is a superpower for AI:
1. **You don't need to know the questions in advance.** Warehouses force you to decide the schema (and thus what analyses are possible) before storing. ML is exploratory — you often discover which features matter *after* looking at raw data.
2. **Raw detail is preserved.** A warehouse might store "total daily sales"; a lake keeps every individual transaction. ML models can find signal in fine-grained detail that aggregation would have destroyed.
3. **It handles unstructured data** — the images, text, and sensor streams that modern ML (deep learning, LLMs) feeds on. Warehouses can't.
4. **Cheap storage** (Parquet/JSON/Avro files on S3, ADLS, GCS) lets you keep everything, cheaply, for years.

### The catch — this is the part the exam wants

Schema-on-read doesn't delete the cleanup work — it **defers it and dumps it on you** at the data-preparation stage. Because the lake stores everything raw and heterogeneous, the **data wrangling** phase becomes heavier and more critical:

- You must parse many formats, join mismatched sources, and handle missing/dirty values *yourself*, at read time.
- Without discipline and metadata/governance, a data lake rots into a **"data swamp"** — a dumping ground nobody can find anything in or trust.

> **The trade-off in one sentence:** a warehouse pays the organization cost *up front* (rigid but tidy); a lake pays it *later*, during wrangling (flexible but you own the mess).

**Vocab:** *data wrangling* = preparación/limpieza de datos · *to defer* = posponer · *data swamp* = pantano de datos · *governance* = gobernanza.

---

## Level 3 - Code

Simulate a lake: three raw sources in three formats. We impose structure **at read time** (schema-on-read) and wrangle them into one training table. Full runnable file: `02_datalake.py`.

```python
import io, json
import pandas as pd

# --- THE "LAKE": three raw sources, three formats (normally files on S3/GCS) ---
RAW_SALES_CSV = "product_id,units,store\n101,3,cali-norte\n102,1,cali-sur\n101,5,cali-norte\n"
RAW_WEB_LOGS_JSON = '[{"product":101,"event":"view"},{"product":101,"event":"view"},{"product":102,"event":"add_to_cart"}]'
RAW_IOT_SENSORS = "101 ; 12\n102 ;\n103 ; 40\n"   # messy: missing value on 102

# --- SCHEMA-ON-READ: give structure to each raw source only when we read it ---
sales = pd.read_csv(io.StringIO(RAW_SALES_CSV)).groupby("product_id")["units"].sum()

events = pd.DataFrame(json.loads(RAW_WEB_LOGS_JSON))
views = events[events["event"] == "view"].groupby("product")["event"].count()

# Parse the dirty sensor text by hand, handling the missing reading gracefully:
rows = []
for line in RAW_IOT_SENSORS.strip().splitlines():
    pid, _, val = line.partition(";")
    rows.append((int(pid.strip()), int(val.strip()) if val.strip() else None))
stock = pd.Series(dict(rows))

# Join 3 heterogeneous sources into ONE table ready to train a demand model:
table = pd.concat([sales, views, stock], axis=1)
print(table)
```

Output:
```
     units_sold  web_views  stock
101           8          2   12.0
102           1          0    NaN     <- missing sensor value survived as NaN, no crash
103           0          1   40.0
```

The point: nothing was cleaned *before* storage. All three formats sat raw in the "lake"; we did the parsing, joining, and missing-value handling **ourselves, at read time** — that's the wrangling burden the lake shifts onto you. And product 101 kept its full detail across all three sources.

> We use `pandas` because it's the standard tool for exactly this tabular wrangling — reading heterogeneous formats, `groupby`, joins, and missing-value handling in a few lines.

---

## When to use each in production

- **Data Warehouse**: stable, structured data for **business intelligence / reporting** — dashboards, monthly KPIs, finance. Schema is known and rarely changes.
- **Data Lake**: **AI/ML and exploratory analytics**, especially with varied/unstructured data (images, text, logs, IoT). When you want to keep raw data and decide later how to use it.
- **In real companies**: often **both** (a "lakehouse" architecture, e.g. Databricks/Delta Lake) — lake for raw + ML, warehouse-style layer on top for clean reporting.

---

## Reflection questions

1. In your own words: why does a data lake make the **data wrangling phase heavier** than a data warehouse does? (Where did the cleanup work go?)
2. A team stores raw data in a lake for two years with no metadata, no naming rules, no documentation. What do they end up with, and what's the term for it?

## Connections

- Previous: [[01-paradigma-ml-vs-programacion-tradicional]] - ML needs (data + answers); the lake is *where that data lives*.
- Next: [[03-data-leakage]] - once you're wrangling data, the #1 methodology trap that silently ruins models.
- The wrangling skills here get formalized in **Phase 1** (pandas/sklearn pipelines).
