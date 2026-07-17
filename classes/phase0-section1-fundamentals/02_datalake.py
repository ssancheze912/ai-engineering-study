"""P2 - Data Lake vs. Data Warehouse: schema-on-read in practice.

A retail company dumps RAW, heterogeneous sources into a "lake":
  - sales.csv        (structured: physical store purchases)
  - web_logs.json    (semi-structured: website events)
  - iot_sensors.txt  (messy: inventory sensor readings, dirty)

The warehouse would force ONE clean schema BEFORE storing (schema-on-write).
The lake stores everything raw NOW and we impose structure WHEN we read it,
during data wrangling (schema-on-read). This script simulates that wrangling.

Run:      ./.venv/Scripts/python.exe 02_datalake.py
Requires: pandas
"""
import io
import json

import pandas as pd

# ============================================================
# THE "LAKE": three raw sources, three different formats.
# In reality these are files/objects in cloud storage (S3, ADLS, GCS).
# Here we inline them as strings to keep the lesson self-contained.
# ============================================================

RAW_SALES_CSV = """product_id,units,store
101,3,cali-norte
102,1,cali-sur
101,5,cali-norte
"""

RAW_WEB_LOGS_JSON = """
[
  {"product": 101, "event": "view"},
  {"product": 101, "event": "view"},
  {"product": 103, "event": "view"},
  {"product": 102, "event": "add_to_cart"}
]
"""

# Messy on purpose: inconsistent spacing, a missing value, a header-less format.
RAW_IOT_SENSORS = """101 ; 12
102 ;
103 ; 40
"""


# ============================================================
# SCHEMA-ON-READ: we give structure to each raw source at read time.
# This is the data-wrangling burden the lake shifts onto us.
# ============================================================

def read_sales(raw_csv):
    df = pd.read_csv(io.StringIO(raw_csv))
    return df.groupby("product_id")["units"].sum().rename("units_sold")


def read_web_views(raw_json):
    events = json.loads(raw_json)
    df = pd.DataFrame(events)
    views = df[df["event"] == "view"]
    return views.groupby("product")["event"].count().rename("web_views")


def read_iot_stock(raw_txt):
    rows = []
    for line in raw_txt.strip().splitlines():
        pid, _, value = line.partition(";")
        value = value.strip()
        # Handle the missing sensor reading instead of crashing.
        stock = int(value) if value else None
        rows.append((int(pid.strip()), stock))
    return pd.Series(dict(rows), name="stock").rename_axis("product_id")


def build_training_table():
    sales = read_sales(RAW_SALES_CSV)
    views = read_web_views(RAW_WEB_LOGS_JSON)
    stock = read_iot_stock(RAW_IOT_SENSORS)

    # Join the three sources into ONE table ready to train a demand model.
    table = pd.concat([sales, views, stock], axis=1)
    table["units_sold"] = table["units_sold"].fillna(0).astype(int)
    table["web_views"] = table["web_views"].fillna(0).astype(int)
    return table


def demo():
    table = build_training_table()
    print("Unified training table (schema imposed at read time):")
    print(table)

    # Product 101 appears in ALL three raw sources -> the lake preserved detail
    # a pre-aggregated warehouse might have thrown away.
    assert table.loc[101, "units_sold"] == 8, "sales join wrong"
    assert table.loc[101, "web_views"] == 2, "web view join wrong"
    # The missing IoT reading survived as NaN instead of crashing the pipeline.
    assert pd.isna(table.loc[102, "stock"]), "missing sensor value not handled"
    print("\nOK: 3 raw formats wrangled into 1 clean table; missing value handled.")


if __name__ == "__main__":
    demo()
