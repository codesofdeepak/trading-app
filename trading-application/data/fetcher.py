import pandas as pd

def fetch_stock(symbol, years=5):
    url = f"https://stooq.pl/q/d/l/?s={symbol.lower()}&i=d"
    df = pd.read_csv(url)

    # ---- FIX DATE COLUMN SAFELY ----
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
    elif "date" in df.columns:
        df.rename(columns={"date": "Date"}, inplace=True)
        df["Date"] = pd.to_datetime(df["Date"])
    else:
        # Sometimes Date is index
        df.reset_index(inplace=True)
        if "Date" not in df.columns:
            raise ValueError("Date column not found in data source")

    # ---- SORT & TRIM ----
    df = df.sort_values("Date")
    df = df.tail(252 * years)

    # ---- ENSURE NUMERIC ----
    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df
