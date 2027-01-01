"""Fundamental-Anreicherung für die RS-Liste.

Läuft nach relative-strength.py. Nimmt alle Titel aus output/rs_stocks.csv mit
Perzentil >= FUNDAMENTALS_MIN_PERCENTILE (config.yaml, Standard 80) plus
FUNDAMENTALS_EXTRA_TICKERS und schreibt output/rs_fundamentals.csv mit:

- Größe/Handelbarkeit: Marktkapitalisierung, Ø-Dollarvolumen 50 Tage
- Trend: Abstand zu SMA50/SMA200, Steigung der SMA200 über 20 Tage
  (aus data/price_history.json, also ohne zusätzliche Abfragen)
- Bewertung/Wachstum: Forward-KGV, erwartetes EPS-Wachstum laufendes und nächstes Jahr
- Umsatz und Gewinn im letzten gemeldeten Quartal gegen das Vorjahresquartal, dazu
  erwartetes Umsatzwachstum laufendes und nächstes Jahr
- Revisionen: Änderung der EPS-Schätzung (laufendes und nächstes Jahr) über 30 und
  90 Tage, Zahl der Hoch-/Herabstufungen in 30 Tagen

Pro Ticker zwei Yahoo-Abfragen (info, earningsTrend). Fehler bei einzelnen Titeln
werden in der Spalte Status vermerkt, der Lauf bricht nicht ab.
"""

import json
import os
import sys
import time

import pandas as pd
import yaml
import yfinance as yf

DIR = os.path.dirname(os.path.realpath(__file__))
RS_FILE = os.path.join(DIR, "output", "rs_stocks.csv")
PRICE_FILE = os.path.join(DIR, "data", "price_history.json")
OUT_FILE = os.path.join(DIR, "output", "rs_fundamentals.csv")


def load_config():
    try:
        with open(os.path.join(DIR, "config.yaml"), encoding="utf-8") as fp:
            return yaml.safe_load(fp) or {}
    except FileNotFoundError:
        return {}


def pct(a, b):
    if a is None or b in (None, 0) or pd.isna(a) or pd.isna(b):
        return None
    return round((a / b - 1) * 100, 2)


def technicals(candles):
    """Kennzahlen aus den bereits geladenen Tageskerzen."""
    if not candles:
        return {}
    df = pd.DataFrame(candles).dropna(subset=["close"])
    if df.empty:
        return {}
    close = df["close"].astype(float)
    vol = df["volume"].astype(float)
    last = close.iloc[-1]
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    out = {
        "Close": round(last, 2),
        "PriceDate": pd.to_datetime(df["datetime"].iloc[-1], unit="s").date().isoformat(),
        "AvgDollarVol50_M": round((close * vol).tail(50).mean() / 1e6, 1),
        "PctVsSMA50": pct(last, sma50.iloc[-1]),
        "PctVsSMA200": pct(last, sma200.iloc[-1]),
        "SMA200Slope20d_Pct": pct(sma200.iloc[-1], sma200.iloc[-21]) if len(sma200) > 220 else None,
        "PctFrom52wHigh": pct(last, close.tail(252).max()),
        "SMA50": round(sma50.iloc[-1], 2) if not pd.isna(sma50.iloc[-1]) else None,
        "SMA200": round(sma200.iloc[-1], 2) if not pd.isna(sma200.iloc[-1]) else None,
        "Below50Streak": streak(close < sma50),
        "Below200Streak": streak(close < sma200),
    }
    return out


def streak(mask):
    """Zahl der letzten Schlusskurse in Folge, für die mask wahr ist."""
    n = 0
    for v in reversed(mask.tolist()):
        if not v:
            break
        n += 1
    return n


FMP_KEY = os.environ.get("FMP_API_KEY", "").strip()


def fmp_estimates(ticker):
    """Konsens-EPS laufendes und nächstes Geschäftsjahr von FMP (optional, Free-Plan)."""
    if not FMP_KEY:
        return {}
    import urllib.request
    url = (f"https://financialmodelingprep.com/stable/analyst-estimates?symbol={ticker}"
           f"&period=annual&limit=4&apikey={FMP_KEY}")
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            data = json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        return {"FMPStatus": type(e).__name__}
    if not isinstance(data, list) or not data:
        return {"FMPStatus": "keine Daten"}
    today = pd.Timestamp.today()
    rows = sorted((d for d in data if d.get("date")), key=lambda d: d["date"])
    future = [d for d in rows if pd.Timestamp(d["date"]) >= today - pd.Timedelta(days=60)]
    out = {"FMPStatus": "ok"}
    for d, tag in zip(future[:2], ("CY", "NY")):
        eps = d.get("epsAvg") or d.get("estimatedEpsAvg")
        out[f"FMP_EPS{tag}"] = round(float(eps), 2) if eps is not None else None
        out[f"FMP_FY{tag}"] = d["date"][:10]
    return out


def get_ci(row, *names):
    """Wert aus einer Zeile, Spaltennamen ohne Groß-/Kleinschreibung."""
    lower = {str(k).lower(): k for k in row.index}
    for n in names:
        k = lower.get(n.lower())
        if k is not None and not pd.isna(row[k]):
            return float(row[k])
    return None


def load_prices_yahoo(tickers):
    """Kursdaten selbst laden, wenn data/price_history.json fehlt (eigener Workflow)."""
    out = {}
    start = (pd.Timestamp.today() - pd.Timedelta(days=430)).date().isoformat()
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        yt = [t.replace(".", "-") for t in chunk]
        try:
            df = yf.download(yt, start=start, auto_adjust=True, group_by="ticker",
                             progress=False, threads=True)
        except Exception as e:  # noqa: BLE001
            print(f"  Kursdaten {i}-{i + len(chunk)}: {type(e).__name__}")
            continue
        for t, y in zip(chunk, yt):
            try:
                sub = df[y].dropna(subset=["Close"])
            except KeyError:
                continue
            out[t] = {"candles": [
                {"close": float(c), "volume": float(v), "datetime": int(ts.timestamp())}
                for ts, c, v in zip(sub.index, sub["Close"], sub["Volume"])
            ]}
        time.sleep(2)
    return out


def warm_up(max_tries=6):
    """Yahoo verlangt für quoteSummary ein Crumb; nach vielen Abfragen gibt es 429.
    Warten, bis ein Test-Abruf wieder Daten liefert."""
    for attempt in range(max_tries):
        try:
            if yf.Ticker("AAPL").info.get("marketCap"):
                print(f"Yahoo-Zugriff ok (Versuch {attempt + 1})")
                return True
        except Exception as e:  # noqa: BLE001
            print(f"Warm-up {attempt + 1}: {type(e).__name__}")
        wait = 60 * (attempt + 1)
        print(f"Kein Zugriff auf Yahoo-Fundamentaldaten, warte {wait}s")
        time.sleep(wait)
        try:  # neues Crumb erzwingen
            from yfinance.data import YfData
            yd = YfData()
            yd._crumb = None
            yd._cookie = None
        except Exception:  # noqa: BLE001
            pass
    return False


def growth_pct(x):
    """Yahoo-Wachstum (0.25) in Prozent (25.0), None wenn es fehlt."""
    ok = isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf")
    return round(x * 100, 1) if ok else None


def fundamentals(ticker):
    t = yf.Ticker(ticker.replace(".", "-"))
    out = {}
    status = []

    try:
        info = t.info or {}
        mc = info.get("marketCap")
        out["MarketCap_B"] = round(mc / 1e9, 2) if mc else None
        fpe = info.get("forwardPE")
        out["ForwardPE"] = round(fpe, 1) if isinstance(fpe, (int, float)) else None
        out["Name"] = info.get("shortName")
        # letztes gemeldetes Quartal gegen das Vorjahresquartal
        out["RevGrowthQ_Pct"] = growth_pct(info.get("revenueGrowth"))
        out["EPSGrowthQ_Pct"] = growth_pct(info.get("earningsGrowth"))
    except Exception as e:  # noqa: BLE001
        status.append(f"info:{type(e).__name__}")

    try:
        est = t.earnings_estimate
        trend = t.eps_trend
        rev = t.eps_revisions
        for period, tag in (("0y", "CY"), ("+1y", "NY")):
            if est is not None and period in est.index:
                g = get_ci(est.loc[period], "growth")
                out[f"EPSGrowth{tag}_Pct"] = round(g * 100, 1) if g is not None else None
                n = get_ci(est.loc[period], "numberOfAnalysts")
                if tag == "NY":
                    out["Analysts"] = int(n) if n is not None else None
            if trend is not None and period in trend.index:
                r = trend.loc[period]
                cur = get_ci(r, "current")
                out[f"EPS{tag}"] = round(cur, 2) if cur is not None else None
                out[f"EPSRev{tag}_30d_Pct"] = pct(cur, get_ci(r, "30daysAgo"))
                out[f"EPSRev{tag}_90d_Pct"] = pct(cur, get_ci(r, "90daysAgo"))
            if tag == "NY" and rev is not None and period in rev.index:
                r = rev.loc[period]
                up = get_ci(r, "upLast30days")
                down = get_ci(r, "downLast30days", "downLast30Days")
                out["Up30d"] = int(up) if up is not None else None
                out["Down30d"] = int(down) if down is not None else None
        if est is None or est.empty:
            status.append("keine Schätzungen")
    except Exception as e:  # noqa: BLE001
        status.append(f"estimates:{type(e).__name__}")

    # Umsatzschätzungen stecken in derselben Yahoo-Antwort wie die EPS-Schätzungen: keine zusätzliche Abfrage.
    # Bewusst nicht in Status vermerkt, damit "ok" seine bisherige Bedeutung behält.
    try:
        sales = t.revenue_estimate
        for period, tag in (("0y", "CY"), ("+1y", "NY")):
            if sales is not None and period in sales.index:
                out[f"RevGrowth{tag}_Pct"] = growth_pct(get_ci(sales.loc[period], "growth"))
    except Exception as e:  # noqa: BLE001
        print(f"  {ticker}: Umsatzschätzung {type(e).__name__}")

    try:
        cal = t.calendar or {}
        ed = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if ed:
            ed = ed[0] if isinstance(ed, (list, tuple)) else ed
            out["NextEarnings"] = pd.Timestamp(ed).date().isoformat()
    except Exception as e:  # noqa: BLE001
        status.append(f"calendar:{type(e).__name__}")

    out["Status"] = ";".join(status) or "ok"
    return out


def main():
    cfg = load_config()
    min_pct = int(cfg.get("FUNDAMENTALS_MIN_PERCENTILE", 80))
    extra = [s.strip().upper() for s in cfg.get("FUNDAMENTALS_EXTRA_TICKERS", []) or []]
    pause = float(cfg.get("FUNDAMENTALS_PAUSE_SECONDS", 0.4))
    fmp_limit = int(cfg.get("FMP_MAX_TICKERS", 150))

    rs = pd.read_csv(RS_FILE)
    sel = rs[(rs["Percentile"] >= min_pct) | (rs["Ticker"].isin(extra))]
    # Zusatz-Ticker zuerst, dann nach Perzentil: FMP-Kontingent geht an die wichtigsten Titel
    sel = sel.assign(_x=~sel["Ticker"].isin(extra)).sort_values(["_x", "Percentile"], ascending=[True, False]).drop(columns="_x")
    print(f"Fundamentals für {len(sel)} Titel (Perzentil >= {min_pct} + {len(extra)} Zusatz-Ticker)")

    if not warm_up():
        print("FEHLER: Yahoo liefert keine Fundamentaldaten (Crumb/Rate-Limit)")
        sys.exit(1)

    if os.path.exists(PRICE_FILE):
        with open(PRICE_FILE, encoding="utf-8") as fp:
            prices = json.load(fp)
    else:
        print("data/price_history.json fehlt – lade Kursdaten selbst")
        prices = load_prices_yahoo(sel["Ticker"].tolist())

    rows = []
    start = time.time()
    for i, r in enumerate(sel.to_dict("records"), 1):
        tk = r["Ticker"]
        row = {
            "Ticker": tk,
            "Percentile": r["Percentile"],
            "Pct1MAgo": r.get("1 Month Ago"),
            "Pct3MAgo": r.get("3 Months Ago"),
            "Sector": r["Sector"],
            "Industry": r["Industry"],
        }
        row.update(technicals(prices.get(tk, {}).get("candles", [])))
        for attempt in range(3):
            f = fundamentals(tk)
            if "RateLimit" not in f["Status"]:
                break
            time.sleep(5 * (attempt + 1))
        row.update(f)
        if FMP_KEY and (tk in extra or i <= fmp_limit):
            row.update(fmp_estimates(tk))
            if row.get("FMP_EPSNY") and row.get("EPSNY"):
                row["FMPvsYahooNY_Pct"] = pct(row["FMP_EPSNY"], row["EPSNY"])
        rows.append(row)
        if i % 50 == 0:
            print(f"  {i}/{len(sel)} ({time.time() - start:.0f}s)")
        time.sleep(pause)

    cols = [
        "Ticker", "Name", "Percentile", "Pct1MAgo", "Pct3MAgo", "Sector", "Industry",
        "MarketCap_B", "AvgDollarVol50_M", "Close", "PriceDate", "PctVsSMA50", "PctVsSMA200",
        "SMA200Slope20d_Pct", "PctFrom52wHigh", "ForwardPE", "EPSCY", "EPSNY",
        "EPSGrowthCY_Pct", "EPSGrowthNY_Pct", "EPSRevCY_30d_Pct", "EPSRevCY_90d_Pct",
        "EPSRevNY_30d_Pct", "EPSRevNY_90d_Pct", "Up30d", "Down30d", "Analysts",
        "SMA50", "SMA200", "Below50Streak", "Below200Streak", "NextEarnings",
        "FMP_FYCY", "FMP_EPSCY", "FMP_FYNY", "FMP_EPSNY", "FMPvsYahooNY_Pct", "FMPStatus", "Status",
        "RevGrowthQ_Pct", "EPSGrowthQ_Pct", "RevGrowthCY_Pct", "RevGrowthNY_Pct",
    ]
    df = pd.DataFrame(rows).reindex(columns=cols)
    df.to_csv(OUT_FILE, index=False)
    ok = (df["Status"] == "ok").sum()
    print(f"Fertig: {len(df)} Zeilen, {ok} ohne Fehler -> {OUT_FILE}")
    # Lauf gilt als gescheitert, wenn Yahoo praktisch nichts geliefert hat
    if len(df) and df["MarketCap_B"].notna().mean() < 0.3:
        print("FEHLER: weniger als 30 % der Titel mit Marktkapitalisierung – vermutlich Rate-Limit")
        sys.exit(1)


if __name__ == "__main__":
    main()
