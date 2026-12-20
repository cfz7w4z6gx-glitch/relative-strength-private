"""Regime-Indikatoren für die Druckenmiller-Simulation (Regelwerk 2.1).

Schreibt output/regime.csv (aktueller Stand, eine Zeile je Indikator) und hängt eine
Zeile an output/regime_history.csv an. Quellen: FRED (fredgraph.csv, ohne Schlüssel)
und Yahoo-Kursdaten über yfinance.

Regeln (Regelwerk 2.1, Schwellen dort):
  Fed-Kurs       +1 letzte Zinsänderung Senkung oder Markt preist Senkungen (6M-T-Bill
                    < Fed Funds − 0,15) | −1 letzte Änderung Erhöhung oder Markt preist
                    Erhöhungen (6M-T-Bill > Fed Funds + 0,10); beides → −1 (2.7)
  Liquidität     WALCL − TGA − RRP über 13 Wochen: > +0,5 % → +1, < −0,5 % → −1
  Kreditspreads  HY-OAS < 200-Tage-Schnitt → +1; +50 bp über 63 Handelstage oder über
                    Schnitt und steigend (20 Tage) → −1
  Marktbreite    > 60 % der S&P-500-Werte über 200T und A/D-Linie bestätigt → +1;
                    < 40 % oder A/D-Divergenz → −1
  Index-Trend    S&P 500 über steigender 200T → +1; darunter und Linie fallend → −1
  Zykl./Def.     (XLY·XLI)/(XLP·XLU) und Kupfer/Gold über 63 Tage beide steigend → +1,
                    beide fallend → −1
Fehlende Daten zählen 0 und stehen in der Spalte Status.
"""

import io
import json
import os
import sys
import time
import urllib.request
from datetime import date

import numpy as np
import pandas as pd
import yfinance as yf

DIR = os.path.dirname(os.path.realpath(__file__))
OUT = os.path.join(DIR, "output", "regime.csv")
HIST = os.path.join(DIR, "output", "regime_history.csv")
UA = {"User-Agent": "Mozilla/5.0 (regime research; github.com/cfz7w4z6gx-glitch)"}



def fred_api(series_id, start):
    """Offizielle FRED-API (kostenloser Schlüssel, Secret FRED_API_KEY)."""
    key = os.environ.get("FRED_API_KEY", "").strip()
    if not key:
        return None
    url = (f"https://api.stlouisfed.org/fred/series/observations?series_id={series_id}"
           f"&observation_start={start}&api_key={key}&file_type=json")
    with urllib.request.urlopen(url, timeout=40) as r:
        obs = json.loads(r.read())["observations"]
    s = pd.Series({pd.Timestamp(o["date"]): pd.to_numeric(o["value"], errors="coerce") for o in obs})
    return s.dropna()


def fred(series_id, start="2015-01-01"):
    if os.environ.get("FRED_API_KEY"):
        for k in range(3):
            try:
                return fred_api(series_id, start)
            except Exception as e:  # noqa: BLE001
                print(f"FRED-API {series_id} Versuch {k + 1}: {e}")
                time.sleep(3 * (k + 1))
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}"
    for i in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=40) as r:
                df = pd.read_csv(io.BytesIO(r.read()))
            df.columns = ["date", "value"]
            df["date"] = pd.to_datetime(df["date"])
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            return df.dropna().set_index("date")["value"]
        except Exception as e:  # noqa: BLE001
            print(f"FRED {series_id} Versuch {i + 1}: {e}")
            time.sleep(5 * (i + 1))
    return pd.Series(dtype=float)


def closes(tickers, period="2y"):
    df = yf.download(tickers, period=period, auto_adjust=True, progress=False,
                     group_by="ticker", threads=True)
    out = {}
    for t in tickers:
        try:
            s = df[t]["Close"].dropna() if len(tickers) > 1 else df["Close"].dropna()
            if len(s):
                out[t] = s
        except KeyError:
            pass
    return out


def sp500_constituents():
    try:
        req = urllib.request.Request(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=UA)
        with urllib.request.urlopen(req, timeout=40) as r:
            tables = pd.read_html(io.BytesIO(r.read()))
        return [s.replace(".", "-") for s in tables[0]["Symbol"].astype(str)]
    except Exception as e:  # noqa: BLE001
        print("S&P-500-Liste nicht ladbar:", e)
        return []


def row(name, score, value, detail, status="ok"):
    return {"Indikator": name, "Score": score, "Wert": value, "Detail": detail, "Status": status}


def fed_indicator():
    tgt = fred("DFEDTARU", "2015-01-01")
    tb6 = fred("DTB6", "2024-01-01")
    eff = fred("DFF", "2024-01-01")
    if tgt.empty:
        return row("Fed-Kurs", 0, None, "", "FRED DFEDTARU fehlt")
    chg = tgt.diff()
    chg = chg[chg != 0].dropna()
    last = chg.iloc[-1] if len(chg) else 0
    last_date = chg.index[-1].date().isoformat() if len(chg) else "-"
    hike = last > 0
    cut = last < 0
    pricing = "keine Daten"
    p_hike = p_cut = False
    if not tb6.empty and not eff.empty:
        spread = tb6.iloc[-1] - eff.iloc[-1]
        p_hike, p_cut = spread > 0.10, spread < -0.15
        pricing = f"6M-T-Bill {tb6.iloc[-1]:.2f} vs. Fed Funds eff. {eff.iloc[-1]:.2f} ({spread:+.2f})"
    score = -1 if (hike or p_hike) else (1 if (cut or p_cut) else 0)
    detail = (f"Zielband oben {tgt.iloc[-1]:.2f} %, letzte Änderung {last:+.2f} am {last_date}; "
              f"{pricing}")
    return row("Fed-Kurs", score, round(float(tgt.iloc[-1]), 2), detail)


def liquidity_indicator():
    walcl, tga, rrp = fred("WALCL", "2023-01-01"), fred("WTREGEN", "2023-01-01"), fred("RRPONTSYD", "2023-01-01")
    if walcl.empty or tga.empty or rrp.empty:
        return row("Netto-Liquidität", 0, None, "", "FRED-Reihe fehlt")
    # Einheiten auf Mrd. USD bringen (WALCL/WTREGEN Mio., RRP Mrd.)
    to_bn = lambda s: s / 1000 if s.median() > 100_000 else s  # noqa: E731
    walcl, tga = to_bn(walcl), to_bn(tga)
    weekly = pd.concat([walcl, tga, rrp.resample("W-WED").last()], axis=1, keys=["w", "t", "r"]).ffill()
    weekly = weekly[weekly.index.isin(walcl.index)].dropna()
    net = weekly["w"] - weekly["t"] - weekly["r"]
    if len(net) < 14:
        return row("Netto-Liquidität", 0, None, "", "zu wenige Wochen")
    ch = net.iloc[-1] / net.iloc[-14] - 1
    score = 1 if ch > 0.005 else (-1 if ch < -0.005 else 0)
    detail = (f"{net.iloc[-1]:,.0f} Mrd. USD am {net.index[-1].date()} "
              f"(13 Wochen {ch * 100:+.2f} %, {net.iloc[-1] - net.iloc[-14]:+,.0f} Mrd.)")
    return row("Netto-Liquidität", score, round(float(net.iloc[-1]), 0), detail)


def spread_indicator():
    hy = fred("BAMLH0A0HYM2", "2024-01-01")
    if len(hy) < 210:
        return row("Kreditspreads", 0, None, "", "zu wenige HY-OAS-Daten")
    last, avg = hy.iloc[-1], hy.tail(200).mean()
    d63, d20 = last - hy.iloc[-64], last - hy.iloc[-21]
    if last < avg:
        score = 1
    elif d63 >= 0.50 or (last > avg and d20 > 0):
        score = -1
    else:
        score = 0
    detail = (f"HY-OAS {last:.2f} % am {hy.index[-1].date()}, 200T-Schnitt {avg:.2f}, "
              f"63T {d63 * 100:+.0f} bp, 20T {d20 * 100:+.0f} bp")
    return row("Kreditspreads", score, round(float(last), 2), detail)


def breadth_and_trend(px_index):
    rows = []
    # Index-Trend
    spx = px_index.get("^GSPC")
    if spx is not None and len(spx) > 220:
        sma = spx.rolling(200).mean()
        above, rising = spx.iloc[-1] > sma.iloc[-1], sma.iloc[-1] > sma.iloc[-21]
        score = 1 if (above and rising) else (-1 if (not above and not rising) else 0)
        rows.append(row("Index-Trend", score, round(float(spx.iloc[-1]), 2),
                        f"S&P 500 {spx.iloc[-1]:,.2f} am {spx.index[-1].date()}, 200T {sma.iloc[-1]:,.2f} "
                        f"({(spx.iloc[-1] / sma.iloc[-1] - 1) * 100:+.1f} %), Linie 20T "
                        f"{(sma.iloc[-1] / sma.iloc[-21] - 1) * 100:+.2f} %"))
    else:
        rows.append(row("Index-Trend", 0, None, "", "S&P-500-Kurse fehlen"))

    # Marktbreite aus den S&P-500-Einzelwerten
    members = sp500_constituents()
    if members and spx is not None:
        px = closes(members, period="2y")
        df = pd.DataFrame(px).sort_index().ffill(limit=3)
        sma200 = df.rolling(200, min_periods=200).mean()
        valid = sma200.iloc[-1].notna()
        pct = float((df.iloc[-1][valid] > sma200.iloc[-1][valid]).mean() * 100)
        ret = df.pct_change(fill_method=None)
        ad = ((ret > 0).sum(axis=1) - (ret < 0).sum(axis=1)).cumsum()
        idx = spx.reindex(ad.index).ffill()
        idx_up = idx.iloc[-1] > idx.iloc[-21]
        ad_up = ad.iloc[-1] > ad.iloc[-21]
        near_high = idx.iloc[-1] >= idx.tail(252).max() * 0.98
        ad_high = ad.iloc[-1] >= ad.tail(252).max() - 0.02 * (ad.tail(252).max() - ad.tail(252).min())
        divergence = (idx_up and not ad_up) or (near_high and not ad_high)
        confirms = (not divergence) and ad_up
        score = 1 if (pct > 60 and confirms) else (-1 if (pct < 40 or divergence) else 0)
        rows.append(row("Marktbreite", score, round(pct, 1),
                        f"{pct:.1f} % von {int(valid.sum())} S&P-500-Werten über 200T; A/D-Linie 20T "
                        f"{'steigend' if ad_up else 'fallend'}, Index 20T {'steigend' if idx_up else 'fallend'}"
                        f"{', Divergenz' if divergence else ''}"))
    else:
        rows.append(row("Marktbreite", 0, None, "", "Mitgliederliste oder Kurse fehlen"))
    return rows


def cyclical_indicator(px):
    need = ["XLY", "XLI", "XLP", "XLU", "HG=F", "GC=F"]
    if any(t not in px for t in need):
        return row("Zykliker vs. Defensive", 0, None, "", "ETF- oder Rohstoffkurse fehlen")
    df = pd.DataFrame({t: px[t] for t in need}).dropna()
    ratio = np.log(df.XLY) + np.log(df.XLI) - np.log(df.XLP) - np.log(df.XLU)
    cg = np.log(df["HG=F"]) - np.log(df["GC=F"])
    r63, c63 = ratio.iloc[-1] - ratio.iloc[-64], cg.iloc[-1] - cg.iloc[-64]
    score = 1 if (r63 > 0 and c63 > 0) else (-1 if (r63 < 0 and c63 < 0) else 0)
    detail = (f"(XLY·XLI)/(XLP·XLU) 63T {r63 * 100:+.1f} %, Kupfer/Gold 63T {c63 * 100:+.1f} % "
              f"(Kupfer {df['HG=F'].iloc[-1]:.2f}, Gold {df['GC=F'].iloc[-1]:,.0f}, {df.index[-1].date()})")
    return row("Zykliker vs. Defensive", score, round(float(c63 * 100), 1), detail)


REGIMES = [(3, "offensiv", "0–10 %"), (1, "konstruktiv", "10–30 %"), (-1, "vorsichtig", "30–60 %"),
           (-3, "defensiv", "60–85 %"), (-99, "Kapitalerhalt", "85–100 %")]


def regime_name(total):
    for lo, name, cash in REGIMES:
        if total >= lo:
            return name, cash
    return REGIMES[-1][1:]


def main():
    px = closes(["^GSPC", "XLY", "XLI", "XLP", "XLU", "HG=F", "GC=F"], period="2y")
    rows = [fed_indicator(), liquidity_indicator(), spread_indicator()]
    bt = breadth_and_trend(px)
    rows += [bt[1], bt[0], cyclical_indicator(px)]
    df = pd.DataFrame(rows)
    total = int(df["Score"].sum())
    name, cash = regime_name(total)
    today = date.today().isoformat()
    df.insert(0, "Datum", today)
    missing = df.loc[df.Status != "ok", "Indikator"].tolist()
    if missing:
        detail = (f"UNVOLLSTÄNDIG: {6 - len(missing)} von 6 Indikatoren berechnet, Teilsumme {total}; "
                  f"fehlend: {', '.join(missing)} – vor der Regime-Einstufung manuell ergänzen")
    else:
        detail = f"Regime {name}, Cash-Ziel {cash}"
    summary = {"Datum": today, "Indikator": "SUMME", "Score": total, "Wert": None,
               "Detail": detail, "Status": "ok" if not missing else "unvollständig"}
    df = pd.concat([df, pd.DataFrame([summary])], ignore_index=True)
    df.to_csv(OUT, index=False)
    print(df.to_string(index=False))

    hist_row = {"Datum": today, **{r["Indikator"]: (r["Score"] if r["Status"] == "ok" else None) for r in rows},
                "Summe": total, "Regime": name if not missing else "unvollständig"}
    h = pd.read_csv(HIST) if os.path.exists(HIST) else pd.DataFrame()
    h = pd.concat([h[h.get("Datum", pd.Series(dtype=str)) != today] if len(h) else h,
                   pd.DataFrame([hist_row])], ignore_index=True)
    h.to_csv(HIST, index=False)
    if (df.Status != "ok").sum() > 2:
        print("FEHLER: mehr als zwei Indikatoren ohne Daten")
        sys.exit(1)


if __name__ == "__main__":
    main()
