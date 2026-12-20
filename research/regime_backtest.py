"""Historischer Test des Regime-Scores (Regelwerk 2.1) gegen den S&P 500, monatlich.

Läuft im Workflow „Regime-Backtest“ (manuell) und schreibt research/regime_backtest.csv
und research/regime_backtest_summary.md.

Abweichungen von der Live-Berechnung (historisch nicht verfügbar):
- Kreditspreads: FRED führt den HY-OAS nur noch 3 Jahre; ersatzweise Moody's Baa minus
  10J-Treasury (BAA10Y) mit derselben Regel (Schnitt 200 Tage, +50 bp in 63 Tagen).
- Marktbreite: keine historische Mitgliederliste; ersatzweise Equal-Weight-ETF RSP:
  +1 wenn RSP über steigender 200T und RSP/SPY über 63T nicht fällt, −1 wenn RSP unter
  fallender 200T oder RSP/SPY über 63T um mehr als 3 % fällt.
- Fed-Kurs: nur die letzte Zinsänderung (Markterwartung über 6M-T-Bill vs. Fed Funds).
- Kupfer/Gold ab 2000 (Futures), Sektor-ETFs ab 1999, RSP ab 2003, RRP ab 2003.
Exposure je Regime = Mitte der Cash-Spanne aus 2.1; Cash verzinst mit 3M-T-Bill.
"""

import io
import os
import json
import time
import urllib.request

import numpy as np
import pandas as pd
import yfinance as yf

UA = {"User-Agent": "Mozilla/5.0 (regime backtest; github.com/cfz7w4z6gx-glitch)"}
START = "2004-01-01"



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


def fred(sid):
    if os.environ.get("FRED_API_KEY"):
        for k in range(3):
            try:
                return fred_api(sid, "2000-01-01")
            except Exception as e:  # noqa: BLE001
                print(f"FRED-API {sid} Versuch {k + 1}: {e}")
                time.sleep(3 * (k + 1))
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2000-01-01"
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                df = pd.read_csv(io.BytesIO(r.read()))
            df.columns = ["date", "v"]
            s = pd.to_numeric(df["v"], errors="coerce")
            s.index = pd.to_datetime(df["date"])
            return s.dropna()
        except Exception as e:  # noqa: BLE001
            print(sid, e)
            time.sleep(5 * (i + 1))
    raise RuntimeError(sid)


def yclose(tickers):
    df = yf.download(tickers, start="1999-01-01", auto_adjust=True, progress=False, group_by="ticker")
    return pd.DataFrame({t: df[t]["Close"] for t in tickers})


def main():
    px = yclose(["SPY", "^GSPC", "RSP", "XLY", "XLI", "XLP", "XLU", "HG=F", "GC=F"]).ffill()
    days = px.index
    al = lambda s: s.reindex(days, method="ffill")  # noqa: E731

    # Fed: letzte Zinsänderung (Ziel bis 2008 DFEDTAR, danach DFEDTARU) + Markterwartung
    tgt = pd.concat([fred("DFEDTAR")[:"2008-12-15"], fred("DFEDTARU")["2008-12-16":]])
    chg = tgt.diff()
    last_move = np.sign(chg.where(chg != 0)).ffill()
    tb6, dff = al(fred("DTB6")), al(fred("DFF"))
    spread6 = tb6 - dff
    fed = pd.Series(0, index=days, dtype=float)
    lm = al(last_move)
    fed[(lm > 0) | (spread6 > 0.10)] = -1
    fed[((lm < 0) | (spread6 < -0.15)) & ~((lm > 0) | (spread6 > 0.10))] = 1

    # Liquidität (wöchentlich, Mrd. USD)
    walcl, tga = fred("WALCL") / 1000, fred("WTREGEN")
    if tga.median() > 100_000:
        tga = tga / 1000
    rrp = fred("RRPONTSYD").resample("W-WED").last()
    w = pd.concat([walcl, tga, rrp], axis=1, keys=["w", "t", "r"]).ffill().fillna({"r": 0})
    w = w[w.index.isin(walcl.index)]
    net = w.w - w.t - w.r
    ch13 = net / net.shift(13) - 1
    liq = al(np.sign(ch13.where(ch13.abs() > 0.005, 0)))

    # Kreditspreads (Ersatz BAA10Y)
    baa = al(fred("BAA10Y"))
    avg = baa.rolling(200).mean()
    spr = pd.Series(0, index=days, dtype=float)
    spr[baa < avg] = 1
    spr[(baa - baa.shift(63) >= 0.50) | ((baa > avg) & (baa > baa.shift(20)))] = -1

    # Index-Trend
    spx = px["^GSPC"]
    sma = spx.rolling(200).mean()
    up = sma > sma.shift(20)
    trend = pd.Series(0, index=days, dtype=float)
    trend[(spx > sma) & up] = 1
    trend[(spx < sma) & ~up] = -1

    # Breite (Ersatz RSP)
    rsp = px["RSP"]
    rs_sma = rsp.rolling(200).mean()
    rs_up = rs_sma > rs_sma.shift(20)
    rel63 = (rsp / px["SPY"]) / (rsp / px["SPY"]).shift(63) - 1
    breadth = pd.Series(0, index=days, dtype=float)
    breadth[(rsp > rs_sma) & rs_up & (rel63 >= 0)] = 1
    breadth[((rsp < rs_sma) & ~rs_up) | (rel63 < -0.03)] = -1
    breadth[rsp.isna() | rs_sma.isna()] = 0

    # Zykliker/Defensive
    ratio = np.log(px.XLY) + np.log(px.XLI) - np.log(px.XLP) - np.log(px.XLU)
    cg = np.log(px["HG=F"]) - np.log(px["GC=F"])
    r63, c63 = ratio - ratio.shift(63), cg - cg.shift(63)
    cyc = pd.Series(0, index=days, dtype=float)
    cyc[(r63 > 0) & (c63 > 0)] = 1
    cyc[(r63 < 0) & (c63 < 0)] = -1

    score = (fed.fillna(0) + liq.fillna(0) + spr.fillna(0) + trend.fillna(0)
             + breadth.fillna(0) + cyc.fillna(0))
    expo_map = lambda s: 0.95 if s >= 3 else 0.80 if s >= 1 else 0.55 if s >= -1 else 0.275 if s >= -3 else 0.075  # noqa: E731

    # Monatlich: Score am Monatsende bestimmt Exposure im Folgemonat
    m = pd.DataFrame({"score": score, "spy": px.SPY, "tb3": al(fred("DTB3"))}).loc[START:]
    me = m.resample("ME").last()
    me["ret_spy"] = me.spy.pct_change()
    me["cash_ret"] = (me.tb3.shift(1) / 100) / 12
    me["expo"] = me.score.shift(1).map(expo_map)
    me["ret_regime"] = me.expo * me.ret_spy + (1 - me.expo) * me.cash_ret
    me = me.dropna(subset=["ret_spy", "expo"])
    for c in ("spy", "regime"):
        me[f"eq_{c}"] = (1 + me[f"ret_{c}"]).cumprod()

    def stats(r, eq):
        yrs = len(r) / 12
        cagr = eq.iloc[-1] ** (1 / yrs) - 1
        dd = (eq / eq.cummax() - 1).min()
        vol = r.std() * np.sqrt(12)
        sharpe = (r.mean() * 12 - me.cash_ret.mean() * 12) / vol if vol else np.nan
        return cagr, dd, vol, sharpe

    s1, s2 = stats(me.ret_spy, me.eq_spy), stats(me.ret_regime, me.eq_regime)
    me.to_csv("research/regime_backtest.csv")
    dist = me.score.shift(1).dropna().map(lambda s: "offensiv" if s >= 3 else "konstruktiv" if s >= 1 else
                                          "vorsichtig" if s >= -1 else "defensiv" if s >= -3 else "Kapitalerhalt")
    lines = [
        f"# Regime-Backtest {me.index[0]:%Y-%m} bis {me.index[-1]:%Y-%m} (monatlich, {len(me)} Monate)", "",
        "| | S&P 500 (SPY) | Regime-Overlay |", "|---|---|---|",
        f"| CAGR | {s1[0]*100:.1f} % | {s2[0]*100:.1f} % |",
        f"| Max. Drawdown | {s1[1]*100:.1f} % | {s2[1]*100:.1f} % |",
        f"| Volatilität | {s1[2]*100:.1f} % | {s2[2]*100:.1f} % |",
        f"| Sharpe | {s1[3]:.2f} | {s2[3]:.2f} |",
        f"| Ø Aktienquote | 100 % | {me.expo.mean()*100:.0f} % |", "",
        "Anteil der Monate je Regime: " + ", ".join(f"{k} {v*100:.0f} %" for k, v in dist.value_counts(normalize=True).items()),
        "", "Kalenderjahre (Rendite SPY / Overlay / Ø Aktienquote):", "",
    ]
    for y, g in me.groupby(me.index.year):
        lines.append(f"- {y}: {((1+g.ret_spy).prod()-1)*100:+.1f} % / {((1+g.ret_regime).prod()-1)*100:+.1f} % / {g.expo.mean()*100:.0f} %")
    lines += ["", "Ersatzgrößen: BAA10Y statt HY-OAS, RSP statt Breite der Einzelwerte (siehe Skriptkopf)."]
    open("research/regime_backtest_summary.md", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
