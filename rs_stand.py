"""Merkt sich, bis zu welchem Handelstag die RS-Liste reicht, und sagt, ob ein neuer Lauf noetig ist.

  python rs_stand.py schreiben   nach dem Lauf: output/rs_stand.csv
  python rs_stand.py noetig      vor dem Lauf: gibt "ja" oder "nein" aus (nur Standardbibliothek)

Hintergrund: GitHub startet geplante Laeufe oft Stunden zu spaet, und Yahoo liefert den letzten Schlusskurs
manchmal erst spaet in der Nacht. Deshalb versucht der Workflow es mehrmals; dieser Test verhindert doppelte Arbeit.
"""
import csv
import datetime as dt
import json
import sys
from collections import Counter
from pathlib import Path

DATEI = Path(__file__).parent / "output" / "rs_stand.csv"
KURSE = Path(__file__).parent / "data" / "price_history.json"


def erwartet(heute):
    """Letzter Werktag vor heute (UTC). An US-Feiertagen wird er nie erreicht: Dann laufen alle Versuche, das schadet nicht."""
    d = heute - dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def noetig(heute, datei=DATEI, mindestens=0.9):
    try:
        with open(datei, newline="") as f:
            z = next(csv.DictReader(f))
        return dt.date.fromisoformat(z["Stand"]) < erwartet(heute) or float(z["Anteil"]) < mindestens
    except Exception:  # Datei fehlt oder ist unlesbar: lieber einmal zu viel laufen
        return True


def stand(kurse):
    """(juengster Handelstag mit Schlusskurs, Anteil der Titel, die ihn haben)"""
    tage = []
    for t in kurse.values():
        k = [c["datetime"] for c in t.get("candles", []) if c["close"] is not None and c["close"] == c["close"]]
        if k:
            tage.append(dt.datetime.fromtimestamp(k[-1], dt.timezone.utc).date())
    n = Counter(tage)
    tag = max(n)
    # einzelne Titel koennen dem Rest voraus sein: massgeblich ist der Tag, den die meisten haben
    haupt = n.most_common(1)[0][0]
    return (tag, n[tag] / len(tage)) if n[tag] / len(tage) >= 0.5 else (haupt, n[haupt] / len(tage))


if __name__ == "__main__":
    if sys.argv[1:] == ["noetig"]:
        print("ja" if noetig(dt.datetime.now(dt.timezone.utc).date()) else "nein")
    elif sys.argv[1:] == ["schreiben"]:
        tag, anteil = stand(json.loads(KURSE.read_text(encoding="utf8")))
        DATEI.write_text(f"Stand,Anteil\n{tag},{anteil:.3f}\n")
        print(f"RS-Liste reicht bis {tag} ({anteil:.0%} der Titel)")
    else:
        sys.exit(__doc__)
