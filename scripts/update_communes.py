"""Regenerates src/core/data/communes_fr.tsv and departements_fr.tsv from the official geo API.

Usage: python scripts/update_communes.py   (or: make update-communes)

Source: https://geo.api.gouv.fr (INSEE Code officiel géographique + La Poste
postal codes), Licence Ouverte / Etalab 2.0; the extraction date is written in
the first line of each file (attribution, README « Données et licences »).
One line per current commune:
INSEE code, official name, department code, postal codes (comma-separated);
one line per department: code, name.
The file is plain text on purpose: the HF Space git rejects binary files.
"""

import sys
from datetime import date
from pathlib import Path

import httpx

API = "https://geo.api.gouv.fr"
DATA = Path(__file__).resolve().parent.parent / "src" / "core" / "data"
HEADER = "source geo.api.gouv.fr, Licence Ouverte / Open Licence 2.0 (Etalab), extrait le {day}"


def _get(path: str, fields: str) -> list[dict]:
    response = httpx.get(f"{API}/{path}", params={"fields": fields, "format": "json"}, timeout=60.0)
    response.raise_for_status()
    return response.json()


def main() -> int:
    communes = _get("communes", "nom,code,codesPostaux,codeDepartement")
    rows = sorted(
        (c["code"], c["nom"], c["codeDepartement"], ",".join(sorted(c.get("codesPostaux") or [])))
        for c in communes
        if c.get("code") and c.get("nom") and c.get("codeDepartement")
    )
    _write("communes_fr.tsv", "insee\tnom\tdepartement\tcodes_postaux", rows)

    departments = sorted((d["code"], d["nom"]) for d in _get("departements", "nom,code"))
    _write("departements_fr.tsv", "code\tnom", departments)
    return 0


def _write(name: str, columns: str, rows: list[tuple[str, ...]]) -> None:
    header = HEADER.format(day=date.today().isoformat())
    lines = [f"# {columns} — {header}"] + ["\t".join(row) for row in rows]
    (DATA / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} lines -> {DATA / name}")


if __name__ == "__main__":
    sys.exit(main())
