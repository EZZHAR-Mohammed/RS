"""Generate an ER diagram and column dictionary from the versioned SQLAlchemy schema."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.schema_v1 import metadata  # noqa: E402


def render() -> str:
    lines = [
        "# Dictionnaire PostgreSQL",
        "",
        "Généré par `python scripts/schema.py` depuis `backend/app/schema_v1.py`. Vérifier la base active avec Alembic. Les dates SQL sont en UTC, les durées suffixées ms sont en millisecondes.",
        "",
        "Les fichiers Parquet contiennent les interactions historiques. Les films autorisés ont des identifiants propres et les gros artefacts restent sur disque. La table des recommandations rattache les décisions au contexte Live ou à une simulation. Le score et les contributions décrivent le calcul avant le retour utilisateur. Les mots de passe, médias et jetons de session en clair sont exclus de ce dictionnaire.",
        "",
        "## Relations",
        "",
        "```mermaid",
        "erDiagram",
    ]
    for t in metadata.sorted_tables:
        if not t.foreign_keys and not any(
            t is fk.column.table for table in metadata.tables.values() for fk in table.foreign_keys
        ):
            lines.append(f"    {t.name}")
        for fk in sorted(t.foreign_keys, key=lambda f: f.parent.name):
            relation = "|o" if fk.parent.nullable else "||"
            lines.append(f"    {fk.column.table.name} {relation}--o{{ {t.name} : {fk.parent.name}")
    lines += [
        "```",
        "",
        "Les relations représentent les clés étrangères. Consulter les contraintes de la migration pour les restrictions supplémentaires et l’unicité composée.",
    ]
    for t in metadata.sorted_tables:
        lines += [
            "",
            f"## {t.name}",
            "",
            "|Champ|Type SQL|Obligatoire|Clé ou référence|",
            "|---|---|---|---|",
        ]
        for col in t.columns:
            keys = ["PK"] if col.primary_key else []
            keys += [fk.target_fullname + " · " + (fk.ondelete or "NO ACTION") for fk in col.foreign_keys]
            lines.append(
                f"|\x60{col.name}\x60|{col.type}|{'non' if col.nullable else 'oui'}|{', '.join(keys)}|"
            )
        for c in sorted(t.constraints, key=str):
            if hasattr(c, "sqltext"):
                lines += ["", f"Contrainte `{c.sqltext}`."]
            if c.__class__.__name__ == "UniqueConstraint":
                lines += ["", "Unicité de " + ", ".join(f"`{k}`" for k in c.columns.keys()) + "."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    doc = ROOT / "docs/data_dictionary.md"
    if "--check" in sys.argv:
        if doc.read_text(encoding="utf8") != render():
            raise SystemExit("Dictionnaire obsolète")
    else:
        doc.write_text(render(), encoding="utf8")
    print(len(metadata.tables), "tables")
