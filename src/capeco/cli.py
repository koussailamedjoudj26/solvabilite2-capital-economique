"""Interface en ligne de commande."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from capeco.config import load_config
from capeco.data import prepare


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="capeco", description="Solvabilité II et capital économique"
    )
    parser.add_argument("--config", type=Path, help="fichier de configuration YAML")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("data", help="télécharger et préparer les données publiques")
    standard = commands.add_parser("standard", help="calculer la formule standard")
    standard.add_argument("--regime", choices=["current", "review"], default="current")
    commands.add_parser("evaluate", help="produire les tableaux et figures de reports/")
    return parser


def main(arguments: list[str] | None = None) -> None:
    options = _parser().parse_args(arguments)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s : %(message)s")
    config = load_config(options.config)

    if options.command == "data":
        prepare(config)
        return
    from capeco.evaluation import Study, evaluate, standard_table

    if options.command == "standard":
        table = standard_table([Study.load(config).standard(options.regime)])
        print(table.round(3).to_string(index=False))
    else:
        tables = evaluate(config)
        for name in ("comparison", "bridge", "measures", "copulas", "sensitivity"):
            print(f"\n{name}")
            print(tables[name].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
