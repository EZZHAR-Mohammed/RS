"""Run from project root with python -m ai_engine.rec_lab.cli."""

import argparse

from .data.acquire import download
from .data.prepare import embed, prepare


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "command",
        choices=[
            "download",
            "prepare",
            "audit",
            "verify",
            "embed",
            "train",
            "validate",
            "readiness",
            "review-replay",
            "panel",
            "inspect",
            "freeze",
            "evaluate",
            "summarize-replay",
            "contextual",
            "summarize-contextual",
        ],
    )
    p.add_argument("--real", action="store_true")
    p.add_argument("--model", choices=["E" + str(i) for i in range(1, 9)], default="E7")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-id", default="demo-ahsa")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--preset", choices=["smoke", "ahsa_cql", "full"])
    p.add_argument("--runs", nargs="+", default=["demo-cql", "demo-ahsa"])
    p.add_argument("--output", default="demo")
    p.add_argument("--exports", nargs=3, help="Trois exports de replay sur le même protocole gelé")
    p.add_argument(
        "--validation", help="Identifiant de l’export de validation complet requis pour le gel"
    )
    args = p.parse_args()
    if args.command == "review-replay":
        import json

        from .evaluation.protocol import review_plan

        if not args.real:
            p.error("Le contrôle du plan de replay exige --real")
        print(json.dumps(review_plan(), ensure_ascii=False, indent=2))
        return
    if args.command == "summarize-contextual":
        if not args.real or args.output == "demo":
            p.error("Préciser --real et l’identifiant contextuel --output")
        from .common import folder
        from .evaluation.context_summary import aggregate

        aggregate(folder(args.output, "contextual"))
    if args.command == "contextual":
        if not args.real or len(args.runs) != 6 or args.output == "demo":
            p.error("Préciser --real, les six modèles --runs et un identifiant --output")
        from .evaluation.contextual import run

        run(args.runs, args.output)
    if args.command == "summarize-replay":
        if not args.real or not args.exports:
            p.error("Synthèse après gel uniquement, préciser --real et --exports")
        from .evaluation.replay_summary import export_replay

        export_replay(args.exports, args.output)
    if args.command == "inspect":
        from .evaluation.forward import record

        record(args.real, args.runs)
    if args.command in ("panel", "freeze"):
        from .common import root
        from .evaluation.protocol import freeze, panel_summary

        if not args.real:
            p.error("Le protocole Small exige --real")
        if args.command == "panel":
            print(panel_summary(root(True))[1])
        elif not args.validation:
            p.error("Préciser --validation et --runs pour geler le replay")
        else:
            freeze(args.runs, args.validation)
    if args.command == "download":
        download()
    if args.command == "verify":
        import json

        from .data.verify import verify

        print(json.dumps(verify(args.real), indent=2))
    if args.command in ("audit", "prepare"):
        prepare(args.real, args.command == "audit")
    if args.command in ("embed", "prepare"):
        embed(args.real)
    if args.command == "train":
        from .training.engine import train

        train(args.real, args.model, args.seed, args.run_id, args.resume, args.preset)
    if args.command == "validate":
        from .evaluation.validation import validate

        validate(args.real, args.runs, args.output)
    if args.command == "readiness":
        from .evaluation.readiness import audit

        audit(args.real, args.runs, args.output)
    if args.command == "evaluate":
        from .evaluation.compare import evaluate

        evaluate(args.real, args.runs, args.output)


if __name__ == "__main__":
    main()
