"""
Run Phase F experiment comparisons.

Examples (from ai-service/):
  python -m evals.run_experiment --list
  python -m evals.run_experiment --name routing_rules_vs_hybrid
  python -m evals.run_experiment --name prompt_general_v1_vs_v2
  python -m evals.run_experiment --name model_answer_styles
  python -m evals.run_experiment --all

Reports are written to evals/experiments/results/ (gitignored).
"""

# Cell 1: imports
import argparse
import json

from evals.experiment_lib import (
    list_experiment_configs,
    load_experiment_config,
    run_experiment,
    save_experiment_report,
)


# Cell 2: print one experiment comparison table
def print_experiment_report(report: dict) -> None:
    print(f"\n=== Experiment: {report['name']} ===")
    print(report.get("description") or "")
    print(f"Dataset: {report['dataset']}")
    print("Variant averages:")
    header = "variant".ljust(28) + "".join(key.ljust(22) for key in report["metric_keys"])
    print(header)
    print("-" * len(header))
    for variant in report["variants"]:
        row = variant["variant_id"].ljust(28)
        for key in report["metric_keys"]:
            value = variant["averages"].get(key)
            cell = "n/a" if value is None else f"{value:.3f}"
            row += cell.ljust(22)
        print(row)
    print("Winners:")
    for metric, winner in report["winners"].items():
        print(f"  - {metric}: {winner or 'n/a'}")


# Cell 3: CLI
def main() -> int:
    parser = argparse.ArgumentParser(description="Compare ECommerceAI experiment variants")
    parser.add_argument("--list", action="store_true", help="list available experiment configs")
    parser.add_argument("--name", help="run one experiment config by name")
    parser.add_argument("--all", action="store_true", help="run every experiment config")
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print the loaded JSON config before scoring",
    )
    args = parser.parse_args()

    if args.list or (not args.name and not args.all):
        names = list_experiment_configs()
        print("Available experiments:")
        for name in names:
            config = load_experiment_config(name)
            print(f"  - {name}: {config.get('description', '')}")
        if not args.all and not args.name:
            return 0

    selected = list_experiment_configs() if args.all else [args.name]
    for name in selected:
        if args.print_config:
            print(json.dumps(load_experiment_config(name), indent=2))
        report = run_experiment(name)
        json_path, md_path = save_experiment_report(report)
        print_experiment_report(report)
        print(f"Saved: {json_path}")
        print(f"Saved: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
