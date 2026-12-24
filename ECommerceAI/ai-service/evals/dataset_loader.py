"""
Load evaluation examples from JSONL files (notebook style).

Each line is one JSON object with:
  - inputs: what we send into the system (usually a question)
  - outputs: human reference fields used for scoring
  - metadata: category flags, human-review markers, notes
"""

# Cell 1: imports
import json
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
DATASETS_DIR = EVALS_DIR / "datasets"


# Cell 2: resolve a dataset path by short name (example: "rag_dev")
def dataset_path(name: str) -> Path:
    # Step 1: allow "rag_dev" or "rag_dev.jsonl"
    file_name = name if name.endswith(".jsonl") else f"{name}.jsonl"
    path = DATASETS_DIR / file_name

    # Step 2: fail clearly when the file is missing
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return path


# Cell 3: load every non-empty JSONL line into a list of dicts
# Example output: [{"inputs": {...}, "outputs": {...}, "metadata": {...}}, ...]
def load_jsonl_dataset(name: str) -> list[dict]:
    # Step 1: open the dataset file
    path = dataset_path(name)
    examples: list[dict] = []

    # Step 2: read one JSON object per non-blank line
    with path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {path.name}") from error

            # Step 3: require the three top-level keys so evaluators stay simple
            if "inputs" not in item or "outputs" not in item:
                raise ValueError(
                    f"Dataset row {line_number} in {path.name} must include 'inputs' and 'outputs'"
                )
            item.setdefault("metadata", {})
            examples.append(item)

    # Step 4: empty files are a configuration mistake
    if not examples:
        raise ValueError(f"Dataset is empty: {path}")
    return examples


# Cell 4: list available dataset stem names
def list_datasets() -> list[str]:
    return sorted(path.stem for path in DATASETS_DIR.glob("*.jsonl"))
