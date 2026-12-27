"""Colab CPU stage: cache pinned HF snapshots, prepare and verify fixed splits."""

from .common import (
    DATA, HOME, MODEL, data_settings, digest, load_config, parser, read_json, revision, write_json,
)
from .protocol import END, compact, encode, prompt, response
from .splits import build_splits


def fetch(settings):
    from datasets import load_dataset
    from datasets.exceptions import DatasetNotFoundError
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import GatedRepoError

    api = HfApi()
    model, data = settings["model"], settings["data"]
    try:
        data_sha = api.dataset_info(data["repo"], revision=data["revision"]).sha
        source = load_dataset(data["repo"], revision=data_sha, split="train")
    except (DatasetNotFoundError, GatedRepoError) as error:
        raise RuntimeError(
            f"Check access to https://huggingface.co/datasets/{data['repo']} and export "
            "HF_TOKEN in the Colab terminal before running the build."
        ) from error
    required = {"query", "tools", "answers"}
    if not required.issubset(source.column_names):
        raise ValueError(f"Expected xLAM columns {required}, found {source.column_names}")
    model_sha = api.model_info(model["repo"], revision=model["revision"]).sha
    snapshot_download(
        model["repo"], revision=model_sha, local_dir=MODEL,
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"],
    )
    source.save_to_disk(str(HOME / "xlam"))
    info = {"model": model, "data_repo": data["repo"], "data_revision": data["revision"],
            "model_sha": model_sha, "dataset_sha": data_sha}
    write_json(HOME / "sources.json", info)
    return source, info


def cached(settings):
    from datasets import load_from_disk

    info = read_json(HOME / "sources.json")
    if (settings["model"] != info["model"] or settings["data"]["repo"] != info["data_repo"]
            or settings["data"]["revision"] != info["data_revision"]):
        raise ValueError("Source settings changed. Start a fresh CPU build.")
    return load_from_disk(str(HOME / "xlam")), info


def main():
    cli = parser(__doc__)
    cli.add_argument("--offline", action="store_true", help="Re-split existing snapshots")
    args = cli.parse_args()
    config = load_config(args.config)
    settings = data_settings(config)
    source, info = cached(settings) if args.offline else fetch(settings)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    if encode(tokenizer, END) != [tokenizer.eos_token_id]:
        raise ValueError("Expected Qwen3 <|im_end|> as the EOS token")

    def fits(row):
        context = encode(tokenizer, prompt(row["query"], row["tools"]))
        target = encode(tokenizer, response(row["calls"]) + END)
        return (
            len(context) + len(target) <= settings["max_length"]
            and len(target) <= settings["max_new_tokens"]
            and len(context) + settings["max_new_tokens"] <= settings["max_model_len"]
        )

    splits, stats = build_splits(source, settings, fits)
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = {
        "settings": settings, "sources": info, "git_commit": revision(),
        "source_rows": len(source), "stats": stats, "splits": {},
    }
    for name, rows in splits.items():
        path = DATA / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(compact(row) + "\n")
        manifest["splits"][name] = {"count": len(rows), "sha256": digest(path)}
        print(name, len(rows))
    write_json(DATA / "manifest.json", manifest)
    first = splits["sft_train"][0]
    print(prompt(first["query"], first["tools"]) + response(first["calls"]) + END)
    print("Skipped:", stats["skipped"])


if __name__ == "__main__":
    main()
