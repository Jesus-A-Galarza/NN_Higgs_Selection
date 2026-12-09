"""Train controlled NN0 and NNpT models using the already frozen group split."""
from pathlib import Path
import argparse

import joblib
import numpy as np
import pandas as pd

import network_training as trainer
import study_core as c


def train_models(output):
    output = Path(output).resolve()
    prepared = c.prepared_manifest(output)
    cfg = prepared["config"]
    signature = c.json_hash({"prepared": c.sha256(output / "prepared_manifest.json"),
                             "trainer": c.sha256(__file__), "network": c.sha256(trainer.__file__),
                             "core": c.sha256(c.__file__), "versions": c.versions()})
    if (output / "training_manifest.json").exists():
        existing = c.training_manifest(output)
        if existing["signature"] != signature:
            raise ValueError("Training inputs or code changed. Choose a new output directory.")
        print("Training already complete; verified models and validation scores.", flush=True)
        return existing
    frame = c.load_mc(output, features=True)
    frame = frame.loc[~frame.split.eq("test")].reset_index(drop=True)
    trainer.validate_unit_mass_inputs(frame)
    scenarios = {"baseline": np.ones(len(frame), bool), "pt_retrained": frame.sel_pt.to_numpy(bool)}
    available = {}
    for name, allowed in scenarios.items():
        for split in ("train", "validation"):
            labels = frame.loc[allowed & frame.split.eq(split).to_numpy(), "label"]
            if set(labels) != {0, 1}:
                raise ValueError(f"{name}/{split} lacks Higgs or background after pT selection. "
                                 "More MC or a different preselection is needed; a comparison cannot be fabricated.")
        counts = [int((allowed & frame.split.eq("train").to_numpy() & frame.label.eq(label).to_numpy()).sum())
                  for label in (0, 1)]
        available[name] = min(cfg["max_train_per_class"], *counts)
    if cfg["match_training_budget"]:
        common = min(available.values())
        available = {name: common for name in scenarios}
    artifacts, records = {}, []
    trainer.MAX_EPOCHS, trainer.PATIENCE = cfg["epochs"], cfg["patience"]
    for seed in cfg["training_seeds"]:
        trainer.SEED = seed
        scores = frame.loc[frame.split.eq("validation"), ["entry_id"]].copy()
        for name, allowed in scenarios.items():
            folder = output / f"models/seed_{seed}/{name}"
            folder.mkdir(parents=True, exist_ok=True)
            selected = frame.loc[allowed].reset_index(drop=True)
            trainer.MAX_TRAIN_PER_CLASS = available[name]
            split = selected.split.to_numpy()
            print(f"\nSeed {seed}: {name}; fixed split; {available[name]:,} entries per training class.", flush=True)
            pipeline, history, used, best_epoch = trainer.train(selected, split)
            metrics = {"seed": seed, "scenario": name, "best_epoch": best_epoch,
                       "entries_per_training_class": available[name], "architecture": [16, 32, 16, 1],
                       "features": c.FEATURES, "input_representation": "p4_over_m4l_v1",
                       "prepared_signature": prepared["signature"],
                       "training_objective": "Unweighted class-balanced subsample; balanced validation log loss.",
                       "evaluation_weights": prepared["normalization"],
                       "preselection": "none" if name == "baseline" else "electron and muon pT cuts only"}
            joblib.dump({"pipeline": pipeline, "features": c.FEATURES, "metrics": metrics}, folder / "model.joblib")
            history.to_csv(folder / "training_history.csv", index=False)
            selected.loc[used, ["entry_id", "_stat_group", "sample", "Run", "Event", "label"]].to_csv(
                folder / "training_entries.csv", index=False)
            c.write_json(folder / "training_info.json", metrics)
            val = selected.loc[selected.split.eq("validation")]
            predicted = np.empty(len(val))
            for start in range(0, len(val), 100000):
                predicted[start:start + 100000] = pipeline.predict_proba(val.iloc[start:start + 100000][c.FEATURES])[:, 1]
            column = "score_nn0" if name == "baseline" else "score_nnp"
            table = pd.DataFrame({"entry_id": val.entry_id.to_numpy(), column: predicted})
            scores = scores.merge(table, on="entry_id", how="left", validate="one_to_one")
            for file in ("model.joblib", "training_history.csv", "training_entries.csv", "training_info.json"):
                rel = str((folder / file).relative_to(output))
                artifacts[rel] = c.sha256(folder / file)
            records.append(metrics)
        score_path = output / f"models/seed_{seed}/validation_scores.csv"
        scores.to_csv(score_path, index=False)
        artifacts[str(score_path.relative_to(output))] = c.sha256(score_path)
    result = {"signature": signature, "prepared_manifest_sha256": c.sha256(output / "prepared_manifest.json"),
              "config": cfg, "artifacts": artifacts, "training_runs": records, "versions": c.versions(),
              "primary_seed": cfg["training_seeds"][0],
              "test_policy": "No test predictions or performance metrics are produced during training.",
              "paired_comparison": "Same features, architecture, hyperparameters, seed list and group partitions. "
                                   "Training examples and conditional validation losses differ after preselection.",
              "training_budget": "matched entries per class" if cfg["match_training_budget"] else "available entries per class"}
    c.write_json(output / "training_manifest.json", result)
    print("Saved both model families. Reserved test performance remains unopened.", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path.cwd() / "selection_study")
    args = p.parse_args()
    train_models(args.output_dir)


if __name__ == "__main__":
    main()
