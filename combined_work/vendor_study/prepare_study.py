"""Prepare the untouched baseline, paper masks, and one common group split."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import physics_inputs as physics
import study_core as c


def fixed_split(meta, seed):
    keys = pd.MultiIndex.from_frame(meta[["sample", "Run", "Event"]].astype(str))
    group = pd.factorize(keys, sort=False)[0]
    audit = pd.DataFrame({"group": group, "label": meta.label, "channel": meta.channel})
    if audit.groupby("group").label.nunique().max() != 1:
        raise ValueError("An MC ID group has conflicting truth labels.")
    counts = audit.drop_duplicates(["group", "label"]).groupby("label").size()
    if (counts.reindex([0, 1], fill_value=0) < 5).any():
        raise ValueError("Need at least five independent MC ID groups per truth class.")
    strata = meta.label.astype(str) + "_" + meta.channel.astype(str)
    sizes = pd.DataFrame({"stratum": strata, "group": group}).drop_duplicates()
    if sizes.groupby("stratum").size().min() < 5:
        strata = meta.label.astype(str)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fold = np.full(len(meta), -1, int)
    for number, (_, indices) in enumerate(splitter.split(np.zeros((len(meta), 1)), strata, group)):
        fold[indices] = number
    split = np.where(fold == 0, "test", np.where(fold == 1, "validation", "train"))
    if pd.DataFrame({"group": group, "split": split}).groupby("group").split.nunique().max() != 1:
        raise RuntimeError("The split leaked an event group.")
    for name in ("train", "validation", "test"):
        if set(meta.loc[split == name, "label"]) != {0, 1}:
            raise ValueError(f"The {name} partition lacks a truth class.")
    return group, split


def weight_table(cfg):
    if not cfg["sample_weights_csv"]:
        return None
    table = pd.read_csv(cfg["sample_weights_csv"], dtype={"sample": str})
    if not {"sample", "weight"} <= set(table) or table["sample"].duplicated().any():
        raise ValueError("Sample weights require unique sample,weight rows.")
    return table.set_index("sample")["weight"]


def prepare(input_dir, output_dir, cfg):
    input_dir, output = Path(input_dir).resolve(), Path(output_dir).resolve()
    files = {folder: sorted((input_dir / folder).glob("*.csv")) for folder in ("MC", "data")}
    if not files["MC"]:
        raise FileNotFoundError(f"No raw MC/*.csv found under {input_dir}.")
    for folder, paths in files.items():
        for path in paths:
            physics.sample_info(path, folder)
    raw_columns = {}
    for folder, paths in files.items():
        columns = []
        for path in paths:
            header = pd.read_csv(path, encoding="utf-8-sig", nrows=0).columns.str.strip().tolist()
            columns.extend(name for name in header if name not in columns)
        raw_columns[folder] = columns
    raw = [{"path": str(path.relative_to(input_dir)), "sha256": c.sha256(path)}
           for paths in files.values() for path in paths]
    signature = c.json_hash({"config": cfg, "raw_files": raw,
                             "preparer": c.sha256(__file__),
                             "physics": c.sha256(physics.__file__), "core": c.sha256(c.__file__),
                             "weights_sha256": c.sha256(cfg["sample_weights_csv"]) if cfg["sample_weights_csv"] else None})
    manifest_path = output / "prepared_manifest.json"
    if manifest_path.exists():
        existing = c.prepared_manifest(output)
        if existing["signature"] != signature:
            raise ValueError("This output directory belongs to a different input/configuration. "
                             "Use a NEW --output-dir to keep comparisons reproducible.")
        print("Preparation already complete; verified the existing baseline and split.", flush=True)
        if cfg["export_full_datasets"]:
            from materialize_selection import materialize
            materialize(output, "all")
        return existing
    if output == input_dir or output in (input_dir / "MC", input_dir / "data"):
        raise ValueError("Choose a separate study output directory.")
    output.mkdir(parents=True, exist_ok=True)
    c.write_json(output / "run_config.json", cfg)
    processed = output / "processed"
    processed.mkdir(exist_ok=True)
    weights = weight_table(cfg)
    cutflow, copies = [], []
    empty_schema = None
    seen_data = {}
    for folder in ("MC", "data"):
        combined = processed / ("mc_selected.csv" if folder == "MC" else "data_selected.csv")
        first, next_entry, output_columns = True, 0, None
        for path in files[folder]:
            offset, removed, retained = 0, 0, 0
            seen_mc = set()
            print(f"Preparing {folder}/{path.name} ...", flush=True)
            reader = pd.read_csv(path, encoding="utf-8-sig", dtype={"Run": str, "Event": str},
                                 chunksize=cfg["chunk_size"], float_precision="round_trip")
            for raw_chunk in reader:
                selected, flows = physics.prepare_sample(path, folder, raw_chunk, offset)
                offset += len(raw_chunk)
                cutflow.extend(flows)
                selected = c.add_cuts(selected, cfg)
                if folder == "data":
                    selected["event_weight"] = 1.0
                elif cfg["event_weight_column"]:
                    name = cfg["event_weight_column"]
                    if name not in selected:
                        raise ValueError(f"{path.name} lacks event-weight column {name}.")
                    selected["event_weight"] = pd.to_numeric(selected[name], errors="raise")
                elif weights is not None:
                    selected["event_weight"] = selected["sample"].map(weights)
                else:
                    selected["event_weight"] = 1.0
                w = selected.event_weight.to_numpy(float)
                if not np.isfinite(w).all() or (w < 0).any():
                    raise ValueError(f"{path.name}: weights must be complete, finite and nonnegative.")
                # Exact content copies only. Distinct MC candidates retain their shared group.
                checked = physics.LEPTON_COLUMNS + ["event_weight"]
                content = pd.util.hash_pandas_object(selected[checked].astype(np.float64), index=False).to_numpy(np.uint64)
                keep = np.ones(len(selected), bool)
                rows = selected[["Run", "Event"]].astype(str).to_numpy()
                years = selected["year"].to_numpy(int)
                for i, ((run, event), digest) in enumerate(zip(rows, content)):
                    if folder == "MC":
                        identity = (run, event, int(digest))
                        if identity in seen_mc:
                            keep[i] = False
                        else:
                            seen_mc.add(identity)
                    else:
                        identity = (int(years[i]), run, event)
                        if identity in seen_data:
                            if seen_data[identity] != int(digest):
                                raise ValueError("Collision data have different candidates for the same year/Run/Event. "
                                                 "Define the physical candidate rule before interpreting event counts.")
                            keep[i] = False
                        else:
                            seen_data[identity] = int(digest)
                removed += int((~keep).sum())
                selected = selected.loc[keep].copy()
                selected["entry_id"] = np.arange(next_entry, next_entry + len(selected), dtype=np.int64)
                next_entry += len(selected)
                retained += len(selected)
                if output_columns is None:
                    output_columns = raw_columns[folder] + [name for name in selected if name not in raw_columns[folder]]
                selected = selected.reindex(columns=output_columns)
                empty_schema = selected.iloc[:0]
                selected.to_csv(combined, mode="w" if first else "a", header=first, index=False)
                first = False
            copies.append({"folder": folder, "sample": path.stem, "raw_rows": offset,
                           "exact_copies_removed": removed, "retained_entries": retained})
        if first:
            if empty_schema is None:
                raise ValueError("No valid MC schema was found.")
            empty_schema.to_csv(combined, index=False)
    mc_path = processed / "mc_selected.csv"
    metadata = ["entry_id", "sample", "Run", "Event", "label", "process", "year", "channel", "event_weight",
                "sel_pt", "sel_paper"] + [f"cut_{key}" for key in c.CUTS]
    meta = pd.read_csv(mc_path, usecols=metadata, dtype={"Run": str, "Event": str})
    if meta.empty or meta.event_weight.sum() <= 0:
        raise ValueError("No usable positive-weight MC remains.")
    group, split = fixed_split(meta, cfg["split_seed"])
    meta["_stat_group"], meta["split"] = group, split
    for name in ("train", "validation", "test"):
        for label in (0, 1):
            if meta.loc[meta.split.eq(name) & meta.label.eq(label), "event_weight"].sum() <= 0:
                raise ValueError(f"{name} has no positive evaluation weight for truth class {label}.")
    manifest_columns = ["entry_id", "sample", "Run", "Event", "_stat_group", "split"]
    meta[manifest_columns].to_csv(output / "split_manifest.csv", index=False)
    mask_columns = ["entry_id", "_stat_group", "split", "sel_pt", "sel_paper"] + [f"cut_{key}" for key in c.CUTS]
    meta[mask_columns].to_csv(output / "selection_masks.csv", index=False)
    # A selected ID table is a dataset view into the common physical baseline.
    datasets = output / "datasets"
    datasets.mkdir(exist_ok=True)
    for method in ["paper", "pt"] + [f"cut_{key}" for key in c.CUTS]:
        meta.loc[c.eligibility(meta, method), manifest_columns].to_csv(datasets / f"{method}_mc_ids.csv", index=False)
    rows = []
    for (name, process), part in meta.groupby(["split", "process"]):
        rows.append({"split": name, "process": process, "entries": len(part),
                     "independent_id_groups": part._stat_group.nunique(),
                     "sumw": part.event_weight.sum(), "pt_entries": int(part.sel_pt.sum()),
                     "paper_entries": int(part.sel_paper.sum())})
    pd.DataFrame(rows).to_csv(output / "split_audit.csv", index=False)
    if cutflow:
        flow = pd.DataFrame(cutflow)
        group_columns = ["sample", "year", "process", "sample_type", "cut"]
        flow = flow.groupby(group_columns, sort=False, as_index=False).n_events.sum()
        totals = flow.loc[flow.cut.eq("input")].set_index("sample").n_events
        flow["fraction_of_input"] = flow.n_events / flow["sample"].map(totals)
        flow.to_csv(output / "preparation_cutflow.csv", index=False)
    pd.DataFrame(copies).to_csv(output / "duplicate_audit.csv", index=False)
    artifacts = ["processed/mc_selected.csv", "processed/data_selected.csv", "split_manifest.csv", "selection_masks.csv"]
    result = {"signature": signature, "config": cfg, "input_dir": str(input_dir), "raw_files": raw,
              "artifacts": {rel: c.sha256(output / rel) for rel in artifacts},
              "versions": c.versions(), "mc_entries": len(meta), "mc_id_groups": int(meta._stat_group.nunique()),
              "normalization": "supplied_nonnegative_weights" if (weights is not None or cfg["event_weight_column"])
                               else "unit_weights_available_MC_mixture",
              "selection_scope": "Partial reproduction of paper kinematics; no new isolation, SIP, ID or FSR reconstruction.",
              "candidate_policy": "Exact content hashes remove copies. Distinct MC candidates with the same sample/Run/Event "
                                  "remain entries in one statistical/split group. Counts are not proven unique physical events.",
              "split_role": "Fixed before paper selections; approximately 60% train, 20% validation, 20% reserved test."}
    c.write_json(manifest_path, result)
    if cfg["export_full_datasets"]:
        from materialize_selection import materialize
        materialize(output, "all")
    print(f"Baseline: {len(meta):,} MC entries in {meta._stat_group.nunique():,} ID groups. "
          "Paper cuts are masks; the baseline retains failing rows.", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=Path.cwd())
    p.add_argument("--output-dir", type=Path, default=Path.cwd() / "selection_study")
    p.add_argument("--config", type=Path)
    args = p.parse_args()
    path = args.config or (args.output_dir / "run_config.json" if (args.output_dir / "run_config.json").exists() else None)
    prepare(args.input_dir, args.output_dir, c.load_config(path))


if __name__ == "__main__":
    main()
