"""Export the completed FINAL fusion output and run the existing official backend."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from OntoGAR.alignment import ASPECTS, ASPECT_ALIASES, ROOTS, GOOntology, file_hash
from OntoGAR.utils.cafa_official import run_official


def read_targets(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not {"protein_id", "aspect"} <= set(reader.fieldnames or []):
            raise ValueError("Target TSV requires protein_id and aspect")
        keys = [(r["protein_id"].strip(), ASPECT_ALIASES[r["aspect"]]) for r in reader]
    if not keys or len(keys) != len(set(keys)) or any(not p for p, _ in keys):
        raise ValueError("Empty or duplicate CAFA targets")
    return set(keys)


def read_truth(path, ontology):
    """Accept original two-column CAFA truth, or a headered annotation TSV."""
    truth = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        first = next(reader, None)
        if not first:
            raise ValueError("Empty CAFA truth")
        headered = first[0] in ("EntryID", "protein_id")
        if headered:
            id_col = "protein_id" if "protein_id" in first else "EntryID"
            go_col = "go_id" if "go_id" in first else "term"
            if not {id_col, go_col, "aspect"} <= set(first):
                raise ValueError("Truth TSV requires protein_id/EntryID, go_id/term, aspect")
            indexes = [first.index(c) for c in (id_col, go_col, "aspect")]
        else:
            from itertools import chain
            reader = chain([first], reader)
        for row in reader:
            if not row:
                continue
            if headered:
                if len(row) != len(first):
                    raise ValueError("Malformed truth TSV row")
                protein, go, aspect = [row[i].strip() for i in indexes]
                aspect = ASPECT_ALIASES[aspect]
            else:
                if len(row) != 2:
                    raise ValueError("Headerless CAFA truth must have protein ID and GO ID")
                protein, go = [field.strip() for field in row]
                canonical = ontology.aliases.get(go, go)
                aspect = ontology.aspects.get(canonical)
                if aspect is None:
                    raise ValueError(f"Unknown original reference GO: {go}")
            go = ontology.canonical(go, aspect)
            if not protein:
                raise ValueError("Empty truth protein ID")
            truth.setdefault((protein, aspect), set()).add(go)
    if not truth or any(not (terms - ROOTS) for terms in truth.values()):
        raise ValueError("Each reference protein/aspect requires active nonroot GO terms")
    return truth


def export_final_predictions(inference_dir, obo, *, truth_path=None, ia_path=None,
                             reference_bundle=None, threshold_step=.01, n_cpu=1, output=None):
    """Validate completed final TSV and export it without rescoring or thresholding."""
    if not math.isfinite(threshold_step) or not 0 < threshold_step < 1 or n_cpu < 1:
        raise ValueError("Invalid official CAFA threshold step or CPU count")
    if bool(reference_bundle) == bool(truth_path):
        raise ValueError("Choose either an original reference bundle or original truth TSV")
    directory = Path(inference_dir).resolve()
    manifest_path = directory / "prediction_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("CAFA evaluation requires completed final predictions")
    for name, digest in manifest["outputs"].items():
        if file_hash(directory / name) != digest:
            raise ValueError(f"Completed prediction output changed: {name}")
    for name in ("predictions.tsv", "proteins.tsv"):
        if name not in manifest["outputs"]:
            raise ValueError(f"Final output is not sealed in prediction manifest: {name}")
    obo = Path(obo).resolve()
    expected_obo = manifest.get("ontology_sha256")
    if expected_obo is None:
        # Compatibility with v1 exports from the preceding incremental package.
        expected_obo = manifest["sources"].get(str(Path(manifest["command"]["obo"]).resolve()))
    if expected_obo != file_hash(obo):
        raise ValueError("CAFA OBO differs from inference OBO")
    ontology = GOOntology(obo)
    queries = read_targets(directory / "proteins.tsv")
    reference_audit, expected_targets = None, None
    source_files = [manifest_path, obo]
    if reference_bundle:
        if ia_path:
            raise ValueError("A reference bundle supplies its own original IA")
        bundle = Path(reference_bundle).resolve()
        reference_audit = json.loads((bundle / "audit.json").read_text(encoding="utf-8"))
        if reference_audit.get("status") not in ("exported_not_evaluated", "official_evaluated"):
            raise ValueError("Original CAFA reference bundle is incomplete")
        for name, digest in reference_audit["files"].items():
            if file_hash(bundle / name) != digest:
                raise ValueError(f"Original reference bundle changed: {name}")
        if file_hash(bundle / "original_go.obo") != file_hash(obo):
            raise ValueError("Original reference bundle and inference OBO differ")
        truth_path, ia_path = bundle / "truth.tsv", bundle / "original_IA.txt"
        expected_targets = read_targets(bundle / "targets.tsv")
        source_files.extend([bundle / "audit.json", bundle / "targets.tsv"])
    if not ia_path:
        raise ValueError("Official weighted CAFA evaluation requires original IA via --cafa-ia")
    truth_path, ia_path = Path(truth_path).resolve(), Path(ia_path).resolve()
    source_files.extend([truth_path, ia_path])
    truth = read_truth(truth_path, ontology)
    if expected_targets is not None and set(truth) != expected_targets:
        raise ValueError("Original reference truth/target universe mismatch")
    # Do not invent annotations in missing namespaces or drop query proteins.
    # A zero-prediction annotated protein stays in truth and in official recall.
    if not set(truth) <= queries or {p for p, _ in truth} != {p for p, _ in queries}:
        raise ValueError("Reference/query protein universe mismatch; use the original evaluation FASTA")
    ia_count = 0
    with ia_path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 2:
                raise ValueError("IA must be the original headerless GO/value table")
            value = float(fields[1])
            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid IA weight")
            ia_count += 1
    if not ia_count:
        raise ValueError("Empty original IA file")
    out = Path(output).resolve() if output else directory / "cafa"
    out.mkdir(parents=True, exist_ok=False)
    (out / "predictions").mkdir()
    predicted_pairs, seen = set(), set()
    with (directory / "predictions.tsv").open(encoding="utf-8-sig", newline="") as source, \
         (out / "predictions/Onto_aligment.tsv").open("w", encoding="utf-8") as target:
        reader = csv.DictReader(source, delimiter="\t")
        if not {"protein_id", "aspect", "go_id", "score"} <= set(reader.fieldnames or []):
            raise ValueError("Invalid final prediction TSV schema")
        for row in reader:
            protein, aspect = row["protein_id"], ASPECT_ALIASES[row["aspect"]]
            if (protein, aspect) not in queries:
                raise ValueError("Final prediction is outside the sealed query universe")
            go = ontology.canonical(row["go_id"], aspect)
            key = (protein, go)
            if key in seen:
                raise ValueError("Duplicate GO in final prediction output")
            seen.add(key)
            score = float(row["score"])
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid final prediction score")
            if score > 0:
                # Only adapt four-column output to official three-column format.
                # Preserve the final fused value; no binary score substitution.
                target.write(f"{protein}\t{go}\t{score:.17g}\n")
                predicted_pairs.add((protein, aspect))
    with (out / "truth.tsv").open("w", encoding="utf-8") as stream:
        for (protein, _), terms in sorted(truth.items()):
            for go in sorted(terms):
                stream.write(f"{protein}\t{go}\n")
    with (out / "targets.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["protein_id", "aspect"])
        writer.writerows(sorted(truth))
    for source, name in ((obo, "original_go.obo"), (ia_path, "original_IA.txt")):
        (out / name).write_bytes(source.read_bytes())
    settings = dict(normalization="cafa", propagation="max", max_terms=None,
                    no_orphans=False, threshold_step=threshold_step, n_cpu=n_cpu)
    (out / "official_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    audit = {"status": "exported_not_evaluated", "protocol": "ontogar.final_alignment_cafa.v1",
             "prediction_source": "completed predictions.tsv; final fused scores",
             "prediction_manifest_sha256": file_hash(manifest_path),
             "prediction_file_sha256": file_hash(directory / "predictions.tsv"),
             "evaluation_mode": "continuous", "fusion_enabled": manifest["fusion_enabled"],
             "fusion_config": manifest["fusion_config"], "reference_bundle": str(reference_bundle) if reference_bundle else None,
             "reference_protocol": reference_audit.get("protocol") if reference_audit else None,
             "namespace_counts": {a: sum(k[1] == a for k in truth) for a in ASPECTS},
             "protein_aspect_n": len(truth), "empty_score_records": len(set(truth) - predicted_pairs),
             "unannotated_query_aspect_n": len(queries - set(truth)),
             "reference_note": "Original truth and IA; no vocabulary filtering, resplitting, or IA refitting",
             "sources": {str(p): file_hash(p) for p in source_files},
             "files": {p.relative_to(out).as_posix(): file_hash(p) for p in out.rglob("*") if p.is_file()}}
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return out


def evaluate_final_predictions(inference_dir, obo, **kwargs):
    bundle = export_final_predictions(inference_dir, obo, **kwargs)
    run_official(bundle)
    return bundle
