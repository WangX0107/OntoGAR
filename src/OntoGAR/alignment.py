"""Inference-only homology transfer and score fusion (no training dependencies)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from OntoGAR.utils.go_term_depth_sorter import _parse_obo_graph

ASPECTS = ("MF", "BP", "CC")
LONG_ASPECT = {"MF": "MFO", "BP": "BPO", "CC": "CCO"}
DIAMOND_VOTE_POWERS = {
    "bitscore": 0, "identity": 1, "identity_squared": 2,
    "identity_fourth": 4, "identity_eighth": 8,
}
CC_TERM_GATE_REPLAY = (25, 0.001, "identity_squared", "shorter")
CC_TERM_GATE_VARIANT = "replay_n25_e0.001_identity_squared_s0.5_a0.75_m1.0_d1.0_g0.0_t0.5"
CC_TERM_GATE_ALPHA, CC_TERM_GATE_SPREAD, CC_TERM_GATE_K, CC_TERM_GATE_STRENGTH = 0.75, 0.5, 4.0, 0.5
ASPECT_ALIASES = {"MF": "MF", "MFO": "MF", "molecular_function": "MF",
                  "BP": "BP", "BPO": "BP", "biological_process": "BP",
                  "CC": "CC", "CCO": "CC", "cellular_component": "CC"}
ROOTS = {"GO:0003674", "GO:0008150", "GO:0005575"}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_fasta(path):
    """Yield unique first-whitespace-delimited FASTA IDs and full sequences."""
    seen, name, parts = set(), None, []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    if not parts:
                        raise ValueError(f"Empty FASTA sequence: {name}")
                    yield name, "".join(parts)
                fields = line[1:].split()
                if not fields or fields[0] in seen:
                    raise ValueError("Empty or duplicate FASTA ID")
                name, parts = fields[0], []
                seen.add(name)
            else:
                if name is None:
                    raise ValueError("FASTA sequence before header")
                sequence = "".join(line.split()).upper()
                if not sequence.isalpha():
                    raise ValueError(f"Invalid protein sequence: {name}")
                parts.append(sequence)
    if name is not None:
        if not parts:
            raise ValueError(f"Empty FASTA sequence: {name}")
        yield name, "".join(parts)
    if not seen:
        raise ValueError("Empty FASTA file")


class GOOntology:
    """Active GO IDs, alt_id normalization, and is_a/part_of ancestor closure."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.nodes = _parse_obo_graph(self.path)
        self.aspects = {go: ASPECT_ALIASES[node.namespace]
                        for go, node in self.nodes.items()
                        if not node.is_obsolete and node.namespace in ASPECT_ALIASES}
        self.aliases = {}
        current = None
        with self.path.open(encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if line.startswith("["):
                    current = None
                elif line.startswith("id: GO:"):
                    current = line[4:].strip()
                elif line.startswith("alt_id: GO:") and current in self.aspects:
                    self.aliases[line[8:].strip()] = current
        if not self.aspects:
            raise ValueError("OBO contains no active GO terms")

    def canonical(self, go, aspect):
        aspect = ASPECT_ALIASES[aspect]
        go = self.aliases.get(go, go)
        if self.aspects.get(go) != aspect:
            raise ValueError(f"Unknown, obsolete or wrong-aspect GO: {aspect}/{go}")
        return go

    @lru_cache(maxsize=None)
    def ancestors(self, go):
        seen, pending = {go}, [go]
        while pending:
            for parent in self.nodes[pending.pop()].parents:
                if parent not in seen and self.aspects.get(parent) == self.aspects[go]:
                    seen.add(parent)
                    pending.append(parent)
        return frozenset(seen)

    def normalize_scores(self, scores, aspect):
        result = {}
        for go, value in scores.items():
            go = self.canonical(go, aspect)
            value = float(value)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid GO score: {go}/{value}")
            result[go] = max(result.get(go, 0.0), value)
        return result

    def propagate(self, scores, aspect):
        result = {}
        for go, score in self.normalize_scores(scores, aspect).items():
            for parent in self.ancestors(go):
                if parent not in ROOTS:
                    result[parent] = max(result.get(parent, 0.0), score)
        return result


@dataclass
class AlignmentResult:
    scores: dict = field(default_factory=dict)
    identity: dict = field(default_factory=dict)


def identity_confidence(identity, k):
    if identity is None or not 0 <= identity <= 1:
        raise ValueError("Fusion requires sequence identity in [0, 1]")
    return math.expm1(-k * identity) / math.expm1(-k) if k else identity


def centered_slope(alpha, spread, center):
    limits = [1.0]
    if center > 0:
        limits.append(alpha / center)
    if center < 1:
        limits.append((1 - alpha) / (1 - center))
    return spread * min(limits)


def gated_diamond_weight(weight, support, strength):
    return weight / (weight + (1 - weight) * math.exp(-strength * (2 * support - 1)))


def term_gate_protein_weight(identity, center):
    confidence = identity_confidence(identity, CC_TERM_GATE_K)
    slope = centered_slope(CC_TERM_GATE_ALPHA, CC_TERM_GATE_SPREAD, center)
    return min(1.0, max(0.0, CC_TERM_GATE_ALPHA + slope * (confidence - center)))


def fit_term_gate_centers(alignment, targets):
    """Fit a separate confidence mean on annotated validation targets in each aspect."""
    confidence = {aspect: [] for aspect in ASPECTS}
    for protein, aspect in sorted(set(targets)):
        result = alignment[protein]
        if result.scores.get(aspect):
            confidence[aspect].append(identity_confidence(result.identity[aspect], CC_TERM_GATE_K))
    if any(not values for values in confidence.values()):
        raise ValueError("Every aspect needs validation targets with DIAMOND scores")
    return {aspect: math.fsum(values) / len(values) for aspect, values in confidence.items()}


def load_cc_identity_center(path):
    experiment = json.loads(Path(path).read_text(encoding="utf-8"))
    if experiment["source_fusion_config"]["k"]["CC"] != CC_TERM_GATE_K:
        raise ValueError("The CC center was computed with a different identity exponent")
    centers = experiment.get("replay_identity_centers", {})
    if CC_TERM_GATE_VARIANT not in centers:
        raise ValueError(f"Missing matching calibration variant: {CC_TERM_GATE_VARIANT}")
    return centers[CC_TERM_GATE_VARIANT]


@dataclass
class FusionConfig:
    """Reference InterLabelGO+ presets; select weights on your validation set."""
    mode: str = "dynamic"
    model_weight: dict = field(default_factory=lambda: {"BP": .94, "CC": .55, "MF": .76})
    a: dict = field(default_factory=lambda: {"BP": .45, "CC": .45, "MF": .25})
    k: dict = field(default_factory=lambda: {"BP": 1.5, "CC": 4., "MF": 5.})
    # Preserve continuous scores for downstream CAFA threshold scans by default.
    threshold: float = 0.
    top_terms: int | None = None
    cc_identity_center: float | None = None
    term_gate_centers: dict | None = None

    def __post_init__(self):
        if self.mode not in ("fixed", "dynamic"):
            raise ValueError("Fusion mode must be fixed or dynamic")
        for mapping in (self.model_weight, self.a, self.k):
            if set(mapping) != set(ASPECTS):
                raise ValueError("Fusion parameters require MF, BP and CC")
            if any(not math.isfinite(float(v)) for v in mapping.values()):
                raise ValueError("Nonfinite fusion parameter")
        if any(not 0 <= v <= 1 for m in (self.model_weight, self.a) for v in m.values()):
            raise ValueError("Weights and a must be in [0, 1]")
        if any(v < 0 for v in self.k.values()):
            raise ValueError("k must be nonnegative")
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        if self.top_terms is not None and (isinstance(self.top_terms, bool)
                or not isinstance(self.top_terms, int) or self.top_terms < 1):
            raise ValueError("top_terms must be a positive integer or None")
        if self.cc_identity_center is not None and not 0 <= self.cc_identity_center <= 1:
            raise ValueError("CC identity center must be in [0, 1]")
        if self.term_gate_centers is not None:
            if self.cc_identity_center is not None:
                raise ValueError("Choose either CC-only or all-aspect term gating")
            if (not isinstance(self.term_gate_centers, dict)
                    or set(self.term_gate_centers) != set(ASPECTS)
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1
                           for v in self.term_gate_centers.values())):
                raise ValueError("Term gate centers must contain MF, BP and CC values in [0, 1]")

    @property
    def gate_centers(self):
        if self.term_gate_centers is not None:
            return self.term_gate_centers
        return {"CC": self.cc_identity_center} if self.cc_identity_center is not None else {}

    def weight(self, aspect, alignment):
        if not alignment.scores.get(aspect):
            return 1.0  # An absent hit must never attenuate model predictions.
        if self.mode == "fixed":
            return float(self.model_weight[aspect])
        if aspect not in alignment.identity:
            raise ValueError(f"Dynamic fusion requires sequence identity for {aspect}")
        identity = float(alignment.identity[aspect])
        if not math.isfinite(identity) or not 0 <= identity <= 1:
            raise ValueError("Sequence identity must be in [0, 1], not percent")
        return self.a[aspect] + (1 - self.a[aspect]) * math.exp(-self.k[aspect] * identity)


def fuse_scores(model_scores, alignment, ontology, config):
    """Union candidates, zero-fill, blend, close ancestors, then filter/rank."""
    output = {}
    gate_centers = config.gate_centers
    for aspect in ASPECTS:
        model = ontology.normalize_scores(model_scores.get(aspect, {}), aspect)
        homology = ontology.normalize_scores(alignment.scores.get(aspect, {}), aspect)
        terms = model.keys() | homology.keys()
        diagnostics = {}
        if aspect in gate_centers:
            base = term_gate_protein_weight(alignment.identity.get(aspect), gate_centers[aspect]) if homology else 0.0
            weight = 1 - base
            term_weights = {
                go: gated_diamond_weight(base, homology.get(go, 0.), CC_TERM_GATE_STRENGTH)
                for go in terms
            }
            diagnostics = {"weight_scope": "protein_base_before_go_gate", "diamond_weight_by_go": term_weights}
            mixed = {go: (1 - w) * model.get(go, 0.) + w * homology.get(go, 0.)
                     for go, w in term_weights.items()}
        else:
            weight = config.weight(aspect, alignment)
            mixed = {go: weight * model.get(go, 0.) + (1 - weight) * homology.get(go, 0.)
                     for go in terms}
        closed = ontology.propagate(mixed, aspect)
        ranked = sorted(((go, score) for go, score in closed.items()
                         if score > 0 and score >= config.threshold), key=lambda row: (-row[1], row[0]))
        selected = dict(ranked[:config.top_terms])
        output[aspect] = {"model_scores": model, "alignment_scores": homology,
                          "model_weight": weight, "sequence_identity": alignment.identity.get(aspect),
                          "fused_scores": mixed, "propagated_scores": closed,
                          "prediction_scores": selected, "predicted_terms": list(selected), **diagnostics}
    return output


class AlignmentKNN:
    """DIAMOND search against per-aspect training databases, or existing TSV scores."""

    def __init__(self, database_dir, ontology, *, diamond="diamond", threads=4,
                 evalue=10., max_hits=500, sensitivity="ultra-sensitive", exclude_self=True):
        self.database_dir = Path(database_dir).resolve()
        self.ontology = ontology
        self.diamond, self.threads = str(diamond), threads
        self.evalue, self.max_hits = evalue, max_hits
        if threads < 1 or max_hits < 1 or not math.isfinite(evalue) or evalue <= 0:
            raise ValueError("Invalid DIAMOND search parameters")
        if sensitivity not in ("fast", "mid-sensitive", "sensitive", "more-sensitive",
                               "very-sensitive", "ultra-sensitive"):
            raise ValueError("Unknown DIAMOND sensitivity")
        self.sensitivity, self.exclude_self = sensitivity, exclude_self
        manifest = self.database_dir / "alignment_manifest.json"
        if manifest.exists():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if data["ontology_sha256"] != file_hash(ontology.path):
                raise ValueError("Alignment database and inference OBO differ")
            for name, digest in data["outputs"].items():
                if file_hash(self.database_dir / name) != digest:
                    raise ValueError(f"Alignment database file changed: {name}")

    @staticmethod
    def build_database(train_fasta, train_terms, output_dir, ontology, *, diamond="diamond", threads=4,
                       unresolved_go_policy="error"):
        """Build from explicit training inputs only. Existing directories are protected."""
        if threads < 1:
            raise ValueError("threads must be positive")
        if unresolved_go_policy not in ("error", "exclude"):
            raise ValueError("unresolved_go_policy must be error or exclude")
        sequences = dict(read_fasta(train_fasta))
        labels = {aspect: {} for aspect in ASPECTS}
        exclusions, input_pairs = [], set()
        row_n = 0
        with Path(train_terms).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            fields = set(reader.fieldnames or [])
            id_col = "protein_id" if "protein_id" in fields else "EntryID"
            go_col = "go_id" if "go_id" in fields else "term"
            if not {id_col, go_col, "aspect"} <= fields:
                raise ValueError("Training TSV requires protein_id/EntryID, go_id/term, aspect")
            for line_number, row in enumerate(reader, 2):
                row_n += 1
                protein = row[id_col].strip()
                if protein not in sequences:
                    raise ValueError(f"Training label has no sequence: {protein}")
                aspect = ASPECT_ALIASES[row["aspect"].strip()]
                input_pairs.add((protein, aspect))
                original_go = row[go_col].strip()
                if len(original_go) != 10 or not original_go.startswith("GO:") or not original_go[3:].isdigit():
                    raise ValueError(f"Malformed training GO ID at line {line_number}: {original_go}")
                candidate = ontology.aliases.get(original_go, original_go)
                node = ontology.nodes.get(candidate)
                reason = "unknown_go" if node is None else "obsolete_go" if node.is_obsolete else None
                if reason and unresolved_go_policy == "exclude":
                    exclusions.append({"source_line": line_number, "protein_id": protein,
                                       "aspect": aspect, "go_id": original_go, "reason": reason})
                    continue
                # Known active terms in the wrong namespace remain a hard error.
                go = ontology.canonical(original_go, aspect)
                labels[aspect].setdefault(protein, set()).update(ontology.ancestors(go))
        if any(not labels[a] for a in ASPECTS):
            raise ValueError("Training labels must contain all three GO aspects")
        out = Path(output_dir).resolve()
        out.mkdir(parents=True, exist_ok=False)
        with (out / "excluded_training_annotations.tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["source_line", "protein_id", "aspect", "go_id", "reason"], delimiter="\t")
            writer.writeheader()
            writer.writerows(exclusions)
        valid_pairs = {(p, a) for a in ASPECTS for p in labels[a]}
        annotation_audit = {"unresolved_go_policy": unresolved_go_policy, "input_annotation_rows": row_n,
                            "excluded_annotation_rows": len(exclusions),
                            "excluded_unique_go_n": len({row["go_id"] for row in exclusions}),
                            "protein_aspect_pairs_without_valid_labels": len(input_pairs - valid_pairs),
                            "excluded_by_reason": {reason: sum(row["reason"] == reason for row in exclusions)
                                                   for reason in ("unknown_go", "obsolete_go")},
                            "ontology_sha256": file_hash(ontology.path),
                            "scope": "alignment training annotations only; model scores and CAFA truth unchanged"}
        (out / "training_annotation_audit.json").write_text(json.dumps(annotation_audit, indent=2), encoding="utf-8")
        print(f"Alignment training annotations: {row_n} rows; {len(exclusions)} unresolved rows excluded "
              f"(policy={unresolved_go_policy}); audit: {out / 'excluded_training_annotations.tsv'}", flush=True)
        for aspect in ASPECTS:
            directory = out / LONG_ASPECT[aspect]
            directory.mkdir()
            fasta = directory / "AlignmentKNN.fasta"
            terms = out / (LONG_ASPECT[aspect] + "_Term")
            with fasta.open("w", encoding="utf-8") as seq_out, terms.open("w", encoding="utf-8") as term_out:
                for protein, gos in sorted(labels[aspect].items()):
                    seq_out.write(f">{protein}\n{sequences[protein]}\n")
                    term_out.write(f"{protein}\t{','.join(sorted(gos))}\n")
            subprocess.run([str(diamond), "makedb", "--in", str(fasta), "--db",
                            str(directory / "AlignmentKNN"), "--threads", str(threads)], check=True)
        manifest = {"schema_version": 1, "ontology_sha256": file_hash(ontology.path),
                    "training_annotation_audit": annotation_audit,
                    "training_inputs": {str(Path(p).resolve()): file_hash(p) for p in (train_fasta, train_terms)},
                    "outputs": {p.relative_to(out).as_posix(): file_hash(p) for p in out.rglob("*") if p.is_file()}}
        (out / "alignment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out

    def _labels(self, aspect):
        labels = {}
        path = self.database_dir / (LONG_ASPECT[aspect] + "_Term")
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                fields = line.strip().split()
                if len(fields) < 2 or fields[0] in labels:
                    raise ValueError(f"Malformed or duplicate alignment label: {path}")
                terms = {self.ontology.canonical(go, aspect) for field in fields[1:] for go in field.split(",")}
                labels[fields[0]] = set().union(*(self.ontology.ancestors(go) for go in terms))
        return labels

    def score_hits(self, path, labels, query_ids, aspect, *, vote="identity", identity_span="shorter",
                   evalue=None, max_hits=None):
        """Collapse duplicate HSPs per target, then normalize the hit votes."""
        if vote not in DIAMOND_VOTE_POWERS:
            raise ValueError(f"Unknown DIAMOND vote: {vote}")
        power = DIAMOND_VOTE_POWERS[vote]
        if identity_span not in ("shorter", "longer"):
            raise ValueError("Identity span must be shorter or longer")
        identity_index = 2 if identity_span == "shorter" else 1
        evalue_limit = self.evalue if evalue is None else evalue
        hit_limit = self.max_hits if max_hits is None else max_hits
        hits = {q: {} for q in query_ids}
        with Path(path).open(encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream, delimiter="\t"):
                if not row:
                    continue
                if len(row) != 8:
                    raise ValueError("DIAMOND output requires 8 fields")
                query, target = row[:2]
                if query not in hits:
                    raise ValueError(f"Unexpected DIAMOND query: {query}")
                if self.exclude_self and query == target:
                    continue
                if target not in labels:
                    raise ValueError(f"DIAMOND target missing training labels: {target}")
                bits, percent, evalue, qlen, slen, nident = map(float, row[2:])
                if (not all(math.isfinite(v) for v in (bits, percent, evalue, qlen, slen, nident))
                        or bits <= 0 or min(qlen, slen) <= 0 or not 0 <= nident <= min(qlen, slen)
                        or not 0 <= percent <= 100 or evalue < 0):
                    raise ValueError("Invalid DIAMOND hit values")
                if evalue > evalue_limit:
                    continue
                hit = (bits, nident / max(qlen, slen), nident / min(qlen, slen))
                previous = hits[query].get(target)
                if previous is None or hit > previous:
                    hits[query][target] = hit
        result = {}
        for query, targets in hits.items():
            ranked = sorted(targets.items(), key=lambda item: (-item[1][0], item[0]))[:hit_limit]
            if not ranked:
                continue
            votes = [(target, bits * ident ** power)
                     for target, (bits, ident, _) in ranked]
            total = sum(weight for _, weight in votes)
            if total <= 0:
                continue
            scores = {}
            for target, weight in votes:
                for go in labels[target]:
                    scores[go] = scores.get(go, 0.) + weight / total
            # Suppress only floating point summation overshoot.
            scores = {go: min(value, 1.) for go, value in scores.items()}
            top = ranked[:5]
            identity = sum(h[0] * h[identity_index] for _, h in top) / sum(h[0] for _, h in top)
            result[query] = (self.ontology.propagate(scores, aspect), identity)
        return result

    def search_fasta(self, fasta, work_dir, *, cc_term_gate=False, term_gate_aspects=()):
        queries = dict(read_fasta(fasta))
        results = {q: AlignmentResult() for q in queries}
        work = Path(work_dir).resolve()
        work.mkdir(parents=True, exist_ok=False)
        for aspect in ASPECTS:
            database = self.database_dir / LONG_ASPECT[aspect] / "AlignmentKNN.dmnd"
            if not database.is_file():
                raise FileNotFoundError(database)
            labels = self._labels(aspect)
            hits = work / (aspect + "_hits.tsv")
            subprocess.run([self.diamond, "blastp", "--db", str(database), "--query", str(Path(fasta).resolve()),
                            "--out", str(hits), "--outfmt", "6", "qseqid", "sseqid", "bitscore", "pident",
                            "evalue", "qlen", "slen", "nident", "--threads", str(self.threads),
                            "--evalue", str(self.evalue), "--max-target-seqs", str(self.max_hits),
                            "--" + self.sensitivity], check=True)
            options = {}
            if aspect in term_gate_aspects or aspect == "CC" and cc_term_gate:
                max_hits, evalue, vote, identity_span = CC_TERM_GATE_REPLAY
                options = dict(max_hits=max_hits, evalue=evalue, vote=vote, identity_span=identity_span)
            for query, (scores, identity) in self.score_hits(hits, labels, queries, aspect, **options).items():
                results[query].scores[aspect] = scores
                results[query].identity[aspect] = identity
        return results

    @staticmethod
    def read_predictions(path, ontology, *, seqid_path=None):
        """Read original AlignmentKNN.tsv; optional seqid.tsv supplies mean-top identity."""
        results = {}
        for source, identity_only in ((path, False), (seqid_path, True)):
            if source is None:
                continue
            with Path(source).open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, delimiter="\t")
                fields = set(reader.fieldnames or [])
                id_col = "protein_id" if "protein_id" in fields else "EntryID"
                go_col = "go_id" if "go_id" in fields else "term"
                required = {id_col, "aspect"} | ({"max_seqid"} if identity_only else {go_col, "score"})
                if not required <= fields:
                    raise ValueError(f"Missing AlignmentKNN TSV columns: {required - fields}")
                for row in reader:
                    protein = row[id_col].strip()
                    if not protein:
                        raise ValueError("Empty alignment protein ID")
                    aspect = ASPECT_ALIASES[row["aspect"].strip()]
                    result = results.setdefault(protein, AlignmentResult())
                    if not identity_only:
                        scores = ontology.normalize_scores({row[go_col].strip(): float(row["score"])}, aspect)
                        target = result.scores.setdefault(aspect, {})
                        for go, value in scores.items():
                            if go not in ROOTS:
                                target[go] = max(target.get(go, 0.), value)
                    if row.get("max_seqid", "").strip():
                        value = float(row["max_seqid"])
                        if not math.isfinite(value) or not 0 <= value <= 1:
                            raise ValueError("max_seqid must be in [0, 1]")
                        if aspect in result.identity and not math.isclose(result.identity[aspect], value, abs_tol=1e-6):
                            raise ValueError(f"Inconsistent alignment identity: {protein}/{aspect}")
                        result.identity[aspect] = value
        return results
