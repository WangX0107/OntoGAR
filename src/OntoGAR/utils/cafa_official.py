"""GO reader and official CAFA backend for OntoGAR reference-set evaluation.

No model-framework dependency; evaluation parameters are read from the sealed bundle.
"""


import csv
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path


ASPECTS = {'MF':'MF','BP':'BP','CC':'CC','molecular_function':'MF','biological_process':'BP','cellular_component':'CC'}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write_json(p, o):
    p.write_text(json.dumps(o, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def load_terms(obo):
    terms = {}
    aliases = {}
    obj = None

    def flush():
        if obj and obj.get('id') and (not obj.get('obsolete')) and (obj.get('namespace') in ASPECTS):
            terms[obj['id']] = ASPECTS[obj['namespace']]
            for t in [obj['id'], *obj['alt']]:
                aliases[t] = obj['id']
    for line in obo.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line.startswith('['):
            flush()
            obj = {'alt': []} if line == '[Term]' else None
        elif obj is not None and ': ' in line:
            k, v = line.split(': ', 1)
            if k in ['id', 'namespace']:
                obj[k] = v
            elif k == 'is_obsolete':
                obj['obsolete'] = v == 'true'
            elif k == 'alt_id':
                obj['alt'].append(v)
    flush()
    if not terms:
        raise ValueError('No active GO terms in OBO')
    return (terms, aliases)


def run_official(directory):
    directory = Path(directory).resolve()
    result = directory / 'official_results'
    if result.exists():
        raise FileExistsError(f'Refusing to overwrite {result}')
    try:
        version = importlib.metadata.version('cafaeval')
        from cafaeval.evaluation import cafa_eval
    except (ImportError, importlib.metadata.PackageNotFoundError) as e:
        raise RuntimeError('Install cafaeval in this environment first; exported original inputs can be retained') from e
    audit = json.loads((directory / 'audit.json').read_text(encoding='utf-8'))
    for name, digest in audit['files'].items():
        if sha(directory / name) != digest:
            raise ValueError(f'Exported input changed: {name}')
    s = json.loads((directory / 'official_settings.json').read_text(encoding='utf-8'))
    kwargs = dict(ia=str(directory / 'original_IA.txt'), no_orphans=s['no_orphans'], norm=s['normalization'], prop=s['propagation'], max_terms=s['max_terms'], th_step=s['threshold_step'], n_cpu=s['n_cpu'])
    if not set(kwargs).issubset(inspect.signature(cafa_eval).parameters):
        raise RuntimeError('Installed cafaeval API differs; refusing silent parameter fallback')
    print(f'Official cafaeval {version}; no inference/GPU needed', flush=True)
    frame, best = cafa_eval(str(directory / 'original_go.obo'), str(directory / 'predictions'), str(directory / 'truth.tsv'), **kwargs)
    if frame is None or frame.empty:
        raise RuntimeError('Official evaluator returned no covered predictions; inspect original score distribution and threshold grid')
    result.mkdir()
    frame.to_csv(result / 'evaluation_all.tsv', sep='\t')
    for metric, table in best.items():
        if not metric.replace('_', '').isalnum():
            raise ValueError('Unsafe external metric key')
        table.to_csv(result / f'best_{metric}.tsv', sep='\t')
    records = []
    flat = frame.reset_index()
    for ns, group in flat.groupby('ns'):
        for column in ['f', 'f_w', 'f_micro', 'f_micro_w', 's', 's_w']:
            if column not in group:
                continue
            valid = group.dropna(subset=[column])
            if valid.empty:
                continue
            idx = valid[column].idxmin() if column.startswith('s') else valid[column].idxmax()
            row = valid.loc[idx]
            records.append(dict(namespace=ns, metric=column, value=float(row[column]), threshold=float(row['tau']), source='extremum_of_official_curve'))
    with (result / 'metrics_summary.tsv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['namespace', 'metric', 'value', 'threshold', 'source'], delimiter='\t')
        w.writeheader()
        w.writerows(records)
    write_json(result / 'summary.json', dict(cafaeval_version=version, expected_namespaces=audit['namespace_counts'], evaluated_namespaces=sorted(set(frame.index.get_level_values('ns'))), best_tables=list(best), settings=s, caution='f, f_w, f_micro, f_micro_w and s are distinct official metrics; inspect original columns. No custom metric is substituted. Missing namespaces/zero-coverage thresholds must be reported.'))
    versions = {}
    for package in ['cafaeval', 'numpy', 'pandas', 'scipy']:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    write_json(result / 'software_versions.json', versions)
    (result / 'requirements_evaluation.txt').write_text(''.join((f'{k}=={v}\n' for k, v in versions.items())), encoding='utf-8')
    audit.update(status='official_evaluated', cafaeval_version=version, official_evaluation_source_sha256=sha(Path(inspect.getfile(cafa_eval))))
    write_json(directory / 'audit.json', audit)
    print(result, flush=True)
