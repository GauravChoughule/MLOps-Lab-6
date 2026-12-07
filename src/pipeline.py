"""Data validation pipeline on the Chicago Taxi data, tracked end to end in MLMD.

    DataIngestion(train, eval, serving) -> StatisticsGen(each split)
    StatisticsGen(train) -> SchemaGen -> SchemaCuration
    ExampleValidator(eval  stats, curated schema, TRAINING env)
    ExampleValidator(serving stats, curated schema, SERVING env)

Usage:
    python -m src.pipeline --run-name run-1
    python -m src.pipeline --run-name run-2 --serving workspace/serving_drifted.csv
"""

import argparse
import os

import tensorflow_data_validation as tfdv
from tensorflow_metadata.proto.v0 import schema_pb2

from src import metadata

DEFAULT_DB = 'workspace/metadata.sqlite'
DEFAULT_OUTPUTS = 'workspace/outputs'
DEFAULT_DATA = {split: f'data/{split}/data.csv' for split in ('train', 'eval', 'serving')}

# Curation rules applied on top of the inferred schema.
CURATION = {
    'label': 'tips',                                   # absent at serving time
    'min_value': {'fare': 0.0, 'trip_miles': 0.0, 'trip_seconds': 0},
    'min_domain_mass': {'company': 0.9},               # tolerate a few unseen companies
    'extra_values': {'payment_type': ['Prcard']},      # valid, but absent from train
}


# ---- step implementations: fn(inputs, params, out_dir) -> outputs ----------

def ingest(inputs, params, out_dir):
    path = params['path']
    with open(path, 'rb') as f:
        num_rows = sum(1 for _ in f) - 1  # minus the header line
    return {'examples': ('DataSet', path, {
        'split': params['split'], 'fingerprint': params['fingerprint'],
        'num_rows': num_rows})}


def generate_statistics(inputs, params, out_dir):
    examples = inputs['examples']
    stats = tfdv.generate_statistics_from_csv(data_location=examples.uri)
    uri = os.path.join(out_dir, 'stats.pbtxt')
    tfdv.write_stats_text(stats, uri)
    return {'statistics': ('ExampleStatistics', uri,
                           {'split': examples.properties['split'].string_value})}


def infer_schema(inputs, params, out_dir):
    stats = tfdv.load_stats_text(inputs['statistics'].uri)
    schema = tfdv.infer_schema(statistics=stats)
    uri = os.path.join(out_dir, 'schema.pbtxt')
    tfdv.write_schema_text(schema, uri)
    return {'schema': ('Schema', uri, {'kind': 'inferred'})}


def curate_schema(inputs, params, out_dir):
    schema = tfdv.load_schema_text(inputs['schema'].uri)
    schema.default_environment.extend(['TRAINING', 'SERVING'])
    tfdv.get_feature(schema, params['label']).not_in_environment.append('SERVING')
    for name, minimum in params['min_value'].items():
        feature = tfdv.get_feature(schema, name)
        if feature.type == schema_pb2.INT:
            tfdv.set_domain(schema, name, schema_pb2.IntDomain(name=name, min=int(minimum)))
        else:
            tfdv.set_domain(schema, name, schema_pb2.FloatDomain(name=name, min=minimum))
    for name, mass in params['min_domain_mass'].items():
        tfdv.get_feature(schema, name).distribution_constraints.min_domain_mass = mass
    for name, values in params['extra_values'].items():
        tfdv.get_domain(schema, name).value.extend(values)
    uri = os.path.join(out_dir, 'schema.pbtxt')
    tfdv.write_schema_text(schema, uri)
    return {'schema': ('Schema', uri, {'kind': 'curated'})}


def validate(inputs, params, out_dir):
    stats = tfdv.load_stats_text(inputs['statistics'].uri)
    schema = tfdv.load_schema_text(inputs['schema'].uri)
    anomalies = tfdv.validate_statistics(stats, schema, environment=params['environment'])
    uri = os.path.join(out_dir, 'anomalies.pbtxt')
    tfdv.write_anomalies_text(anomalies, uri)
    count = len(anomalies.anomaly_info)
    return {'anomalies': ('ExampleAnomalies', uri, {
        'split': inputs['statistics'].properties['split'].string_value,
        'anomaly_count': count, 'status': 'FAIL' if count else 'PASS'})}


# ---- orchestration ---------------------------------------------------------

def run_pipeline(store, run_name, data_paths, output_root, note=''):
    """Run every step for one pipeline run. Returns the anomaly artifacts by split."""
    runner = metadata.StepRunner(store, run_name, output_root, note)

    stats = {}
    for split, path in data_paths.items():
        # A missing file is still recorded, as a FAILED DataIngestion execution.
        fingerprint = metadata.file_fingerprint(path) if os.path.exists(path) else 'missing'
        dataset = runner.run('DataIngestion', ingest, params={
            'split': split, 'path': path, 'fingerprint': fingerprint})['examples']
        stats[split] = runner.run('StatisticsGen', generate_statistics,
                                  inputs={'examples': dataset})['statistics']

    inferred = runner.run('SchemaGen', infer_schema,
                          inputs={'statistics': stats['train']})['schema']
    curated = runner.run('SchemaCuration', curate_schema,
                         inputs={'schema': inferred}, params=CURATION)['schema']

    results = {}
    for split, environment in (('eval', 'TRAINING'), ('serving', 'SERVING')):
        results[split] = runner.run('ExampleValidator', validate,
                                    inputs={'statistics': stats[split], 'schema': curated},
                                    params={'environment': environment})['anomalies']
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--note', default='')
    parser.add_argument('--db', default=DEFAULT_DB)
    parser.add_argument('--outputs', default=DEFAULT_OUTPUTS)
    for split, path in DEFAULT_DATA.items():
        parser.add_argument(f'--{split}', default=path, help=f'{split} CSV path')
    args = parser.parse_args()

    store = metadata.connect(args.db)
    paths = {split: getattr(args, split) for split in DEFAULT_DATA}
    try:
        results = run_pipeline(store, args.run_name, paths, args.outputs, args.note)
    except ValueError as exc:  # duplicate run name
        parser.error(str(exc))
    except metadata.StepFailed as exc:
        raise SystemExit(f'Run {args.run_name!r} stopped: {exc} '
                         f'(recorded as FAILED; see `python -m src.lineage runs`)')

    print(f'\nRun {args.run_name!r} finished. Steps recorded:')
    run_ctx = store.get_context_by_type_and_name('PipelineRun', args.run_name)
    type_names = {t.id: t.name for t in store.get_execution_types()}
    for execution in store.get_executions_by_context(run_ctx.id):
        state = metadata.Execution.State.Name(execution.last_known_state)
        print(f'  #{execution.id:<4} {type_names[execution.type_id]:<17} {state}')
    print('Validation results:')
    for split, artifact in results.items():
        print(f'  {split:<8} {artifact.properties["status"].string_value:<5}'
              f'{artifact.properties["anomaly_count"].int_value} anomalies -> {artifact.uri}')


if __name__ == '__main__':
    main()
