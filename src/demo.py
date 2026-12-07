"""One-command demo of the lab, run against a fresh metadata store.

  run-1          clean data: every step executes (COMPLETE).
  run-2-drifted  serving data with injected problems: only the serving branch
                 re-executes, everything else is reused from MLMD (CACHED), and
                 the serving validation FAILs.
  run-3-missing  serving file does not exist: DataIngestion is recorded FAILED.
  run-4-rerun    same inputs as run-1: every step is CACHED.

Then it queries the store: runs, failing validations with their root data,
an upstream trace, a downstream impact report and Mermaid lineage graphs.
"""

import csv
import os
import shutil

from src import lineage as lineage_cli
from src import metadata
from src.pipeline import DEFAULT_DATA, DEFAULT_DB, DEFAULT_OUTPUTS, run_pipeline

WORKSPACE = os.path.dirname(DEFAULT_DB)
DRIFTED = os.path.join(WORKSPACE, 'serving_drifted.csv')


def make_drifted_serving(source, target):
    """Copy the serving split and inject problems the curated schema should catch."""
    with open(source, newline='') as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows):
        if i % 4 == 0:
            row['fare'] = str(-abs(float(row['fare'] or 0)) - 1)  # negative fares
        if i % 3 == 0:
            row['payment_type'] = 'Crypto'                        # unseen category
    with open(target, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def banner(text):
    print(f'\n{"=" * 70}\n{text}\n{"=" * 70}')


def main():
    # Start from an empty workspace. It is a mounted folder, so clear its contents.
    os.makedirs(WORKSPACE, exist_ok=True)
    for entry in os.scandir(WORKSPACE):
        shutil.rmtree(entry.path) if entry.is_dir() else os.remove(entry.path)
    make_drifted_serving(DEFAULT_DATA['serving'], DRIFTED)
    store = metadata.connect(DEFAULT_DB)

    scenarios = [
        ('run-1', DEFAULT_DATA, 'baseline on clean data'),
        ('run-2-drifted', {**DEFAULT_DATA, 'serving': DRIFTED}, 'drifted serving data'),
        ('run-3-missing', {**DEFAULT_DATA, 'serving': 'data/serving/missing.csv'},
         'serving file missing'),
        ('run-4-rerun', DEFAULT_DATA, 'same inputs as run-1'),
    ]
    for run_name, paths, note in scenarios:
        banner(f'Pipeline {run_name}: {note}')
        try:
            results = run_pipeline(store, run_name, paths, DEFAULT_OUTPUTS, note)
            for split, artifact in results.items():
                print(f'  {split:<8} {artifact.properties["status"].string_value} '
                      f'({artifact.properties["anomaly_count"].int_value} anomalies)')
        except metadata.StepFailed as exc:
            print(f'  run stopped: {exc}')

    lineage = lineage_cli.Lineage(store)
    banner('Runs recorded in the metadata store')
    lineage_cli.print_runs(store, lineage)

    banner('Failing validations and the data they came from')
    lineage_cli.print_anomalies(lineage)

    failing = lineage.failing_validations()
    if failing:
        banner(f'Upstream trace of artifact #{failing[-1].id}')
        lineage_cli.print_trace(lineage, failing[-1].id)

    train = next(a for a in store.get_artifacts_by_type('DataSet')
                 if a.properties['split'].string_value == 'train')
    banner(f'Impact analysis: everything derived from the train DataSet #{train.id}')
    lineage_cli.print_impact(lineage, train.id)

    banner('Lineage graphs')
    for run_name, _, _ in scenarios:
        out = os.path.join(WORKSPACE, f'lineage_{run_name}.md')
        with open(out, 'w') as f:
            f.write(f'# Lineage of run `{run_name}`\n\n{lineage.mermaid(run_name)}\n')
        print(f'  wrote {out}')
    print('\nDemo finished successfully.')


if __name__ == '__main__':
    main()
