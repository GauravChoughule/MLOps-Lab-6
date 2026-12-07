"""End-to-end checks of the MLMD bookkeeping on small slices of the data."""

import itertools
import os

import pytest

from src import metadata
from src.demo import make_drifted_serving
from src.lineage import Lineage
from src.pipeline import DEFAULT_DATA, run_pipeline

Execution = metadata.Execution


@pytest.fixture
def data(tmp_path):
    """First 300 rows (or fewer) of each split, so TFDV runs quickly."""
    paths = {}
    for split, source in DEFAULT_DATA.items():
        with open(source) as f:
            lines = list(itertools.islice(f, 301))
        paths[split] = str(tmp_path / f'{split}.csv')
        with open(paths[split], 'w') as f:
            f.writelines(lines)
    return paths


@pytest.fixture
def store():
    return metadata.connect(None)  # in-memory fake database


def states(store, run_name):
    ctx = store.get_context_by_type_and_name('PipelineRun', run_name)
    return [Execution.State.Name(x.last_known_state)
            for x in store.get_executions_by_context(ctx.id)]


def test_first_run_completes_and_rerun_is_fully_cached(store, data, tmp_path):
    out = str(tmp_path / 'out')
    first = run_pipeline(store, 'a', data, out)
    assert set(states(store, 'a')) == {'COMPLETE'}
    assert len(states(store, 'a')) == 10  # 3 ingest + 3 stats + gen + curate + 2 validate

    second = run_pipeline(store, 'b', data, out)
    assert set(states(store, 'b')) == {'CACHED'}
    assert {s: a.id for s, a in second.items()} == {s: a.id for s, a in first.items()}


def test_changed_serving_data_reruns_only_serving_branch(store, data, tmp_path):
    out = str(tmp_path / 'out')
    run_pipeline(store, 'clean', data, out)
    drifted = str(tmp_path / 'drifted.csv')
    make_drifted_serving(data['serving'], drifted)
    results = run_pipeline(store, 'drifted', {**data, 'serving': drifted}, out)

    assert states(store, 'drifted').count('COMPLETE') == 3  # ingest, stats, validate
    assert results['serving'].properties['status'].string_value == 'FAIL'

    lineage = Lineage(store)
    assert results['serving'].id in {a.id for a in lineage.failing_validations()}
    roots = {a.uri for a in lineage.root_datasets(results['serving'].id)}
    assert roots == {drifted, data['train']}  # serving data + train data behind the schema


def test_missing_file_is_recorded_as_failed(store, data, tmp_path):
    with pytest.raises(metadata.StepFailed):
        run_pipeline(store, 'broken', {**data, 'serving': 'nope.csv'}, str(tmp_path))
    failed = [x for x in store.get_executions() if x.last_known_state == Execution.FAILED]
    assert len(failed) == 1
    assert 'nope.csv' in failed[0].properties['error'].string_value


def test_impact_of_train_data_reaches_every_validation(store, data, tmp_path):
    results = run_pipeline(store, 'a', data, str(tmp_path))
    train = [a for a in store.get_artifacts_by_type('DataSet')
             if a.uri == data['train']][0]
    derived = {a.id for a in Lineage(store).downstream(train.id)}
    assert {a.id for a in results.values()} <= derived


def test_duplicate_run_name_is_rejected(store, data, tmp_path):
    run_pipeline(store, 'a', data, str(tmp_path))
    with pytest.raises(ValueError):
        run_pipeline(store, 'a', data, str(tmp_path))


def test_cache_is_skipped_when_output_files_are_gone(store, data, tmp_path):
    out = str(tmp_path / 'out')
    first = run_pipeline(store, 'a', data, out)
    os.remove(first['eval'].uri)
    run_pipeline(store, 'b', data, out)
    assert states(store, 'b').count('COMPLETE') == 1  # only the eval validation reran
