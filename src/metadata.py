"""ML Metadata (MLMD) layer: store connection, type registry and step runner.

Every pipeline step goes through `StepRunner.run`, which
  1. builds a cache key from the step name, its parameters and its inputs,
  2. asks MLMD whether a COMPLETE execution with the same key already exists
     and, if so, records a CACHED execution that reuses those outputs,
  3. otherwise records a RUNNING execution, runs the step, and records it as
     COMPLETE (with its output artifacts) or FAILED (with the error message).

All artifacts and executions are attached to a `Pipeline` context and to one
`PipelineRun` context per run, so lineage can be queried per run later.
"""

import hashlib
import json
import os
from datetime import datetime, timezone

from ml_metadata.metadata_store import metadata_store
from ml_metadata.proto import metadata_store_pb2 as mlmd_pb2

STRING, INT = mlmd_pb2.STRING, mlmd_pb2.INT
Execution, Event = mlmd_pb2.Execution, mlmd_pb2.Event

PIPELINE_NAME = 'chicago_taxi_data_validation'

ARTIFACT_TYPES = {
    'DataSet': {'split': STRING, 'fingerprint': STRING, 'num_rows': INT},
    'ExampleStatistics': {'split': STRING},
    'Schema': {'kind': STRING},  # 'inferred' or 'curated'
    'ExampleAnomalies': {'split': STRING, 'anomaly_count': INT, 'status': STRING},
}

# Every step type shares the same bookkeeping properties.
_EXECUTION_PROPERTIES = {'cache_key': STRING, 'params': STRING, 'error': STRING}
EXECUTION_TYPES = ['DataIngestion', 'StatisticsGen', 'SchemaGen',
                   'SchemaCuration', 'ExampleValidator']

CONTEXT_TYPES = {
    'Pipeline': {},
    'PipelineRun': {'started_at': STRING, 'note': STRING},
}


def connect(db_path=None):
    """Open the metadata store: a SQLite file, or an in-memory fake DB if None."""
    config = mlmd_pb2.ConnectionConfig()
    if db_path is None:
        config.fake_database.SetInParent()
    else:
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        config.sqlite.filename_uri = db_path
        config.sqlite.connection_mode = mlmd_pb2.SqliteMetadataSourceConfig.READWRITE_OPENCREATE
    return metadata_store.MetadataStore(config)


def register_types(store):
    """Register all types. put_*_type is idempotent for identical definitions."""
    ids = {}
    for name, props in ARTIFACT_TYPES.items():
        ids[name] = store.put_artifact_type(_typed(mlmd_pb2.ArtifactType(), name, props))
    for name in EXECUTION_TYPES:
        ids[name] = store.put_execution_type(
            _typed(mlmd_pb2.ExecutionType(), name, _EXECUTION_PROPERTIES))
    for name, props in CONTEXT_TYPES.items():
        ids[name] = store.put_context_type(_typed(mlmd_pb2.ContextType(), name, props))
    return ids


def _typed(type_proto, name, props):
    type_proto.name = name
    for key, value_type in props.items():
        type_proto.properties[key] = value_type
    return type_proto


def file_fingerprint(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _set_props(message, values):
    for key, value in values.items():
        if isinstance(value, int):
            message.properties[key].int_value = value
        else:
            message.properties[key].string_value = str(value)


class StepFailed(RuntimeError):
    pass


class StepRunner:
    """Runs pipeline steps and records each one in MLMD, inside one run context."""

    def __init__(self, store, run_name, output_root, note=''):
        self.store = store
        self.type_ids = register_types(store)
        self.output_root = output_root
        self.pipeline_ctx = self._get_or_create_context('Pipeline', PIPELINE_NAME, {})
        if store.get_context_by_type_and_name('PipelineRun', run_name):
            raise ValueError(f'A run named {run_name!r} already exists in the store.')
        self.run_ctx = self._get_or_create_context('PipelineRun', run_name, {
            'started_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'note': note,
        })
        store.put_parent_contexts([mlmd_pb2.ParentContext(
            child_id=self.run_ctx.id, parent_id=self.pipeline_ctx.id)])

    def _get_or_create_context(self, type_name, name, props):
        existing = self.store.get_context_by_type_and_name(type_name, name)
        if existing:
            return existing
        ctx = mlmd_pb2.Context(type_id=self.type_ids[type_name], name=name)
        _set_props(ctx, props)
        [ctx.id] = self.store.put_contexts([ctx])
        return ctx

    def run(self, step_type, fn, inputs=None, params=None):
        """Run `fn(inputs, params, out_dir)` as an execution of `step_type`.

        `inputs` maps a port name to an input Artifact. `fn` returns a dict that
        maps an output port name to (artifact_type, uri, properties).
        Returns a dict that maps output port names to stored Artifacts.
        """
        inputs, params = inputs or {}, params or {}
        cache_key = self._cache_key(step_type, inputs, params)
        execution = Execution(type_id=self.type_ids[step_type])
        _set_props(execution, {'cache_key': cache_key,
                               'params': json.dumps(params, sort_keys=True)})
        input_events = [(artifact, _event(Event.INPUT, port))
                        for port, artifact in inputs.items()]
        contexts = [self.pipeline_ctx, self.run_ctx]

        cached = self._find_cached_outputs(step_type, cache_key)
        if cached is not None:
            execution.last_known_state = Execution.CACHED
            output_events = [(a, _event(Event.OUTPUT, port)) for port, a in cached.items()]
            self.store.put_execution(execution, input_events + output_events, contexts,
                                     reuse_context_if_already_exist=True)
            return cached

        execution.last_known_state = Execution.RUNNING
        execution.id, _, _ = self.store.put_execution(
            execution, input_events, contexts, reuse_context_if_already_exist=True)
        out_dir = os.path.join(self.output_root, step_type, str(execution.id))
        os.makedirs(out_dir, exist_ok=True)
        try:
            produced = fn(inputs, params, out_dir)
        except Exception as exc:
            execution.last_known_state = Execution.FAILED
            _set_props(execution, {'error': f'{type(exc).__name__}: {exc}'})
            self.store.put_executions([execution])
            raise StepFailed(f'{step_type} failed: {exc}') from exc

        outputs = {}
        for port, (type_name, uri, props) in produced.items():
            artifact = mlmd_pb2.Artifact(type_id=self.type_ids[type_name], uri=uri,
                                         state=mlmd_pb2.Artifact.LIVE)
            _set_props(artifact, props)
            outputs[port] = artifact
        execution.last_known_state = Execution.COMPLETE
        output_events = [(a, _event(Event.OUTPUT, port)) for port, a in outputs.items()]
        _, artifact_ids, _ = self.store.put_execution(
            execution, output_events, contexts, reuse_context_if_already_exist=True)
        for artifact, artifact_id in zip(outputs.values(), artifact_ids):
            artifact.id = artifact_id
        return outputs

    @staticmethod
    def _cache_key(step_type, inputs, params):
        # Input artifacts are identified by id: a cached step hands back the same
        # artifacts, so unchanged upstream steps keep downstream keys stable.
        payload = {'step': step_type, 'params': params,
                   'inputs': {port: a.id for port, a in sorted(inputs.items())}}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _find_cached_outputs(self, step_type, cache_key):
        """Outputs of an earlier COMPLETE execution with this cache key, or None."""
        # ml-metadata 1.21 dropped filter_query (no ZetaSQL), so filter in Python.
        for previous in self.store.get_executions_by_type(step_type):
            if (previous.last_known_state != Execution.COMPLETE
                    or previous.properties['cache_key'].string_value != cache_key):
                continue
            events = [e for e in self.store.get_events_by_execution_ids([previous.id])
                      if e.type == Event.OUTPUT]
            artifacts = self.store.get_artifacts_by_id([e.artifact_id for e in events])
            by_id = {a.id: a for a in artifacts}
            outputs = {event_port(e): by_id[e.artifact_id] for e in events}
            # Only reuse outputs whose files still exist on disk.
            if all(os.path.exists(a.uri) for a in outputs.values()):
                return outputs
        return None


def _event(event_type, port):
    event = Event(type=event_type)
    event.path.steps.add().key = port
    return event


def event_port(event):
    return event.path.steps[0].key if event.path.steps else ''
