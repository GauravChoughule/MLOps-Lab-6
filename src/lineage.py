"""Query the metadata store: runs, failing validations, lineage and impact.

Usage:
    python -m src.lineage runs
    python -m src.lineage anomalies            # failed validations + their root data
    python -m src.lineage trace  <artifact_id> # upstream: what produced this?
    python -m src.lineage impact <artifact_id> # downstream: what used this?
    python -m src.lineage graph --run run-1 --out workspace/lineage_run-1.md
"""

import argparse
from collections import Counter

from src import metadata
from src.pipeline import DEFAULT_DB

Event, Execution = metadata.Event, metadata.Execution


class Lineage:
    def __init__(self, store):
        self.store = store
        self.artifact_types = {t.id: t.name for t in store.get_artifact_types()}
        self.execution_types = {t.id: t.name for t in store.get_execution_types()}

    # -- labels ---------------------------------------------------------------
    def artifact_label(self, artifact):
        props = {k: (v.string_value or v.int_value) for k, v in artifact.properties.items()
                 if k != 'fingerprint'}
        extra = ', '.join(f'{k}={v}' for k, v in sorted(props.items()))
        return f'{self.artifact_types[artifact.type_id]}#{artifact.id}({extra})'

    def execution_label(self, execution):
        state = Execution.State.Name(execution.last_known_state)
        return f'{self.execution_types[execution.type_id]}#{execution.id}[{state}]'

    # -- graph walking --------------------------------------------------------
    def producer(self, artifact_id):
        """The execution that first produced the artifact (CACHED reuses skipped)."""
        events = [e for e in self.store.get_events_by_artifact_ids([artifact_id])
                  if e.type == Event.OUTPUT]
        if not events:
            return None
        executions = self.store.get_executions_by_id([e.execution_id for e in events])
        real = [x for x in executions if x.last_known_state != Execution.CACHED]
        return min(real or executions, key=lambda x: x.id)

    def inputs_of(self, execution_id):
        events = [e for e in self.store.get_events_by_execution_ids([execution_id])
                  if e.type == Event.INPUT]
        return self.store.get_artifacts_by_id([e.artifact_id for e in events])

    def consumers(self, artifact_id):
        events = [e for e in self.store.get_events_by_artifact_ids([artifact_id])
                  if e.type == Event.INPUT]
        return self.store.get_executions_by_id(sorted({e.execution_id for e in events}))

    def outputs_of(self, execution_id):
        events = [e for e in self.store.get_events_by_execution_ids([execution_id])
                  if e.type == Event.OUTPUT]
        return self.store.get_artifacts_by_id([e.artifact_id for e in events])

    def upstream(self, artifact_id):
        """Yield (depth, artifact, producing execution) walking back to raw data."""
        stack = [(0, self.store.get_artifacts_by_id([artifact_id])[0])]
        while stack:
            depth, artifact = stack.pop()
            execution = self.producer(artifact.id)
            yield depth, artifact, execution
            if execution:
                stack.extend((depth + 1, a) for a in reversed(self.inputs_of(execution.id)))

    def downstream(self, artifact_id):
        """All artifacts derived (directly or not) from the given artifact."""
        seen, frontier = set(), [artifact_id]
        while frontier:
            current = frontier.pop()
            for execution in self.consumers(current):
                for artifact in self.outputs_of(execution.id):
                    if artifact.id not in seen:
                        seen.add(artifact.id)
                        frontier.append(artifact.id)
        return self.store.get_artifacts_by_id(sorted(seen))

    def root_datasets(self, artifact_id):
        return [a for _, a, _ in self.upstream(artifact_id)
                if self.artifact_types[a.type_id] == 'DataSet']

    def runs_of(self, artifact_id):
        return [c.name for c in self.store.get_contexts_by_artifact(artifact_id)
                if c.type_id == self.store.get_context_type('PipelineRun').id]

    # -- reports --------------------------------------------------------------
    def failing_validations(self):
        """Anomaly artifacts with at least one anomaly."""
        return [a for a in self.store.get_artifacts_by_type('ExampleAnomalies')
                if a.properties['anomaly_count'].int_value > 0]

    def mermaid(self, run_name):
        """Mermaid flowchart of every execution and artifact in one run."""
        ctx = self.store.get_context_by_type_and_name('PipelineRun', run_name)
        if ctx is None:
            raise SystemExit(f'No run named {run_name!r}.')
        lines = ['```mermaid', 'flowchart LR']
        styles = {'COMPLETE': 'fill:#d4edda', 'CACHED': 'fill:#e2e3e5',
                  'FAILED': 'fill:#f8d7da'}
        artifacts = {}
        for execution in self.store.get_executions_by_context(ctx.id):
            state = Execution.State.Name(execution.last_known_state)
            lines.append(f'  e{execution.id}["{self.execution_label(execution)}"]')
            lines.append(f'  style e{execution.id} {styles.get(state, "fill:#fff3cd")}')
            for event in self.store.get_events_by_execution_ids([execution.id]):
                artifacts[event.artifact_id] = None
                edge = (f'a{event.artifact_id} --> e{execution.id}' if event.type == Event.INPUT
                        else f'e{execution.id} --> a{event.artifact_id}')
                lines.append(f'  {edge}')
        for artifact in self.store.get_artifacts_by_id(list(artifacts)):
            lines.append(f'  a{artifact.id}[("{self.artifact_label(artifact)}")]')
        lines.append('```')
        return '\n'.join(lines)


def print_runs(store, lineage):
    run_type = store.get_context_type('PipelineRun')
    for ctx in store.get_contexts_by_type(run_type.name):
        executions = store.get_executions_by_context(ctx.id)
        states = Counter(Execution.State.Name(x.last_known_state) for x in executions)
        summary = ', '.join(f'{n} {s}' for s, n in sorted(states.items()))
        print(f'{ctx.name:<16} started {ctx.properties["started_at"].string_value}  '
              f'{len(executions)} executions ({summary})')
        for execution in executions:
            if execution.last_known_state == Execution.FAILED:
                print(f'    {lineage.execution_label(execution)}: '
                      f'{execution.properties["error"].string_value}')


def print_anomalies(lineage):
    failing = lineage.failing_validations()
    if not failing:
        print('No failing validations recorded.')
    for artifact in failing:
        print(lineage.artifact_label(artifact))
        print(f'  file:     {artifact.uri}')
        print(f'  runs:     {", ".join(lineage.runs_of(artifact.id))}')
        for dataset in lineage.root_datasets(artifact.id):
            print(f'  root data: {lineage.artifact_label(dataset)} {dataset.uri} '
                  f'sha256={dataset.properties["fingerprint"].string_value[:12]}')


def print_trace(lineage, artifact_id):
    for depth, artifact, execution in lineage.upstream(artifact_id):
        made_by = f'  <- {lineage.execution_label(execution)}' if execution else ''
        print(f'{"    " * depth}{lineage.artifact_label(artifact)}{made_by}')


def print_impact(lineage, artifact_id):
    source = lineage.store.get_artifacts_by_id([artifact_id])[0]
    print(f'Artifacts derived from {lineage.artifact_label(source)}:')
    for artifact in lineage.downstream(artifact_id):
        print(f'  {lineage.artifact_label(artifact)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--db', default=DEFAULT_DB)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('runs')
    sub.add_parser('anomalies')
    for name in ('trace', 'impact'):
        sub.add_parser(name).add_argument('artifact_id', type=int)
    graph = sub.add_parser('graph')
    graph.add_argument('--run', required=True)
    graph.add_argument('--out')
    args = parser.parse_args()

    store = metadata.connect(args.db)
    lineage = Lineage(store)
    if args.command == 'runs':
        print_runs(store, lineage)
    elif args.command == 'anomalies':
        print_anomalies(lineage)
    elif args.command == 'trace':
        print_trace(lineage, args.artifact_id)
    elif args.command == 'impact':
        print_impact(lineage, args.artifact_id)
    else:
        diagram = lineage.mermaid(args.run)
        if args.out:
            with open(args.out, 'w') as f:
                f.write(f'# Lineage of run `{args.run}`\n\n{diagram}\n')
            print(f'Wrote {args.out}')
        else:
            print(diagram)


if __name__ == '__main__':
    main()
