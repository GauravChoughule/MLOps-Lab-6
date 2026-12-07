# Lineage of run `run-3-missing`

```mermaid
flowchart LR
  e25["DataIngestion#25[FAILED]"]
  style e25 fill:#f8d7da
  e24["StatisticsGen#24[CACHED]"]
  style e24 fill:#e2e3e5
  a3 --> e24
  e24 --> a4
  e23["DataIngestion#23[CACHED]"]
  style e23 fill:#e2e3e5
  e23 --> a3
  e22["StatisticsGen#22[CACHED]"]
  style e22 fill:#e2e3e5
  a1 --> e22
  e22 --> a2
  e21["DataIngestion#21[CACHED]"]
  style e21 fill:#e2e3e5
  e21 --> a1
  a1[("DataSet#1(num_rows=10000, split=train)")]
  a2[("ExampleStatistics#2(split=train)")]
  a3[("DataSet#3(num_rows=5000, split=eval)")]
  a4[("ExampleStatistics#4(split=eval)")]
```
