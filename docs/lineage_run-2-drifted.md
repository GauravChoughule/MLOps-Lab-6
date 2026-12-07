# Lineage of run `run-2-drifted`

```mermaid
flowchart LR
  e20["ExampleValidator#20[COMPLETE]"]
  style e20 fill:#d4edda
  a12 --> e20
  a8 --> e20
  e20 --> a13
  e19["ExampleValidator#19[CACHED]"]
  style e19 fill:#e2e3e5
  a4 --> e19
  a8 --> e19
  e19 --> a9
  e18["SchemaCuration#18[CACHED]"]
  style e18 fill:#e2e3e5
  a7 --> e18
  e18 --> a8
  e17["SchemaGen#17[CACHED]"]
  style e17 fill:#e2e3e5
  a2 --> e17
  e17 --> a7
  e16["StatisticsGen#16[COMPLETE]"]
  style e16 fill:#d4edda
  a11 --> e16
  e16 --> a12
  e15["DataIngestion#15[COMPLETE]"]
  style e15 fill:#d4edda
  e15 --> a11
  e14["StatisticsGen#14[CACHED]"]
  style e14 fill:#e2e3e5
  a3 --> e14
  e14 --> a4
  e13["DataIngestion#13[CACHED]"]
  style e13 fill:#e2e3e5
  e13 --> a3
  e12["StatisticsGen#12[CACHED]"]
  style e12 fill:#e2e3e5
  a1 --> e12
  e12 --> a2
  e11["DataIngestion#11[CACHED]"]
  style e11 fill:#e2e3e5
  e11 --> a1
  a1[("DataSet#1(num_rows=10000, split=train)")]
  a2[("ExampleStatistics#2(split=train)")]
  a3[("DataSet#3(num_rows=5000, split=eval)")]
  a4[("ExampleStatistics#4(split=eval)")]
  a7[("Schema#7(kind=inferred)")]
  a8[("Schema#8(kind=curated)")]
  a9[("ExampleAnomalies#9(anomaly_count=0, split=eval, status=PASS)")]
  a11[("DataSet#11(num_rows=100, split=serving)")]
  a12[("ExampleStatistics#12(split=serving)")]
  a13[("ExampleAnomalies#13(anomaly_count=2, split=serving, status=FAIL)")]
```
