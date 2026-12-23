\# NARSA Smart Assistant - Performance Testing



Performance evaluation using Apache JMeter 5.6.3 against the local FastAPI server.



\## Results



| Scenario | Requests | Average (ms) | P95 (ms) | Requests/sec | Error rate |

|---|---:|---:|---:|---:|---:|

| Baseline 10 | 100 | 12 | 15 | 21.6 | 0% |

| Load 50 | 1000 | 87 | 143 | 88.3 | 0% |

| Stress 100 | 2000 | 515 | 820 | 99.9 | 0% |

| Stress 200 | 4000 | 1136 | 2768 | 118.1 | 0% |

| Stress 300 | 6000 | 1831 | 2984 | 120.6 | 0% |

| Stress 500 | 10000 | 2307.47 | 3822 | 126.37 | 25.78% |

| Stress 1000 | 20000 | 1061 | 3524 | 282.6 | 63.83% |

| Spike 500 | 10000 | 1057 | 3036 | 177.2 | 55.8% |

| Endurance 50 | 21702 | 339.26 | 660 | 36.23 | 0% |

| 1 Worker | 2000 | 772.80 | 1410.95 | 89.83 | 0% |

| 2 Workers | 2000 | 10.90 | 22 | 198.95 | 0% |

| RAG | 6 | 33.17 | 37 | 2.30 | 0% |



\## Findings



\- No errors during the baseline, moderate load and endurance tests.

\- High stress levels resulted in significant connection failures.

\- The two-worker configuration showed better observed performance.

\- The RAG endpoint successfully passed the configured assertions.



\## Limitations



Tests were performed in a local environment. Worker benchmark results may be affected by warm-up and runtime conditions. The RAG scenario evaluates context retrieval with a limited sample and does not establish LLM generation performance.



\## Artifacts



JMeter test plans (.jmx) are version-controlled. Raw JTL files, local databases and generated HTML dashboards are excluded from Git.

