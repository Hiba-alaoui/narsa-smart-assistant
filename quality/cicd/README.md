\# NARSA Smart Assistant - CI and MLOps



\## Objectives



Automate software quality, testing, machine learning

training, model validation and API performance testing.



Working branch: qa/evaluation-narsa



\## 1. Continuous Integration



Workflow: .github/workflows/ci.yml



\- Ruff static analysis

\- Black formatting verification

\- Pytest and Python coverage

\- Streamlit tests

\- Playwright frontend tests

\- JavaScript LCOV coverage

\- SonarQube Cloud analysis

\- SonarQube Quality Gate

\- Automatic publication of test reports



Validated local results:

\- 323 Python tests passed

\- 85% Python coverage



Validated SonarQube CI results:

\- 81.34% new code coverage

\- Required coverage: 80%

\- 0 new issues

\- 0% new code duplication

\- Quality Gate: PASSED



Artifact: narsa-ci-quality-reports



\## 2. Continuous Training



Workflow: .github/workflows/ct.yml



\- Temporary MLflow tracking server

\- Training of four Logistic Regression configurations

\- Comparison and selection of the best configuration

\- Final evaluation on 3000 test samples

\- Model Quality Gate

\- Model Registry with champion alias

\- Inference verification

\- MLflow database and artifact backup



Validated model:

\- Best configuration: LR-C10

\- Accuracy: 99.2667%

\- Macro F1-score: 99.2600%

\- Minimum required F1-score: 90%

\- Quality Gate: PASSED



A controlled negative test was executed with a

100% F1-score threshold.



Result:

\- Quality Gate: FAILED as expected

\- Model registration blocked

\- Inference skipped

\- Reports preserved



Artifact: narsa-ct-mlflow-reports



The registry is temporary and isolated from the

local MLflow registry and the application model.



\## 3. Automated Performance Testing



Workflow: .github/workflows/performance.yml



\- Temporary FastAPI server

\- Apache JMeter 5.6.3

\- Classification model warm-up

\- Baseline load test

\- Automatic performance Quality Gate

\- JTL, JSON and HTML reports



Scenario:

\- 10 users

\- 10 iterations

\- 5 seconds ramp-up

\- 100 requests

\- POST /classify



Quality Gate thresholds:

\- Error rate <= 1%

\- P95 response time <= 500 ms

\- Expected samples: 100



GitHub Actions results:

\- Requests: 100

\- Errors: 0

\- Error rate: 0%

\- Average response time: 2.82 ms

\- P95: 4 ms

\- Maximum response time: 44 ms

\- Quality Gate: PASSED



Historical local stress test:

\- 500 users

\- 10000 requests

\- Error rate: 25.78%

\- P95: 3822 ms

\- Quality Gate: FAILED as expected



Artifact: narsa-jmeter-performance-reports



The CI performance test uses one API worker,

a warm classification model and disabled rate

limiting in an isolated environment.



These results do not represent full RAG latency

or production capacity.



\## 4. Quality Gate scripts



\- check\_model.py: ML model validation

\- check\_performance.py: JMeter result validation

\- requirements-ct.txt: MLflow environment dependencies



\## 5. Validated GitHub Actions runs



CI:

https://github.com/Hiba-alaoui/narsa-smart-assistant/actions/runs/51089980825



CT successful:

https://github.com/Hiba-alaoui/narsa-smart-assistant/actions/runs/51094393449



CT controlled rejection:

https://github.com/Hiba-alaoui/narsa-smart-assistant/actions/runs/51096745846



Performance:

https://github.com/Hiba-alaoui/narsa-smart-assistant/actions/runs/51100042310



\## 6. Limitations and maintenance



\- RAGAS and large stress tests are performed separately.

\- Voice integration tests may be skipped on CI when

&#x20; local Piper voice files are unavailable.

\- CI and CT are independent workflows.

\- MLflow Registry state is preserved as an artifact.

\- GitHub Actions artifacts have a 30-day retention period.

\- Deprecated GitHub Actions dependencies should be

&#x20; upgraded during future maintenance.

\- No production model deployment is performed.



Production deployment, Continuous Deployment,

Azure infrastructure and Continuous Monitoring

belong to the next project phase.

