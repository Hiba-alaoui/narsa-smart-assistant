

\# NARSA Smart Assistant - MLflow Evaluation



\## Objectifs



\- Suivi des experimentations Machine Learning.

\- Optimisation du classificateur d'intentions.

\- Comparaison des hyperparametres.

\- Validation des performances.

\- Versioning et enregistrement du meilleur modele.

\- Verification de la reproductibilite.

\- Centralisation des resultats RAGAS.



\## Environnement



\- Python 3.13.17

\- MLflow 3.19.0

\- Scikit-learn

\- Logistic Regression

\- Embeddings multilingues de dimension 384

\- 60 intentions



\## Donnees



\- Entrainement total : 12000 exemples

\- Entrainement pour comparaison : 9600 exemples

\- Validation : 2400 exemples

\- Test final : 3000 exemples



\## Demarrage de MLflow



Depuis la racine du projet :



```cmd

mlflow server --backend-store-uri sqlite:///qa-out/mlflow/mlflow.db --artifacts-destination ./qa-out/mlflow/artifacts --host 127.0.0.1 --port 5000

```



Interface locale : http://127.0.0.1:5000



\## Execution



```cmd

python quality/mlflow/train.py

python quality/mlflow/evaluate\_best.py

python quality/mlflow/register\_model.py

python quality/mlflow/predict.py

python quality/mlflow/log\_ragas.py

```



Le script register\_model.py cree une nouvelle version.

Le script log\_ragas.py importe des resultats existants.



\## Comparaison sur le jeu de validation



| Modele | C | Accuracy | F1 macro |

|---|---:|---:|---:|

| LR-C0.1 | 0.1 | 86.75% | 86.64% |

| LR-C1 | 1 | 96.13% | 96.11% |

| LR-C3 | 3 | 98.46% | 98.45% |

| LR-C10 | 10 | 99.50% | 99.50% |



\## Evaluation finale



Modele selectionne : LR-C10



| Metrique | Resultat |

|---|---:|

| Accuracy | 99.27% |

| Precision macro | 99.29% |

| Recall macro | 99.27% |

| F1 macro | 99.26% |

| Temps d'entrainement | 5.6035 s |

| Temps de prediction par embedding en lot | 0.003782 ms |

| Predictions correctes | 2978 |

| Predictions incorrectes | 22 |

| Seuil F1 macro | 90% |

| Quality Gate | PASSED |



\## Model Registry



\- Nom : NARSAIntentClassifier

\- Version observee : 1

\- Alias : champion

\- URI : models:/NARSAIntentClassifier@champion

\- Inference Test : PASSED



\## Experiences MLflow



1\. NARSA-Intent-Classification (4 runs)

2\. NARSA-Intent-Classification-Final (1 run)

3\. NARSA-RAG-Evaluation (5 runs)



Total : 10 runs observes.



\## Resultats RAGAS centralises



| Metrique | Score global |

|---|---:|

| Faithfulness | 0.634900 |

| Response Relevancy | 0.741454 |

| Context Precision | 0.588652 |

| Context Recall | 0.702128 |



47 cas eligibles sur 54 cas documentaires.



Les resultats sont importes depuis le fichier

quality/ragas/ragas\_full\_summary.csv.



\## Limites



\- Le test final utilise le jeu de test historique du projet.

\- Le temps de prediction exclut la generation des embeddings.

\- Les metriques RAGAS sont importees sans nouvelle evaluation.

\- Le modele original de production reste inchange.



\## Stockage



Les bases MLflow et les artefacts generes restent dans

qa-out/mlflow et ne sont pas versionnes dans Git.



Les fichiers de resultats versionnes constituent

un instantane des experiences du 22 decembre 2026.



