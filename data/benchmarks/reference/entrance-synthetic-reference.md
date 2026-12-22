# Évaluation entrée — scénarios synthétiques

37 scénarios (7 nommés + 30 aléatoires, seed 1000).

| system | queue_count_mae | waiting_precision | waiting_recall | waiting_f1 | false_positive_people | group_recall | phantom_groups | party_size_accuracy | wait_mae_seconds | entries_abs_error |
|---|---|---|---|---|---|---|---|---|---|---|
| rule_v0 | 0.1358 | 0.9752 | 1.0 | 0.9874 | 15 | 0.843 | 49 | 0.7892 | 2.83 | 3 |
| rule | 0.1094 | 0.9768 | 1.0 | 0.9883 | 14 | 0.9669 | 14 | 0.953 | 1.689 | 3 |
| trajectory_gbm.joblib | 0.1126 | 0.98 | 1.0 | 0.9899 | 12 | 0.9669 | 14 | 0.9615 | 1.689 | 3 |
| trajectory_gru.pt | 0.1026 | 0.9849 | 1.0 | 0.9924 | 9 | 0.9669 | 11 | 0.9615 | 1.689 | 3 |
