# Caméra d'entrée — validation GPU (membre 2)

Ce document décrit le travail du membre 2 : la caméra d'entrée, la distinction entre attente et passage, la validation des deux flux et la contribution au détecteur staff/clients. Toutes les commandes se lancent dans PowerShell, depuis la racine du dépôt.

## 1. Ce qui a changé

### Logique de file (`src/services/entrance_processor.py`)

| Problème constaté | Correction |
|---|---|
| Un passant qui coupe la zone de file créait un faux groupe `left_queue` qui faussait l'historique et les temps d'attente | Les groupes ne sont créés qu'à partir de personnes **confirmées** |
| Le chrono repartait à zéro au moindre écart de bordure ou changement d'ID ByteTrack | Tolérance de sortie (`QUEUE_EXIT_GRACE_SECONDS`) et **re-liaison des pistes** : un nouvel ID qui apparaît à l'endroit où une piste vient de disparaître hérite de son chrono et de son groupe |
| Pendant une coupure caméra, chaque groupe était clôturé, puis recréé à la reprise | Une coupure (`CAMERA_GAP_SECONDS`) est traitée comme une pause : les groupes restent ouverts |
| `entry_line` était dessinée mais jamais utilisée | **Comptage directionnel** des entrées et sorties ; le staff est compté à part |
| Les groupes étaient formés sur la seule base d'une fenêtre de temps, et les arrivées rapprochées fusionnaient | **Mouvement commun** : les membres d'un groupe arrivent ensemble, proches **et** à la même vitesse |
| Un passant lent qui traverse la zone était confirmé au bout de 3 s | Pour être confirmé, il faut aussi une vitesse récente faible (`QUEUE_MAX_SPEED`), plus un veto optionnel du classifieur de trajectoires |
| `person_roles.py` utilisait `settings` sans l'importer, donc une `NameError` dès qu'un modèle de rôles détectait un employé | Import corrigé |
| Le marqueur tablier passait en « staff » dès la 2ᵉ image, et le fond bleu (devanture, bus) déclenchait le marqueur | Mesure sur le centre du torse uniquement, avec au moins 6 observations et 50 % de votes |

### Résultats sur 37 scénarios synthétiques

Ces résultats sont obtenus sur des seeds d'évaluation (1000–1029), distinctes des seeds de réglage (2000+) et d'entraînement (5000+). Le fichier complet est `data/benchmarks/reference/entrance-synthetic-reference.md`.

| Système | Faux positifs | MAE file | Rappel groupes | Groupes fantômes | Taille exacte | Erreur attente |
|---|---|---|---|---|---|---|
| Règle d'origine (approx.) | 15 | 0,136 | 0,84 | 49 | 79 % | 2,83 s |
| Règle améliorée | 14 | 0,109 | 0,97 | 14 | 95 % | 1,69 s |
| + GBM trajectoires | 12 | 0,113 | 0,97 | 14 | 96 % | 1,69 s |
| **+ GRU trajectoires** | **9** | **0,103** | **0,97** | **11** | **96 %** | **1,69 s** |

Le rappel des clients qui attendent est de 100 % dans tous les cas. Les modèles livrés dans `models/` ont été entraînés sur CPU, avec 60 scénarios et 12 époques : réentraîne-les sur la 3090 (étape 5).

> Ces chiffres valident la **logique** à partir de pistes simulées. Ils ne disent rien de la détection ni du suivi sur de vraies images : c'est le rôle des étapes 3 et 4.

## 2. Installation

```powershell
uv lock          # une seule fois : ajoute scikit-learn et motmetrics au uv.lock (à committer)
uv sync --python 3.12
uv run python -m pytest -q        # 106 tests
```

Pour TensorRT, Ultralytics installe le paquet automatiquement au premier export. En cas d'échec, lance `uv pip install tensorrt-cu13`, ou `tensorrt-cu12` selon la version CUDA de Torch.

## 3. Parcours de validation, dans l'ordre

### Étape 1 — Logique sur scénarios (sans GPU, environ 3 min)

```powershell
uv run python scripts/eval_entrance.py synthetic --random 30
```

Cette commande compare `rule_v0`, qui reproduit le comportement d'origine, à la règle actuelle. Elle produit un rapport dans `data/benchmarks/`.

### Étape 2 — Test négatif sur Dublin (aucune annotation)

La vidéo de Dublin ne contient que des passants : **chaque personne confirmée est un faux positif.**

```powershell
uv run python scripts/run_entrance_video.py --video videos/raw/dublin-03h00-03h10.mp4 `
    --out runs/entrance/dublin --save-video
uv run python scripts/eval_entrance.py negative --tracks runs/entrance/dublin/tracks.jsonl
```

Indicateurs à relever : `false_confirmed_per_minute`, `false_groups` et `false_entries`. Relance ensuite avec `--tracker botsort` et `--trajectory-model models/trajectory_gru.pt` pour comparer.

Les zones utilisées sont celles de la caméra `entrance` dans `config/cameras.json` ; recalibre-les dans `/calibration` si besoin.

### Étape 3 — CAVIAR : suivi et attente sur vérité terrain publique

CAVIAR fournit 26 couloirs de centre commercial filmés de face, avec un XML d'annotation par personne et par image. La licence est CC BY-SA.

```powershell
uv run python scripts/download_caviar.py --accept-license        # 14 clips (7 train, 7 test), ~90 Mo
uv run python scripts/caviar_benchmark.py --configs bytetrack,botsort,botsort+reid
```

- **Métriques** : MOTA, IDF1 et changements d'ID (`motmetrics`), F1 attente/passage (« attente » = immobile ≥ 3 s d'après le XML) et FPS.
- **Configuration** : `config/regions_caviar.json` traite toute l'image comme zone d'attente. On mesure donc le suivi et la séparation immobile/passant, pas des zones de restaurant.
- **Un seul clip, avec vidéo annotée** :

```powershell
uv run python scripts/run_entrance_video.py --video data/datasets/caviar/raw/OneShopOneWait2front.mpg `
    --regions config/regions_caviar.json --gt data/datasets/caviar/raw/fosow2gt.xml `
    --out runs/entrance/fosow2 --tracker botsort --save-video
```

### Étape 4 — Deux flux simultanés (critères de la page 6)

Arrête d'abord le serveur web.

```powershell
uv run python scripts/benchmark_two_streams.py `
    --dining videos/raw/storefront-now-10min.mp4 `
    --entrance videos/raw/dublin-03h00-03h10.mp4 --seconds 300
```

Le script relève, par caméra : FPS analysé, images sautées et perdues, retard maximal, **tendance du retard** (s'il augmente, le pipeline ne tient pas la cadence), reconnexions, pic de VRAM (torch et nvidia-smi) et repli 640 → 512. Il vérifie ensuite les critères : au moins 9,5 FPS par caméra, aucune erreur, retard stable, VRAM ≤ 3 600 Mio (budget de la RTX 3050 de référence).

Variantes :
- `--role-model <best.pt>` : mesure l'effet du détecteur de rôles ;
- `--model models/yolo26n-pose.engine` : utilise TensorRT (voir l'étape 6).

Pour la coupure caméra : la gestion en direct est couverte par `test_camera_health_reports_reconnecting_then_stale`, et la logique de file par le scénario `camera_deconnectee`. Sur un flux YouTube live, coupe le réseau 10 s pendant le benchmark pour la vérifier en conditions réelles.

### Étape 5 — Réentraîner le classifieur de trajectoires (3090)

```powershell
uv run python scripts/download_caviar.py --accept-license --all --gt-only   # trajectoires réelles en plus
uv run python scripts/train_trajectory_model.py --scenarios 400 --epochs 60
uv run python scripts/eval_entrance.py synthetic --models models/trajectory_gbm.joblib,models/trajectory_gru.pt
```

Pour l'activer ensuite dans l'application, ajoute `TRAJECTORY_MODEL_PATH=models/trajectory_gru.pt` dans `.env`. Par défaut, le classifieur sert de **veto** contre les passants. La confirmation anticipée (`TRAJECTORY_EARLY_CONFIRM=true`) permet de compter plus tôt un client clairement immobile.

### Étape 6 — Vitesse : PyTorch FP32, FP16, TensorRT

```powershell
uv run python scripts/benchmark_inference.py --video videos/raw/dublin-03h00-03h10.mp4 --int8
```

Le script exporte le moteur TensorRT (batch dynamique jusqu'à 2, celui des deux caméras). Il mesure ensuite la latence p50/p95, le FPS et la VRAM pour des batchs de 1 et 2, et vérifie que les détections restent équivalentes à FP32 (rappel des boîtes à IoU 0,5).

### Étape 7 — Détecteur staff/clients : sortir des 8,97 % mAP50

Un détecteur de personnes COCO est déjà très bon pour trouver les gens. Ce qui manque, c'est le **rôle**. On compare donc :

- **un étage** : le détecteur 3 classes actuel, réentraîné ;
- **deux étapes** : le détecteur de personnes du modèle pose, suivi d'un classifieur assis / debout / staff entraîné sur les découpes. Cette approche demande beaucoup moins de données.

Les deux approches sont évaluées avec **le même code** de mAP (`src/evaluation/detection_metrics.py`).

```powershell
# a) référence (commande de la passation)
uv run python src/training.py evaluate --weights "runs/roles/interior-v2-20261104/roles-yolo26n-seed42-2/weights/best.pt"

# b) un étage, mieux réglé pour la 3090 (batch, modèle s/m, plus de patience)
uv run python src/training.py train --models yolo26s.pt,yolo26m.pt --epochs 150 --batch 16 --imgsz 640 `
    --patience 40 --workers 4 --name-suffix "-3090" `
    --extra config/roles_train_3090.json

# c) deux étapes
uv run python scripts/roles_two_stage.py prepare
uv run python scripts/roles_two_stage.py train --model yolo26n-cls.pt --epochs 60 --batch 64
uv run python scripts/roles_two_stage.py evaluate `
    --classifier runs/roles_cls/roles-cls-yolo26n-cls/weights/best.pt `
    --compare "runs/roles/interior-v2-20261104/roles-yolo26n-seed42-2/weights/best.pt" `
    --save-errors
```

`--save-errors` range chaque personne manquée, fausse alarme ou mauvais rôle dans `runs/roles_errors/`. C'est la revue d'erreurs demandée avant le prochain run (page 5 de la passation). Choisis le seuil sur `val`, puis mesure une seule fois sur `test`.

## 4. Réglages `.env` ajoutés

| Variable | Défaut | Rôle |
|---|---|---|
| `TRACKER_TYPE` | `bytetrack` | Tracker : `bytetrack` ou `botsort` |
| `TRACKER_REID_MODEL` | vide | Ré-identification d'apparence avec BoT-SORT (`yolo11n-cls.pt`), sur une même caméra uniquement |
| `QUEUE_EXIT_GRACE_SECONDS` | 1,0 | Tolérance de sortie de la zone de file |
| `QUEUE_MAX_SPEED` | 0,35 | Vitesse maximale (hauteurs de boîte / s) pour être confirmé |
| `QUEUE_GROUP_DISTANCE_RATIO` | 1,0 | Distance « ensemble » (hauteurs de boîte) |
| `QUEUE_GROUP_VELOCITY_GAP` | 0,4 | Écart de vitesse maximal pour « marcher ensemble » |
| `QUEUE_GROUP_AFFINITY` | 0,35 | Part minimale de l'approche faite ensemble |
| `TRACK_RELINK_SECONDS` / `_DISTANCE_RATIO` | 2,0 / 0,8 | Re-liaison après un changement d'ID |
| `CAMERA_GAP_SECONDS` | 1,5 | Au-delà de cette durée, une absence d'images est traitée comme une coupure |
| `ENTRY_LINE_DEBOUNCE_SECONDS` | 1,0 | Anti-rebond du comptage sur la ligne |
| `TRAJECTORY_MODEL_PATH` | vide | Classifieur `.pt` (GRU) ou `.joblib` (GBM) |
| `TRAJECTORY_PASSERBY_VETO_PROB` | 0,65 | Probabilité de veto « passant » |
| `TRAJECTORY_EARLY_CONFIRM` | false | Autorise la confirmation anticipée |
| `STAFF_MIN_OBSERVATIONS` / `STAFF_VOTE_RATIO` | 6 / 0,5 | Vote du marqueur tablier |
| `STAFF_MARKER_SIDE_MARGIN` | 0,2 | Part de la largeur ignorée de chaque côté du torse |

Les réglages de groupe ont été choisis à partir des données (seeds 2000–2011) : 92 % des vraies paires sont détectées, pour 11 % de fausses.

## 5. Données pour l'équipe

`data/scenarios/entrance/` contient 7 scénarios nommés : `groupe_attend`, `passant_traverse`, `camera_deconnectee`, `table_se_libere`, `staff_dans_la_file`, `abandon_et_entree_directe` et `changement_identifiant`. Il y a deux fichiers par scénario :

- `<nom>.json` : les pistes simulées et la vérité terrain exacte ;
- `<nom>.queue.json` : **un instantané `/api/queue` par seconde**, plus les événements (groupe clôturé, table libérée, coupure caméra). C'est le format à brancher directement dans le dashboard (membre 3) et dans les statistiques et l'export CSV (membre 4).

`table_se_libere` couvre le parcours d'intégration : une table se libère, l'alerte de nettoyage apparaît, et l'attente estimée se met à jour.

Pour régénérer les scénarios ou en ajouter : `uv run python src/simulation/entrance_scenarios.py --random 10`.

## 6. Limites

- **Le synthétique valide la logique, pas la vision.** Les erreurs de détection réelles (occultations, contre-jour) ne s'y trouvent pas. Les étapes 2 à 4 sont indispensables.
- **CAVIAR est un couloir de centre commercial**, pas un restaurant, et ses vidéos sont en 384 × 288. Il sert à mesurer le suivi et la séparation immobile/passant.
- **Seuil du marqueur staff** : `minimum_ratio = 0,025` dans `cameras.json` est très bas. Des vêtements bleu foncé suffisent à déclencher le marqueur (constaté en test). Échantillonne le tablier dans `/calibration` et vise plutôt 0,15 à 0,25.
- **HOTA** n'est pas calculé (MOTA et IDF1 le sont) ; TrackEval pourra être ajouté si l'équipe en a besoin.
- **Rien n'a été exécuté sur GPU ici.** Toutes les mesures de FPS et de VRAM sont à produire sur ta machine.

## 7. Fichiers

```text
src/services/entrance_processor.py       logique d'entrée v2 (analyze / draw / finish)
src/services/trajectory.py                caractéristiques de trajectoire (sans dépendance au plan)
src/services/trajectory_classifier.py     GBM / GRU, chargement et prédiction par lot
src/services/person_roles.py              ByteTrack / BoT-SORT (+ReID), marqueur tablier plus robuste
src/simulation/entrance_scenarios.py      scénarios avec vérité terrain et timelines /api/queue
src/evaluation/entrance_eval.py           métriques métier sur scénarios
src/evaluation/video_runner.py            pipeline hors ligne mesuré sur une vidéo
src/evaluation/detection_metrics.py       mAP / matrice de confusion indépendants d'Ultralytics
src/public_datasets/caviar.py             catalogue, parseur XML, MOT et F1 attente
scripts/eval_entrance.py                  synthetic | negative | caviar
scripts/run_entrance_video.py             une vidéo → tracks.jsonl, summary.json, annotated.mp4
scripts/download_caviar.py                téléchargement, licence, SHA-256
scripts/caviar_benchmark.py               comparaison des trackers et classifieurs sur CAVIAR
scripts/train_trajectory_model.py         entraînement GBM + GRU
scripts/benchmark_inference.py            PyTorch FP32/FP16 vs TensorRT FP16/INT8
scripts/benchmark_two_streams.py          validation des deux flux (critères de la passation)
scripts/roles_two_stage.py                rôles en deux étapes, comparaison et revue d'erreurs
tests/test_entrance_v2.py                 15 tests (bugs, re-liaison, coupure, ligne, groupes)
```
