# Rapport membre 2 — Caméra d'entrée et validation des deux flux sur GPU

Branche `feature/validation-entree-gpu`, basée sur `main` @ `ca9e699`.
Mission : page 6 du dossier de passation (calibrage de l'entrée, extraits avec vérité terrain,
faux positifs, benchmark à deux flux). Le détecteur YOLO staff/clients (page 5) est suivi par Yassine.

## Matériel et versions

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3090, 24 Go |
| OS | Windows, Python 3.12.10 (python.org ; le Python géré par uv est bloqué par Smart App Control) |
| PyTorch | 2.14.1+cu130 |
| Ultralytics | 8.4.183 |
| TensorRT | 11.5 (export FP16) |
| uv | 0.13.10 |
| Tests | 149 tests + 23 sous-tests passent (91 au départ) |

## Configuration retenue pour la démo

| Réglage | Valeur | Pourquoi |
|---|---|---|
| Modèle | `yolo26n-pose`, moteur TensorRT FP16, 960 px | rappel CAVIAR ×1,8 par rapport à 640 px, 5,3 ms/image |
| Confiance | `CONF=0.25` | rappel plus haut sans faux positif sur Dublin |
| Suivi | ByteTrack | BoT-SORT et BoT-SORT+ReID n'apportent rien sur CAVIAR |
| Passant / attente | règles v2 + classifieur de trajectoire GRU (veto passant) | faux positifs synthétiques 15 → 3 |
| Zoom file | `ENTRANCE_ROI_ZOOM=true` (2e passe sur la zone de file) | 0 → 2,3 personnes détectées en moyenne dans la file (extrait de jour) |
| Marqueur staff entrée | `minimum_ratio` 0,5 | mesuré sur 205 passants de Dublin : ~6 % au-dessus de 0,5 contre 79,5 % au-dessus de 0,025 |

`.env` correspondant :

```
MODEL_PATH=models/yolo26n-pose-960-fp16.engine
IMGSZ=960
CONF=0.25
TRACKER_TYPE=bytetrack
TRAJECTORY_MODEL_PATH=models/trajectory_gru.pt
ENTRANCE_ROI_ZOOM=true
```

## 1. Calibrage de l'entrée

- Zones dessinées dans `/calibration` pour l'entrée Dublin : polygone d'attente, couloir des passants,
  zone intérieure, ligne entrée/sortie (`config/cameras.json`).
- Zones de la salle Frozen Yogurt recalibrées (tables T-01 à T-07) : les polygones d'origine ne
  correspondaient pas aux tables.
- Marqueur staff : mesuré au torse central seulement (marges latérales 20 %), vote sur au moins
  6 observations. Le seuil 0,025 d'origine classait 79,5 % des passants de Dublin comme staff ; à 0,5
  il en reste environ 6 %.

## 2. Extraits avec vérité terrain

Pas de scène filmée avec l'équipe : la vérité terrain vient de trois sources reproductibles.

### a. Scénarios synthétiques (37 : 7 nommés + 30 aléatoires, vérité exacte)

Générés par `src/simulation/entrance_scenarios.py` (trajectoires + timeline `/api/queue` attendue).
Les paramètres ont été réglés sur les graines 2000–2011, la mesure est faite sur les graines 1000+.

| Système | MAE compte file | Faux positifs | Groupes fantômes | Taille de groupe juste | MAE attente |
|---|---|---|---|---|---|
| Règles d'origine (`rule_v0`) | 0,136 | 15 | 49 | 79 % | 2,83 s |
| Règles v2 | 0,109 | 14 | 14 | 95 % | 1,69 s |
| **Règles v2 + GRU (3090)** | **0,102** | **3** | **6** | **96,6 %** | **1,69 s** |

F1 attente 0,998 ; rappel des groupes 0,967 ; entrées comptées : 3 d'erreur absolue sur 37 scénarios.

### b. CAVIAR (clips réels annotés, 7 clips de test front view, licence recherche)

| Détecteur | Rappel | MOTA | IDF1 |
|---|---|---|---|
| yolo26n-pose 640 px, conf 0,40 (origine) | 0,24 | 0,23 | 0,33 |
| **yolo26n-pose 960 px, conf 0,25 (retenu)** | **0,43** | **0,41** | **0,49** |
| yolo26s-pose 960 px | 0,20 | — | — |
| yolo26m-pose 1280 px | 0,38 | — | — |

Classifieur de trajectoire sur les clips CAVIAR de test : macro-F1 GRU 0,867, GBM 0,817.

### c. Dublin (passants uniquement) : test de faux positifs

| Extrait | Personnes suivies | Faux clients confirmés | Fausses entrées |
|---|---|---|---|
| 40 s, 640 px, règles / GRU | 66 | 0 | 0 |
| 5 min, 640 px, règles / GRU | 425 | 0 | 0 |
| 5 min, 960 px conf 0,25 | 613 | 0 | 0 |

### Scénarios de la page 6

| Scénario | Résultat |
|---|---|
| Passant traversant le trottoir | ✅ 0 faux positif sur 613 passants réels (Dublin) |
| Client qui s'arrête en zone | ✅ synthétique (`groupe_attend`) + CAVIAR (`OneShopOneWait`, `OneStopNoEnter`) |
| Staff qui sort ou sert | ⚠️ synthétique seulement (`staff_dans_la_file`) ; pas de vrai tablier filmé |
| Clients debout et assis près de deux tables | ❌ non mesuré (salle, membre 1) |
| Perte du live et fin de fichier | ⚠️ synthétique (`camera_deconnectee`) + reconnexion de `record_live.py` ; pas de coupure réelle provoquée |

## 3. Deux flux simultanés (5 min chacun, cible 10 FPS par caméra)

| Run | FPS analysés (salle / entrée) | Images sautées | Retard max | VRAM (nvidia-smi) | Résultat |
|---|---|---|---|---|---|
| PyTorch 640 px | 10,0 / 10,0 | 0 | ≤ 0,11 s | ~1,4 Go | ✅ |
| TensorRT FP16 640 px | 10,0 / 10,0 | 0 | 0,065 s | 1 585 Mo | ✅ |
| **TensorRT FP16 960 px, conf 0,25** | **10,0 / 10,0** | **0** | **0,078 s** | **1 736 Mo** | ✅ |

Critères du dossier (≥ 9,5 FPS par caméra, retard qui ne grandit pas, VRAM ≤ 3 600 Mo) : tous respectés,
pas de repli 640 → 512. Le repli se déclenchait à tort sur les flux live qui démarrent lentement : il ne
s'applique plus quand le modèle a de la marge (`model_fps ≥ 1,2 × besoin`).
Inférence seule à 960 px, lot de 2 : PyTorch ~10 ms/image, TensorRT FP16 5,3 ms/image. INT8 n'est pas
plus rapide et change les comptes (écart moyen 2,3 personnes) : rejeté.
Effet du détecteur de rôles : non mesuré, faute de modèle de rôles disponible (`ROLE_MODEL_PATH` vide).
`scripts/benchmark_two_streams.py --role-model <best.pt>` le mesurera dès qu'un modèle existe.

## 4. Ajouts au code

- `src/services/entrance_processor.py` réécrit : hystérésis de sortie de file, recollage des pistes
  après changement d'ID, gestion des coupures caméra, comptage directionnel sur la ligne, regroupement
  par co-mouvement, règle de vitesse, veto du classifieur de trajectoire, `finish()` en fin de fichier.
- Classifieurs de trajectoire GBM et GRU (`src/services/trajectory*.py`, `scripts/train_trajectory_model.py`).
- Zoom de détection sur la zone de file (`src/services/roi_detection.py`).
- Outils d'évaluation : `scripts/eval_entrance.py`, `caviar_benchmark.py`, `benchmark_two_streams.py`,
  `benchmark_inference.py`, `run_entrance_video.py`, `record_live.py`, `compare_roi.py`.
- Interface (zoom sur la file, liste de file filtrée, carte Phase 4) : proposée au coéquipier 3 dans
  `propositions-coequipier-3/`, pour ne pas modifier le dashboard dont il est responsable.
- Phase 4 (bonus) : prévisions sur 180 jours simulés, attente avant placement 6,52 → 4,28 min
  (−34 %, gradient boosting) contre la moyenne historique ; arrivées −0,8 % (Ridge) ; autres tâches :
  la référence reste meilleure.
- Second détecteur (bonus, demande de l'enseignant) : Faster R-CNN entraîné par nous sur CrowdHuman +
  CAVIAR, interrupteur YOLO / Faster R-CNN sur le site (`DETECTEUR_FASTER_RCNN.md`).
  Entraîné sur la 3090 (12 époques, 3 h 55) : AP50 0,779 sur
  1 000 images CrowdHuman de validation. Sur les 7 clips CAVIAR de test : rappel 0,92 contre
  0,42 pour YOLO, MOTA 0,76 contre 0,41, mais 3 fois plus lent et avantagé par des clips de la même caméra.

## Ce qui reste / erreurs connues

1. **Détecteur staff/clients (page 5)** : hors de ma partie (suivi par Yassine) et le dataset annoté
   n'est plus disponible. Côté entrée, le staff est reconnu par la couleur du tablier (seuil mesuré
   ci-dessus). Si un modèle de rôles est entraîné plus tard, les scripts sont prêts
   (`src/training.py --extra config/roles_train_3090.json`, `scripts/roles_two_stage.py`).
2. **Rappel de nuit** : sur le live de Dublin la nuit, 10 à 15 personnes étaient détectées sur 40 à 50
   visibles. Le zoom sur la file a été vérifié en direct la nuit sur GPU
   (21/12/2026, 35 s) : 17,5 personnes suivies et 2,7 dans la zone de file en moyenne, 0 faux staff, contre 0
   dans la zone avant le zoom. 0 à 3 personnes y étaient confirmées « en attente » : sans vérité terrain, on ne
   sait pas si elles attendaient vraiment.
3. **Pas de vraie file filmée ni de vrai tablier** : la sortie du staff et les vraies files ne sont
   testées qu'en simulation et sur CAVIAR (galerie marchande, pas un restaurant).
4. Le rappel CAVIAR reste modeste (0,43) : beaucoup de personnes petites ou partiellement cachées.

## Reproduire

Depuis la racine du dépôt (Windows PowerShell), après `uv sync --locked --python 3.12` :

```powershell
uv run python -m pytest -q                                            # 149 tests
uv run python scripts/download_caviar.py --accept-license --all       # 26 clips (~170 Mo)
uv run python scripts/train_trajectory_model.py                       # GBM + GRU -> models/
uv run python scripts/eval_entrance.py synthetic --models models/trajectory_gru.pt
uv run python scripts/caviar_benchmark.py --configs bytetrack --imgsz 960 --conf 0.25
uv run python scripts/record_live.py --seconds 300                    # enregistre les 2 lives
uv run python scripts/run_entrance_video.py --video videos/raw/<entree>.mp4 --out runs/entrance/dublin
uv run python scripts/eval_entrance.py negative --tracks runs/entrance/dublin/tracks.jsonl
uv run python scripts/benchmark_inference.py --imgsz 960 --int8       # PyTorch vs TensorRT FP16/INT8
uv run python scripts/benchmark_two_streams.py --dining videos/raw/<salle>.mp4 `
    --entrance videos/raw/<entree>.mp4 --seconds 300 --conf 0.25
uv run python scripts/train_forecasting.py                            # Phase 4
```

Les résultats sont écrits dans `data/benchmarks/` (JSON + Markdown). Guide détaillé : `ENTRANCE.md`.
Les vidéos enregistrées, les poids et les clips CAVIAR ne sont pas dans le dépôt (licences et taille) :
ils sont partagés par le canal de l'équipe.
