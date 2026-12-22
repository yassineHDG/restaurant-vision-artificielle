# Second détecteur : Faster R-CNN entraîné par le projet

## Pourquoi

YOLO26n-pose est livré **déjà entraîné** (COCO). Le second modèle est **entraîné par nous** :

| | YOLO26n-pose | Faster R-CNN |
|---|---|---|
| Architecture | YOLO, une étape | Faster R-CNN ResNet-50 FPN v2, deux étapes (RPN + tête) |
| Poids de départ | modèle de détection complet (COCO) | tête de détection **vide** ; seul le backbone part d'ImageNet (classification, pas de détection) |
| Données d'entraînement | COCO (Ultralytics) | CrowdHuman (15 000 images de foule) + clips CAVIAR d'entraînement |
| Squelette (keypoints) | oui | non (cadres seulement) |

## Lancer

Double-cliquez sur `ENTRAINER_FASTER_RCNN.bat`. Il fait tout dans l'ordre :

1. Installe ce qui manque (Python 3.12, uv, dépendances, gdown).
2. Télécharge les 26 clips CAVIAR (~170 Mo) et CrowdHuman (~11 Go, miroir HuggingFace, sinon Google Drive).
3. Prépare le jeu de données (`data/datasets/person_frcnn`).
4. Entraîne 12 époques sur le GPU (RTX 3090 : 4 h).
5. Compare YOLO et Faster R-CNN sur les 7 clips CAVIAR de test et écrit `RESULTATS_FASTER_RCNN.md`.
6. Active le modèle pour le site (`FRCNN_MODEL_PATH` dans `.env`).

Prévoir environ 30 Go libres. **Si la fenêtre se ferme ou le PC s'éteint, relancez le .bat** : le
téléchargement et l'entraînement reprennent là où ils s'étaient arrêtés.

## Sur le site

Le serveur bascule de détecteur à chaud : `POST /api/detectors/frcnn` ou `POST /api/detectors/yolo`
(état : `GET /api/detectors`). Le bouton **Détecteur : YOLO26 / Faster R-CNN** et la carte de comparaison
sont proposés au coéquipier 3 dans `propositions-coequipier-3/` (dashboard). Le changement est immédiat et le
reste du pipeline ne change pas : suivi ByteTrack, file d'attente, GRU, zoom sur la file, tables.
La carte « Second modèle » en bas de page affiche la comparaison et le temps par image en direct.
Pour démarrer directement sur Faster R-CNN : `DETECTOR=frcnn` dans `.env`.

## Comparaison (scripts/compare_detectors.py)

- AP50 / rappel de détection sur les clips CAVIAR de test (jamais vus à l'entraînement) ;
- pipeline complet de l'entrée : MOTA, IDF1, changements d'ID ;
- vitesse : ms par image pour un lot de 2 caméras en 1280x720, VRAM.

Faster R-CNN a vu d'autres clips de la même caméra CAVIAR (jamais les clips de test) : c'est
l'intérêt d'un modèle entraîné sur son domaine, mais il faut le dire en présentant les résultats.

## Affinage avec des scènes vides

Le premier modèle inventait 1,19 personne par image sur une terrasse vide. `PREPARER_SCENES_VIDES.bat` enregistre la
terrasse et prépare les images (passants effacés grâce au fond fixe, personnes collées, fonds CrowdHuman sans
personne) ; `AFFINER_FASTER_RCNN.bat` affine 3 époques (34 min sur RTX 3090), mesure le seuil de confiance sur la
validation et n'installe le nouveau modèle que s'il est meilleur. Résultat : 0 personne inventée sur le test, AP50
CAVIAR inchangé (0,900). Ancien modèle gardé dans `models/frcnn_person_v1.pt`.

## Limites

- **En salle, il compte trop de monde** : 223 clients comptés pour 98 réels sur Banyan Food Market (YOLO : 57).
  Il encadre parfois la même personne deux ou trois fois et compte le personnel. Préférer YOLO en salle.
- Pas de keypoints : dans la salle, le filtre « assis / debout » ne s'applique pas avec Faster R-CNN
  (chaque personne est gardée, comme quand YOLO ne voit pas la pose).
- Plus lent que YOLO (mesuré : 28 ms par image contre 9,5 ms en PyTorch). Il tient, hors zoom sur la file, 2 caméras
  à 10 FPS sur la 3090 (ligne « Tient 2 caméras à 10 FPS »).
- CrowdHuman : licence CC BY-NC 4.0 (usage non commercial, OK pour le projet d'école).

## Fichiers

`src/services/detectors.py`, `scripts/prepare_person_dataset.py`, `scripts/train_frcnn.py`,
`scripts/compare_detectors.py`, `scripts/prepare_empty_scenes.py`, `scripts/finetune_frcnn.py`, `propositions-coequipier-3/detector-switch.js`, `tests/test_detectors.py`,
API `GET /api/detectors`, `POST /api/detectors/{yolo|frcnn}`, `GET /api/detectors/report`.
