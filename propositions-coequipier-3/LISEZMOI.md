# Propositions d'interface pour le coéquipier 3 (dashboard)

Ce dossier n'est **pas chargé par le site**. Le dashboard (`frontend/`) reste celui de `main` pour ne pas
entrer en conflit avec ton travail. Tout ce qui suit est optionnel : prends, adapte ou ignore.

Le serveur fournit déjà toutes les données ci-dessous (API testées). Il ne manque que l'affichage.

## Ce que l'API fournit de nouveau

| Donnée | Où | Contenu |
|---|---|---|
| **Limite de file dynamique** | `GET /api/operations` → `queue_limit` | `limit_people`, `queue_people`, `seatable_people`, `over_limit_people`, `room_left_people`, `horizon_minutes`, `tables_soon[]` (id, capacity, available_in_seconds), `message` (phrase prête à afficher) |
| Alerte de limite | `GET /api/operations` → `alerts[]` | `kind: "queue_limit"`, `id: "queue:limit"` (comme les autres alertes) |
| Nouveaux réglages | `GET/PUT /api/operations/settings` | `queue_limit_horizon_minutes` (1–120, défaut 15), `expected_cleaning_minutes` (0–60, défaut 3) |
| Détecteurs | `GET /api/detectors`, `POST /api/detectors/{yolo\|frcnn}` | détecteur actif, disponibles, ms par image |
| Comparaison des détecteurs | `GET /api/detectors/report` | `state: "not_trained"` ou le tableau YOLO vs Faster R-CNN |
| **Retour en arrière** | `GET /api/replay/{dining\|entrance}`, `GET /api/replay/{caméra}/frame?t=…` | début et fin gardés, détecteur actif à chaque moment ; image JPEG déjà analysée (en-têtes `X-Frame-Time`, `X-Detector`) |
| Prévisions (Phase 4) | `GET /api/forecast/report` | modèles entraînés vs référence, par tâche |
| Attente par groupe | `GET /api/operations/history` → `queue_groups` | `served`, `average_wait_seconds`, `max_wait_seconds` |

## Les pièces proposées

| Fichier | Ce que ça affiche |
|---|---|
| `interface.patch` | Modifs de `index.html`, `app.js`, `style.css` : encadré « Limite de file dynamique » dans la carte File d'attente (barre + message, rouge si dépassée), 2 champs dans « Seuils & alertes », liste de la file sans les passants, historique en courbe **par jour** au-delà de 48 h, heures en **heure locale** (aujourd'hui le site affiche l'heure UTC), dates sur les pics, emplacements des 4 scripts ci-dessous. |
| `entrance-zoom.js` | Zoom sur la vidéo d'entrée : boutons Zoom file / + / − / ⟲ / plein écran, molette, glisser, double-clic. |
| `detector-switch.js` | Bouton « Détecteur : YOLO26 / Faster R-CNN » dans l'en-tête + carte de comparaison des deux modèles. |
| `replay.js` | Barre sous chaque vidéo : −10 s, pause, +10 s, curseur, Direct. Revoit les 30 dernières minutes telles que le modèle les a analysées. |
| `calibration.html` et `calibration.js` (dans `interface.patch`) | Boutons « Détecter les tables avec » YOLO26 / Mask R-CNN (`POST /api/calibration/table-proposals/{yolo\|maskrcnn}`) ; lancé tout seul sur une caméra pas encore calibrée. |
| `forecast-card.js` | Remplit la carte Phase 4 avec les résultats des prévisions. |

## Intégrer (si tu veux tout)

Depuis la racine du dépôt, sur ta branche :

```powershell
git apply propositions-coequipier-3/interface.patch
Copy-Item propositions-coequipier-3/*.js frontend/
```

Si `git apply` refuse parce que tu as déjà modifié ces fichiers, prends les morceaux à la main : chaque
bloc du patch est indépendant (rechercher `queue-limit`, `detector-switch`, `historyLabel`).

Questions : voir avec le membre 2.
