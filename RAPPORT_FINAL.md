# Restaurant Vision — rapport final

Projet de vision artificielle en équipe de 4. Dépôt `yassineHDG/restaurant-vision-artificielle`.
Rapports détaillés : `RAPPORT_MEMBRE2_ENTREE_GPU.md` (entrée et deux flux), `DETECTEUR_FASTER_RCNN.md`
(second modèle), `ENTRANCE.md` (guide entrée), `SIMULATION.md` (simulateur).

## 1. Le problème

Entre midi et 14 h, un restaurant doit savoir combien de clients attendent, combien de temps,
et quand une table va se libérer. Le restaurateur veut une **limite de file dynamique** :
« si deux tables de quatre seront prêtes bientôt, huit places sont un repère », en tenant compte
de la taille des groupes et du nettoyage.

Le système regarde deux caméras, sans reconnaissance faciale ni suivi d'une caméra à l'autre :
- **salle** : qui est assis à quelle table, depuis combien de temps, quelles tables sont à nettoyer ;
- **entrée** : qui attend vraiment (et pas les passants), en quels groupes, depuis combien de temps.

## 2. Architecture

```
Caméra salle ──┐                     ┌─ Salle : filtre assis/debout, attribution aux tables,
               ├─ lecture CPU ─┐     │          stabilisation des comptes, durée d'occupation
Caméra entrée ─┘  (files      ├─ GPU ┤
                   bornées)   │ lot  └─ Entrée : ByteTrack, zones, ligne d'entrée, groupes,
                              │ de 2            classifieur de trajectoire GRU, zoom sur la file
              détecteur au choix :
              YOLO26n-pose (TensorRT FP16 960 px)  |  Faster R-CNN (entraîné par nous)
                                   │
                    Service opérationnel (états des tables, alertes,
                    attente estimée, limite de file dynamique) ── SQLite (historique)
                                   │
                    API FastAPI ── site : direct, file, historique, calibration, réglages
```

- Une seule inférence GPU par lot de deux images, un suivi indépendant par caméra.
- Sources : fichiers vidéo ou flux live (YouTube) avec reconnexion.
- Toutes les zones se dessinent dans `/calibration` ; les seuils se règlent sur le site.
- Les nouveaux éléments d'interface (limite de file, bouton de détecteur, zoom sur la file, retour en
  arrière, historique par jour en heure locale) sont dans `propositions-coequipier-3/` : le dashboard reste la partie du
  coéquipier 3, qui les intègre.

## 3. Ce qui a été réalisé

| Partie | Contenu | État |
|---|---|---|
| Salle | comptage par table, filtre debout, stabilisation, sessions d'occupation, tables recalibrées | ✅ ; erreur mesurée avec de vrais clients (section 4) |
| Entrée | file confirmée/incertaine, passants exclus, groupes, staff au tablier, coupures caméra, zoom file | ✅ |
| Deux flux GPU | 10 FPS par caméra, 0 image perdue, 1,7 Go de VRAM | ✅ mesuré |
| Opérations | états des tables, alertes (service, nettoyage, file, attente), actions staff | ✅ testé de bout en bout |
| **Limite de file dynamique** | places libres bientôt (nettoyage compris) vs groupes en attente | ✅ testée (API + alerte) ; affichage proposé au coéquipier 3 |
| Historique | courbes heure/jour, pics et staff conseillé, rotation par table, export CSV | ✅ testé |
| Prévisions (Phase 4) | attente, arrivées, libération des tables, sur données simulées | ✅ |
| Second modèle | Faster R-CNN entraîné sur CrowdHuman + CAVIAR, puis réentraîné avec des scènes vides ; bascule YOLO / Faster R-CNN | ✅ meilleur à l'entrée (rappel 0,92 contre 0,42 sur CAVIAR), mais surcompte en salle ; 3 fois plus lent |
| Tables proposées automatiquement | page Calibration : YOLO26x-seg ou Mask R-CNN (extension de Faster R-CNN), pré-entraînés sur COCO, dessinent les tables à partir du direct ; un humain corrige et enregistre | ✅ les deux retrouvent les 9 tables de Banyan tracées à la main. Mask R-CNN a remplacé Faster R-CNN, qui ne donne que des rectangles : recouvrement moyen avec nos tracés 0,75 contre 0,28. Quelques faux (enceinte, fontaine, tabouret) |
| Retour en arrière | revoit les 30 dernières minutes telles que le modèle les a analysées | ✅ testé ; barre proposée au coéquipier 3 |
| Détecteur staff/clients YOLO (Yassine) | mAP50 8,97 % sur le test, dataset annoté plus disponible | ⚠️ remplacé par le marqueur tablier |

## 4. Résultats

### Entrée (membre 2)

| Mesure | Avant | Après |
|---|---|---|
| Faux clients confirmés sur 613 passants réels (Dublin, 5 min) | — | **0** |
| Scénarios simulés (37) : faux positifs | 15 | **3** |
| Scénarios simulés : groupes fantômes | 49 | **6** |
| Scénarios simulés : taille de groupe juste | 79 % | **96,6 %** |
| Scénarios simulés : erreur sur l'attente | 2,83 s | **1,69 s** |
| CAVIAR (7 clips réels de test) : rappel / MOTA / IDF1 | 0,24 / 0,23 / 0,33 | **0,43 / 0,41 / 0,49** |

### Deux caméras en même temps (RTX 3090, 5 min)

TensorRT FP16 960 px : **10,0 FPS** par caméra, 0 image sautée, retard max 0,078 s, **1 736 Mo** de VRAM
(objectif du dossier : ≥ 9,5 FPS, retard stable, ≤ 3 600 Mo). Inférence : 5,3 ms par image.

### Salle : erreur de comptage par table

Mesure du 22/12/2026 sur 5 min de direct (Banyan Food Market, 9 tables), 30 images, une toutes les 10 s, **avec de
vrais clients** : 2 personnes à T-02 pendant tout l'enregistrement, 2 à T-09 pendant les 19 premières images.
Mêmes images pour les deux modèles, vérité comptée avant de regarder leurs réponses.

| Mesure | YOLO26n-pose | Faster R-CNN (affiné) |
|---|---|---|
| Erreur moyenne par table | **0,18 client** | 0,46 client |
| Compte exact | **89 %** | 69 % |
| Occupée / vide juste | **92 %** | 85 % |
| Clients comptés (réel : 98) | 57 | 223 |
| T-02, au premier plan : compte exact | **77 %** | 23 % |
| T-09, au fond : clients comptés (réel : 38) | 0 | 105 |

- **YOLO sous-compte** : presque juste au premier plan (53 clients sur 60), il ne voit jamais les deux clients du fond.
- **Faster R-CNN surcompte** : il voit la table du fond, mais encadre une même personne plusieurs fois et compte
  le personnel qui débarrasse.
- Les 7 autres tables étaient vides : cela remonte la moyenne des deux modèles.
- Vérité terrain comptée par une IA (Claude), **à confirmer par un membre** ; 5 minutes, une seule soirée.

Test précédent (29/11/2026, autre terrasse, tables toutes vides) : YOLO compte bien 0 partout (203 sur 203).

### Second modèle : YOLO pré-entraîné vs Faster R-CNN entraîné par nous

**Entraînement (fait, 21-22/12/2026, RTX 3090, 3 h 55)** : 12 époques sur 17 550 images. Validation sur
1 000 images CrowdHuman jamais vues :

| Époque | AP50 | AP50-95 | Rappel (conf. 0,25) |
|---|---|---|---|
| 1 | 0,683 | 0,363 | 0,765 |
| 6 | 0,763 | 0,448 | 0,836 |
| **12 (retenue)** | **0,779** | **0,473** | **0,839** |

**Comparaison sur les 7 clips CAVIAR de test** (22/12/2026, même tracker, mêmes règles, confiance 0,25) :

| Mesure | YOLO26n-pose (pré-entraîné) | Faster R-CNN (le nôtre) |
|---|---|---|
| AP50 | 0,505 | **0,898** |
| AP50-95 | 0,306 | **0,589** |
| Rappel | 0,418 | **0,924** |
| MOTA (suivi) | 0,411 | **0,759** |
| IDF1 (suivi) | 0,489 | **0,815** |
| Changements d'identité | **51** | 102 |
| Temps par image (2 caméras) | **9,5 ms** | 28,3 ms |
| Débit maximal | **105 images/s** | 35 images/s |
| Mémoire GPU | **68 Mo** | 720 Mo |

À lire avec prudence :
- **Avantage de domaine** : Faster R-CNN a vu à l'entraînement d'autres clips de la même caméra CAVIAR (jamais
  les 7 clips de test). YOLO n'a pas été réentraîné. Le gain sur une caméra nouvelle n'est pas mesuré.
- YOLO est mesuré ici en PyTorch (TensorRT bloqué par Windows ce jour-là) ; avec TensorRT il prend 5,3 ms.
- Deux caméras à 10 FPS demandent 20 images/s, et jusqu'à 30 avec le zoom sur la file : la marge de
  Faster R-CNN est alors faible. En direct le 22/12/2026, avec le zoom : 15 images/s pour les deux caméras
  (53 ms par image), sous l'objectif de 20 ; YOLO en PyTorch faisait 17 au même moment, les flux YouTube
  limitant aussi le débit.
- Il suit plus de personnes, mais change plus souvent leur identité.

**Réentraînement avec des scènes vides (22/12/2026, 34 min)**. En direct, ce premier modèle inventait des clients
sur une terrasse vide : toutes les images CrowdHuman contiennent des personnes, il n'avait jamais vu « personne ».
On l'a affiné 3 époques avec la terrasse vide (jour et nuit), la même terrasse avec des personnes collées, et
1 500 fonds sans personne. Test sur des enregistrements non utilisés (80 images vides, même caméra) :

| Mesure | Avant | Après |
|---|---|---|
| Personnes inventées par image vide | 1,19 | **0** |
| Personnes collées retrouvées | 95,8 % | **97,9 %** |
| AP50 sur CAVIAR test (entrée) | 0,898 | **0,900** |

Les autres chiffres de cette section (MOTA, IDF1, vitesse) sont ceux du modèle d'avant l'affinage.

**Choix** : YOLO reste le détecteur par défaut (rapide, squelette utile en salle, meilleur comptage par table).
Faster R-CNN est le meilleur des deux pour la caméra d'entrée.
YOLO26n-pose est livré entraîné sur COCO ; la tête de détection de Faster R-CNN est entraînée
par nous (seul le backbone part d'ImageNet).

### Prévisions (180 jours simulés, test sur des jours jamais vus)

| Prévision | Référence (moyenne historique) | Meilleur modèle |
|---|---|---|
| Attente avant placement | 6,52 min | **4,28 min (−34 %, gradient boosting)** |
| Arrivées par 15 min | 3,29 | 3,26 (−0,8 %, Ridge) |
| Temps restant à table / avant table prête / nettoyage | — | la référence reste la meilleure |

Données simulées : à revalider sur de vrais services.

### Limite de file dynamique

Pour chaque table : libre/prête → maintenant ; à nettoyer → temps de nettoyage restant ;
occupée → libération prévue + nettoyage. Les tables disponibles dans l'horizon (15 min par défaut)
donnent la limite en places. Les groupes en attente (les plus anciens d'abord) sont placés chacun sur
la plus petite table qui leur convient ; ceux qui ne rentrent pas déclenchent l'alerte « File au-delà
de la limite dynamique » avec le nombre de personnes à prévenir. Exemple testé : deux tables de 4
libres dans 8 min → limite 8 ; une file de 4 + 4 + 3 → 3 personnes à prévenir.

### Validation de bout en bout (page 7 du dossier)

Test automatique (`tests/test_end_to_end_service.py`, base SQLite réelle) : un groupe attend,
l'alerte d'attente excessive s'ouvre, une table non servie déclenche l'alerte de service, la table se
libère → alerte de nettoyage puis nettoyage en retard, le staff la marque prête → alerte fermée,
attente estimée à 0, la limite de file la compte disponible ; le groupe s'assoit → file vide, groupe
enregistré, historique horaire rempli, export CSV identique aux relevés. **149 tests passent.**

## 5. Limites connues

- **Nuit** : sur le live de Dublin, 10 à 15 personnes détectées sur 40 à 50. Le zoom sur la file aide
  (0 → 2,3 personnes dans la file en moyenne, de jour) ; vérifié en direct la nuit sur GPU
  (21/12/2026, 35 s) : 17,5 personnes suivies et 2,7 dans la zone de file en moyenne, 0 faux staff, contre 0
  dans la zone avant le zoom. 0 à 3 personnes y étaient confirmées « en attente » : sans vérité terrain, on ne
  sait pas si elles attendaient vraiment.
- **Pas de vraie file filmée** ni de vrai tablier : sortie du staff testée en simulation seulement.
- **Staff** reconnu par la couleur du tablier ; le détecteur YOLO staff/clients (8,97 % mAP50) n'est
  pas utilisable faute de données.
- **Prévisions et historique de démo** : données simulées, clairement marquées (`PREPARER_DEMO.bat`,
  retirées par `RETIRER_DONNEES_DEMO.bat`).
- **TensorRT parfois bloqué par Windows** (Smart App Control) : le programme se replie alors sur la version
  PyTorch du même modèle YOLO, plus lente (~10 ms par image contre 5,3 ms).
- **Faster R-CNN en salle** : pas de squelette (assis et debout confondus), personnel compté comme client et
  personnes encadrées deux ou trois fois. À faire : supprimer les cadres doublons et choisir le seuil sur une
  autre vidéo que celle du test, ou garder YOLO en salle et Faster R-CNN à l'entrée.
- **YOLO en salle** : ne voit pas les clients petits et lointains (table T-09).
- **Caméra de salle publique** (Banyan Food Market, Thaïlande) : affluence de 11 h à 15 h, heure du Maroc.

## 6. Reproduire

Windows, depuis la racine du projet :

| Fichier | Rôle |
|---|---|
| `LANCER.bat` | installe et démarre le site (localhost:5000) ; sans lui : commandes page 3 du dossier de passation |
| `ENTRAINER_FASTER_RCNN.bat` | télécharge les données, entraîne le second modèle, le compare à YOLO |
| `PREPARER_SCENES_VIDES.bat` puis `AFFINER_FASTER_RCNN.bat` | enregistre la terrasse vide, affine Faster R-CNN ; l'ancien modèle n'est remplacé que s'il est battu |
| `COMPARER_SALLE.bat` | enregistre 5 min de salle, passe les mêmes images dans les deux modèles |
| `COMPTAGE_SALLE.bat` | extrait 30 images de la salle, page de comptage, calcule l'erreur par table |
| `PREPARER_DEMO.bat` / `RETIRER_DONNEES_DEMO.bat` | ajoute / retire 14 jours d'historique simulé |
| `uv run python -m pytest -q` | 149 tests |

Commandes d'évaluation détaillées : section « Reproduire » de `RAPPORT_MEMBRE2_ENTREE_GPU.md`.
