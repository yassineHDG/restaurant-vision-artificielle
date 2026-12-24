# Déroulé de la démo (≈ 12 minutes)

Le site a cinq pages dans le menu de gauche : Direct, File, Historique, Modèles, Calibration. Pour projeter :
thème sombre, puis **Plein écran** (vidéo, alertes, chiffres et plan de salle ensemble).

**Heure** : la salle est Banyan Food Market (Thaïlande). Présenter entre **11 h et 15 h**, heure du Maroc : c'est
leur dîner. Le soir au Maroc, le restaurant est fermé ou vide. L'entrée reste la caméra de Dublin.

## La veille

1. `PREPARER_DEMO.bat` : 14 jours d'historique simulé (à annoncer comme simulé).
2. `LANCER.bat`, vérifier que les deux caméras tournent (badges « En direct ») et que le choix
   **YOLO26 / Faster R-CNN** au-dessus de la vidéo est actif (sinon, entraînement pas encore fait : rester sur YOLO).
3. Ouvrir `RESULTATS_FASTER_RCNN.md` et `RESULTATS_COMPTAGE.md` dans un onglet, au cas où.
4. Plan B si le live tombe : dans `.env`, mettre `DINING_VIDEO_PATH` et `ENTRANCE_VIDEO_PATH` sur les
   enregistrements `videos/raw/salle/dining-live-*.mp4` et `entrance-live-*.mp4` (faits par `record_live.py`
   ou `COMPARER_SALLE.bat`), puis relancer : les zones calibrées restent valables pour ces fichiers.

## Pendant la démo

| Min | À l'écran | Ce qu'on dit |
|---|---|---|
| 0–1 | Page **Direct** | Le problème : le rush de midi, la file, les tables. Deux caméras, un seul GPU, pas de reconnaissance faciale. |
| 1–3 | Vidéo de la salle, **plan de salle** | Chaque personne assise est attribuée à une table, une chaise se remplit sur le plan ; cliquer une table la montre sur la vidéo ; durée d'occupation et libération prévue. |
| 3–5 | Page **File**, bouton **Cadrer la file** | Les passants ne comptent pas (0 faux client sur 613 passants), seuls ceux qui restent ≥ 3 s dans la zone ; groupes, attente, zoom sur la file pour les gens lointains. |
| 5–7 | Page **File**, encadré **Limite de la file** | Le cas métier : « 8 places prêtes dans 15 min, la file peut encore accueillir X personnes ». La liste dessous dit quelle table attend quel groupe. Si la file dépasse → alerte avec le nombre de personnes à prévenir. |
| 7–8 | Une table vide « à nettoyer » → bouton **Marquer prête** | Alerte de nettoyage puis table prête : l'attente estimée et la limite se mettent à jour aussitôt. |
| 8–9 | Page **Historique** (7 jours), **Exporter en CSV** | Pics de midi, staff conseillé, rotation par table (données simulées). |
| 9–11 | Page **Modèles**, choix **YOLO26 / Faster R-CNN** | YOLO arrive pré-entraîné ; Faster R-CNN a été entraîné par nous sur CrowdHuman + CAVIAR. Changer en direct, montrer le tableau de comparaison et le temps par image. Commencer et finir sur YOLO pour la salle ; Faster R-CNN se montre sur l'entrée. |
| (option) | Barre sous la vidéo : **−10 s**, curseur, **Direct** | Revoir un moment douteux avec les cadres du modèle qui tournait à ce moment-là. Laisser le site ouvert 30 min avant. |
| 11–12 | Page **Modèles**, **Prévisions d'affluence** | Sur données simulées : −34 % d'erreur sur l'attente avant placement par rapport à la moyenne historique. Limites : nuit, vraie file à filmer. |

## Questions probables

- **Pourquoi deux modèles ?** YOLO est pré-entraîné ; Faster R-CNN est entraîné par nous et mesuré
  sur les mêmes clips. On garde celui qui a le meilleur compromis précision / vitesse.
- **Comment vous évitez de compter les passants ?** Zones dessinées + durée ≥ 3 s + vitesse +
  classifieur de trajectoire GRU entraîné sur la 3090.
- **Et le personnel ?** Couleur du tablier mesurée sur le torse, vote sur 6 observations ; seuil
  mesuré sur 205 passants réels.
- **Quel modèle est le meilleur ?** À l'entrée, Faster R-CNN (rappel 0,92 contre 0,42). En salle, YOLO (89 % de
  comptes exacts contre 69 %) : Faster R-CNN compte certaines personnes deux fois.
- **Qu'avez-vous appris ?** Un bon score de test ne garantit rien sur une autre caméra : le modèle inventait des
  clients sur une terrasse vide. On l'a réentraîné avec des scènes vides (1,19 → 0 par image).
- **D'où viennent les chiffres ?** Scénarios simulés à vérité exacte, clips CAVIAR annotés,
  flux réel de Dublin, salle réelle (30 images avec clients). Tout se rejoue avec les .bat et `pytest`.
