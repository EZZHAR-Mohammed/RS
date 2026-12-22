# Protocole de travail
RQ1–RQ5 de la spécification v1.0. Train global temporel 80 %, validation 10 %, test réservé 10 %, ex æquo groupés. Sélection sur validation Big uniquement. Horizon 20, sans remplacement en replay, feedback Small après choix. Distinguer résultats observés, prédits et techniques. Les [règles du replay](evaluation_protocol.md) sont documentées. Le gel final reste à effectuer après revue de la campagne complète.

Le propriétaire a retenu les 1 379 profils possédant au moins 20 vidéos admissibles après la fin de la validation Big. Conserver toutes leurs vidéos admissibles jusqu’à 128, soit de 20 à 106 par profil ici. Le [contrat de simulation](API.md#contrat-du-replay) protège l’accès aux profils gelés et limite les politiques aux paires de modèles vérifiées et à leurs références. Le pilote, les événements Live et les essais techniques Colab restent séparés.

## Sources et conditions de diffusion

Contrôle du 22 décembre 2026. Le [dépôt KuaiRec](https://github.com/chongminggao/KuaiRec) et la première ligne de `KuaiRec 2.0/LICENSE` dans le ZIP indiquent CC BY-SA 4.0. La [notice Zenodo 18164998](https://zenodo.org/records/18164998) indique CC BY 4.0 dans `metadata.license.id` de son [API](https://zenodo.org/api/records/18164998). Conserver les deux mentions et demander aux auteurs de clarifier le périmètre avant redistribution. Aucune donnée brute, trace individuelle, vidéo ou poids n’est publié. Le manifeste brut historique est préservé. Les nouvelles acquisitions consignent aussi la mention du ZIP.

Les trois tailles et MD5 ont été recoupés avec Zenodo. `python -m ai_engine.rec_lab.cli verify --real` les vérifie avec les SHA-256 locaux, le contrat de préparation et les empreintes des fichiers train, validation, items, taxonomie et texte. Les contrôles supplémentaires portent sur l’ordre temporel par utilisateur, la position dans l’épisode, les historiques, les bornes du ratio et les terminaux. Le cache pilote est comparé aux transitions triées, dans le même ordre. Le contrôle ne lit aucune interaction de test.

## EDA de KuaiRec 2.0

Chiffres de `data/processed/real/audit.json`, `split_manifest.json` et `feature_manifest.json`. Le manifeste brut est dans `data/raw/manifest.json`.

| Mesure | Big | Small |
|---|---:|---:|
| Lignes brutes | 12 530 806 | 4 676 570 |
| Utilisateurs | 7 176 | 1 411 |
| Vidéos | 10 728 | 3 327 |
| Densité des paires distinctes avant exclusion des ex æquo | 13,38 % | 99,62 % |
| Doublons sur les champs de l’audit | 965 819 | 0 |
| Répétitions de paire après déduplication | 1 264 018 | 0 |
| Horodatages manquants | 0 | 181 992 |
| Ratios différant de la durée lue divisée par la durée vidéo de plus de 0,0001 | 0 | 231 |
| Médiane approximative du ratio brut | 0,724 | 0,769 |
| Maximum du ratio brut | 573,46 | 571,52 |
| Lignes retenues | 11 560 614 | 4 676 570 |

La densité utilise les couples distincts. Compter toutes les lignes, répétitions incluses, donne un autre dénominateur de comparaison. La déduplication assimile les champs temporels textuels via le hash DuckDB de `time` et `date`. Les 4 373 lignes encore ambiguës pour un même utilisateur et instant sont exclues de Big. Les répétitions à des instants différents restent présentes. Aucune paire utilisateur–vidéo commune entre les deux matrices brutes selon l’audit. Leurs périodes se recouvrent. Small est un lookup statique potentiel. Les horodatages manquants ne sont pas imputés. Les deux ratios sont conservés et le ratio publié sert de cible.

Big contient 9 248 492 événements train, 1 156 061 de validation et 1 156 061 de test. Bornes supérieures incluses en secondes Unix UTC du train et de la validation, respectivement 1598609188,441 et 1598881819,866. Le premier événement de chaque partition suivante est strictement postérieur. Les sessions redémarrent à la partition et après un écart supérieur à 1 800 s. Le budget de 20 décisions termine la cible de Bellman. La mémoire causale peut traverser ce budget au sein de la même session. Une fin de partition est aussi marquée tronquée.

Ratio normalisé par division par le 95e centile du train, puis bornage dans [0, 1]. Les seuils des trois tranches de durée sont 10 et 30 secondes. Quantiles respectifs de 2,694865, 1,753250 et 0,536149. Le quantile global de 2,338136 s’applique en dessous de 100 exemples. Les durées utilisées pour les embeddings correspondent aux médianes du train, les items absents du train ont une durée inconnue.

La taxonomie retient les chemins maximaux cohérents de un à trois niveaux. 251 annotations de niveaux non pris en charge et deux chemins invalides ont été écartés. L’audit compte deux probabilités invalides, 46 vidéos sans chemin et 2 223 multi-étiquettes. Les nœuds distincts connus reçoivent des poids égaux par niveau. Le vocabulaire vient du train. Une catégorie inconnue ne crée pas de similarité. Les titres et catégories statiques sont traités rétrospectivement, leur disponibilité au moment exact de chaque exposition reste incertaine.

Le [protocole de replay](evaluation_protocol.md) conserve toutes les paires observables après la validation Big pour les 1 379 profils ayant au moins 20 vidéos admissibles. Plafond de 128 et horizon fixe de 20. `python -m ai_engine.rec_lab.cli panel --real` vérifie ce support sans sélectionner les retours Small. L’accès aux labels de replay est fermé avant le gel. Voir aussi [les mesures du pilote](pilot.md).
