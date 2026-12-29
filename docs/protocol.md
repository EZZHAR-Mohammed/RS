# Protocole de travail

**29 décembre 2026 · Small ouvert puis évalué avec accord explicite.** Le [rapport définitif du test](resultats_small.md) applique la règle de décision du [protocole v0.4](evaluation_protocol.md) conservé octet pour octet après le [gel](gel_replay.md). Les retours ont été consultés. Les 16 548 sessions donnent un compromis E7 contre E2. Les mentions antérieures de fermeture relèvent de l’historique. Aucun réglage sur ce test ni nouvelle utilisation comme test inédit.

**29 décembre 2026 · revue scientifique.** L’[audit](audit_scientifique.md) distingue l’historique de 100 positions utilisé pour les strates de délai de `full-main` et les 20 positions utilisées pour l’exposition AHSA et les diagnostics V2. Pour le replay statique, lorsque l’horizon épuise le catalogue, le ratio moyen et l’ILD dépendent uniquement des vidéos disponibles. Le [test synthétique](../ai_engine/tests/test_replay_summary.py) illustre cette limite. Le protocole d’évaluation reste en attente de décision commune.

**29 décembre 2026 · contrôles de personnalisation et de répétition.** Le [protocole exploratoire](tau_separation.md) décompose la variance par catégorie puis par profil, en réservant les moyennes de validation à la description. Les interventions de centrage utilisent le train uniquement. La réplication du coefficient d’exposition 0,5 dans Q conserve E7 historique et exclut les 384 profils du pilote précédent. Ces contrôles de validation ne sont pas des politiques nouvellement entraînées.

**29 décembre 2026 · réception des trois têtes AHSA.** Lire les [résultats V2](tau_v2_results.md). Comparaison des époques retenues par la perte prévue, métrique principale MSE par événement, bootstrap apparié par profil. Les retraits séparés du décalage et de l’interaction dans V2 sont des diagnostics après sélection. Les quinze politiques, le protocole de replay et les tests finaux restent inchangés.

**29 décembre 2026 · pilote τ V2.** Le [protocole de comparaison](colab_tau_v2.md) précise la formule, la variante et ses deux témoins, le critère principal par événement et les intervalles appariés par profil. Seules les têtes AHSA sont concernées. Les choix issus de Big restent exploratoires et séparés du replay.

**29 décembre 2026 · sensibilité de τ.** [Comparaison à poids fixes](tau_sensitivity.md) sur les 1 156 061 événements de validation Big. Moyenne du profil calculée sur un échantillon de 98 304 événements train. Intervalles par bootstrap de profils, graine 2026, 1 000 répétitions, par événement et par profil. Les comparaisons de τ en inférence restent exploratoires et distinctes des ablations entraînées. Aucun changement de Q ou du protocole final.

**29 décembre 2026 · retour de τ v1.** Le [bilan](tau_validation.md) compare les deux époques AHSA à E7-42 sur validation Big. L’époque 2 reste sélectionnée par la perte prévue. La décomposition des termes, les temps fixes et le bootstrap apparié sont des analyses exploratoires après sélection. Aucune politique, aucun seuil de décision et aucun protocole final ne changent.

**29 décembre 2026 · notebook du contrôle de τ.** Le [guide](colab_tau.md) fixe le périmètre AHSA sur Big, graine 42 et le format des mesures. Cette expérience reste séparée des politiques de replay.

**29 décembre 2026 · pilote.** Lire le [contrôle de τ](tau_pilot.md) pour le budget, la sélection et les limites des deux bras courts et des diagnostics d’inférence. Les résultats restent isolés du replay et du Live.

**29 décembre 2026 · complément.** Le [diagnostic de l’exposition](exposure_diagnostic.md) porte sur le train, la validation et des simulations avec historique. Les résultats sont exploratoires et distincts des métriques du replay.

**29 décembre 2026** · Les [ablations sur Big](ablations_big.md) complètent les six modèles par neuf entraînements des variantes E3, E6 et E8. La comparaison conserve les profils, les partitions et les graines. La campagne CPU reste en pause. Les tests finaux et le replay Small restent fermés.

**28 décembre 2026** · Les trois paires Colab E2/E7 sont disponibles. La revue commune du [classement sur Big](big_validation.md) et des [simulations et diagnostics](contextual_validation.md) précède toute décision de gel ou d’ouverture de Small. Les essais techniques de graine 2026 restent séparés.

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

Le [masque vérifié](gel_replay.md) conserve 52 533 paires observables après la validation Big pour les 1 379 profils ayant au moins 20 vidéos admissibles. Plafond de 128 et horizon fixe de 20. Voir aussi [les mesures du pilote](pilot.md).
