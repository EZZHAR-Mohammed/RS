# Audit scientifique de RecLab AI avant le test final

29 décembre 2026 · P7 partielle · Revue pour le mémoire de Master 2 IA

**Avis d’encadrement.** Le travail offre une base convaincante pour un mémoire de recherche appliquée, sous réserve de défendre aussi les résultats négatifs. Le résultat le plus instructif est le décalage entre retrouver la prochaine vidéo du journal et varier les thèmes d’une session. La validation ne démontre ni une réduction de la fatigue humaine, ni un avantage propre au partage parent–enfant, ni une personnalisation utile des temps de récupération.

**Prochaine décision commune.** Accepter ce périmètre pour le mémoire et valider les conditions d’interprétation du replay. Aucune expérience supplémentaire recommandée pour l’instant. Le [protocole de validation](evaluation_protocol.md) reste inchangé. Le gel et la première consultation de Small attendent chacun une décision explicite.

## Contribution à défendre

> Nous étudions comment une représentation hiérarchique de l’exposition passée influence la prédiction du visionnage et les décisions d’un système de recommandation séquentielle. Sur la validation Big de KuaiRec 2.0, les modèles qui utilisent directement l’exposition dans Q retrouvent légèrement mieux la vidéo observée. Dans le simulateur contextuel, ils recommandent plus souvent le même thème. Nous évaluons dans quelle mesure la pénalité de saturation et le partage temporel modifient ce compromis.

Le [module AHSA](../ai_engine/rec_lab/models/saturation.py) estime des durées de décroissance bornées à partir du profil passé et des catégories. E7 additionne des effets le long du chemin hiérarchique. Les 20 positions précédentes alimentent une exposition à trois niveaux. Le module retranche une contribution positive ou nulle au logit de base. Une baisse estimée du visionnage est donc imposée par la forme du modèle. Sa présence ne prouve pas que la répétition cause de la lassitude. Le [critique CQL discret](../ai_engine/rec_lab/models/cql.py) apprend aussi un terme direct d’exposition dont le signe est libre. La pénalité dans la récompense et cette entrée de Q peuvent conduire à des choix différents.

Le principe conservateur vient de [Kumar et al.](https://arxiv.org/abs/2006.04779). [CIRS](https://arxiv.org/abs/2204.01266) étudie déjà la surexposition en recommandation interactive, [Xie et al.](https://doi.org/10.1145/3511808.3557651) la fatigue à plusieurs échelles, [FRec](https://arxiv.org/abs/2405.11764) les intérêts et la fatigue séquentielle, [FAN](https://arxiv.org/abs/2304.04529) les non-clics en commerce électronique. La contribution défendable est l’implémentation de cette combinaison et sa mise à l’épreuve par des comparaisons appariées. La recherche bibliographique est ciblée. Elle n’établit aucune primauté. Aucune comparaison chiffrée directe avec ces articles n’a été réalisée.

## Réponses aux cinq questions de la spécification

| Question de [PROJECT_SPEC](../PROJECT_SPEC.md) | Verdict sur Big | Limite qui compte pour le jury |
|---|---|---|
| RQ1. Hiérarchie face à une représentation plate ou à un compteur simple | **Partielle.** E7 abaisse la MAE par profil de 0,202700 à 0,202319 face à E2. | E2 ne reçoit pas l’exposition. Ce contraste ne sépare pas la hiérarchie des autres changements. E4 et E5 relèvent du pilote. Aucun avantage général sur un compteur simple n’est établi. |
| RQ2. Durées apprises face à une durée fixe | **Résultat local favorable.** À la graine 42, V2 réduit la MSE par événement de 0,445 % face à 30 s fixes et de 0,235 % face à la tête par catégorie. | Le gain provient des retours après 60 s. L’erreur augmente sur les retours rapides. Les trois têtes sont des expériences prédictives distinctes du CQL évalué. |
| RQ3. Partage parent–enfant sur catégories rares | **Non résolue.** E7 moins E6 donne +0,000016 de NDCG@10 global, IC 95 % [−0,000009, +0,000040]. | Ce classement global ne mesure pas l’erreur prédictive sur catégories rares. Le pilote E6/E7 ne compte que 33 événements rares. Sur la validation complète, les 5 017 cas rares de l’étude V2 comparent d’autres têtes. Aucune équivalence démontrée. |
| RQ4. Pertinence, diversité et répétition | **Résultat mixte.** Gain modeste de classement. L’amélioration de diversité et la baisse des répétitions attendues sont contredites dans le simulateur, avec et sans historique. | Le classement porte sur l’action enregistrée parmi 128 candidats. Le simulateur prédit les retours. Aucun de ces deux exercices ne mesure la satisfaction. |
| RQ5. Robustesse | **Partielle.** Trois graines pour les politiques, deux types d’historiques, analyses de délai et de nouveauté. | La sensibilité à d’autres horizons, seuils de session et modèles de réponse reste ouverte. Les résultats de V2 reposent sur une graine. |

### Résultats décisifs et objections possibles

Les [résultats Big](big_validation.md) et les [ablations](ablations_big.md) couvrent 9 248 492 événements d’entraînement et 1 156 061 événements de validation sur 6 884 profils de validation. Les quinze checkpoints correspondent à cinq variantes et trois graines, 42, 73 et 101. Les empreintes de l’échantillon, des candidats, des partitions et des caractéristiques concordent entre `full-main` et `full-ablations`.

| Mesure | CQL E2 | AHSA-CQL E7 | Écart apparié E7 − E2 et IC à 95 % |
|---|---:|---:|---:|
| NDCG@10 de la prochaine vidéo observée | 0,111303 | 0,112348 | +0,001045 [+0,000928, +0,001161] |
| Thème répété immédiatement, simulation avec historique | 15,19 % | 34,15 % | +18,961 points [+18,811, +19,107] |
| Diversité ILD, même simulation | 0,91322 | 0,89177 | −0,02145 [−0,021886, −0,021035] |

- **Le gain est-il important ?** +0,94 % est un gain relatif de classement. Les trois graines ont le même signe, avec des amplitudes différentes. Les retours au même thème en 60 s représentent 6,68 % des événements. Leur contribution au gain vaut +0,001605, contre −0,000560 ailleurs. Cette décomposition a été examinée après les résultats. Le coût cumulé d’entraînement d’E7 augmente d’environ 41 % face à E2.
- **Qu’apportent les composants ?** E3 atteint 14,97 % de répétition avec historique. Passer d’E3 à E8, qui utilise l’exposition dans Q, ajoute 19,279 points. Ajouter la pénalité avec E7 en retire 0,098. Le contraste E7 contre E6 inclut aussi la régularisation du partage. Ces résultats orientent vers la représentation d’exposition comme source du compromis.
- **Pourquoi ne pas déployer la correction ?** Sur [768 profils](tau_separation.md) issus de Big et distincts du premier pilote, réduire de moitié le terme direct d’E7 ramène la répétition de 33,82 % à 24,06 % contre 14,80 % pour E2. Le NDCG@10 baisse de 0,81 % en relatif face à E7. C’est une analyse à poids fixes effectuée après observation des résultats. Elle reste hors du replay.
- **V2 a-t-elle résolu la personnalisation ?** [V2](tau_v2_results.md) prédit un peu mieux, mais 96,63 % des couples état–catégorie actifs atteignent une borne. Après bornage, 99,9617 % de la variance de log(τ) correspond aux écarts entre catégories, 0,0204 % aux écarts entre profils dans une catégorie et 0,0179 % aux fluctuations au sein du même couple. Le [contrôle par moyenne de catégorie du train](tau_separation.md) laisse la MSE pratiquement inchangée. Un gain face à une tête entraînée séparément ne suffit pas à attribuer ce gain au profil.
- **Peut-on faire confiance au juge ?** Sur les vidéos connues du train, la MAE du juge vaut 0,19333 contre 0,20782 pour la moyenne par durée. Sur les vidéos nouvelles, elle monte à 0,46469 contre 0,22461. Globalement, elle est moins bonne, 0,22514 contre 0,20988. Le [simulateur](contextual_validation.md) utilise les vidéos connues et un même juge par graine pour les politiques. Les trajectoires dépendent de ses prédictions successives. La pénalité F commune provient d’E7 et n’est pas une validation indépendante de la fatigue.

Les intervalles ci-dessus proviennent de 1 000 rééchantillonnages appariés des profils, après moyenne des trois graines fixes. Ils ne couvrent ni la variabilité de futurs entraînements, ni les multiples choix effectués sur Big. Les comparaisons secondaires sont exploratoires. Éviter d’assimiler une différence statistiquement précise à une amélioration utile. Big a servi à la sélection des checkpoints.

## Ce qui doit être décidé avant le gel

1. **Choisir la portée du mémoire.** Recommandation à valider ensemble, conserver les quinze politiques comme références, faire d’E7 contre E2 la comparaison principale et présenter E3, E6 et E8 comme explications sur Big. Donner à V2 une section séparée sur la prédiction. Ne pas lancer d’autre entraînement. Si le jury exige une réponse directe à RQ3, la première piste serait de comparer les erreurs E6 et E7 à poids fixes sur les mêmes événements rares de Big. Cet examen complémentaire reste à décider.
2. **Confirmer le replay prévu.** Le [protocole existant](evaluation_protocol.md) et la [configuration](../configs/replay.yaml) prévoient les six checkpoints Colab E2/E7, les graines 42, 73 et 101, Popularity et Greedy dérivé de E2. Les métadonnées déjà documentées donnent 1 379 profils et 52 533 paires admissibles après la validation, avec 20 à 106 vidéos par profil. Historique initial vide, 20 choix sans remplacement, masque et départage communs. Les chiffres de support sont antérieurs à cet audit. Aucun retour réservé n’a été consulté.
3. **Écrire la règle d’interprétation avant toute lecture.** Les deux critères principaux prévus sont le ratio brut moyen et la diversité ILD des racines connues. Publier les valeurs, les différences appariées à E2, les effectifs évaluables, les intervalles et les trois graines, y compris en cas de désaccord entre critères. En l’absence d’une marge de non-infériorité fixée et justifiée à l’avance, une différence incertaine ne démontre pas la préservation du visionnage. Proposition pour la discussion, présenter séparément les deux effets et qualifier explicitement tout compromis. Aucune règle de succès ou de correction de multiplicité n’a été adoptée par cet audit.
4. **Expliquer les limites du replay.** Le retour d’une paire observée est statique et demeure le même quel que soit son nouvel ordre. Si un profil a exactement 20 candidats, les 20 choix épuisent le catalogue. Le ratio moyen et l’ILD, lorsqu’elle est définie, sont alors invariants à l’ordre. La répétition thématique consécutive peut varier. Conserver tous les profils admissibles et signaler cette limite. Le [test synthétique](../ai_engine/tests/test_replay_summary.py) vérifie ce cas sans données réelles. Le replay ne peut ni mesurer la récupération individuelle ni établir une causalité.
5. **Conserver la séparation des autorisations.** Après revue commune, consigner les décisions, les critères et les limites puis vérifier les empreintes, le protocole écrit et les six checkpoints avant un éventuel gel autorisé. L’ouverture de Small requiert ensuite un accord explicite distinct. Une fois les retours consultés, publier les résultats de toutes les comparaisons prévues et renoncer à toute nouvelle sélection sur ce test.

## Ordre de livraison

| Étape | Critère de sortie |
|---|---|
| Maintenant, revue du cadrage | Les cinq verdicts ci-dessus et les conclusions autorisées sont discutés avec l’équipe. Les expériences restent en pause. |
| Avant le test | Le périmètre, les hypothèses, la lecture conjointe des critères, les limites et le plan statistique sont écrits et approuvés. Le gel est vérifié séparément. |
| Après accord d’ouverture | Une évaluation traçable sur les trois graines produit les synthèses, les effectifs et les intervalles des comparaisons prévues. Les résultats défavorables figurent aussi dans le bilan. |
| Application et validation | Distinguer les résultats Big, les prédictions du simulateur, le replay observé et le fil Live. Vérifier API, migrations, exports, interface sur ordinateur et mobile et démonstration reproductible. Les contrôles Docker et l’installation propre restent à justifier sur un poste compatible. |
| Mémoire, article et soutenance | Le [brouillon](paper/draft.tex) et son [générateur de tableaux](../scripts/paper.py) portent encore sur le pilote CPU. Préparer les sections méthode et limites dès maintenant. Intégrer ensuite les résultats complets depuis les exports, valider auteurs et format, contrôler le PDF de **12 pages maximum pour l’article**, références comprises, et répéter la démonstration. |

Pour les travaux récents demandés, distinguer l’actualisation du retour futur chez [Yan](https://www.nature.com/articles/s41598-026-84740-4) de la décroissance de l’exposition par τ, le DQN de [Di](https://link.springer.com/article/10.1007/s44163-026-02098-y) du critique conservateur, et le cadre continu de [KuaiRecV2](https://arxiv.org/abs/2611.16795) du jeu KuaiRec 2.0 utilisé ici. Voir la [matrice bibliographique](literature_matrix.md).

## Contrôles effectués sur le poste d’origine

Les contrôles relisent les sorties existantes et vérifient les agrégats. Ils ne relancent aucun apprentissage. Les scripts suivants s’exécutent à la racine avec l’environnement Python du projet et les artefacts privés en place.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B scripts/review_big.py
& $py -B scripts/review_ablations.py
& $py -B scripts/review_tau_v2.py --verify
& $py -B scripts/review_tau_separation.py --verify
& $py -B scripts/review_half_replication.py
& $py -B -m pytest -q -p no:cacheprovider ai_engine/tests/test_replay_summary.py backend/tests/test_replay_gate.py backend/tests/test_contextual_report.py
```

- Big a passé le contrôle des empreintes et du décompte de 13 872 732 traces, des statistiques par profil et des 78 agrégats. Le contrôle des ablations a vérifié 84 intervalles globaux, 40 par groupe, 90 en simulation et un échantillon de 144 sessions, soit 2 880 décisions. Les synthèses V2, séparation et exposition réduite sont reproductibles. Les 30 tests ciblés ont réussi.
- Une [précision sur la fenêtre de délai](big_validation.md) corrige la lecture du tableau des erreurs. Les trois graines de `artifacts/exports/full-main/validation.json` donnent 611 017 retours après 60 s avec l’historique de 100 positions. Le [calcul V2](../scripts/receive_tau_v2.py) en compte 546 827 avec les 20 dernières positions. Les 64 190 événements d’écart se retrouvent dans le groupe sans racine commune de la fenêtre courte. Les résultats n’ont pas été recalculés avec une nouvelle définition.
- La revue s’appuie sur les audits de données déjà consignés dans le [protocole de travail](protocol.md). Elle ne renouvelle ni l’acquisition de KuaiRec ni la préparation des partitions. Le [suivi du projet](progress.md) sépare les preuves disponibles des étapes encore ouvertes.
