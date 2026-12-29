# Pourquoi AHSA-CQL répète les thèmes sur Big

**Mise à jour après le diagnostic.** Le [pilote contrôlé](tau_pilot.md) a été exécuté séparément. Il ne reproduit pas le blocage du témoin à ce budget. La proposition d’essai de ce document est conservée pour retracer la démarche.

**Diagnostic exploratoire du 29 décembre 2026 · P7.** Le signal d’exposition aide E7 à reproduire les choix du journal. Dans le simulateur, il peut aussi faire passer une vidéo du même thème devant une alternative mieux classée par le reste du modèle. La pénalité de saturation apprise ne compense que faiblement cette tendance. Les [ablations entraînées](ablations_big.md) et les diagnostics ci-dessous répondent à des questions différentes.

**Recommandation à discuter.** Conserver les quinze checkpoints. Une amélioration ciblée est justifiée si l’objectif reste de réduire les répétitions sans perdre en pertinence. Éviter de masquer simplement la dernière vidéo. Avant toute nouvelle campagne, vérifier la stabilité des temps de récupération et le compromis sur plusieurs délais. Aucun gel, changement du modèle servi ou accès au test Small.

## Pourquoi le critique peut favoriser l’exposition

Dans [la fonction de score](../ai_engine/rec_lab/models/cql.py), le critique additionne une compatibilité état–vidéo et une somme pondérée des trois expositions. Les coefficients du premier et du deuxième niveau sont positifs pour E7 aux trois graines. Par exemple, si le reste du score est identique, la vidéo avec davantage d’exposition à ces deux niveaux est favorisée lorsque le troisième niveau ne change pas.

La [récompense de E7](../ai_engine/rec_lab/reward.py) inclut un bonus de diversité et soustrait 0,1 × F pendant l’entraînement. À l’inférence, la sélection maximise Q. Cette pénalité ne fixe pas le signe des trois coefficients. Les quantités F, récompense instantanée et valeur Q ont des rôles différents. Il serait trompeur de soustraire à nouveau 0,1 × F pour expliquer les scores déjà appris.

### Signal dans les données d’entraînement

Un tirage reproductible à 1 % sur les 32 partitions du train Big donne 92 788 événements. Pour chaque état, l’action journalisée et 31 autres vidéos suivent le [plan d’échantillonnage du moteur](../ai_engine/rec_lab/data/batches.py). Le taux de répétition est mesuré par paire de vidéos ayant des catégories connues. Il n’y a pas de pondération par profil dans ce diagnostic de l’objectif d’apprentissage.

| Comparaison avec la vidéo précédente | Thème commun | Paires exploitables | Fréquence |
|---|---:|---:|---:|
| Vidéo journalisée | 12 853 | 86 385 | 14,88 % |
| Autres candidates tirées | 206 221 | 2 672 403 | 7,72 % |

Ces autres vidéos ne sont pas des rejets observés. La différence peut aussi refléter la politique de collecte et la distribution du catalogue.

Le terme conservateur de CQL vaut ici 0,5 × (logsumexp des scores − score de l’action journalisée). Sur les mêmes panneaux, on multiplie uniquement la contribution directe d’exposition par un coefficient c. À paramètres constants, sa dérivée par rapport à c vaut la moitié de la différence entre la contribution moyenne sous la distribution softmax de Q et celle de l’action journalisée.

| Graine | Contribution Q moyenne sur la vidéo journalisée | Sur les autres candidates | Variation du coût conservateur de c = 0 à c = 1 | Dérivée à c = 1 |
|---|---:|---:|---:|---:|
| 42 | 0,008720 | 0,002627 | −0,002049 | −0,001901 |
| 73 | 0,048478 | 0,030854 | −0,004054 | −0,003636 |
| 101 | 0,008133 | 0,002303 | −0,001989 | −0,001856 |

La contribution directe diminue ce coût moyen pour chaque graine. Localement, cette partie de la perte encourage encore son augmentation. Ce calcul utilise les poids finaux sur de nouveaux tirages. Il ne reconstitue ni les lots Colab ni le gradient de la perte totale, qui comprend aussi la cible de Bellman. Il ne permet pas d’attribuer à lui seul la formation des coefficients.

## Quels niveaux changent la décision ?

Sur les 413 040 décisions avec historique, les choix E7 d’origine sont tous reproduits. Neutraliser le terme direct change 146 268 décisions, comme dans le [premier diagnostic](contextual_validation.md). Pour mesurer la répétition entre deux choix générés, on retire le premier choix de chaque session. Les 392 388 transitions restantes utilisent toutes l’historique de E7, y compris lorsque l’autre score proposerait une vidéo différente.

Sur les 390 162 transitions interprétables pour E7 et sa version sans terme direct, activer ce terme crée **90 761 répétitions** et en évite **924**. Dans les 90 761 cas ajoutés, la vidéo qui répète le thème part avec un déficit moyen de 0,14350 sur la composante état–vidéo. Les trois contributions d’exposition ajoutent en moyenne 0,15096, 0,10999 et −0,00515 au différentiel de score. Au total, cette vidéo gagne avec une avance moyenne de 0,11230.

Pour attribuer le changement en points de répétition, on réévalue les huit combinaisons possibles des niveaux et on fait la moyenne des contributions marginales dans les six ordres d’ajout (valeurs de Shapley). Le support commun aux huit scores et aux deux contrôles supplémentaires compte 390 155 transitions pour 6 884 profils. Les taux sont calculés par profil puis moyennés sur les graines fixes. Les intervalles à 95 % utilisent 1 000 tirages appariés de profils.

| Composante directe | Graine 42 | Graine 73 | Graine 101 | Moyenne en points | IC à 95 % |
|---|---:|---:|---:|---:|---|
| Thème racine | +21,30 | +7,42 | +14,40 | +14,37 | [+14,28 à +14,48] |
| Niveau 2 | +6,92 | +6,54 | +13,63 | +9,03 | [+8,95 à +9,12] |
| Niveau 3 | +0,05 | −0,36 | −0,85 | −0,38 | [−0,40 à −0,37] |
| Total | +28,27 | +13,61 | +27,19 | +23,02 | [+22,87 à +23,17] |

À historique fixé sur ce support commun, le taux moyen passe de 11,08 % sans terme direct à 34,10 % avec ce terme. Changer seulement le critique E7 pour celui de E8 donne 34,21 %. L’écart entre E7 et E8 est de −0,106 point. Le calcul attribue les décisions aux entrées du score à poids fixés. Il n’isole pas le partage parent–enfant lors de l’apprentissage. La comparaison E7 face à E6 reste le contrôle de cette question.

## Si on ignore seulement la dernière exposition

Pour isoler la récence, on écarte la dernière vidéo uniquement du calcul des expositions utilisées dans Q. L’encodeur et le calcul de τ utilisent toujours tout l’historique disponible. Le masque exclut toujours le préfixe initial et les vidéos déjà recommandées. F est mesuré sur l’historique complet. Au même état de E7, cette modification donne 18,31 % de répétition immédiate.

On laisse ensuite les choix modifiés produire leurs propres historiques dans le simulateur avec le même juge E2 et les mêmes panneaux. Ces 20 652 sessions avec historique totalisent 413 040 nouvelles décisions. Le tableau compare les trajectoires complètes. Une distance de deux signifie que deux vidéos partagent un thème avec une seule vidéo entre elles. Ce taux inclut aussi les séries de trois vidéos de même thème.

| Indicateur | E2 | E7 | E7 sans la dernière exposition dans Q | Écart à E7 et IC à 95 % |
|---|---:|---:|---:|---|
| Même thème à la suite | 15,19 % | 34,15 % | 17,92 % | −16,23 pts [−16,37 à −16,09] |
| Même thème à distance 2 | 13,43 % | 21,43 % | 27,87 % | +6,44 pts [+6,31 à +6,56] |
| Même thème à distance 3 | 12,43 % | 15,85 % | 15,52 % | −0,34 pt [−0,45 à −0,22] |
| Thème revu en 60 secondes | 48,42 % | 53,99 % | 52,55 % | −1,44 pt [−1,51 à −1,37] |
| Diversité ILD | 0,91322 | 0,89177 | 0,89690 | +0,00513 [+0,00483 à +0,00545] |
| Ratio de visionnage prédit | 0,35411 | 0,35562 | 0,35527 | −0,000355 [−0,000472 à −0,000235] |

**Une partie des répétitions se décale.** Le progrès immédiat s’accompagne d’une hausse à distance deux. Le retour à 60 secondes et la diversité restent moins bons que pour E2. Les 14,22 % précédemment publiés concernent un [autre diagnostic](contextual_validation.md#trajectoires-sans-terme-direct-dexposition) qui neutralise les trois niveaux pour tout l’historique. Aucun classement NDCG n’a été calculé pour cette nouvelle intervention limitée à la dernière vidéo. Elle n’est pas retenue comme nouvelle politique.

Les résultats de simulation sont exploratoires. Ils portent sur un départ avec historique et les vidéos connues du train. Le juge prédit la réponse, sans mesurer une fatigue ou une rétention réelle. Les intervalles sont conditionnels aux graines, sans ajustement pour comparaisons multiples.

## Le temps de récupération est-il réellement personnalisé ?

**Sur deux graines, la valeur effective reste à 15 secondes pour toutes les catégories actives de la validation.** La mesure porte sur les 1 156 061 événements des 32 partitions de Big validation. Parmi eux, 1 051 538 ont au moins un nœud connu dans les vingt expositions précédentes. Chaque nœud, parent compris, compte une fois par état où il apparaît. Cela donne 22 626 807 couples état–catégorie par modèle et par graine. Les autres catégories ont une exposition nulle dans cet état. Les bornes sont contrôlées avec une tolérance relative de 10⁻⁶ en float32.

| Modèle | Graine | Au minimum de 15 s | Entre les bornes | Au maximum de 3 600 s |
|---|---:|---:|---:|---:|
| E6 | 42 | 100 % | 0 % | 0 % |
| E7 | 42 | 100 % | 0 % | 0 % |
| E6 | 73 | 42,24 % | 15,63 % | 42,13 % |
| E7 | 73 | 42,11 % | 7,94 % | 49,95 % |
| E6 | 101 | 100 % | 0 % | 0 % |
| E7 | 101 | 100 % | 0 % | 0 % |

Aux graines 42 et 101, les temps de E6 et E7 sont strictement identiques sur tous les nœuds actifs de chaque état exploitable. Le partage parent–enfant ne peut donc pas différencier leurs expositions par ce canal sur ces états. Leurs critiques et sensibilités apprises peuvent encore différer. À la graine 73, seules 74 927 situations sur 1 051 538 donnent des temps identiques sur tous les nœuds actifs. L’estimation varie, avec 92,06 % des couples état–catégorie sur une borne pour E7. Ce constat limite fortement ce qu’on peut affirmer sur la personnalisation. Il ne prouve pas que tout écart de répétition provient de τ.

### Une explication technique à tester

Dans [le module AHSA](../ai_engine/rec_lab/models/saturation.py), la base est un paramètre **logarithmique** initialisé à log(180). Les effets du profil et des catégories s’y ajoutent avant bornage et passage à l’exponentielle. Un bornage dur donne un gradient nul pour les valeurs strictement à l’extérieur de l’intervalle. Le [moteur](../ai_engine/rec_lab/training/engine.py) crée un groupe AdamW pour tous les paramètres du module, sans exception pour cette base. La décroissance de poids rapproche le logarithme de zéro, ce qui correspond à une base de **1 seconde**.

Les sources CUDA vérifiées utilisent le même appel AdamW. Les trois derniers checkpoints E7 confirment un coefficient de décroissance de 0,01 pour l’optimiseur sauvegardé en phase CQL. Le code AHSA utilise le même défaut, avec un taux d’apprentissage différent. Les états intermédiaires de son optimiseur ne sont pas conservés dans ces derniers checkpoints.

Avec les 48 186 lots par époque, on peut isoler mathématiquement l’effet du seul facteur multiplicatif de décroissance. À chaque étape, multiplier le paramètre logarithmique par (1 − taux × 0,01), avec un taux de 0,001 puis de 0,00095. Sans contribution du gradient des données, la base passerait de 180 à 24,71 puis 7,61 secondes. Les bases de E7 réellement sauvegardées valent 6,69, 9,24 et 6,64 secondes avant les effets du profil, des catégories et le bornage. La proximité des ordres de grandeur justifie un essai contrôlé. **Cette illustration ne démontre pas que la décroissance explique à elle seule les valeurs observées.**

Pour isoler ce mécanisme lors d’un futur pilote autorisé, comparer à réglages égaux la configuration actuelle et une version qui exempte uniquement la base logarithmique de cette décroissance. Suivre les quantiles de τ, la part aux bornes et la MAE de validation à chaque époque. Ne modifier ni la pénalité ni le reste de l’architecture dans cette première comparaison.

## Suite proposée avant le test

1. **Préserver E7, E2 et les ablations comme références.** Écarter la correction qui ne tient compte que de la dernière vidéo. Aucun changement des coefficients, des hyperparamètres ou du protocole de test.
2. **Vérifier sur Big le compromis de la politique sur toute la fenêtre.** Si une nouvelle variante est décidée, annoncer avant son évaluation la comparaison à E2 et E7 sur les mêmes candidats, graines et profils. Suivre simultanément NDCG@10, répétition à une et deux positions, retours à 60 secondes et ILD. Ne pas retenir une règle sur la seule baisse de répétition immédiate.
3. **Avant une nouvelle campagne, contrôler l’apprentissage de τ.** Examiner ses bornes, la variation par profil et catégorie, la calibration et le comportement sur les catégories rares. Si une nouvelle paramétrisation est retenue, comparer d’abord à τ fixe sur un petit essai autorisé. Un changement des temps appris nécessite de réévaluer le critique correspondant. Les quinze modèles d’origine restent utilisables pour les comparaisons.

## Vérifications et reproduction

Les quatre diagnostics sont locaux et séparés des exports de référence. Leurs fichiers se trouvent dans `artifacts/exposure_probes/`, sous les identifiants indiqués ci-dessous. Chaque répertoire contient `protocol.json`, `aggregate.json` et `manifest.json`. Les deux analyses de décisions conservent les traces compactes privées au format NPZ. Aucune trace individuelle n’entre dans le ZIP de documentation.

Sur le PC d’origine avec l’environnement activé, utiliser `python -B scripts/review_exposure.py` pour les contrôles sans réexécuter les expériences. Le vérificateur reproduit les recouvrements de thèmes à état fixé sur toutes les transitions, les contributions par permutation, 51 intervalles et 960 décisions sur 48 sessions simulées du nouvel essai. Il contrôle les empreintes, la cohérence des effectifs de τ et les différences de coûts. Il ne refait pas la totalité des calculs sur le train et la validation.

Sur une copie préparée avec les quinze poids et les sorties d’origine disponibles, les commandes suivantes produisent les quatre diagnostics. Les scripts refusent un dossier de sortie existant.

```powershell
python -B scripts/exposure_train.py training-signal-v1
python -B scripts/exposure_levels.py fixed-warm-v1
python -B scripts/exposure_lags.py lag-warm-v1
python -B scripts/exposure_tau.py tau-val-v1
python -B scripts/review_exposure.py
```

Les [tests synthétiques autonomes](../ai_engine/tests/test_exposure_probes.py) couvrent les six ordres d’ajout, la dérivée du coût conservateur par différences finies, les catégories inconnues, les délais, les bornes de τ, l’intervention ciblée et la protection des sorties existantes.
