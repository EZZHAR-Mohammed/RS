# Protocole de validation v0.4 · projet de test final

**Version du 29 décembre 2026 à relire ensemble.** [Plan du test final](#plan-du-test-final-proposé-le-29-décembre-2026) · [Lecture des résultats](#analyse-appariée-et-règle-de-lecture-à-valider) · [Audit des cinq questions du mémoire](audit_scientifique.md). Le propriétaire a demandé la préparation du protocole. Le gel et l’ouverture de Small restent en attente.

Ce document décrit le pilote et la campagne complète sur Big. Aucun `frozen.json` réel n’a été créé. Les hypothèses RQ1–RQ5 restent celles de PROJECT_SPEC v1.0. Les résultats de validation servent au développement. Ils ont aussi déterminé les checkpoints retenus. Le 28 décembre 2026, le propriétaire a demandé une revue commune de ces résultats avant toute décision d’ouverture du test.

## Campagne complète

**Pilote local après les diagnostics.** Le [plan et les résultats](tau_pilot.md) distinguent l’exemption de décroissance sur la base de τ, le coefficient 0,5 à l’inférence et la restauration de la seule base après entraînement. Le pilote reste exploratoire sur Big. Aucun de ces réglages ne remplace les références du protocole final.

**Diagnostic exploratoire du 29 décembre.** Le [contrôle de l’exposition](exposure_diagnostic.md) distingue les états E7 fixés, les trajectoires modifiées avec historique, la distribution des temps de récupération sur Big validation et le signal du terme conservateur sur un échantillon du train. Les retours à deux et trois positions sont complémentaires. Aucun critère du test final ne change.

**Extension du 29 décembre 2026.** Le [rapport des ablations](ablations_big.md) porte sur les cinq politiques E2, E3, E6, E7 et E8 avec les mêmes trois graines. Le contrôle principal sur Big utilise NDCG@10. Les analyses complémentaires couvrent HR et NDCG aux seuils 5, 10 et 20, la présence au train et les thèmes revus en 60 secondes. Les comparaisons E3 − E2, E8 − E3, E7 − E8 et E7 − E6 isolent respectivement le bonus, la représentation d’exposition, la pénalité et le partage hiérarchique avec sa régularisation. E7 − E2 mesure l’écart global. Ces résultats ont été produits après examen de la comparaison initiale. Ils sont exploratoires et aucun seuil de décision sur Small n’en est déduit.

En simulation, les trajectoires de E2 et E7 ont été reprises depuis `colab-v1` avec contrôle des empreintes. Les neuf nouveaux modèles repartent des mêmes états et candidats. Le juge et la mesure de F restent ceux de E2 et E7 de la même graine. E6 sélectionne avec sa propre exposition. E8 utilise les mêmes paramètres AHSA que E7 et son propre critique Q. E3 n’utilise pas d’exposition dans Q. Les différences sont calculées par profil avant moyenne et bootstrap sur 1 000 tirages à graines fixes. Les intervalles sont descriptifs, sans correction pour comparaisons multiples.

Les six entraînements Colab E2 et E7 couvrent chacun 9 248 492 lignes train (7 176 profils) et 1 156 061 lignes de validation (6 884 profils). Les graines sont 42, 73 et 101. Lots de 192, deux époques par phase. Chaque fichier contient des profils entiers. En validation, les générateurs de candidats et de départage passent d’un fichier au suivant sans réinitialisation. Un partage du calcul est autorisé lorsque l’encodeur et le juge des deux modèles ont exactement les mêmes tenseurs. E2 utilise son propre critique sans exposition, E7 utilise le sien avec exposition. Voir la [revue Big](big_validation.md).

Le contrôle du juge utilise les trois juges E2 et une référence moyenne par tranche de durée ajustée sur le train complet. Le diagnostic complémentaire par présence de la vidéo au train est post hoc. Rapporter l’analyse globale et les deux strates, y compris les vidéos inconnues. La simulation contextuelle utilise le catalogue de vidéos déjà observées en entraînement et un juge commun par graine. Ses prédictions restent exploratoires.

Deux [diagnostics complémentaires sur Big](contextual_validation.md) examinent le terme direct d’exposition de E7 après lecture des simulations. Le premier change un choix à historique fixé. Le second alimente l’historique avec chaque nouveau choix et le retour prédit. Les deux conservent les poids et la référence E2. Ces essais restent hors de la comparaison principale et du futur replay. Les écarts sur les nouvelles trajectoires utilisent 1 000 rééchantillonnages de profils communs après moyenne sur les trois graines fixes.

Le [contrôle de classement](big_validation.md#classement-sans-terme-direct-dexposition) applique la même neutralisation à la sélection de la prochaine vidéo observée sur Big. Les historiques restent ceux du journal de validation. La prédiction du juge et les retours simulés n’interviennent pas. Pour chaque événement, réutiliser le tirage de 128 candidats et le départage de `full-main` en vérifiant les deux empreintes des événements et des candidats ainsi que les rangs de E2. Comparer le NDCG et le HR aux seuils 5, 10 et 20, avec priorité au NDCG@10. Rapporter les écarts appariés face à E2 et à E7. Les ventilations par nouveauté de la cible et par partage d’une racine dans les 20 dernières actions et 60 secondes sont descriptives. Ne pas sélectionner une politique sur une seule strate.

## Échantillon et apprentissage du pilote

Sur chaque partition Big, prendre les premières interactions par utilisateur, au plus 100 dans le train et 20 en validation. Trier par `hash(user_id,2026)` de DuckDB 1.5.6, puis par identifiant et index chronologique. Garder respectivement 10 000 et 1 024 lignes, soit 100 et 53 utilisateurs. Le dernier profil peut être incomplet. Le découpage écrête les sessions longues et privilégie les débuts de partition. Aucune prétention de représentativité. Les utilisateurs peuvent apparaître dans les deux partitions chronologiques. Les scalers, popularités, durées et supports de catégories proviennent du train Big entier. Seule l’optimisation des poids est limitée au sous-ensemble.

Pour E2 et E7, exécuter les graines 42, 73 et 101. Pour les contrôles E1–E8, graine 42 commune. Même configuration de base dans `configs/ahsa_cql.yaml`, `baseline.yaml` et `data.yaml`. Deux époques par phase, lots de 64, représentation 32, GRU à deux couches sur les 20 dernières interactions, pooling temporel sur 100. La projection utilise les textes MiniLM multilingues gelés et les catégories. Les rangs supervisés utilisent l’action observée et 31 autres candidats. Sélection du minimum de perte de validation par phase.

Les expositions sont recalculées à chaque décision sur 20 événements passés selon le profil causal courant. Les temps sont en secondes. τ fixe vaut 180 s pour E4 et E5. Les autres τ appris sont bornés entre 15 et 3 600 s. E6 utilise des incréments indépendants, E7 et E8 les cumulent sur les préfixes et les régularisent selon le support. La différence de prédiction de visionnage avec et sans exposition n’identifie aucun effet causal.

La récompense de E2 est le ratio normalisé observé. E3–E8 ajoutent 0,1 fois le bonus de diversité, E4–E7 retranchent 0,1 fois la pénalité AHSA. La projection et les têtes de feedback sont gelées pendant l’apprentissage de Q. CQL discret emploie un logsumexp approximé sur 32 actions incluant l’action observée. La cible Double DQN utilise un autre échantillon indépendant. γ vaut 0,95, Polyak 0,005 et α 0,5 sauf E1 où α est nul. L’échantillonnage est sans répétition au sein de chaque panneau. Le catalogue admissible est celui du train complet, sans filtre de date de sortie fiable.

## Validation hors replay

Pour chaque événement, classer l’action observée et 127 autres vidéos du catalogue train. Inclure la cible même pour un nouvel item. Les candidats sont identiques pour les politiques et les graines, avec générateur 2026 et départage aléatoire indépendant 2027. Une empreinte de toute la séquence de candidats contrôle cette égalité. Les observations antérieures de validation peuvent alimenter l’état. La cible courante ne participe pas au calcul de l’état. Popularity classe par nombre d’interactions train et Greedy par la tête supervisée de E2 de même graine.

Calculer HR, Recall et NDCG aux rangs 5, 10, 20. Une seule cible rend HR et Recall identiques. Calculer MAE, RMSE et biais sur le ratio normalisé. Mesurer chaque indicateur par utilisateur, puis moyenner les utilisateurs. Calculer les écarts signés relativement à E2 pour les mêmes profils et graines. Les IC descriptifs à 95 % utilisent 1 000 rééchantillonnages de profils avec remise, graine 2026. Pour la synthèse, moyenner les graines par utilisateur avant bootstrap. Rapporter séparément l’écart-type entre moyennes des graines avec correction de Bessel. Une seule graine donne une dispersion indisponible.

Les diagnostics par événement incluent le biais par décile fixe de prédiction, les profondeurs connues, le support minimal des nœuds connus, les items nouveaux et le délai depuis la dernière racine partagée dans l’historique disponible (jusqu’à 60 s, au-delà, aucune). Distinguer ces diagnostics sans IC des résultats par profil.

## Contrôles effectués sur le pilote

Commande `python -m ai_engine.rec_lab.cli readiness --real --runs pilot-E2-42 pilot-E2-73 pilot-E2-101 --output pilot-v1`. Le fichier `artifacts/diagnostics/pilot-v1/readiness.json` donne les erreurs, biais et courbes de calibration. Le juge MLP indépendant de la tête AHSA et de Q est comparé à une moyenne statique des ratios normalisés par tranche de durée nominale (médiane des durées de l’article sur le train). Ajustement sur les mêmes 10 000 lignes train du pilote. Les tranches de moins de 100 exemples et les items de durée inconnue utilisent la moyenne globale.

|Graine|MAE du juge|MAE statique|IC apparié à 95 % de la différence juge moins statique|
|---|---:|---:|---|
|42|0,23023|0,23010|[−0,00527, 0,00531]|
|73|0,22814|0,23010|[−0,00774, 0,00333]|
|101|0,22934|0,23010|[−0,00642, 0,00454]|

Les 53 profils, chacun de même poids, ne permettent pas de conclure à la supériorité du juge. Les sorties contextuelles sont des prédictions exploratoires. Les erreurs sont aussi ventilées par délai et par nouveauté. Le contrôle complet figure dans la revue Big.

## Replay Small retenu le 22 décembre 2026

Le décompte de support n’utilise que les identifiants, les horodatages et la popularité train. Parmi 4 676 570 lignes, 181 992 n’ont pas d’horodatage et 4 668 108 concernent un item du train. Cette dernière catégorie inclut encore les temps manquants. Le filtre strict après le train donne 144 832 paires, dont 153 profils avec au moins 128 items. Après la validation, il reste 53 042 paires et aucun profil de cette taille. Aucun label réservé n’a servi au choix.

Le propriétaire a retenu le second seuil, `ts > 1598881819.866`. Exclure les profils avec moins de 20 vidéos admissibles. **1 379 profils et 52 533 paires**, de 20 à 106 actions par profil. Toutes sont conservées sous le plafond de 128. SHA-256 de la représentation JSON triée du masque, `7ca5bfa807d1e6237bbcdf77efa060921c7e6f054975901e9cd55635d6c84bf8`. Départage par permutation déterministe (graine, profil). Chaque politique repart d’un historique vide, avance 20 fois sans remplacement et reçoit uniquement le retour de son choix. Les profils exclus n’ont aucune récompense imputée. La sélection de paires observables reste un biais. L’ordre simulé ne rend pas les retours statiques causaux.

## Plan du test final proposé le 29 décembre 2026

**Question principale.** Sur le support observable de KuaiRec 2.0, AHSA-CQL E7 sélectionne-t-il en 20 décisions des vidéos dont le ratio de visionnage brut moyen et la diversité thématique sont tous deux plus élevés que ceux de CQL E2 ? Cette question porte sur la sélection parmi des retours historiques. L’effet de l’ordre sur un spectateur et le bénéfice propre de la personnalisation de τ ne sont pas identifiables ici.

### Population et politiques

- Le masque ci-dessus donne le même catalogue à chaque politique pour un profil. Les 1 379 profils, 52 533 paires et bornes 20 à 106 proviennent du décompte antérieur sur métadonnées. Ils n’ont pas été recalculés lors de la préparation de cette version. Au gel autorisé, [le contrôle du support](../ai_engine/rec_lab/evaluation/protocol.py) doit retrouver le seuil temporel, les quatre effectifs et l’empreinte du masque inscrits dans [replay.yaml](../configs/replay.yaml). Tout écart demande une investigation avant le test. Ne pas adapter le masque aux résultats.
- Les variantes principales sont les **E2 et E7 historiques** de l’export Big `full-main`, graines 42, 73 et 101. Utiliser `checkpoint_best.pt`, minimum de perte de validation par phase sur Big, deux époques par phase, lots de 192. Conserver les poids et le prétraitement du train. Chaque paire partage la graine de départage. Le suivi des empreintes s’appuie sur le SHA-256 du manifeste de validation `e3044bce18c5b1bdf69aa5507f0141bd1df2fbaffb2906db504b381df73f1c0f`.
- **Popularity** classe les vidéos admissibles par fréquence dans le train. **Greedy** maximise la prédiction de visionnage de l’encodeur E2 de la même graine. Les deux références sont secondaires. E3, E6, E8, les variantes pilotes, les trois têtes τ V2 et l’exposition multipliée par 0,5 restent dans l’analyse exploratoire de Big. Aucun modèle Live, juge contextuel ou résultat de Small n’intervient dans la sélection des checkpoints.

| Graine | CQL | AHSA-CQL | Greedy |
|---|---|---|---|
| 42 | `colab-full-E2-42` | `colab-full-E7-42` | `greedy:colab-full-E2-42` |
| 73 | `colab-full-E2-73` | `colab-full-E7-73` | `greedy:colab-full-E2-73` |
| 101 | `colab-full-E2-101` | `colab-full-E7-101` | `greedy:colab-full-E2-101` |

### Une session par profil, politique et graine

1. Réinitialiser l’historique à vide. Permuter les identifiants admissibles triés avec le générateur NumPy initialisé par la graine et le profil. Garder cet ordre pour départager les ex æquo de façon stable. Le replay réel couvre tous les profils du masque. La limite de 32 profils de la configuration concerne la fixture.
2. À chaque décision, retirer les vidéos déjà choisies et classer les restantes sur l’historique antérieur. E2 et E7 maximisent leur propre Q. L’évaluateur ne communique à la politique que le retour de l’action retenue, après le choix. Utiliser le ratio brut publié, qui peut dépasser 1. Pour l’état suivant, utiliser le ratio normalisé préparé avec le 95ᵉ centile du train par tranche de durée, plafonné à 1. Les tranches de moins de 100 exemples emploient le centile global du train.
3. Le temps simulé avance de la durée nominale en secondes multipliée par le ratio **brut** observé, plus 2 s. Le simulateur contextuel de Big utilise quant à lui une prédiction **normalisée**. Aucune date future du journal ne pilote l’état.
4. Terminer après 20 choix distincts. Un retour obligatoire manquant, une paire absente, une session tronquée ou un item répété invalident l’export. Aucune imputation. Conserver l’échec et ses traces. La cible de couverture est de 16 548 sessions et 330 960 décisions, calculées pour 1 379 profils × 4 politiques × 3 graines × 20 étapes. Ces effectifs sont prévus et ne constituent pas des résultats.

### Critères et dénominateurs

| Critère | Définition par profil et graine | Sens |
|---|---|---|
| Visionnage `watch_raw` | Somme des 20 ratios bruts divisée par 20, sans pondération par durée ni écrêtage | Plus élevé |
| Diversité `ILD` | Moyenne des distances de Jaccard entre les ensembles de racines des vidéos pour toutes les paires non ordonnées ayant chacune au moins une racine connue. Distance égale à 1 moins la taille de l’intersection divisée par la taille de l’union. Au plus 190 paires par session. Sans paire évaluable, mesure absente. | Plus élevée |

**Limite structurelle.** Pour un catalogue de 20 vidéos, toutes les politiques utilisent exactement le même ensemble. Les deux critères principaux sont alors invariants à l’ordre lorsqu’ils sont définis. Garder ces profils et publier leur nombre dans `profiles_exhausting_catalogue`. La répétition consécutive peut varier pour un même ensemble. La sélection des seules paires observables restreint aussi la généralisation à d’autres catalogues.

**Mesures secondaires descriptives.** Ratio normalisé moyen, somme brute, somme actualisée avec γ = 0,95 à partir de l’exposant 0, répétition d’item, répétitions thématiques consécutives aux niveaux 1 à 3, entropie des racines en bits et latences médiane et p95 des décisions par session. La répétition à un niveau est la part des transitions entre deux vidéos renseignées à ce niveau partageant au moins un préfixe de catégorie, parmi les transitions consécutives renseignées. Une transition incomplète est exclue sans rapprocher les vidéos distantes. La couverture par politique et graine divise le nombre de vidéos distinctes choisies par la taille de l’union des catalogues admissibles. Rapporter les trois fractions et leur moyenne. NDCG@10 reste une mesure de classement sur Big.

### Analyse appariée et règle de lecture à valider

Le seul contraste principal est **E7 moins E2**. Pour chaque critère, retenir les profils avec une valeur pour les deux politiques aux trois graines. Calculer pour chaque profil la moyenne des trois différences, puis la moyenne des profils à poids égal. Publier l’effectif apparié de chaque critère, les deux moyennes sur cet ensemble, l’écart absolu et l’écart relatif en pourcentage de la moyenne E2 appariée. Si cette moyenne vaut zéro, l’écart relatif est indisponible. Les ensembles évaluables peuvent différer entre critères. Une mesure absente ne vaut jamais zéro.

Les exports de chaque graine indiquent les effectifs disponibles. Dans la synthèse sur trois graines, chaque moyenne de politique utilise ses profils renseignés aux trois graines et chaque contraste utilise l’intersection avec E2. Les différences doivent être lues directement dans les lignes appariées. Publier les moyennes des graines dans l’ordre 42, 73, 101 et leur écart-type avec correction de Bessel. La variabilité sur de nouveaux entraînements n’est pas couverte par les intervalles.

- Conserver les intervalles descriptifs à 95 % de la synthèse habituelle. Rééchantillonner les profils avec remise 1 000 fois, graine 2026, après avoir moyenné les graines par profil. Les décisions d’un même profil restent liées.
- **Proposition pour les deux critères principaux.** Utiliser deux intervalles bilatéraux par bootstrap percentile à 97,5 % chacun, correction de Bonferroni pour un risque familial nominal de 5 %. Calculer les quantiles 1,25 % et 98,75 % des différences moyennes rééchantillonnées. La couverture est approximative. N’utiliser pour la lecture commune que ces intervalles ajustés de la section `primary` de la [synthèse](../ai_engine/rec_lab/evaluation/replay_summary.py).
- Comparer les bornes non arrondies à zéro. Une borne inférieure strictement positive indique une hausse, une borne supérieure strictement négative une baisse. Tout intervalle touchant ou contenant zéro laisse le sens incertain. Si moins de deux profils sont appariés, conserver les données disponibles et omettre l’intervalle décisionnel.

| Résultat pour E7 face à E2 | Code de la synthèse | Conclusion autorisée |
|---|---|---|
| Hausse des deux critères | `both_higher` | Amélioration conjointe sur ce support de replay |
| Baisse des deux critères | `both_lower` | Les deux critères favorisent E2 |
| Hausse de l’un et baisse de l’autre | `trade_off` | Compromis, préciser le sens et l’amplitude de chaque effet |
| Au moins un sens incertain, effectifs suffisants | `inconclusive` | Présenter chaque effet séparément, sans conclusion conjointe |
| Effectif insuffisant sur au moins un critère | `insufficient` | Documenter les effectifs et la raison de l’indisponibilité |

Aucune marge de non-infériorité n’est justifiée à ce stade. Une absence de différence claire ne démontre ni équivalence ni maintien du visionnage. Aucun score composite, sous-groupe, indicateur secondaire ou meilleur résultat isolé ne peut remplacer ces deux critères. Même une progression conjointe ne démontre ni baisse de fatigue ressentie, ni satisfaction, ni rétention à long terme.

### Vérification et autorisations

La commande `python -B -m ai_engine.rec_lab.cli review-replay --real` contrôle la configuration, le manifeste Big, les six manifestes de modèles et les empreintes des meilleurs poids. Elle lit les manifestes des partitions et caractéristiques locales, sans interroger la matrice Small, préparer le masque ou écrire un gel. Le champ `small_checked` reste faux. Les tests synthétiques du [plan](../ai_engine/tests/test_replay_plan.py) et de la [synthèse](../ai_engine/tests/test_replay_summary.py) restent exécutables sans poids privés.

1. **Avant le gel.** Revoir ce texte et la règle statistique avec le propriétaire. Consigner sa décision. Après accord explicite pour le gel, vérifier le masque sur les seules métadonnées et les empreintes des fichiers de validation, configurations, sources et six checkpoints. Conserver le fichier de gel et son empreinte. Un écart bloque le passage au test.
2. **Après le gel.** Attendre l’accord distinct pour la première lecture des retours. L’existence d’un fichier de gel ne vaut pas autorisation. Garder le replay de l’interface désactivé pendant la collecte initiale pour éviter toute inspection prématurée.
3. **Après autorisation d’ouverture.** Produire un export par graine sous le même gel, puis une synthèse des trois exports. Conserver traces, versions, durées, données par profil et sommes de contrôle en stockage privé. Rapporter toutes les comparaisons prévues. Si l’exécution échoue après lecture, documenter le périmètre déjà consulté. Toute reprise technique conserve le plan et les sorties antérieures. Aucun réglage ultérieur ne peut réutiliser ces observations comme test inédit.

Les trois exports doivent se rapporter au même gel. Une synthèse manquante ou un contrôle d’intégrité en échec interdit la publication d’un bilan complet.

Les vérifications sur Big, les analyses de τ et le fil Live restent séparés du test final.
