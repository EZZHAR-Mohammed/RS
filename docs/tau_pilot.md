# Pilote de récupération temporelle · Big · 29 décembre 2026

**Suite du pilote.** Le [notebook pour le contrôle AHSA seul à budget complet](colab_tau.md) est prêt. Le calcul distant reste à lancer par le propriétaire.

## Résultat et décision proposée

**Le pilote confirme que l’exemption de décroissance modifie le paramètre visé. Il ne permet pas d’affirmer que le blocage à 15 secondes est corrigé.** Le témoin ne rencontre lui-même aucune borne. Sur les poids Colab, réduire de moitié la contribution directe d’exposition diminue la répétition aux deux distances, avec une perte de classement. La répétition reste supérieure à celle de CQL.

Je recommande de conserver les quinze références et de différer tout nouvel entraînement CQL complet. Le contrôle le plus informatif serait de répéter uniquement la phase AHSA de la graine 42 à budget complet, avec l’exemption testée. Cette graine atteint systématiquement le minimum dans le modèle original. La phase AHSA de référence a pris environ 21 minutes de calcul sur T4, validation d’époque comprise. Il faut ajouter le chargement, l’audit de τ et les éventuelles interruptions. Aucune campagne distante ni modification du modèle servi. Small reste fermé.

### Ce que le pilote a vérifié

Les deux bras réutilisent les poids de l’encodeur et du juge de la même graine Colab. Les modules AHSA et critique ont été réinitialisés. Les empreintes initiales, les ordres de lots et les états finaux du générateur des candidats concordent entre A et B. L’entraînement a utilisé 100 profils et la sélection d’époque 53 profils. Les six essais ont retenu la deuxième époque AHSA et la première époque CQL. Les durées observées sur CPU sont de 47,1 secondes jusqu’au dernier essai et de 95,1 secondes pour l’évaluation, hors vérifications indépendantes.

| Graine | Base A (s) | Base B (s) | Médiane τ A (s) | Médiane τ B (s) | MAE A | MAE B |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 173,26 | 174,19 | 130,75 | 131,47 | 0,21519127 | 0,21519108 |
| 73 | 175,34 | 176,28 | 354,89 | 356,83 | 0,22021810 | 0,22021897 |
| 101 | 175,44 | 176,38 | 175,62 | 176,56 | 0,22556922 | 0,22556879 |

Ce tableau porte sur les 1 024 événements de sélection. La base correspond à l’exponentielle du paramètre global avant modulation par le contexte. La médiane couvre 8 160 couples état–catégorie actifs par graine. Aucune valeur aux bornes aux deux époques. La MAE de ce tableau est pondérée par événement.

### Évaluation sur les 384 profils

Le tirage a sélectionné 68 166 événements. Un des 384 profils est aussi présent dans les 53 profils de sélection du pilote. Toute cette validation a déjà servi à la campagne Colab. Elle reste une mesure de développement. Chaque profil pèse autant dans les moyennes ci-dessous. Les 128 candidats et les départages sont les mêmes que dans le rapport initial. Les rangs des six références E2 et E7 concordent pour tous les événements de l’échantillon. Les simulations avec historique portent sur 23 040 choix par politique, dont 115 200 décisions nouvellement simulées pour les cinq interventions. Les prédictions du juge commun ne mesurent pas une satisfaction réelle.

**Expérience sur les modules courts.** Les valeurs absolues du classement reflètent le faible budget du critique. La comparaison pertinente pour isoler la décroissance est B face à A au même coefficient.

| Pilote | Coefficient dans Q | NDCG@10 | Répétition immédiate | Distance deux | Retour en 60 s | ILD |
|---|---:|---:|---:|---:|---:|---:|
| A, témoin | 1 | 0,026106 | 10,43 % | 8,64 % | 31,59 % | 0,93563 |
| B, base exemptée | 1 | 0,026115 | 10,46 % | 8,63 % | 31,59 % | 0,93562 |
| A | 0,5 | 0,026093 | 8,36 % | 7,81 % | 35,00 % | 0,93781 |
| B | 0,5 | 0,026090 | 8,36 % | 7,82 % | 35,03 % | 0,93779 |

La différence B − A de MAE par profil est de −0,00000050. Sur les vidéos comportant un nœud connu de support train au plus égal à 100 (276 événements, 227 profils), elle vaut −0,00000115. Sur les 5 398 réexpositions en 60 secondes (312 profils), elle vaut +0,00000100. Ces écarts sont minuscules. La baisse moyenne de répétition immédiate pour B à coefficient 0,5 provient de la graine 73, les deux autres évoluent en sens inverse.

**Expérience sur les poids Colab existants.** Le coefficient 0,5 agit sur les trois expositions dans la couche linéaire du critique. La pénalité, les historiques, le juge et les poids restent inchangés au départ. Chaque politique actualise ensuite son propre historique.

| Politique | NDCG@10 | HR@10 | Répétition immédiate | Distance deux | Retour en 60 s | ILD | Visionnage prédit |
|---|---:|---:|---:|---:|---:|---:|---:|
| E2 · CQL | 0,111910 | 21,61 % | 14,84 % | 13,06 % | 48,39 % | 0,91370 | 0,35219 |
| E7 · AHSA-CQL | 0,113194 | 21,78 % | 33,93 % | 21,00 % | 53,69 % | 0,89244 | 0,35368 |
| E7 · coefficient 0,5 | 0,112369 | 21,68 % | 23,98 % | 14,96 % | 50,06 % | 0,90706 | 0,35275 |

| Écart du coefficient 0,5 à E7 | Moyenne | IC à 95 % |
|---|---:|---|
| NDCG@10 | −0,000825 | [−0,001251 à −0,000505] |
| Répétition immédiate | −9,95 points | [−10,52 à −9,42] |
| Distance deux | −6,04 points | [−6,59 à −5,50] |
| Retour en 60 secondes | −3,63 points | [−4,00 à −3,25] |
| Diversité ILD | +0,01462 | [+0,01292 à +0,01637] |

La baisse des trois indicateurs de répétition apparaît aux trois graines. Le NDCG@10 recule de 0,73 % face à E7 et reste en moyenne 0,41 % au-dessus de E2. L’écart absolu à E2 varie de −0,000332 à +0,001172 selon la graine. La répétition immédiate reste 9,14 points au-dessus de E2. Le coefficient 0,5 reste une piste exploratoire. Aucun coefficient optimal n’est établi. Les intervalles conditionnels aux trois graines ne couvrent ni leur variabilité future ni les limites du simulateur. Les résultats de ce sous-ensemble ne remplacent pas ceux des 6 884 profils.

### Sensibilité de la base de τ après entraînement

La restauration de la base à 180 secondes s’effectue sur une copie en mémoire, en gardant les effets du profil et des catégories appris par E7. Chaque ligne porte sur 1 392 571 couples état–catégorie actifs. Pour la graine 73, le déplacement vers le plafond souligne que le réglage du seul terme global ne garantit pas une personnalisation stable.

| Graine | E7 au minimum | Base restaurée au minimum | E7 au maximum | Base restaurée au maximum |
|---|---:|---:|---:|---:|
| 42 | 100 % | 0,099 % | 0 % | 0 % |
| 73 | 41,914 % | 0,042 % | 50,280 % | 56,944 % |
| 101 | 100 % | 0,152 % | 0 % | 0 % |

La MAE par profil change de −0,0000051, avec un intervalle [−0,0000313 à +0,0000156]. Le calcul confirme une sensibilité de la dynamique au paramètre global. Il ne prouve pas que l’optimiseur est la cause unique du blocage. Cette intervention est réservée au diagnostic de τ et de la prédiction.

## Contrôles et reproduction

- Les six essais sont dans `artifacts/tau_pilots/tau-decay-v1/{A,B}-{42,73,101}/`. Les fichiers `ahsa.json` et `cql.json` décrivent la sélection. Chaque phase conserve ses poids retenus et son dernier état avec cible, optimiseur, calendrier et générateur. `checkpoint_best.pt` réunit les modules retenus. Ces sorties restent séparées du registre de modèles.
- Les résultats et les traces privées se trouvent dans `artifacts/tau_evaluations/tau-decay-v1/`. `aggregate.json` contient les mesures par graine, les écarts et les intervalles. `profiles.npz` et `ranks.npz` permettent la vérification locale. Chaque répertoire principal contient un protocole et un manifeste.
- Pour relire les résultats sur le PC d’origine avec l’environnement Python activé, lancer `python -B scripts/review_tau_pilot.py tau-decay-v1`. Le contrôle indépendant vérifie la sélection, les empreintes, les 106 mises à jour par phase, les moyennes par profil de classement et de MAE globale, 136 intervalles et 3 600 décisions simulées avec prédictions et pénalités.
- Les scripts nécessitent les quinze références, les deux sous-ensembles locaux vérifiés du [premier pilote](pilot.md), les partitions Big, les rangs `full-ablations-v1` et les trajectoires `colab-v1`. La copie de reprise contient le code et les rapports. Elle exclut ces fichiers privés.

Pour une reproduction volontaire dans un emplacement neuf sur le poste équipé, utiliser les commandes ci-dessous. La première entraîne les deux modules courts. L’option `--resume` reprend un pilote interrompu à la dernière époque complète. Un fichier `cancel.flag` dans le répertoire principal du pilote interrompt le calcul.

```powershell
python -B scripts/tau_pilot.py tau-reproduction
python -B scripts/evaluate_tau_pilot.py tau-reproduction tau-reproduction
python -B scripts/review_tau_pilot.py tau-reproduction
```

## Plan arrêté avant l’essai

Le [diagnostic](exposure_diagnostic.md) a montré que deux des trois graines E7 ont des temps de récupération systématiquement au minimum sur les catégories actives de Big validation. L’objectif principal de ce pilote est de contrôler la décroissance AdamW sur la base logarithmique. L’objectif secondaire est de distinguer son effet de celui d’une réduction du terme direct d’exposition dans Q.

- **Apprentissage.** Deux bras appariés A et B aux graines 42, 73 et 101. Reprendre l’encodeur et le juge gelés de la campagne complète. Initialiser AHSA et Q à neuf et à l’identique pour les deux bras. En A, conserver AdamW à 0,01 sur tous les paramètres. En B, exclure seulement `ahsa.global_log` de la décroissance. Conserver la régularisation hiérarchique, la pénalité, le bonus, l’architecture et les taux des deux phases. Les quinze modèles d’origine restent indépendants de ces sorties.
- **Budget.** Sous-ensembles Big du pilote local, 10 000 événements d’apprentissage et 1 024 de validation. Deux époques de chaque phase, lots de 192 comme sur T4, choix sur la perte de validation de chaque phase. Le coût d’une phase est de 106 mises à jour, contre 96 372 dans la campagne complète. Ce petit pilote vérifie le mécanisme et ses effets à court terme. Il ne peut pas établir la stabilité de τ sur la durée complète.
- **Mesures de τ.** Suivre à chaque époque la base, les quantiles et les bornes sur les nœuds distincts de l’historique actif, la MAE et le biais. Vérifier séparément sur les poids Colab ce qui se passe si l’on replace uniquement la base à log(180) après apprentissage. Ce diagnostic de sensibilité ne reproduit pas un entraînement sans décroissance.
- **Sélection.** Comparer le score original à un seul coefficient exploratoire, 0,5, appliqué à la contribution directe des trois expositions en inférence uniquement. Comparer A à B sans changement du score, puis chaque variante à elle-même avec ce coefficient. Comparer aussi les politiques Colab E2, E7 et E7 avec contribution divisée par deux sur les mêmes profils. Aucun balayage de coefficients.
- **Évaluation.** Échantillon reproductible de 384 profils parmi les 6 884 de Big validation, sans remise, ordre des identifiants trié après tirage NumPy de graine 2026. Tous leurs événements pour le classement avec les candidats et départages de la validation initiale. Même préfixe du train, juge E2 et horizon de 20 pour la simulation avec historique. Mesurer NDCG@10, HR@10, répétition aux distances un et deux, retour en 60 secondes, ILD et visionnage prédit. Bootstrap apparié de 1 000 tirages de profils après moyenne sur trois graines fixes.
- **Décision.** Aucun basculement automatique. Ne pas juger la correction de τ sur le seul écart de classement. Si le témoin ne reproduit pas le problème, proposer une vérification AHSA seule à budget complet avant toute dépense CQL supplémentaire. Les poids Big ont déjà été sélectionnés à partir de cette validation. Les résultats sont exploratoires et Small reste fermé.
