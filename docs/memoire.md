# L’exposition thématique dans la recommandation séquentielle de vidéos courtes

**Mohammed EZZHAR et Oussama EZZAHRI** · Faculté des Sciences et Techniques de Marrakech (FSTG), Université Cadi Ayyad, Marrakech, Maroc.

RecLab AI · Master 2 en intelligence artificielle · Synthèse complémentaire du 29 décembre 2026. L’[article en anglais](paper/article.pdf) tient lieu de rapport.

## Résumé

Un système de recommandation peut apprendre qu’un thème récent prédit bien la vidéo suivante et finir par le proposer trop souvent. Ce mémoire étudie cette tension avec AHSA-CQL. La méthode estime une exposition décroissante à plusieurs niveaux d’une taxonomie, puis utilise ce signal dans une prédiction de visionnage et dans un modèle de décision séquentielle entraîné hors ligne.

Sur la validation Big de KuaiRec 2.0, AHSA-CQL gagne 0,94 % en NDCG@10 face à CQL. Pourtant, le simulateur contextuel prédit des trajectoires où les thèmes se répètent davantage. Le test final Small sur 1 379 profils confirme que les vidéos sélectionnées par AHSA-CQL ont un ratio historique de visionnage légèrement supérieur (+0,358 %) et une diversité thématique inférieure (−1,265 %). Le compromis est cohérent sur trois graines. L’analyse des variantes explique une partie du phénomène par le poids que le critique apprend à donner aux expositions récentes. L’utilité spécifique d’une récupération personnalisée et la fatigue ressentie restent à établir.

**Mots-clés** · recommandation séquentielle, apprentissage par renforcement hors ligne, CQL discret, diversité, exposition, KuaiRec.

## 1. Problématique

Quand un spectateur regarde deux tutoriels d’un même thème, plusieurs explications restent possibles. Il peut rechercher une série cohérente de conseils. La plateforme peut aussi lui avoir présenté un ensemble très homogène. Le journal enregistre la vidéo retenue, les caractéristiques disponibles et la durée de lecture. Il ne révèle pas ce que cette personne aurait fait si la plateforme avait changé l’ordre ou proposé un autre sujet.

Une politique qui prédit correctement les actions observées peut ainsi reproduire les habitudes de la politique de collecte. Si ces habitudes comportent des répétitions, la pertinence apparente augmente sans que les sessions deviennent plus variées. Nous évaluons séparément la capacité à retrouver une action et la capacité à composer une session de vingt recommandations.

La question centrale est la suivante. **L’ajout d’une mémoire temporelle et hiérarchique de l’exposition à un critique CQL discret permet-il d’améliorer conjointement le visionnage historique et la diversité thématique des vidéos sélectionnées ?** Trois questions mécanistes concernent le rôle de la hiérarchie, celui des durées apprises et le bénéfice du partage des paramètres pour les catégories rares. Une dernière question porte sur la robustesse des résultats.

## 2. Travaux proches et positionnement

CQL régularise les valeurs apprises sur des actions dont le support dans les données est limité. CIRS étudie la surexposition dans la recommandation interactive. Xie et ses coauteurs analysent déjà la fatigue à plusieurs granularités. FRec s’intéresse aux relations entre les intérêts historiques et les intérêts cibles. FAN exploite des signaux de retour négatif dans la prédiction de clic. Les modèles de récupération temporelle et d’utilité multi-catégories fournissent d’autres antécédents à notre idée.

Trois travaux récents précisent le périmètre. Yan adapte le facteur d’actualisation des récompenses futures. Ici, γ demeure constant et τ agit sur la mémoire du passé. Di étudie une politique DQN qui combine des objectifs immédiats et différés dans un simulateur. Notre évaluation finale s’appuie sur des retours enregistrés. Li et ses coauteurs étudient l’apprentissage continu et multitâche sur KuaiRecV2, distinct de KuaiRec 2.0. Les catalogues, les récompenses et les populations diffèrent. Nous limitons ces comparaisons au niveau conceptuel.

Notre contribution est d’avoir construit et testé un couplage précis entre partage temporel parent–enfant, estimation bornée d’exposition et décision conservatrice discrète. Les ablations rendent ce couplage vérifiable. L’antériorité des travaux sur la fatigue hiérarchique exclut une revendication de primauté fondée sur la seule taxonomie. La [matrice bibliographique](literature_matrix.md) et les [références de l’article](paper/references.bib) donnent les sources et les différences de protocole.

## 3. Données et prévention des fuites

Le journal Big contient initialement 12 530 806 lignes. Le nettoyage écarte 965 819 doublons selon la clé d’audit et 4 373 interactions qui restent ambiguës au même instant pour un profil. Deux frontières chronologiques donnent 9 248 492 interactions de train, 1 156 061 de validation et 1 156 061 réservées. Le train couvre 7 176 profils et la validation 6 884. Un même profil peut être présent à des dates différentes. Ce découpage étudie une généralisation dans le temps.

Une session commence au changement de partition ou après 1 800 secondes d’inactivité. L’état de décision ne reçoit que les interactions passées. Le vocabulaire, les fréquences, les durées et les échelles de normalisation sont construits sur le train. L’accès exact aux métadonnées statiques à la date historique de chaque vidéo demeure une limite.

Le test Small conserve uniquement des paires observées après la fin de la validation Big et dont la vidéo apparaît dans le train. La règle d’au moins vingt vidéos disponibles par profil sélectionne 1 379 profils, 52 533 paires et 918 vidéos. Une politique ne peut pas choisir une vidéo pour laquelle aucun retour admissible n’existe. Cette sélection réduit la portée des conclusions. Elle évite aussi d’attribuer une valeur arbitraire aux réponses manquantes.

## 4. Architecture de la méthode

### 4.1. Représenter le profil et la vidéo

Les vidéos sont décrites par leur texte, leur place dans une taxonomie à trois niveaux et leur durée. Un encodeur de texte multilingue gelé fournit des vecteurs. Le modèle combine ces représentations avec les catégories connues et la durée. Un GRU à deux couches exploite les vingt dernières interactions. Une mémoire plus longue pondère jusqu’à cent événements selon leur ancienneté. Une porte ajuste leur contribution au vecteur d’état de dimension 32. Un état initial appris permet le démarrage à vide.

### 4.2. Calculer la mémoire d’exposition avant le choix

Pour un nœud de catégorie, le logarithme de la durée de récupération associe une base, un effet du profil, des incréments cumulés sur le chemin parent–enfant et une interaction entre profil et nœud. Les durées restent comprises entre 15 et 3 600 secondes. La régularisation pénalise davantage les incréments des catégories peu observées.

Une exposition unitaire conserve une fraction exp(−Δt/τ) après un délai Δt. Lorsque Δt égale τ, la fraction restante vaut environ 36,8 %. Le poids d’une vidéo multi-étiquette est partagé entre les catégories connues d’un même niveau. Les contributions historiques sont additionnées puis bornées par la transformation 1 − exp(−somme). Le score d’un candidat agrège les nœuds pertinents à chacun des trois niveaux. Les catégories inconnues ne créent pas de contribution artificielle.

### 4.3. Distinguer prédiction, récompense et choix

La tête de visionnage produit une estimation de base p₀. Les contributions d’exposition, positives ou nulles, réduisent son logit et donnent p. La différence F = p₀ − p est une baisse prédictive imposée par la forme de la tête. Seule une étude adaptée aux réactions humaines pourrait établir qu’elle correspond à une lassitude.

Pour E7, la récompense d’apprentissage additionne le ratio normalisé et 0,1 fois le bonus de diversité, puis retire 0,1 fois F. Le critique choisit ensuite le maximum de Q parmi les actions autorisées. La compatibilité état–vidéo et une somme pondérée des trois expositions forment Q. Le poids de chaque exposition est libre. Si ce poids est positif, deux candidats de même compatibilité peuvent être départagés en faveur d’un thème déjà rencontré.

L’apprentissage combine une perte temporelle de Huber, une cible Double DQN et la pénalité conservatrice calculée sur l’action observée et 31 autres candidates. Le facteur d’actualisation vaut 0,95 et le coefficient conservateur 0,5. Les transitions terminales annulent la valeur future. La sélection des poids repose sur la validation. Les cinq variantes apprises aux graines 42, 73 et 101 ont demandé au total 20,76 heures cumulées sur Tesla T4. Aucun de ces modèles n’a été réentraîné pour le test final.

## 5. Démarche expérimentale

Les trois expériences répondent à des questions différentes.

| Expérience | Entrée et retour | Ce que permet la mesure |
|---|---|---|
| Classement sur Big | Historique antérieur et cible observée parmi 128 candidates | Mesurer la place de l’action enregistrée |
| Simulation contextuelle Big | Départ vide ou fin de session du train, puis 20 retours prédits par le même juge de la graine | Suivre l’évolution des choix et l’accumulation des erreurs |
| Replay Small | Départ vide, 20 choix sans remise et retour observé fixe par paire | Comparer les ensembles sélectionnés sur le support historique |

Les six poids CQL et AHSA-CQL, les deux politiques de référence, les conditions de départ, les métriques et la règle de décision ont été [gelés avant l’ouverture](gel_replay.md). Les 15 politiques n’ont pas été départagées après consultation du test. Les trois têtes prédictives V2 restent des expériences distinctes.

Le ratio de visionnage brut moyen constitue le premier critère. La diversité intra-liste, ou ILD, est le second. Pour deux vidéos dont les racines connues sont A et B, la distance vaut 1 − |A ∩ B| / |A ∪ B|. La moyenne porte sur au plus 190 paires de positions par session. La répétition consécutive teste seulement le partage d’une racine entre deux positions voisines. Changer l’ordre peut modifier cette répétition sans modifier l’ILD.

Chaque profil contribue par la moyenne de ses trois différences E7 moins E2. Les intervalles ajustés sont obtenus par bootstrap apparié de 1 000 rééchantillonnages des profils, graine 2026. Les bornes à 1,25 % et 98,75 % mettent en œuvre une correction de Bonferroni pour les deux critères. La [règle de décision originale](evaluation_protocol.md#analyse-appariée-et-règle-de-lecture-à-valider) exige deux hausses pour conclure à une amélioration conjointe.

## 6. Résultats et mécanismes

### 6.1. Une cible mieux classée sur Big

CQL obtient un NDCG@10 moyen de 0,111303 et AHSA-CQL de 0,112348, soit un écart de +0,001045 avec un intervalle descriptif de +0,000928 à +0,001161. L’écart relatif est inférieur à 1 %. La MAE moyenne du visionnage normalisé par profil évolue de 0,202700 à 0,202319. Ces gains modestes sur la validation doivent être interprétés en tenant compte de la sélection des checkpoints sur cette même partition.

Dans les simulations avec historique, le pourcentage de transitions qui répètent un thème passe de 15,19 % à 34,15 %. L’ILD passe de 0,91322 à 0,89177. À vide, la répétition passe de 16,45 % à 31,87 %. Les [simulations](contextual_validation.md) utilisent un juge commun à toutes les politiques d’une graine. La MAE du juge est meilleure que celle d’une référence statique sur les vidéos connues et plus élevée sur l’ensemble de la validation. La restriction aux vidéos connues limite une source d’erreur. Rien ne garantit que les prédictions demeurent calibrées après plusieurs décisions générées.

### 6.2. Ce que les ablations permettent d’isoler

| Modification | Comparaison | Lecture des expériences avec historique |
|---|---|---|
| Bonus de diversité | E3 contre E2 | Répétition inférieure d’environ 0,22 point, accompagnée d’une petite perte de classement |
| Exposition comme entrée de Q | E8 contre E3 | Hausse de la répétition d’environ 19,28 points et amélioration du classement |
| Pénalité de saturation | E7 contre E8 | Réduction de la répétition d’environ 0,10 point, insuffisante pour compenser l’effet précédent |
| Partage et régularisation | E7 contre E6 | Incertitude sur le classement et sur la répétition à l’échelle globale |

Les poids des deux premiers niveaux d’exposition dans Q sont positifs aux trois graines de E7. Dans un échantillon reproductible du train, les actions journalisées reprennent une racine de la vidéo précédente dans 14,88 % des cas renseignés, contre 7,72 % pour les actions échantillonnées. L’exposition récente est donc informative pour distinguer l’action enregistrée. La pénalisation conservatrice peut exploiter ce signal.

L’intervention qui annule le terme direct d’exposition de E7 au moment du choix fait descendre la répétition à 14,22 % en simulation avec historique. Le NDCG@10 passe alors 0,53 % sous celui de CQL. Cette intervention est un diagnostic exploratoire. Elle se distingue des [variantes entraînées](ablations_big.md) et n’a jamais remplacé la politique testée sur Small.

### 6.3. Temps de récupération et personnalisation

Au cours des diagnostics, la concentration de τ à ses bornes a motivé des entraînements prédictifs complémentaires. Avec les poids de l’encodeur E7 de graine 42 fixés, trois têtes ont été comparées. V2 obtient une erreur quadratique moyenne de 0,057894, contre 0,058152 pour une durée fixe de 30 secondes et 0,058030 pour une tête par catégorie. L’amélioration relative de 0,445 % face au témoin fixe s’accompagne d’une dégradation pour les thèmes qui reviennent au plus tard après 60 secondes.

Sur 22 626 807 couples état–catégorie actifs, les différences entre catégories expliquent 99,9617 % de la variance de log(τ) après bornage. Les profils à catégorie identique représentent 0,0204 % et les variations au sein d’un profil et d’une catégorie, 0,0179 %. Cette [décomposition](tau_separation.md) concerne une sortie du modèle. Les paramètres sont conditionnés par le profil, mais les résultats ne démontrent pas une personnalisation utile en pratique.

### 6.4. Test final sur Small

Sur 16 548 sessions complètes et 330 960 choix, le contrôle indépendant retrouve les deux écarts et les bornes de leurs intervalles ajustés. Les six poids et les fichiers protégés par le gel sont inchangés.

| Critère principal | CQL | AHSA-CQL | Différence | Intervalle ajusté à 97,5 % |
|---|---:|---:|---:|---:|
| Ratio brut | 0,931854 | 0,935188 | +0,003334 | [+0,001331 à +0,005270] |
| ILD | 0,859421 | 0,848550 | −0,010871 | [−0,011762 à −0,009996] |

La règle commune conclut à un compromis. L’intervalle du ratio est strictement positif. L’intervalle de l’ILD est strictement négatif. Le sens des deux différences se reproduit aux graines 42, 73 et 101. La répétition de thème passe de 19,54 % à 30,01 %. La différence calculée avant arrondi atteint +10,48 points de pourcentage. Les vidéos ne se répètent jamais à l’identique car le protocole les retire après sélection.

Greedy obtient le plus haut ratio brut, 1,10505, et la plus faible diversité, 0,77562. Une vidéo peut être rejouée au-delà de sa durée nominale. Popularity obtient la diversité la plus élevée, 0,88897, et le ratio le plus faible, 0,91116. Aucun classement universel des politiques ne découle de cette expérience. Le choix demande une préférence explicite entre des objectifs différents. Les [mesures complètes](resultats_small.md) incluent les deux références, la normalisation, les trois profondeurs de catégorie, les couvertures et les intervalles.

## 7. Discussion des questions de recherche

| Question | Réponse soutenue par les données |
|---|---|
| RQ1. Hiérarchie face à un compteur simple | Partielle. Comparer E7 à E2 fait varier plusieurs éléments. Le bénéfice propre à la hiérarchie face à une représentation plate reste ouvert. |
| RQ2. Temps appris face à un temps fixe | Un faible gain prédictif apparaît dans V2 à la graine 42. Il varie selon le délai. Son transfert à une politique CQL reste à vérifier. |
| RQ3. Partage parent–enfant sur catégories rares | Non résolue. Les comparaisons globales E7 contre E6 ne mesurent pas directement cette hypothèse. |
| RQ4. Pertinence, diversité et répétition | Le test montre un avantage modeste de visionnage et une baisse de diversité. L’hypothèse d’une hausse conjointe échoue pour la méthode testée. |
| RQ5. Robustesse | Les signes sont cohérents sur trois graines et la répétition augmente aussi en simulation avec deux initialisations. La généralisation à d’autres horizons, catalogues ou publics demeure incertaine. |

Les 330 960 décisions réutilisent les mêmes 52 533 paires possibles pour plusieurs politiques et graines. Le retour associé à une paire reste fixe même si le modèle change l’ordre des recommandations. Les 12 profils dotés de vingt choix épuisent nécessairement leur catalogue. Une différence nette entre les moyennes de groupes ne révèle donc pas la réaction d’une personne à une autre séquence.

Le bootstrap conserve le profil comme unité. Il ne couvre ni toutes les dépendances entre profils à travers les mêmes vidéos, ni l’incertitude sur de nouveaux entraînements. La valeur pratique du gain reste à évaluer. Le protocole ne comportait aucune marge de non-infériorité et nous n’en définissons aucune après observation.

## 8. Mise en œuvre et reproductibilité

RecLab sépare le stockage analytique, les modèles entraînés et les sessions interactives. Les fichiers Parquet et DuckDB permettent l’analyse des partitions. Les checkpoints, les manifestes et les empreintes relient chaque politique à ses paramètres. FastAPI expose les mesures vérifiées. PostgreSQL conserve les sessions, les choix et les explications, et un worker exécute les simulations longues. L’interface React permet de parcourir chaque trajectoire sans réentraîner la politique.

Le fil vidéo utilise des extraits autorisés indépendants du journal KuaiRec. Les retours de ce fil relèvent d’une démonstration locale. La simulation contextuelle utilise des réponses prédites et la page des résultats finaux présente des réponses historiques agrégées. Le [parcours de démonstration](demo.md) illustre cette séparation. La [fiche de conservation](resultats_small.md#preuves-et-conservation) et le [journal des contrôles](progress.md) expliquent comment vérifier l’expérience.

## 9. Conclusion et perspectives

Le résultat central concerne la séparation entre le rôle prédictif de l’exposition et son rôle dans la décision. Une tête qui diminue la prédiction de visionnage à mesure que l’exposition augmente peut coexister avec un critique qui privilégie les thèmes récents. La politique complète exploite cette information et retrouve légèrement mieux les actions historiques. Le coût mesuré est une augmentation nette des répétitions et une réduction de la diversité.

Pour une étude ultérieure, une comparaison entre coefficients libres et coefficients contraints du critique permettrait de tester directement ce mécanisme. E3 constituerait une référence utile. Toute nouvelle étude confirmatoire doit disposer d’un autre jeu de test indépendant. Les résultats actuels permettent déjà de défendre une contribution expérimentale documentée avec ses limites.

[Article scientifique en anglais](paper/article.pdf) · [Bibliographie](paper/references.bib) · [Support de soutenance](soutenance.pdf) · [Tableau des résultats](paper/small_metrics.csv)
