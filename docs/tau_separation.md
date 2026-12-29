# Que reste-t-il de la personnalisation de τ à catégorie identique ?

**Décision proposée le 29 décembre 2026.** Conserver V2 comme meilleure tête prédictive des trois entraînements à la graine 42. Ne pas engager de réentraînement CQL à ce stade. Le profil explique très peu de variation des durées à catégorie identique. Redonner de l’amplitude à son effet ne réduit pas l’erreur. La réduction du poids de l’exposition dans le score Q reste une piste distincte pour les répétitions.

## 1. Séparer catégorie, profil et état

Le [bilan V2](tau_v2_results.md) distinguait déjà les catégories. Ce calcul sépare aussi les différences entre profils et les changements d’état au fil des interactions d’un même profil. Il s’appuie sur les poids V2 retenus, les 6 884 profils et 1 156 061 observations de validation Big. Les 22 626 807 couples état–catégorie comptent les nœuds actifs distincts des 20 dernières positions, parents inclus et remplissage exclu.

Pour chaque catégorie, on compare la moyenne de chaque profil à la moyenne de la catégorie. Pour chaque couple profil–catégorie, on mesure les écarts des observations à leur propre moyenne. Les trois sommes de carrés sont pondérées par les effectifs et se recomposent en variance totale. Cette décomposition ne sert qu’à décrire les résultats. Les moyennes de validation ne sont jamais réinjectées dans les prédictions.

| Composante de la variance de log(τ) | Avant les bornes finales | Après les bornes de 15 et 3 600 s |
|---|---:|---:|
| Différences entre moyennes des 325 catégories actives | 98,4887 % | 99,9617 % |
| Différences entre profils dans une même catégorie | 0,4068 % | 0,0204 % |
| Changements d’état d’un même profil dans une même catégorie | 1,1046 % | 0,0179 % |

La catégorie domine déjà avant le bornage. Desserrer seulement les bornes aurait donc peu de chances de suffire. La variance totale passe de 18,5230 à 4,4513 en unités logarithmiques au carré. La décomposition porte sur les valeurs calculées par le modèle. Elle ne mesure pas une part causale de la performance. La composante entre profils inclut des différences de contexte et du bruit. Sur 556 468 couples profil–catégorie, 33 885 n’apparaissent qu’une fois.

Parmi les 1 309 454 correspondances entre un nœud de l’action observée et l’historique actif, seuls 5 684 temps (0,434 %) sont strictement entre les bornes, avec la tolérance relative de 10⁻⁶. Une correspondance est un nœud commun. Une vidéo peut en avoir plusieurs.

## 2. Contrôles à poids fixés

J’ai utilisé le même échantillon du train que dans le [diagnostic initial](tau_sensitivity.md), soit 3 072 observations par partition tirées sans remise, graine 2026 plus l’indice de partition. Les 98 304 événements donnent 91 707 états actifs. Les 2 042 949 couples actifs couvrent 398 nœuds. Aucune optimisation de poids ou utilisation du retour futur.

Soit `x` le log-temps V2 avant bornage. La moyenne `m(c)` est calculée uniquement sur les états du train où la catégorie est active. En son absence, la tête reçoit le vecteur moyen des états actifs du train. La première comparaison utilise directement cette moyenne à la place de `x`, avec les bornes historiques. Il s’agit d’une copie de V2, distincte de la tête AHSA-Catégorie entraînée séparément.

Pour isoler différentes contributions à base comparable, on limite ensuite la base `b(c)` à l’intervalle [log(30), log(1 800)]. Ce choix laisse une marge d’un facteur deux dans chaque direction. La fonction `g(d) = log(2) × tanh(d / log(2))` borne les écarts. Les durées sont réinjectées dans la même tête de prédiction de visionnage. Les termes de sensibilité, les vidéos et les historiques restent inchangés.

| Calcul à l’inférence | MSE par événement ↓ | MAE par événement ↓ |
|---|---:|---:|
| V2 retenue, inchangée | 0,057893865 | 0,182936786 |
| Moyenne brute par catégorie du train `m(c)` | 0,057893812 | 0,182936751 |
| Base avec marge `b(c)` | 0,057926346 | 0,183078366 |
| Base + écart de l’état courant `g(x − m(c))` | 0,057985039 | 0,183316373 |
| Base − même écart, contrôle de signe | 0,057896351 | 0,182942209 |
| Base + écart historique du profil dans cette catégorie | 0,057934447 | 0,183100111 |
| Base + écart historique d’un autre profil de cette catégorie | 0,057931296 | 0,183098509 |

L’écart historique utilise la moyenne des log-temps bruts pour la paire profil–catégorie du train, moins `m(c)`, puis la même fonction `g`. Dans le témoin permuté, une permutation aléatoire suivie d’une rotation attribue l’écart d’un autre profil dans chaque catégorie. Aucun profil ne reçoit sa propre valeur. L’écart est nul dans les deux cas si la paire manque ou s’il y a moins de deux profils éligibles. Au moins une correspondance permet ce contrôle dans 609 302 des 624 067 événements partageant une catégorie avec leur historique. Le contrôle de permutation utilise une seule permutation déterministe par catégorie. Les intervalles n’intègrent pas l’incertitude sur ce choix.

### Interprétation

Les écarts ci-dessous sont exprimés en millionièmes de MSE par événement. Un écart positif signifie que la première condition a plus d’erreur. Les intervalles descriptifs à 95 % utilisent 1 000 rééchantillonnages appariés de profils, graine 2026.

| Première condition moins seconde | Écart | IC 95 % |
|---|---:|---:|
| V2 − moyenne brute par catégorie | +0,053 | [−0,003, +0,127] |
| Base avec marge − V2 | +32,48 | [+29,60, +35,73] |
| État courant centré − base avec marge | +58,69 | [+55,31, +62,12] |
| Historique personnel − base avec marge | +8,10 | [+6,06, +10,15] |
| Historique personnel − historique permuté | +3,15 | [+0,39, +5,91] |

La correction par l’état courant réduit les valeurs aux bornes de 96,63 % à 15 couples sur 22,6 millions. Son erreur augmente de 0,157 % face à V2. Une partie de cette hausse vient du déplacement de la base. À base identique, l’écart personnel actuel dégrade encore la MSE. L’inversion du signe ne bat pas V2. Sur les retours en 60 s au plus, l’historique personnel fait mieux que le permuté, mais son écart face à la base seule reste incertain [−10,21, +3,89] millionièmes. Cette analyse exploratoire par sous-groupe ne suffit pas à justifier un nouvel apprentissage.

**Conséquence pour le mémoire.** V2 améliore la prédiction face aux deux témoins réentraînés. Une moyenne par catégorie calculée sur les sorties de V2 reproduit pourtant presque toute sa performance. Les résultats ne permettent pas d’attribuer ce gain à la personnalisation. Ils ne permettent pas non plus d’exclure un effet avec un autre apprentissage. L’intérêt scientifique immédiat est de documenter ce résultat et les limites des corrections testées.

## 3. Répétitions et décision concernant Q

J’ai repris l’intervention du [pilote sur 384 profils](tau_pilot.md) en divisant par deux le seul terme direct d’exposition dans le score du critique E7 d’origine. Le calcul conserve les poids historiques de chaque graine. La tête V2 ne remplace aucun composant de ces politiques. Ce contrôle sépare la question du classement de celle de la prédiction de visionnage.

Le tirage déterministe sans remise, graine 2027, sélectionne 768 profils hors des 384 du pilote. Ces profils ont déjà figuré dans la validation Big complète. Ce contrôle ne constitue donc pas un nouveau test final. Les 128 101 événements utilisent les mêmes 128 candidats et départages que les ablations. Les 1 152 909 rangs de référence de E2, E3 et E7 aux trois graines 42, 73 et 101 concordent. La simulation contextuelle avec historique utilise les mêmes profils et catalogues. Chaque politique met à jour son propre historique pendant 20 décisions, soit 46 080 décisions par condition. Les réponses du juge sont prédites.

| Politique | NDCG@10 ↑ | Répétition immédiate ↓ | À distance deux ↓ | Retour en 60 s ↓ | Diversité ILD ↑ |
|---|---:|---:|---:|---:|---:|
| E2, CQL standard | 0,110338 | 14,80 % | 13,53 % | 48,52 % | 0,91394 |
| E3, bonus de diversité | 0,110176 | 14,80 % | 13,02 % | 48,34 % | 0,91438 |
| E7 d’origine | 0,111714 | 33,82 % | 21,21 % | 54,07 % | 0,89314 |
| E7, exposition × 0,5 dans Q | 0,110810 | 24,06 % | 15,72 % | 50,44 % | 0,90656 |

Les intervalles appariés utilisent 1 000 tirages de profils, en conservant les trois graines liées à chaque profil. Les moyennes donnent le même poids aux profils. Les écarts suivants comparent E7 avec exposition réduite à E7 d’origine.

- La répétition immédiate baisse de **9,76 points** [−10,15, −9,41]. Dans le pilote précédent, elle baissait de 9,95 points. La baisse par graine atteint 12,34, 5,02 et 11,94 points.
- La répétition à distance deux baisse de 5,50 points [−5,87, −5,12]. Le retour en 60 s baisse de 3,63 points [−3,88, −3,38]. L’ILD augmente de 0,01343 [+0,01234, +0,01443].
- Le NDCG@10 recule de 0,000904 [−0,001156, −0,000687], soit **−0,81 %** en relatif. La baisse apparaît aux trois graines. Le visionnage normalisé prédit diminue de 0,001138 [−0,001472, −0,000810].
- Face à E2, l’essai conserve +0,000472 de NDCG@10 [+0,000235, +0,000722], avec 9,26 points de répétition immédiate supplémentaires [+8,90, +9,60]. Face à E3, il conserve +0,000634 de NDCG@10 et 9,26 points de répétition supplémentaires.

**Recommandation.** Conserver les quinze politiques et les trois têtes. Ne pas lancer de nouvel entraînement AHSA ou CQL pour l’instant. Garder le coefficient 0,5 comme compromis expérimental reproductible. Son coût en classement et la répétition résiduelle ne justifient pas une adoption automatique. Pour le mémoire, présenter E2 et E3 comme comparateurs de diversité, E7 comme référence de classement et les variantes à poids fixes comme diagnostics. Les mesures de répétition proviennent du simulateur et ne démontrent pas une amélioration chez de vrais utilisateurs. Revoir ces conclusions ensemble avant tout changement de protocole. Small reste fermé.

## 4. Reproduction et contrôles

Les scripts utilisent les données Big, les archives et les traces privées du poste d’origine. Les sorties sont isolées et les scripts de calcul refusent une destination existante. Un fichier `cancel.flag` dans la destination permet d’arrêter les calculs aux points de contrôle. Les deux commandes de vérification relisent les traces sans entraînement.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B scripts/review_tau_separation.py --verify
& $py -B scripts/review_half_replication.py
```

- [Décomposition et interventions](../scripts/tau_v2_separation.py) puis [synthèse appariée](../scripts/review_tau_separation.py) dans `artifacts/tau_audits/tau-separation-42-v3/`. Les deux premiers dossiers de calcul ne contiennent qu’un protocole interrompu. Le suffixe v3 désigne la version du calcul, la tête reste τ V2. Les agrégations sont exécutées séparément pour chaque condition afin de conserver l’égalité exacte des contrôles sans historique. Les 32 traces sont agrégées par profil et catégorie. SHA-256 de `report.json`, `02c91d86e1b719a1991804814352398fa423380d539878754fab9b5a47dfb0fd`.
- [Réplication du score réduit](../scripts/replicate_half_exposure.py) et [vérification des trajectoires](../scripts/review_half_replication.py) dans `artifacts/tau_evaluations/half-confirm-768-v1/`. SHA-256 de `report.json`, `fa67cc818cbb7817e766fe465a1723f2160f9c431d3a2a2767ab6221dfb556b3`.

Pour reproduire les calculs complets dans une copie équipée dont les deux destinations sont absentes, exécuter les commandes suivantes. Les traitements locaux initiaux ont pris environ 145 s pour la séparation et 106 s pour la réplication du score, hors synthèse complémentaire et vérifications.

```powershell
& $py -B scripts/tau_v2_separation.py
& $py -B scripts/review_tau_separation.py
& $py -B scripts/replicate_half_exposure.py
& $py -B scripts/review_half_replication.py
```
