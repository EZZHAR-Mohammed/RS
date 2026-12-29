# Matrice bibliographique
Relevé du 22 décembre 2026, recherche non exhaustive. Source primaire KuaiRec [Gao et al., CIKM 2022](https://doi.org/10.1145/3511808.3557220), [dépôt](https://github.com/chongminggao/KuaiRec). Données d'exposition sélectionnées, matrice dense avec paires bloquées. La version 2.0 réindexe les vidéos après retrait de l'ancienne 1225.

## Comparaisons retenues dans le rapport

Le 29 décembre, la [discussion de l’article](paper/article.tex) rapproche les résultats internes de ceux des études ci-dessous. Chaque différence se rapporte à la référence et au protocole de sa propre étude.

- [Yan, résultats et tests](https://www.nature.com/articles/s41598-026-84740-4) rapporte un gain moyen de 4,7 % de NDCG@10 face à RLUR sur trois jeux de données. Notre gain de 0,94 % face à E2 concerne la validation Big parmi 128 candidats.
- [Di, comparaison de diversité](https://link.springer.com/article/10.1007/s44163-026-02098-y) rapporte une ILD de 0,72 pour DQN, 0,65 pour MF et 0,61 pour DNN. Le changement de sens observé entre E7 et E2 sur Small se discute en tenant compte des candidats et de la distance utilisée.
- [Li et al., KuaiRecV2, section 4.2](https://arxiv.org/pdf/2611.16795) relèvent une concentration des choix et une couverture limitée. Dans notre replay, le dénominateur de couverture est le support restreint de 918 vidéos.
- [FRec, section sur les tests en ligne et tableau 6](https://arxiv.org/pdf/2405.11764) mesure la concentration sur six vidéos. Nos répétitions sont adjacentes. [CIRS, figure 7](https://arxiv.org/pdf/2204.01266) dépend de la sortie simulée des utilisateurs, tandis que notre horizon est fixe.

## Point de comparaison ajouté le 29 décembre 2026

[Xie, Ling, Zhang, Xia et Lin, *Multi-granularity Fatigue in Recommendation*, CIKM 2022](https://doi.org/10.1145/3511808.3557651) étudient déjà la fatigue à plusieurs échelles, notamment la session et la taxonomie. Voir le [texte des auteurs](https://ruobingxie.github.io/publications/CIKM-2022_fatigue.pdf). La prise en compte de plusieurs niveaux ne suffit donc pas à justifier une revendication d’originalité. Le [bilan scientifique](audit_scientifique.md) évalue ce qu’apportent le partage temporel entre nœuds et l’emploi de l’exposition dans le critique CQL de RecLab. Les données et protocoles diffèrent entre ces travaux.

## Positionnement du pilote

Vérification par identifiant arXiv, titre et DOI des sources suivantes. Les dates arXiv ci-dessous correspondent à la version consultée. Le contrôle concerne les notices et résumés des auteurs. Les dépôts de code cités restent à auditer avant tout portage. Comparaisons qualitatives uniquement.

| Référence et accès | Approche | Conséquence pour RecLab |
|---|---|---|
| [Kumar, Zhou, Tucker et Levine, CQL, v3 du 19 août 2020](https://arxiv.org/abs/2006.04779) | Régularisation de la valeur Q en apprentissage hors ligne, expériences en contrôle discret et continu | Le principe conservateur est antérieur. Quantifier l’effet du terme α par E1 et E2 et documenter l’approximation par échantillonnage. |
| [Chongming Gao et al., CIRS, v2 du 22 avril 2023](https://arxiv.org/abs/2204.01266), [code annoncé](https://github.com/chongminggao/CIRS-codes) | Modèle utilisateur de la surexposition, planification RL et évaluation KuaiEnv | Antériorité directe. Le head AHSA reste prédictif. Isoler la contribution des paramètres temporels et du partage parent–enfant. |
| [Nian Li et al., FRec, v2 du 22 mai 2024](https://arxiv.org/abs/2405.11764), [code annoncé](https://github.com/tsinghua-fib-lab/SIGIR24-FRec) | Similarités entre cible et historique selon plusieurs intérêts, fusion des intérêts et apprentissage de la fatigue | Comparer d’abord la prédiction du feedback sous un protocole commun. Les métriques de classement publiées ne fournissent pas un retour de politique CQL. |
| [Ming Li et al., FAN, 10 avril 2023](https://arxiv.org/abs/2304.04529) | Prévision de clic en commerce électronique. Les non-clics alimentent une représentation fréquentielle conditionnée par la catégorie | La différenciation par catégorie existe déjà. KuaiRec ne fournit pas ici les non-clics individuels nécessaires à une reproduction fidèle. |
| [Danhua Yan, Scientific Reports, 21 décembre 2026](https://www.nature.com/articles/s41598-026-84740-4) | Actualisation γ dépendant du contexte et de la dérive, Actor-Critic, double Q et correction IPS. KuaiRec figure parmi les jeux étudiés | Dans le pilote, γ est fixe et τ gouverne la décroissance d’exposition. Éviter toute confusion entre ces deux variables temporelles. Le dépôt est annoncé dans l’article, son accès effectif reste à établir. |
| [Chenxu Li et al., KuaiRecV2, 12 novembre 2026](https://arxiv.org/abs/2611.16795), [dépôt annoncé](https://github.com/cxli2333/KuaiRecV2) | Apprentissage continu, catalogue dynamique, diversité et équilibrage de plusieurs objectifs sur 30 jours | Ce benchmark est distinct de KuaiRec 2.0. Aucune combinaison des IDs, splits ou résultats. Pertinent pour discuter le changement de catalogue. |
| [Juan Di, Discover Artificial Intelligence, 26 septembre 2026](https://link.springer.com/article/10.1007/s44163-026-02098-y) | Agent DQN dans un simulateur fondé sur KuaiRec, récompenses immédiates et différées | Référence proche pour le contrôle DQN. Notre E1 est un contrôle interne. Il faudrait aligner le simulateur, les signaux et les baselines pour une réplication. |

## Autres références du brouillon

| Référence et accès | Question à distinguer dans RecLab |
|---|---|
| [Pike-Burke et Grünewälder, Recovering Bandits, NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/hash/9a093d729036a5bd4736e03c5d634501-Abstract.html) | Le délai depuis la sélection d’une action est déjà étudié. Comparer cette notion à l’exposition accumulée sur plusieurs niveaux de catégories. |
| [Song, Sahoo et Ofek, Management Science, 2019](https://doi.org/10.1287/mnsc.2018.3127) | La saturation personnelle par catégorie a des antécédents. Décrire ce qui est partagé entre niveaux et ce qui dépend du profil. |
| [Zhang et al., ROLeR](https://arxiv.org/abs/2407.13163) | Distinguer l’incertitude sur la récompense hors ligne et la pénalité prédictive liée à l’exposition. |
| [Hidasi et al., GRU4Rec](https://arxiv.org/abs/1511.06939) et [Kang et McAuley, SASRec](https://arxiv.org/abs/1808.09781) | Les contrôles E0 du [pilote](pilot.md) réutilisent les entrées sémantiques et les candidats de RecLab. Les résultats concernent ces adaptations supervisées. |

Les notices seules ne permettent pas d’établir l’absence d’un partage hiérarchique comparable dans les travaux antérieurs. Restent à approfondir les définitions précises d’exposition, les équations et les citations croisées. L’originalité du couplage entre dynamique hiérarchique personnalisée et CQL demeure une hypothèse.
