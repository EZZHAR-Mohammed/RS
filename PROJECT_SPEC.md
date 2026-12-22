# RecLab AI — PROJECT_SPEC.md

**Spécification fonctionnelle, technique et scientifique de référence — v1.0**  
**Statut :** conception à implémenter et à valider, aucun résultat expérimental acquis.  
**Projet :** Master 2 IA — système de recommandation séquentielle de vidéos courtes.  
**Nom du modèle proposé :** AHSA-CQL — *Adaptive Hierarchical Saturation-Aware Conservative Q-Learning*.  
**Application :** RecLab AI — Interactive Video Recommendation Research Lab.  
**Date de cadrage :** 22 décembre 2026.

> Ce document constitue le contrat d'implémentation. `AGENTS.md` fixe le mode de travail de Codex. Les décisions techniques sont des valeurs de départ modifiables si une justification, une expérience ou une contrainte matérielle l'exige. Toute modification de la méthodologie scientifique doit être documentée. Ne jamais inventer de résultats, de fichiers téléchargés, de performances ou de preuves d'originalité.

## Sommaire

1. Objectifs et périmètre
2. Contribution scientifique et état de l'art
3. Architecture d'ensemble
4. Données, préparation et protocole sans fuite
5. Architecture IA détaillée
6. Entraînement hors ligne
7. Évaluation et simulateurs
8. Stockage, base de données et modèle relationnel
9. Backend et API
10. Frontend et expérience interactive
11. Vidéos réelles et inférence Live Feed
12. Développement, sécurité, tests et livraison
13. Plan A à Z, priorités et définition de terminé
14. Article scientifique final et reproductibilité

---

## 1. Objectifs et périmètre

### 1.1 Problème

Les recommenders séquentiels qui visent la prochaine interaction peuvent privilégier la pertinence immédiate sans considérer la diversité d'une succession de recommandations. Une répétition peut être appréciée ou associée à une baisse de feedback ; il ne faut pas supposer qu'elle est systématiquement nuisible. Le but est d'étudier le compromis entre pertinence, engagement observé et diversification dans une session finie, sous contrôle de l'utilisateur.

### 1.2 Solution

Développer une plateforme web originale et professionnelle associant :

- **Moteur scientifique** : CQL discret, représentations sémantiques, deux échelles d'intérêts, module de dynamique d'exposition/saturation hiérarchique personnalisée (AHSA), récompense enrichie.
- **Research Lab** : analyse de KuaiRec, architecture interactive, entraînement, simulation reproductible, explication des scores, comparaison et ablations.
- **Live Video Feed** : véritables clips autorisés, lecture, scroll vertical, feedbacks explicites et implicites, recommandations calculées par un modèle chargé, visualisation en direct de l'état et des scores.
- **Infrastructure** : backend FastAPI, frontend React TypeScript, PostgreSQL transactionnel, DuckDB/Parquet analytique, artefacts PyTorch, jobs séparés, tests, Docker.
- **Livrable académique** : article de 12 pages maximum à produire une fois toutes les expériences disponibles, PDF + source LaTeX + bibliographie, en anglais académique sauf consigne du professeur.

### 1.3 Deux modes impérativement séparés

| Mode | Données | Finalité |
|---|---|---|
| **Research Mode** | KuaiRec : interactions et métadonnées originales, feedbacks historiques / prédits selon le simulateur | Résultats scientifiques reproductibles, comparaisons équitables, trajectoires de 20 décisions |
| **Live Feed Mode** | Catalogue propre de clips autorisés et interactions de démonstration consenties | Démonstration applicative et test exploratoire hors domaine |

KuaiRec ne distribue pas les fichiers vidéo MP4 originaux dans l'archive officielle. Ne jamais présenter un clip tiers comme une vidéo originale de KuaiRec ni lui associer un Watch Ratio historique fictif. En mode Research : fiche vidéo, titre/description, catégories originales (traduction affichable), scores et historique ; aucune obligation de lecteur de média. En Live : vrais médias et mesures de session réelles. Les résultats du Live Feed ne constituent pas une validation scientifique de KuaiRec.

Les utilisateurs doivent pouvoir arrêter, passer, masquer un thème, réinitialiser leurs préférences et effacer la session de démo. Pas de mécanisme visant à prolonger indéfiniment le visionnage. Le visionnage et la lassitude sont des **proxies comportementaux**, pas des mesures cliniques de satisfaction ou de fatigue.

### 1.4 Critères de réussite principaux

1. Une installation reproductible à partir du dépôt avec guide Windows/Linux et Docker Compose.
2. Un pipeline de données vérifié et un checkpoint CQL de référence ; un checkpoint AHSA-CQL utilisable.
3. Un protocole Research gelé avant test final, résultats réels, comparables et traçables.
4. Démonstration stable : nouvelle session → interaction → état actualisé → recommandation calculée → explication et persistance de l'événement.
5. Interface moderne, accessible, interactive, originale, responsive ; pas de contrôles factices ni de données de performance simulées non signalées.
6. Analyse de l'hypothèse de recherche, y compris les résultats négatifs et limites ; article scientifique final conditionné à la disponibilité des données réelles.

---

## 2. Contribution scientifique et état de l'art

### 2.1 Positionnement honnête

CQL, GRU/Transformer, embeddings textuels, gestion de la diversité, personnalisation de la saturation et décroissance temporelle existent déjà. AHSA-CQL est un **nom de travail pour notre adaptation proposée**, pas un modèle publié ni validé. Une simple combinaison des composants existants ne suffit pas à réclamer la nouveauté.

**Contribution centrale candidate (à confirmer)** : apprendre une dynamique temporelle d'exposition hiérarchique conditionnée par utilisateur et catégorie, avec partage de paramètres entre catégories parentes et enfants (partial pooling), puis injecter cette représentation et une pénalité comportementale calibrée dans une politique CQL discrète. Évaluer particulièrement le transfert aux catégories rares et le compromis pertinence/diversité à horizon fixe. Les temps de récupération estimés doivent être interprétés comme des paramètres prédictifs, pas comme une causalité prouvée.

### 2.2 Questions de recherche pré-spécifiées

- RQ1 : l'exposition hiérarchique améliore-t-elle la prédiction du feedback vs la similarité plate et les compteurs simples ?
- RQ2 : des constantes temporelles apprises par profil et catégorie améliorent-elles la prédiction selon les délais inter-expositions vs un coefficient global fixe ?
- RQ3 : le partage parent–enfant réduit-il l'erreur pour les catégories peu observées vs paramètres indépendants, à capacité comparable ?
- RQ4 : sur un environnement commun, AHSA-CQL préserve-t-il la pertinence et améliore-t-il la diversité / réduit-il la répétition excessive vs CQL et les baselines ?
- RQ5 : robustesse des résultats à la longueur de session, aux profils, aux seuils de session, aux simulateurs et aux catégories inconnues ?

Hypothèses à tester, non conclusions. Si l'effet estimé est faible, nul, contradictoire ou si la généralisation échoue, le rapport doit l'indiquer. Pas de revendication « state of the art », « first » ou « garantit » sans preuve et recherche de littérature complémentaire.

### 2.3 Bibliographie de départ (liens vérifiables ; relire les sources avant citation finale)

| Référence | Apport / implication |
|---|---|
| Kumar et al., *Conservative Q-Learning for Offline Reinforcement Learning*, NeurIPS 2020 — https://arxiv.org/abs/2006.04779 | Algorithme CQL existant. |
| Gao et al., *KuaiRec: A Fully-observed Dataset and Insights for Evaluating Recommender Systems*, CIKM 2022 — https://doi.org/10.1145/3511808.3557220 ; https://arxiv.org/abs/2202.10842 | Dataset et limites de l'évaluation sur logs. |
| Gao et al., *CIRS: Bursting Filter Bubbles by Counterfactual Interactive Recommender System*, ACM TOIS 2023 (préprint 2022) — https://doi.org/10.1145/3594871 ; https://arxiv.org/abs/2204.01266 ; https://github.com/chongminggao/CIRS-codes | Priorité de comparaison : surexposition, sensibilité individuelle, temps, KuaiRec et RL. Ne pas réinventer ni présenter ceci comme nouveau. |
| Li et al., *Modeling User Fatigue for Sequential Recommendation* (FRec), SIGIR 2024 — https://doi.org/10.1145/3626772.3657802 ; https://arxiv.org/abs/2405.11764 ; https://github.com/tsinghua-fib-lab/SIGIR24-FRec | Fatigue, fusion d'intérêts, apprentissage contrastif ; référence de modélisation du feedback. |
| Li et al., *FAN: Fatigue-Aware Network for Click-Through Rate Prediction in E-commerce Recommendation*, 2023 — https://arxiv.org/abs/2304.04529 | Fatigue par catégorie et différences entre catégories ; antériorité. |
| Song, Sahoo & Ofek, *When and How to Diversify—A Multicategory Utility Model for Personalized Content Recommendation*, 2019 — https://doi.org/10.1287/mnsc.2018.3127 | Saturation par catégorie et diversification selon l'individu. |
| Pike-Burke & Grünewälder, *Recovering Bandits*, NeurIPS 2019 — https://papers.nips.cc/paper_files/paper/2019/file/9a093d729036a5bd4736e03c5d634501-Paper.pdf | Récupération temporelle de récompenses ; antériorité. |
| Wang et al., *Sparks of Surprise: Multi-Objective Recommendations with Hierarchical Decision Transformers for Diversity, Novelty, and Serendipity*, CIKM 2024 — https://eprints.gla.ac.uk/330233/ | Objectifs multiples et hiérarchie de décisions. |
| Zhang et al., *ROLeR: Effective Reward Shaping in Offline Reinforcement Learning for Recommender Systems*, CIKM 2024 — https://arxiv.org/abs/2407.13163 ; https://github.com/ArronDZhang/ROLeR | Estimation de récompense et incertitude : étude complémentaire. |
| Hidasi et al., *Session-based Recommendations with Recurrent Neural Networks* — https://arxiv.org/abs/1511.06939 | GRU4Rec baseline. |
| Gao et al., *KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos* — https://arxiv.org/abs/2208.08696 ; https://kuairand.com/ | Évaluation supplémentaire éventuelle, signaux explicites et expositions randomisées, protocole distinct. |

**Trois publications récentes sélectionnées en décembre 2026, à conserver dans Related Work :**

1. Danhua Yan, *Deep reinforcement learning with adaptive time discounting for user engagement shift modeling in short format recommendation systems*, Scientific Reports, 21/12/2026 — https://doi.org/10.1038/s41598-026-84740-4 : actualisation temporelle adaptative, Actor-Critic, changement de comportement. Ne pas présenter notre tau comme une invention de gamma adaptatif.
2. Chenxu Li et al., *KuaiRecV2: Benchmarking Large-Scale Continual Learning for Diversified and Multi-task Recommendation*, prépublication 12/11/2026 — https://arxiv.org/abs/2611.16795 ; https://github.com/cxli2333/KuaiRecV2 : benchmark à grande échelle, diversité, apprentissage continu. Dataset distinct de KuaiRec 2.0, à traiter comme comparaison de contexte sauf réplication vérifiée. Ne pas confondre noms/versions.
3. Juan Di, *Long-term engagement-oriented short video recommendation via deep reinforcement learning*, Discover Artificial Intelligence, 26/09/2026 — https://doi.org/10.1007/s44163-026-02098-y : agent DQN, KuaiRec, récompenses immédiates et retardées. Référence récente directement proche du sujet.

Les dates et détails ci-dessus ont été repérés dans les sources ; vérifier accès, version publiée, auteurs, méthodologie et artefacts avant la bibliographie finale. Ne pas traiter les résultats d'articles sous autres données/splits comme nos résultats. Une comparaison expérimentale exige même catalogue, profils, environnement, métriques, seeds et budget ; si une réplication est impossible, comparaison qualitative clairement marquée.

**Action initiale de recherche** : créer `docs/literature_matrix.md` avec requêtes, dates, sources primaires, approches, datasets, définition de l'exposition, niveau hiérarchique, récupération, personnalisation, partage de paramètres, code, limites et différences réelles. Recherche ciblée (ex. « recommender user fatigue hierarchical taxonomy exposure recovery offline RL », CIRS, FRec, FAN, recovering bandits, CQL). Contrôler les travaux postérieurs et citations connexes ; ne pas affirmer une exhaustivité mondiale.

---

## 3. Architecture d'ensemble

```mermaid
flowchart TB
  K[KuaiRec: logs + metadata + taxonomy] --> P[Data audit and temporal preprocessing]
  P --> D[(Parquet / DuckDB)]
  D --> S[Supervised pretraining: item + dual-interest encoder]
  D --> H[Hierarchical exposure dynamics training]
  S --> F[State representation and candidate scorer]
  H --> F
  D --> T[Logged transitions]
  F --> T
  T --> C[Discrete CQL + target Q + adaptive shaped reward]
  C --> A[Versioned checkpoints and manifests]
  A --> I[FastAPI inference]
  D --> E[Independent Research simulator and evaluator]
  A --> E
  I --> L[Live Feed: licensed clips + feedback]
  E --> R[Research Lab: compare and explain]
  L --> B[(PostgreSQL: sessions + events)]
  R --> B
  M[Training worker + MLflow] --> A
  M --> B
```

La flèche du module appris vers les transitions signifie construction des caractéristiques/récompenses à partir des logs, non génération de nouvelles expériences avec le simulateur. Entraînement **model-free offline** initial ; simulateur externe réservé à l'évaluation. Si une variante model-based est testée, la séparer et l'étiqueter.

### 3.1 Stack cible

- Python 3.11/3.12 selon compatibilité réelle, PyTorch, NumPy, Polars/Pandas, DuckDB, PyArrow, sklearn, Sentence Transformers multilingue.
- FastAPI + Pydantic, SQLAlchemy 2.x, Alembic, PostgreSQL, Uvicorn.
- Frontend React, TypeScript strict, Vite, Tailwind CSS, composants accessibles type shadcn/ui, ECharts, React Flow.
- MLflow (tracking expérimental local, optionnel si l'outillage de démarrage est contraint), logs structurés JSONL + contrôles persistants en DB. Docker & Compose, CI GitLab ou GitHub Actions.
- Stockage local monté en dev : médias, artefacts, Parquet ; stockage objet compatible S3/MinIO optionnel et non bloquant.
- Pas de LLM à entraîner de zéro, pas de dépendance à un service d'IA payant pour fonctionner. Fixer les versions exactes après test et conserver lockfiles, pas de versions arbitraires dites « latest ».

### 3.2 Structure du dépôt recommandée

```text
RecLab-AI/
  PROJECT_SPEC.md
  AGENTS.md
  README.md
  .gitignore
  .env.example
  docker-compose.yml
  Makefile                       # ou scripts portables
  configs/
    data.yaml
    baseline.yaml
    ahsa_cql.yaml
    evaluation.yaml
    smoke.yaml
  data/                           # ignoré Git sauf README/manifests d'exemple
    raw/ processed/ embeddings/
  media/                          # clips autorisés montés; pas de gros binaires dans Git
    catalog.example.csv
  artifacts/                      # checkpoints, manifests, metrics, exports; ignoré Git
  ai_engine/
    pyproject.toml
    rec_lab/
      data/                       # audit, split, sessions, taxonomy, features, transitions
      models/                     # semantic, short_term, long_term, fusion, saturation, q_network
      training/                   # pretrain, saturation_train, cql_train, checkpoint
      baselines/
      reward.py
      simulator/
      evaluation/                 # metrics, compare, ablations, bootstrap, export
      inference/
      cli.py
    tests/
  backend/
    pyproject.toml
    app/
      main.py
      config.py
      db/ models/ schemas/ api/ services/ workers/
    alembic/
    tests/
  frontend/
    package.json
    src/
      app/ pages/ components/ features/ api/ charts/ styles/
    tests/
  scripts/                        # setup, download, benchmark, smoke, seed, restore
  docs/
    literature_matrix.md
    decisions.md
    progress.md
    data_dictionary.md
    evaluation_protocol.md
    architecture.md
    API.md
    demo.md
    paper/                        # manuscript + refs + figures/tables réelles
  .github/workflows/              # ou .gitlab-ci.yml selon dépôt
```

Schémas, contrats, interfaces métier et checkpoints doivent rester versionnés. Si le workspace contient déjà une structure, l'étendre plutôt que la recréer sans raison.

---

## 4. Données, préparation et protocole sans fuite

### 4.1 Sources officielles

- https://kuairec.com/
- https://github.com/chongminggao/KuaiRec
- https://zenodo.org/records/18164998 (archive et raw features)
- https://zenodo.org/records/18164998/files/KuaiRec.zip
- Fichiers supplémentaires du dépôt : `kuairec_caption_category.csv`, `video_raw_categories_multi.csv`, `user_features_raw.csv`.

Statistiques annoncées du jeu officiel : Big Matrix 7 176 utilisateurs, 10 728 vidéos, 12 530 806 lignes d'interactions, densité 16,3 % ; Small Matrix 1 411 utilisateurs, 3 327 vidéos, 4 676 570 interactions, densité 99,6 %. Les chiffres traités peuvent différer : publier les effectifs mesurés après nettoyage et split, avec explication.

Colonnes d'interactions officielles : `user_id`, `video_id`, `play_duration`, `video_duration` (millisecondes), `time`, `date`, `timestamp`, `watch_ratio`. La distribution ne fournit pas de like/click individuel équivalent à ceux de KuaiRand. Ne pas fabriquer de labels de click/like/abandon. Les compteurs globaux quotidiens s'ils existent ne sont pas des feedbacks individuels. Ne jamais lire un agrégat de la journée entière comme si connu avant l'événement.

### 4.2 Fichiers et rôles

| Fichier | Transformation |
|---|---|
| big_matrix.csv | Logs pour constitution de trajectoires, entraînement/validation/test temporels |
| small_matrix.csv | Feedbacks quasi denses pour évaluation Research ; ne pas optimiser sur labels de test |
| user_features.csv | Profil minimal, voir date de disponibilité ; privilégier historique comportemental |
| item_categories.csv | Tags, mapping multi-label et fallback |
| kuairec_caption_category.csv | Description textuelle (chinois), niveaux hiérarchiques simplifiés |
| video_raw_categories_multi.csv | Annotations détaillées : category_id, level, parent/root, confidence/prob, source |
| item_daily_features.csv | Optionnel, jointures as-of strictes / disponibilité documentée |
| user_features_raw.csv / social_network.csv | Optionnels, exclure données sensibles/non nécessaires de l'usage par défaut |

### 4.3 Audit et acquisition

- Script de download documenté (URL directe officielle, cache local, contrôles SHA-256 calculés/manifest et MD5 officiel si fourni, extraction sécurisée). En cas de réseau indisponible, afficher les liens et le chemin où poser l'archive ; lancer des tests sur fixture explicitement synthétique. Ne pas récupérer les clips Kuaishou par scraping ni inventer des accès.
- Inventorier les vrais chemins de l'archive, le schéma, versions, doublons exacts, répétitions authentiques, taux/types de valeurs manquantes, valeurs extrêmes, timestamps valides/ambigus, intervalles, ID overlaps, date de disponibilité des items/features, support des paires, distribution des catégories. Conserver un rapport JSON et Markdown; ne pas écraser raw.
- Vérifier alignement des IDs (la version 2.0 a réindexé des items), cardinalités, mapping, ratios de jointure et couverture de la taxonomie. En cas de divergence, arrêter les jointures ambiguës, signaler et définir un mapping vérifiable.
- Dédupliquer uniquement les doublons exacts justifiés ; ne pas effacer les vraies répétitions. Trajectoires utilisent timestamps valides ; exclure ou traiter explicitement les timestamps manquants/ambiguës, jamais inventer un ordre. Pour lookup Small Matrix sans timestamp, indiquer l'usage statique seulement. Durée vidéo >0, durée observée >=0 ; conserver raw ratio et ratio recalculé, tracer différences. Rapport des exclusions. Utiliser les conventions temporelles (UTC normalisé, unité ms/s vérifiée).
- Taxonomie : chemins root/parent/leaf, plusieurs annotations possibles, poids de confiance si cohérents, classe UNKNOWN à chaque niveau, masquer les niveaux absents. Vérifier acyclicité, clés stables par niveau, mapping des identifiants et des textes. Ne pas implémenter un arbre arbitraire en supposant les niveaux toujours complets. Encodeur/normalisation catégorie appris sur train uniquement ; métadonnées non disponibles à date considérées comme analyse rétrospective et rapportées en limite.
- Conserver tokens de texte original. Traductions optionnelles d'affichage, pas de génération d'un faux titre officiel. Ne pas utiliser données géographiques/démographiques brutes inutiles ; jamais profiler une vulnérabilité.

### 4.4 Partition et sessions

1. Auditer les périodes couvertes, recouvrements des matrices et ordre d'exposition avec timestamp. Définir et sauvegarder des bornes temporelles immuables.
2. Big Matrix : split chronologique global proposé 80/10/10 par temps (ou quantile de timestamps sans couper les ex-aequo ; publier les effectifs). Ne pas faire de split aléatoire de lignes. Historiques de validation/test n'incorporent que le passé autorisé ; pas de futur. Construire un test users/items distincts si réalisable, avec segments réservés et règle cold-start documentée. Répétitions réelles autorisées, mais rapporter recouvrement des paires et test de novelty distinct.
3. Small Matrix : réserve d'évaluation, avec utilisateurs de validation de politique/simulateur distincts des utilisateurs de test final lorsque la validation sur elle est indispensable. Sinon régler sur Big validation. Ne pas entraîner ou choisir les hyperparamètres sur les feedbacks finaux de Small Matrix. Si collecte non strictement postérieure, ne pas appeler cela prévision temporelle causale. Embargo / filtrage des événements d'entraînement postérieurs à l'instant évalué quand dates disponibles ; documenter le protocole. Ne jamais prétendre au hasard causal.
4. Sessions par utilisateur : écart d'inactivité initial 30 min (seuil heuristique ; sensibilité 15/60 min), segmentation au split. Historique long jusqu'à 100 événements passés, court 20, padding + mask. Travailler sur transitions de session de longueur max H=20, inclure index/temps restant lorsque utile. Une troncature expérimentale n'est pas forcément une vraie sortie. Distinguer terminal de tâche, session gap, truncation et fin de split. Ne pas bootstrap sur terminal d'horizon défini ; définir convention de troncature par config.
5. Les entrées de l'état avant a_t n'incluent ni son Watch Ratio, ni prochain item, ni durée réellement regardée de a_t. a_t peut utiliser métadonnées disponibles et durée nominale de la vidéo. s_{t+1} contient feedback observé et mise à jour d'exposition. En simulateur et feed, calculer le temps écoulé depuis une horloge cohérente ; en logs, seulement timestamps passés. Éviter de confondre un pas et une minute.
6. Scalers, percentiles, vocabulary, normalisations, encodeurs/apprentissages et agrégats de popularité : train uniquement. En phase validation/test, utiliser version figée. Assertions de non-fuite dans tests.

### 4.5 Stockage analytique

```text
data/processed/
  users.parquet
  items.parquet
  taxonomy.parquet
  item_category_paths.parquet
  interactions/train/*.parquet
  interactions/val/*.parquet
  interactions/test/*.parquet
  interactions/small_eval/*.parquet
  sessions/*.parquet
  transitions/*.parquet
  audit.json
  split_manifest.json
  feature_manifest.json
```

Transition conceptuelle : (user_id, state_history_indices, action_id, timestamp, observed_watch_ratio, next_history_indices, episode_id, step, terminal, truncated). Exposition et reward précomputables seulement avec l'historique autorisé et module appris figé. Stocker références d'indices + offsets/masks, pas une duplication de millions de séquences de 100 embeddings. DataLoader/Arrow en streaming ou mmap, chunking, cache vérifié. Fixture déterministe distincte, utilisable CPU hors réseau. Rapports dataset avec provenance et effectifs effectivement utilisés.

---

## 5. Architecture IA détaillée

### 5.1 Décisions centrales

- Action discrète : choisir un item. **Pas d'Actor séparé obligatoire** ; réseau Q + réseau cible, politique greedy ou stochastique documentée.
- Q(s,a) utilise caractéristiques candidates et contexte, pas exclusivement un tableau Q indexé par ID. Cela facilite le test de nouvelles vidéos ; aucune garantie de généralisation. Version ID-free ou ID dropout/UNKNOWN entraîné dès le départ pour Live. Garder comparaison ID-only.
- CQL initial model-free apprend à partir des transitions observées, pas d'interactions production.
- Uncertainty-aware ensemble optionnel seulement si core termine, mesurer impact et coût plutôt que multiplier les modules.

### 5.2 Semantic Encoder

- Texte : encodeur Sentence Transformer multilingue préentraîné, gelé initialement et batché; modèle exact et licence à enregistrer, accès approuvé. Cache embeddings `float32/float16` (mesurer précision), ID de modèle/hash; pour fixture, encoder déterministe local distinct étiqueté.
- Catégories : embeddings multi-niveaux / multi-label, pondération par confiance validée, fallback UNKNOWN.
- Numériques : durée nominale, caractéristiques accessibles à la décision.
- Embedding e_a = projection MLP de [text embedding, category embeddings, numeric features, optional ID embedding] vers d=128 (config). Geler base textuelle, entraîner projection. Normaliser si utilisé pour cosinus.
- Nouveaux items : calcul à partir de leurs métadonnées ; mapper de véritables catégories de demo au vocabulaire connu ou UNKNOWN, jamais faux ID KuaiRec. Pour items inconnus, ne pas supposer que CQL est fiable hors distribution.

### 5.3 Dual-Interest Encoder

- Tokens d'historique : e_v + embedding Watch Ratio **passé** (observé/normalisé) + position et time gap + mask.
- Mémoire longue : pooling masqué pondéré par temps ou GRU sur historique jusqu'à 100 interactions, avec abstraction de préférences.
- Mémoire courte : GRU ou Transformer causal, 2 blocs/4 heads, d=128, 20 interactions. Mask padding et causalité. GPU si disponible.
- Fusion : g_t = sigmoid(MLP([z_short,z_long,available_context])), z_t = g_t*z_short + (1-g_t)*z_long, puis contexte (budget restant, temps, paramètres de diversité, exposition si nécessaire).
- Profil nouveau : historique vide → embedding global et/ou thèmes sélectionnés explicitement, pas de profil démographique imposé. Gate lisible mais pas preuve causale de décision.
- Sorties : état z_t et embedding item ; head supervisé prédiction du prochain item + head watch ratio. Le head de préférence base est comparé à la version saturation.

### 5.4 AHSA — contribution principale

**Objectif :** représenter et apprendre le lien entre l'exposition passée à un chemin thématique et le feedback futur, avec des constantes de décroissance personnalisées, partage hiérarchique pour catégories rares. Ne pas interpréter automatiquement cela comme fatigue réelle.

Définir w_l(a,c) = poids (normalisé) de présence du noeud c dans les annotations de l'item a au niveau l (racine, milieu, feuille). Si aucune annotation disponible, masque UNKNOWN ; évite de compter artificiellement une catégorie inconnue comme similaire.

Pour chaque utilisateur u et noeud c, conserver un compteur E et timestamp dernier update. Avant action a_t :
```text
E^-_(u,c,t) = E^+_(u,c,t-1) * exp(- max(0,t - t_prev)/tau_(u,c))
E^+_(u,c,t) = E^-_(u,c,t) + w_level(a_t,c)
```
Unités temps explicites : secondes. État pré-action utilise E^- ; mise à jour après exposition précédente, le feedback courant est fourni uniquement après décision. Récurrence lazy sur noeuds concernés ou historique tronqué causal H_exp (documenter compromis et ablation). Entre sessions, définir reset ou decay selon configuration, pas de réinitialisation cachée. Fraction d'exposition bornée E_b = 1-exp(-E^-). Pour une candidate, vecteur par niveau : E_l(s,a) = combinaison pondérée de ses noeuds E_b. Tous les calculs doivent fonctionner avec multi-label et niveaux manquants.

**Constante de récupération personnalisée et parent-child sharing :**
```text
log_tau(u,c) = theta_global + user_effect(z_past)
              + sum(delta_node for node in valid_path(c))
              + dot(project_user(z_past), category_embedding(c))
tau = exp(clamp(log_tau, log(tau_min), log(tau_max)))
```
Bornes config initiales d'expérience, par exemple 15 s à 3600 s (à sélectionner via validation, en cohérence avec historique et resolution timestamps). Pénalité L2/partial pooling sur incréments enfant, pondérée par support d'entraînement (plus de shrinkage pour données rares, valider); paramètres de parents partagés, catégories inconnues via parent connu ou global. Effet utilisateur dérivé du passé, pas besoin d'un ID appris pour cold-start. En production, ne pas changer tau rétroactivement sans définir convention ; soit modèle par session figé/paramètres appris sur historique de début, soit recomputation causale de la fenêtre bornée pour candidate si tau dépend du nouveau contexte. Documenter coût et cohérence training/inférence. Version initiale recommandée : tau calculé à partir du profil historique connu au début de la fenêtre/session, puis fixé sur cette fenêtre.

**Head de feedback interprétable :**
```text
p0(s,a) = sigmoid(h(z_s, e_a))
b_l(s,a) = softplus(MLP_l(z_s,e_a))       # bornes/stabilité à définir
w_hat(s,a,E) = sigmoid(h(z_s,e_a) - sum_l b_l(s,a)*E_l(s,a))
F(s,a) = max(0, p0(s,a) - w_hat(s,a,E))
```
p0 et F sont des estimations, pas des labels observés ni un véritable contrefactuel causal. Sensibilité b peut tendre vers zéro; un modèle monotone négatif est une hypothèse à tester, pas règle générale de comportement. Comparer head libre (effets signés) ou sans exposition ; si relation réelle positive/nulle pour certains groupes, rapporter et ne pas forcer une conclusion. Pré-entraîner h sur données historiques (inclure analyse faible exposition), calibrer, geler temporairement/regulariser lors de l'apprentissage de tau/b. Ne pas interpréter des paramètres non identifiables si manque de variation délai/exposition. Analyser dispersion par catégorie et intervalles; limiter calcul à des supports suffisants.

**Loss du module :** Huber/MSE contre Watch Ratio normalisé observé + shrinkage hiérarchique (et éventuelle stabilité). Pas de labels de fatigue fabriqués ; si augmentations synthétiques, option/ablation distincte clairement indiquée. Comparer prédictif sur test historique stratifié par niveau, délai, support et groupes d'utilisateurs. Geler version finale avant formation du CQL. Ajouter attribution du score par niveau (ex. b_l E_l, différences du head, signaler non causal).

### 5.5 Récompense et état MDP

- s_t = (z_t, historique/récompenses passées, exposition et contexte/temps, budget de session).
- a_t = vidéo candidate autorisée; masque catalogue et contenu bloqué/répété selon règle commune. Chaque action logged doit être dans le masque lors du learning.
- r_t calculé avec le feedback **observé** w_t dans les logs et caractéristiques figées pré-action :
```text
w_tilde = clip(watch_ratio / max(q95_train_by_duration_bucket, eps), 0, 1)
D_t = p0(s,a) * (1 - max_similarity_to_recent(s,a))
r_t = w_tilde + lambda_u * D_t - beta * F(s,a)
```
Quantile train par bucket de durée : fallback global si faible support, contrôler outliers, publier ratio brut et normalisé séparés, versionner buckets. D_t borné [0,1] (similarité cosinus remise à l'échelle ou Jaccard), sans bonus pour non-pertinence. Paramètres baselines/ablation : lambda=beta=0, lambda fixe, F plat, F hiérarchique, tau fixe, tau personnalisé sans partage, complet. lambda_u option adaptative bornée déterminée par profil passé/entropie de catégories ou préférence explicite, gelée par règle calibrée validation ; beta fixe réglée validation initialement. Ne jamais modifier les coefficients après test pour améliorer les résultats artificiellement. Si une préférence explicite peut changer en Live, choisir variantes entraînées ou conditionner le modèle sur lambda (ne pas accepter slider trompeur).
- Préoccupation double comptage : w_tilde reflète déjà le comportement, pénaliser F peut surcorriger, tester beta=0 et analyser le compromis. Les métriques primaires communes n'utilisent jamais exclusivement la récompense façonnée du modèle.
- gamma initial 0,95, H=20 en Research ; horizon de 5/10/50 en stress test. Ne pas promettre rétention à plusieurs semaines. Inclure step restant et durée ; conserver possibilité d'arrêt volontaire.

### 5.6 Réseau Q et CQL discret

Architecture candidate-conditioned : Q_theta(s,a) = score(z_s, e_a, exposition candidate si retenue). Préférer score bilinéaire/deux tours vectorisé plus petit terme d'exposition, ou MLP batched/chunké. Eviter d'instancier batch x catalogue x dimension énorme à chaque pas. Full catalogue (3 327 / 10 728 selon mask) pour une loss exacte si ressources le permettent; sinon échantillonnage/candidate retrieval documenté (inclure logged action, mesure recall du retriever, approximation explicitée). Même catalogue/masks par modèle lors de comparaison. Ne pas utiliser labels futurs pour sélectionner les candidats; gérer item indisponible/blocage. Si masque de paires Small Matrix manquantes utilisé, le déclarer comme catalogue commun de benchmark et rapporter couverture.

Double DQN style target :
```text
a_star = argmax_{a' valid} Q_online(s_next, a')
y = r + gamma*(1-terminal)*Q_target(s_next,a_star)
L_TD = huber(Q_online(s,a_logged), stopgrad(y))
L_cons = logsumexp_{a valid}(Q_online(s,a)) - Q_online(s,a_logged)
L_CQL = mean(L_TD) + alpha*mean(L_cons)
```
Réseau cible mis à jour avec Polyak (ex. 0.005) ou intervalle hard, pas les deux dans une expérience non documentée. Stabilité : logsumexp flottant stable, grad clip, masks -inf avant max/logsumexp, traiter aucune action valide/terminal proprement, detach target. Test numérique manuel sur petit batch; alpha>=0. Politique évaluation greedy et tie-breaking seedé. Ne pas confondre le coefficient alpha conservateur avec beta de la récompense ni tau de récupération.

---

## 6. Entraînement hors ligne

### 6.1 Phases et contrôles

A. Cache embeddings textuels et catégories.  
B. Pré-entraînement supervisé next-item + watch head : CE catalogue/negative sampling explicité + eta Huber sur feedback logged, historiques masqués, early stopping validation, sauvegarde.  
C. Apprentissage AHSA (heads exposition/temps/partage), évaluer prediction error et calibration vs head sans exposition/flat. Geler AHSA puis calculer reward et features sur logs autorisés.  
D. Fine-tuning du réseau état/Q (geler puis éventuellement affiner l'encodeur sous config; ne pas muter le module qui définit la récompense). Entraîner CQL uniquement logged transitions.  
E. Sélection du meilleur checkpoint via critère préspécifié sur validation; ne pas regarder test; exécuter test final puis exporter.  
F. Comparaisons et ablations mêmes budgets, seeds, partitions, masques; garder résultats négatifs.

### 6.2 Valeurs de départ (configuration, pas résultats)

| Paramètre | Défaut expérimental proposé |
|---|---|
| d | 128 |
| heads / blocks | 4 / 2 |
| short / long | 20 / 100 |
| horizon | 20 |
| inactivity gap | 30 min, test 15/60 |
| batch size | 256 (adapter mémoire) |
| optimizer | AdamW |
| LR | 1e-4 CQL, validation pour les autres étapes |
| gamma | 0.95 |
| alpha CQL | grille 0.1, 0.5, 1.0 ; baseline alpha=0 pour contrôle non conservateur |
| beta / lambda | grille bornée à définir avant test selon échelle r, commencer zéro et petites valeurs |
| epochs | smoke 1 ; pilote 5–10 ; early stopping, budget final déterminé par benchmark |
| seeds | au moins 3 pour principaux modèles, idéalement 5 si budget |
| dtype/device | auto CPU/CUDA, AMP optionnel et validé |

### 6.3 Temps et ressources

Ne pas donner de temps d'entraînement mesuré sans exécution. Développement en étapes : fixture/10k, 100k, 1M, puis dataset complet. Mesurer temps par batch après warmup (ex. 100–1000 batches), peak RAM/VRAM, temps de validation, échantillonnage candidat et I/O. Estimer `ceil(N/B)*time_per_batch*epochs` plus overhead. Sur 10M et batch 256, un batch à 25–100 ms donne théoriquement ~2.7–10.9h pour 10 epochs, hors autres étapes ; ce n'est PAS une mesure matérielle. Budgeter plusieurs seeds et ablations ; demander matériel/disponibilité si besoin, pas d'achat/crédits/GPU payant sans accord. Si GPU indisponible, smoke CPU, réduire d/échantillon pour validation technique et annoncer limites. Ne pas bloquer le frontend en attendant la recherche lourde.

### 6.4 Checkpoints et reprise

`artifacts/runs/<run_id>/{config.yaml,manifest.json,logs.jsonl,metrics.parquet,checkpoint_best.pt,checkpoint_last.pt,summary.json}` et exports agrégés.

Manifeste : version code/commit, split/data hash, encoders/text model, mapping item/taxonomie, normalisation, hyperparamètres, seeds, hardware, durées, versions, critère checkpoint, mode fixture/reel, catalogue/masques. Sauver poids + optimiseur/scheduler/epoch/RNG pour reprise, state_dict portable pour serving. Charger seulement des artefacts de confiance, validation schéma/version et device. Ne jamais redémarrer training à chaque interaction : inference `model.eval()` + no_grad/inference_mode, update état d'utilisateur uniquement. Réentraînement versionné lorsque changement de données/config, agendé par responsable et évalué avant promotion. Checkpoints initialisés/aléatoires ne sont pas « entraînés ».

### 6.5 Baselines

- Popularity train-only.
- Greedy Watch Ratio avec même encodeur supervisé : vérifie l'apport RL par rapport à immédiat.
- GRU4Rec, SASRec (séquentiels supervisés, inputs et ranking communs).
- DQN-style offline non conservateur (alpha=0, contrôle), CQL standard (mêmes features/architecture, reward de base ; pas saturation).
- CIRS (réplication via code officiel et environnement commun si faisable) : ne pas substituer une version non équivalente sans label; si portage, tracer différences.
- FRec (code original peut nécessiter TensorFlow et ancien environnement) : comparaison de prediction/pointwise ranking sur données compatibles ou reproduction documentée ; ne pas prétendre que FRec est un agent CQL.
- FAN/ROLeR et autres travaux : qualitatif et expérimental seulement si budget et protocole compatible.
- Ordre MVP : Popularity, greedy, CQL, AHSA-CQL; ensuite GRU4Rec, SASRec, contrôles DQN, CIRS et FRec selon faisabilité scientifique. L'article doit expliciter tout écart, et privilégier la comparaison aux antériorités proches.

## 7. Évaluation et simulateurs

### 7.1 Deux évaluateurs indépendants

**Historical Replay / KuaiEnv-like** : feedback observé pour paire u–v dans Small Matrix, après choix de l'agent. Matrice utilisée exclusivement par évaluateur, pas accessible à politique ni aux features de sélection. Lookup statique ne reproduit PAS effet de l'ordre ou du délai ; ne pas affirmer mesurer une causalité/rétention. Pour paire absente (peut correspondre à blocage), ne pas convertir en récompense zéro inventée. Politique de support commune annoncée (masque d'items non évaluables, ou politique de manquants avec couverture/erreur séparée). Interdire les replays d'items déjà choisis si règle commune de tâche sans remplacement. Même historique initial. Simuler 20 décisions ou catalogue épuisé/arrêt autorisé. Tracer source de chaque score (observé, prédit, indisponible).

**Contextual Simulator** : tête feedback indépendante (GRU/MLP/sequence surrogate) entraînée sur Big train, sélection Big validation, test historique et test stratifié par délai/exposition. Ne pas réutiliser le module de saturation optimisé par AHSA comme juge de sa performance. Calibration, MAE/RMSE, comparaison à modèle statique, prédictions et incertitude. Utiliser temps simulé explicite (durée observée/réponse simulée + inter-gap défini, pas timestamp futur réel inaccessible), signaler hypothèses. Geler avant comparer les politiques. Stress test avec différentes hypothèses et éventuellement scénarios semi-synthétiques explicitement séparés, jamais résultats « réels ». Pas de règle d'abandon tautologique favorisant le modèle qui pénalise précisément ce critère. Ne pas déclarer une rétention à long terme véritable.

Interface commune `reset(user, history, seed, horizon, mode)`, `step(action)` → next_state, feedback, terminal/truncated, diagnostics. Si Gymnasium utilisé : respect contract reset/step. Traces JSONL/Parquet; assert déterminisme même seed + actions. Plans de test séparés des actions Live.

### 7.2 Métriques principales communes

- Watch Ratio brut moyen et calibré moyen (rapport par session / utilisateur, pas simple poids par nombre de lignes), retour cumulé brut à horizon fixe (discounted et non), diversité ILD avec similarité externe commune, coverage du catalogue, distance distributionnelle catégories, répétition par niveau (part de paires / proportions de thèmes successifs), concentration/entropie, taux de répétition d'items ; documenter dénominateurs, horizon et cas sans données.
- Recall@K, NDCG@K, HR@K (K=5,10,20), sur protocole next-item historique ou ranking d'interactions pertinentes si threshold de pertinence train défini. Ne pas mélanger directement métriques top-K et qualité d'une trajectoire. Candidate masks/sampling identiques.
- **Test du module AHSA** : MAE/RMSE Watch Ratio normalisé, calibration, performance par quantile de support user-category (threshold défini train), par temps depuis dernière exposition et profondeur du chemin. Vérifier généralisation aux catégories rares / nouvelles (separation des interactions et entrées, catégories parentes connues), compare sans partage à paramétrage/capacité équivalente. Si données insuffisantes, le noter et remplacer revendication ambitieuse par preuve limitée.
- Temps preprocessing/entraînement, peak memory, latency p50/p95 inference (warm et cold), taille checkpoint, coverage actions invalides, coûts candidats.
- Rendre les intervalles de confiance par bootstrap apparié au niveau utilisateur/session (tenir compte de la dépendance intra-utilisateur), moyenne +/- écart-type sur seeds, écart absolu/relatif avec dénominateur documenté. Pas de métrique de saturation « prouvée » uniquement par le F_t que nous avons nous-mêmes pénalisé. Rapporter les métriques indépendantes. Comparer retour commun non shaped et diversité; définir en validation un seuil de non-infériorité raisonnable si nécessaire, avant test, pas de marge choisie post hoc. Utiliser Pareto trade-offs si approprié.

### 7.3 Matrice d'expériences

| ID | Variante |
|---|---|
| E0 | Popularity / greedy watch predictor / GRU4Rec / SASRec |
| E1 | DQN-style offline (alpha=0) et CQL reward de base |
| E2 | CQL + dual encoder + semantic, sans F ni bonus |
| E3 | CQL + diversité seule (contrôle beta=0) |
| E4 | CQL + exposition/saturation plate et tau fixe |
| E5 | CQL + hiérarchie, tau global fixe |
| E6 | CQL + tau personnalisé, paramètres indépendants |
| E7 | AHSA-CQL complet : tau profil/catégorie, partial pooling, reward |
| E8 | AHSA-CQL sans pénalité F mais représentation d'exposition |
| E9 | CIRS / FRec selon protocoles comparables et budget, autres références si faisables |

Même seeds/splits et paramètres d'entraînement équitables, budgets calibrés. Ablation isolée, pas plusieurs changements simultanés pour une conclusion causale. Contrôle capacité/param count. Évaluer sur mêmes profils initialisés, catalogue, horizon et scénarios. Reporter budget et impossibilités. Stocker résultats bruts par user/session/seed, agrégations par script, tableaux CSV, plots SVG/PDF. Ne pas copier des valeurs d'article comme résultats recalculés.

**Fichier `docs/evaluation_protocol.md`** à geler (commit/tag/hash) avant lecture test final : hypotheses, metrics primaires, masks, candidate retrieval, thresholds, horizons, splits, seeds, selection checkpoint, ablations, hypotheses simulateur et analyses statistiques.

---

## 8. Stockage et base de données

### 8.1 Choix

- PostgreSQL : données transactionnelles et application, références vers artefacts.
- DuckDB + Parquet : statistiques, interactions et trajectoires KuaiRec (pas de copie des 12M lignes dans Postgres, pas de route qui charge tout en mémoire).
- Volume local/media ou objet storage optionnel : fichiers MP4/audio autorisés, thumbnails, checkpoints/plots. Stocker chemins relatifs/URI approuvés + checksum, métadonnées et manifeste, jamais les vidéos originales supposées de KuaiRec.
- MLflow ou manifests/JSONL comme suivi expérimental, agrégats référencés dans Postgres. Éviter double source de vérité : artefact CSV/Parquet immutable pour mesures détaillées, DB pour index/métadonnées/agrégats.

### 8.2 Schéma relationnel de référence (MCD/MLD à formaliser via migrations)

Types SQL à adapter (UUID PK ou BIGSERIAL cohérent, timestamptz UTC, JSONB pour config/détails versionnés, enums/check constraints). Tous les IDs de demo distincts des IDs KuaiRec; namespace explicite.

| Table | Clés / champs minimum | Contraintes |
|---|---|---|
| accounts | id PK, email nullable unique, password_hash nullable, role, created_at | mode local démo anonyme possible; pas d'identifiants en clair |
| demo_videos | id PK, title, description, category_paths JSONB, duration_ms, storage_key, thumbnail_key, source_url, author, license_name/url, rights_verified_at, status, sha256, created_at | source/licence obligatoire pour publication du clip; duration positive; storage_key relatif validé |
| video_embeddings | id PK, demo_video_id FK, encoder_version, taxonomy_version, artifact_key ou vector_ref, created_at | unique (video, encoder_version, taxonomy_version) |
| models | id PK, name, architecture, version, status, feature_contract_version, config_hash, created_at | unique (name, version); statuses planned/trained/validated/archived, promotion explicite |
| training_runs | id PK, model_id FK, status, config JSONB, seed, dataset_manifest_hash, started_at, finished_at, progress, artifact_key, error_summary | statuses queued/running/completed/failed/cancelled; pas de completed sans artefacts |
| training_metrics | id PK, run_id FK, split, step, epoch, name, value, recorded_at | unique (run,split,step,name); finite, batch ingestion |
| checkpoints | id PK, run_id FK, path/key, sha256, epoch, metric_name, metric_value, is_best, created_at | uniquement checkpoint validé compatible, pas upload arbitrary executable |
| live_sessions | id PK, account_id FK nullable, model_id FK nullable, model_version, initial_preferences JSONB, started_at, ended_at, consent_version/null, status, state_version, expires_at | isolation par session et consentement pour collecte; possibilité effacer/reset |
| live_interactions | id PK, live_session_id FK, recommendation_id optional FK, demo_video_id FK, event_id UUID, event_type, event_time, active_watch_ms, duration_ms, raw_watch_ratio, feedback JSONB | idempotency unique (session,event_id); nonnegative; time server et client distingués; pas de raw PII inutile |
| simulations | id PK, model_id FK, dataset_version, mode, kuai_user_ref, current_step, horizon, seed, config JSONB, status, started_at, state_version | mode historique/contextuel/synthétique, namespace Research |
| recommendations | id PK, live_session_id FK nullable, simulation_id FK nullable, step, candidate_namespace, candidate_ref, candidate_demo_id nullable, model_version, score_q nullable, predicted_watch nullable, diversity nullable, predicted_saturation nullable, reason_codes JSONB, provenance, selected_at | EXACTEMENT un parent; unique (session,step) par namespace, concurrence contrôlée; valeurs absentes null et non 0 |
| saturation_scores | id PK, recommendation_id FK, category_level, category_ref, exposure, tau_seconds nullable, coefficient nullable, contribution nullable | Vecteurs diagnostiques, unités, source; ne pas exposer introspection fictive |
| evaluation_runs | id PK, protocol_hash, model_id FK, split, simulator, seed, config JSONB, status, trace_artifact, started_at, finished_at | mode réel/synthétique; protocole immuable |
| evaluation_results | id PK, evaluation_run_id FK, metric_name, metric_value nullable, lower_ci nullable, upper_ci nullable, n nullable, unit, group_key | metric undefined -> null avec raison; idem artefacts |
| app_settings / audit_events (optionnel) | id, clé, valeurs non sensibles, created_at | jamais secrets/PII dans logs |

Relations : model 1:N runs/evaluations/simulations; run 1:N training_metrics/checkpoints; account 1:N sessions (nullable pour démo) ; session 1:N interactions/recommendations ; simulation 1:N recommendations ; recommendation 1:N saturation_scores ; evaluation_run 1:N evaluation_results ; demo_video 1:N embeddings/interactions. Indexes sur timestamps, FKs, status, event_id, run/step, session/step. Transactionner appending interaction/recommendation, optimistic locking `state_version` ou verrous, éviter double step. Politique de cascade pour sessions de démo supprimables ; ne pas supprimer artefacts scientifiques sans demande.

Dessiner l'ER et le dictionnaire exact dans `docs/data_dictionary.md`. Alembic migrations versionnées + upgrade/downgrade-dev (jamais drop production sans autorisation) + idempotent seed fixture. Développer avec PostgreSQL local ; SQLite uniquement tests isolés si compatible, pas substitut final. Requêtes DuckDB paramétrées, contrôle de pagination / filtre, gestion readonly et whitelist fichier/colonne.

---

## 9. Backend FastAPI et API

### 9.1 Couches

Routers (validation et auth éventuelle) → services métier → repositories PostgreSQL/DuckDB → moteur inference/simulateur/worker. Dépendances injectables pour tests. Pydantic models type-safe, OpenAPI, erreurs JSON structurées, timestamps UTC, pagination stable, timeouts, request IDs, auth si expose au réseau. CORS limité aux origins configurées. Pas de fuite de chemin absolu, de token ou secrets dans JSON/logs.

Service inference charge une fois le checkpoint compatible au démarrage/lazy load cache versionné, vérifie manifest, `eval()` et inference_mode, threadpool/process pour calcul bloquant. Service prépare candidats, calcule scores batched, masque, persiste décision/feedback, retourne diagnostics **mesurés**. En absence checkpoint : status not trained + message clair; baseline autorisée ou fixture distinguée, pas fake AHSA. State serializable/reconstructible via événements; assumer run mono-instance si pas de queue distribuée; expliciter limites.

Training worker dans processus/service séparé, utilise jobs persistants DB (ou queue robuste Redis/RQ si nécessaire avec compose et documentation). Progression réelle : started, epochs/batches, metrics, logs résumé, failed causes, cancel coopératif et sauvegarde compatible. Respect ressources : un job GPU à la fois par défaut. Lancer des configurations validées, pas de shell arbitraire par API. SSE (`text/event-stream`, heartbeat, reconnexion) pour suivi, polling fallback. Websocket facultatif. Validation et évaluation lourde aussi en job; aucun calcul long bloquant les requêtes. Secure paths et lecture des artefacts pré-approuvés.

### 9.2 Endpoints de référence (versionner sous /api/v1)

| Méthode / route | Payload/retour essentiel |
|---|---|
| GET /health | statut service, DB/engine readiness, version non sensible |
| GET /api/v1/dataset/stats?split=... | source/mode, effectifs, missing, dates, distribution, freshness |
| GET /api/v1/dataset/items?search=&category=&cursor=&limit= | fiches paginées + catégories |
| GET /api/v1/dataset/users?cursor=&limit= | IDs anonymisés et agrégats, pas données raw sensibles |
| GET /api/v1/dataset/users/{id}/history | historique autorisé et feedback observé, pagination |
| GET /api/v1/models | versions, état, checkpoint readiness, capacités, provenance |
| GET /api/v1/models/{id}/architecture | graphe, fichiers/classes, shapes, params quand mesurés, méthode |
| GET /api/v1/videos | catalogue de demo playable autorisé, URLs médias contrôlées |
| POST /api/v1/feed/session | model_version, preferences, consent; crée session, TTL et premier candidat ou disponibilité |
| POST /api/v1/feed/{id}/feedback | event_id, recommendation_id, watch_ms, duration_ms, feedback, timestamp, state_version; idempotent, nouvel état |
| POST /api/v1/feed/{id}/next | state_version, client_request_id; retourne recommandation unique après feedback précédent ou règle skip explicite |
| GET /api/v1/feed/{id}/state | résumé mémoire, exposition et décisions, provenance |
| POST /api/v1/feed/{id}/end | termine session volontaire |
| DELETE /api/v1/feed/{id} | effacement des sessions démo autorisées (confirmation UI) |
| POST /api/v1/training/start | modèle/config presets bornés, split/seed; 202 run_id |
| GET /api/v1/training/{id} | status, progress réel, summary, checkpoints |
| GET /api/v1/training/{id}/metrics?cursor=&name= | séries mesurées |
| GET /api/v1/training/{id}/events | SSE métriques/progress réels |
| POST /api/v1/training/{id}/cancel | annulation contrôlée |
| POST /api/v1/simulations | user, checkpoint(s), horizon, seed, mode, scenario ; crée comparatif |
| POST /api/v1/simulations/{id}/step | state_version ; avance toutes les politiques du comparatif sur leur propre état, init commune |
| POST /api/v1/simulations/{id}/run | exécuter jusqu'à horizon en job, cancel |
| GET /api/v1/simulations/{id} | traces, comparaisons, feedback source, step/horizon |
| GET /api/v1/recommendations/{id}/explanation | valeur Q, predicted watch, niveau de saturation, contributions disponibles, alternatives |
| POST /api/v1/evaluation/start | config/protocole autorisé, modèle(s), seed(s), split ; 202 job |
| GET /api/v1/evaluation/compare | agrégats, CI, delta, n, seed/protocole et sources |
| GET /api/v1/evaluation/export | CSV/JSON réels ou réponse vide justifiée |

Codes HTTP pertinents : 400/422 validation, 403/404, 409 version concurrente ou état incompatible, 503 modèle absent, 429 limites ressources, 202 job. Erreurs structurées `{code,message,details?,request_id}`. Aucun score d'un modèle non exécuté.

Exemple réponse (schéma, valeurs fictives SANS usage production) :
```json
{
  "recommendation_id": "demo-reference",
  "session_id": "session-reference",
  "step": 1,
  "item": {"namespace": "live", "id": "clip_001", "title": "Training in the park", "category_paths": [["Sport", "Football"]], "media_url": "/media/clip_001.mp4"},
  "scores": {"q_value": null, "predicted_watch_ratio": null, "diversity": null, "estimated_saturation": null},
  "exposure": [],
  "provenance": {"mode": "live", "model_version": null, "source": "example_schema_only"},
  "state_version": 1
}
```
UI n'affiche pas 0 si valeur null. Une Q-value n'est pas une probabilité/percentage; indiquer son unité estimée de retour. Les raisons décrivent les contributions calculées ou des diagnostics, pas une relation causale ni des pensées prêtées à l'utilisateur. Alternatives classées selon sorties du modèle, masquées si non disponibles.

---

## 10. Frontend moderne et expérience interactive

### 10.1 Direction design

**Nom : RecLab AI.** Application originale, pas copie visuellement indistinguable d'une plateforme existante. UI premium de laboratoire : thème sombre ardoise/navy (ex. #0B1120, panels #151E32), accents indigo (#6366F1), teal pour métriques positives, ambre pour incertitude, rouge réservé aux risques/erreurs. Variables de thème + mode clair facultatif, contraste accessible, typographie claire (Inter ou system), espaces cohérents, sections lisibles. Éviter décorations inutiles et promesses visuelles trompeuses.

Desktop : sidebar navigation repliable, topbar avec projet/model version/mode, main canvas, panneaux d'inspection. Mobile : navigation compacte, feed pleine largeur, diagnostics repliables. Toutes pages ont loading/empty/error/retry, navigation clavier, aria labels, reduced motion, pagination/virtualisation si besoin. Les actions de la UI doivent fonctionner avec API réelle ou mode fixture **explicitement marqué DEMO SYNTHÉTIQUE**, sans inventer outputs. Éviter 4 graphiques dupliquant même donnée. Format français principal, terminologie technique anglaise; labels i18n si temps.

### 10.2 Routing / huit pages

| Route | Page | Exigences et interactions |
|---|---|---|
| / | Overview | données mesurées : counts, versions modèles, jobs récents, carte architecture, statut validé; résultats uniquement issus d'expériences. Liens directs vers modules. |
| /feed | Live Video Feed | véritable lecteur vidéo vertical (voir §11), choix modèle/checkpoint prêt et préférences, session démarrage/arrêt/reset, feedback, historique récent, AI Inspector temps réel ; fallback transparent. |
| /dataset | Dataset Explorer | filtres split/temps/catégorie, recherche ID anonymisé, pagination, profils, histogramme Watch Ratio/durée, distrib catégories/hierarchie/temps, interactions, missing, audits et source. Pas de raw PII ni énorme payload. |
| /architecture | Model Architecture | diagramme React Flow navigable (zoom/pan), nodes inspectables, liens/entrées/sorties/shape/params mesurés, comparaison architecture base/AHSA, explication math en français; diagramme statique accessible. |
| /training | Training Center | sélection modèle, presets, config et budget, lancer/cancel, progression/job réel, loss TD/CQL, validation metrics, GPU/CPU si mesurés, logs, meilleur checkpoint, erreur/reprise; pas auto-training sur ouverture. |
| /simulation | Simulation Lab | sélection user test anonymisé, modèles prêts, seed, horizon, mode, historique initial commun. Step/Play/Pause/Reset/Run, timeline par politique, état et vidéo metadata, feedback source, courbe cumulée, métriques communes, export. Aucune animation n'invente des recommandations. |
| /explain | AI Explainability | sélection recommandation enregistrée, chemin taxonomy et exposition/temps par niveau, contribution à F, historique court/long + gate et candidates Q; graphique récupération issu du module ou sandbox pédagogique explicitement étiqueté. Contrôles de scénario ne modifient pas résultat enregistré. |
| /results | Research Results | filtres split/protocol/mode/seed/modèle, tableau mean/CI/n, ablation, trade-off pertinence/diversité, support catégories, latence, export CSV/plots, liens vers run/manifests. Si pas de résultats, état d'attente, jamais faux chiffres. |

### 10.3 Écrans prioritaires et UX

**Live Feed :** lecteur 9:16 en colonne centrale avec scroll vertical, controls discrets, un seul média actif ; à droite panel « AI Inspector » déroulable : modèle, namespace, step, watch mesuré précédent, short/long distribution, catégories hiérarchiques, risque estimé, Q, facteurs contribution, top candidates (si réellement calculés). Historique et raisons. Boutons J'aime, Pas intéressé, Sauvegarder, Son, Pause, Suivant, Terminer. Option mode normal (inspecteur masqué / préférence). Pas de faux score "95% satisfaction" ; predicted watch calibré et score saturé borné selon convention clairement nommée.

**Research Lab :** deux ou plusieurs colonnes de politiques, même profil/historique initial, déroulement synchrone en step mais état de chaque politique distinct, cartes metadata kuai (pas de clip fictif), charts cumulés observé/prédit, divergences, attribution. Navigation vers détail par décision et comparaison flat vs hierarchy. Traces réelles. Pour sandbox pédagogique, inputs comme compteur d'exposition ou tau calculent une courbe math; bandeau « démonstration synthétique, pas résultat entraîné », jamais mêlés aux bench.

**Architecture :** au clic sur node, panneau avec méthode, fiche I/O (dimension config et dimension mesurée lors du forward enregistré), version file/classes, rôle, loss, paramètres appris/fixes, citation. Ne pas générer de pseudo heatmap si pas de tensors disponibles ; attention weights ne sont pas des explications causales. Fournir lecture textuelle du diagramme.

**Dataset :** visualiser effectifs après filtres, ratio raw/normalisé, hist des durées, distribution et arbre taxonomy, counts de support user-category, délai entre expositions, comparaison train/val/test, statut audit.

**Training :** distinction `queued/running/completed/failed/cancelled`, vrai temps écoulé, config et type de dataset, résultats validation. Lancer des runs de smoke via interface locale seulement avec confirmation des ressources ; entraînement complet batch CLI recommandé. SSE support ou polling avec backoff, reconnect, progrès non déterminable marqué indéterminé.

### 10.4 Contrats et qualité frontend

Types générés OpenAPI ou interface TS partagée documentée; React Query ou équivalent cache/déduplication; gestion de sessions par client/scope serveur; composants charts réutilisables avec axes/unités, tooltip et données exportables; cleanup timers/observers/subscriptions. Aucune valeur de benchmark hardcodée. Test Vitest, Testing Library et E2E Playwright pour chemins critiques; fixtures distinguées et clés de données test-only.

---

## 11. Vidéos réelles et inférence Live Feed

### 11.1 Acquisition des clips

Objectif démo initial 12–30 clips variés jouables hors ligne; extension à 100–300 seulement si temps/droits/stockage le permettent. Créer ses propres clips ou sélectionner des clips dont les conditions permettent cet usage : https://www.pexels.com/videos/ et https://www.pexels.com/license/ ; https://commons.wikimedia.org/ (chaque fichier a sa licence ; respecter attribution/version). Pas de scraping de TikTok, YouTube ou Kuaishou ni utilisation de clips non autorisés. Éviter personnes identifiables non nécessaires et données personnelles. Ne pas recopier design, marques, musiques ou contenus propriétaires sans autorisation. Si source disponible uniquement via lien et usage local non autorisé, ne pas héberger. Ne jamais prétendre avoir téléchargé les vidéos si accès/manque de permission. Mettre checklist et instructions d'import: catalogue importable CSV + vérification fichiers/sha256/licence par personne responsable.

Métadonnées catalogue : demo_id, nom descriptif, description, root/parent/leaf ou liste compatible, duration_ms (mesurée ffprobe ou metadata validée), tags, filename/key, format/type, thumbnail, source_url, creator, license_name/url, attribution, rights_verified_at, approved. MP4 H.264/AAC ou WebM compatible sur navigateur cible, portrait 9:16 ou letterbox élégant, compressé. Héberger via volume et serveur supports Range, content-type et cache corrects (local FastAPI StaticFiles/serveur dédié adapté, tester seek). Pas de binaires volumineux versionnés dans Git. Le catalogue vide doit être géré.

### 11.2 Feedback réel de lecture

- Utiliser HTML video, CSS scroll-snap vertical, IntersectionObserver seuil ~0.7 à calibrer, un seul actif. Autoplay muted uniquement selon règles navigateur, commandes play/pause et volume; pas autoplay avec son surprise. Navigation souris/touch/clavier; explicit end/reset. En arrière-plan pause/stop timer.
- Mesurer le temps pendant visibilité ET lecture non pause non buffering, hors seeking. Chronomètre monotone (`performance.now()` ou segments), enregistrer active_watch_ms, watch_ratio_raw, replay, ended, skip, like/dislike/save; durée nominale connue validée côté serveur. Envoyer événements finalisés/idempotents sur changement de clip, pause/fin selon convention, pas dépendre uniquement d'un unload non garanti. Ne pas compter du temps après fermeture/onglet invisible. Sérialiser feedback avant demande next ou transaction combinée atomique. Double clic/scroll rapide/retry ne doit pas incrémenter deux fois. Le Watch Ratio peut dépasser 1 lors d'un rewatch si métrique choisie, conserver brut et faire clamp uniquement dérivé.
- Les likes/non intéressé/saves sont loggés. KuaiRec n'a pas ces labels ; exploiter explicitement comme filtre/prefs UX (ex. Pas intéressé bloque item/thème si choix explicite) ou futur modèle entraîné avec consentement et vrais labels; ne pas donner fausse prédiction de like par AHSA. « Pas intéressé » ne doit jamais être ignoré dans recommandation.
- Session anonyme par défaut, consentement clair, suppression/reset facile, données minimales, TTL, pas de traces sensibles ni de surveillance hors feed. Aucune collecte background ou d'identifiants système inutiles. Bouton pause/stop visible, horizon/pauses contrôlables ; pas de nudges addictifs. Pour recherche avec participants, demander protocole/autorisation établissement avant collecte, anonymisation et consentement éclairé.

### 11.3 Stratégie de recommandation live

1. Init par thèmes choisis explicites ou prior global, historique vide masqué, config horizon. Version checkpoint et mapping cohérents.
2. Candidate pool : demo catalogue autorisé/licencié, médias disponibles, filtres utilisateur, éviter répétitions non voulues. Aucun ID KuaiRec inventé pour un clip. Nouveau catalogue encodé avec le même modèle texte, même normalisation (train), vocabulaire catégorie, UNKNOWN et durations réelles.
3. Sélection AHSA-CQL si checkpoint réellement entraîné pour scoring candidate-conditioned et test cold-start acceptable; OOD flag/support et fallback clair. Pas de promesse directe de validité. Une stratégie sémantique overlay (cosinus + diversité/exposition transparente) ou Popularity/random seedé fonctionne comme baseline démo si AHSA non compatible/non prête, label exact. Ne pas renommer fallback AHSA.
4. Feedback → persist event, update historique et E causal, actualiser z, F pré-action, score candidats. Poid modèle fixe. Pas de fine-tune live automatique. Retourner vrai choix + provenance + diagnostics; décider uniquement après interaction passée.
5. Si aucune vidéo valable : proposer reset, choix mode, fin de session; pas contournement contraintes. Évaluation scientifique du Research Lab séparée; résultats du live nouveau catalogue exploratoires uniquement. Tester items holdout/metadata-only sur KuaiRec avant de présenter généralisation.

---

## 12. Développement, tests et déploiement

### 12.1 Configuration & sécurité

`.env.example` sans secret, options par défaut explicites : DATABASE_URL (config dev), DATA_ROOT, MEDIA_ROOT, ARTIFACT_ROOT, MODEL_MANIFEST, APP_ENV, FIXTURE_MODE, allowed CORS, limits worker/VRAM, port frontend/backend, auth/secrets nécessaires seulement via env. Ne jamais committer données réelles, clips non autorisés, checkpoints gros/inconnus, secrets, comptes, credentials/token ou env privé. Valider paths sous racines, size/mime import, SQL parametré, safe deserialization, migrations.

Commandes reproductibles à fournir/tester : `make setup`, `make data-audit`, `make prepare`, `make test`, `make smoke-train`, `make smoke-eval`, ou scripts `python -m rec_lab.cli ...` et variantes PowerShell ; ces noms sont un contrat souhaité, ne pas prétendre qu'ils existent avant création. README exact : installer, récupérer dataset, placer media, exécuter migration, fixture, dev, train, resume, eval, lancement UI, backup/restauration local, export article. Include example config fixture + real. `docker compose up --build` doit lancer DB, backend, frontend, worker selon profil, MLflow facultatif, healthchecks, migrations séparées/automatisées sans drop. Volumes persistants DB/media/data/artifacts; CPU par défaut; profil CUDA facultatif compatible host. Ne pas imposer de GPU au frontend. CI lint/test build et fixture légère CPU; expériences lourdes hors CI. PNPM/npm lock, python lock ou pinned requirements.

### 12.2 Tests minimum (Definition of Done)

**Données** : fixture multi-users/items/path, missing/duplicate/negative/duration, timestamp ties, leakage split, taxonomie multi-label/unknown, mapping version, normalization train-only, vérifier exposure au bon instant, terminal/truncation, DataLoader mémoire.
**IA** : dimensions et causal mask, cold start/hist vide, item unknown, forward sans NaN, tau positif borné, décroissance monotone E à action constante, update path correct, partage parent-child gradients/shrinkage, p0/range/beta, D_t borné, loss CQL numérique/gradient/detach/masking/terminal, no-grad inference, sauvegarde/recharge même scores, reproducibility CPU seed; smoke overfit petit batch sans prétendre qualité générale.
**Simulator** : reset/step deterministic, masks identiques, paires manquantes, stops, true observed/predicted provenance, état isolé par policy, métriques testées sur cas calculables, aucun accès label final pendant sélection.
**Backend** : migrations DB vierge, CRUD, validation/types, 409 double step/idempotent event, erreur absence checkpoint, auth/session separation, no SQL injection/path traversal, media valid + Range et unavailable, progress/cancel worker, SSE ou fallback, CORS, exports. Tests intégration PostgreSQL + DuckDB fixture.
**Frontend** : loading/empty/error, sélection modèle, filtre dataset, responsive, navigation accessible, pause/scroll/watch timing, request retry pas duplication, feedback & next, simulation step/run/reset, training réel (fixture explicite), charts vrais/provenance, architecture selection, export. E2E navigateur (Playwright) test parcours research + live; utiliser clip fixture autorisé généré localement ou vidéo de licence vérifiée. Capture et vérification desktop/mobile, réparer overflow, contrôles cassés, console errors. Pas de faux boutons.
**End-to-end** : clone propre + setup + fixture de petite taille; audit → prepare → train smoke → reload checkpoint → evaluate → API → chart → Live demo; puis réel seulement si files/hardware dispo. Test end_session/reset/delete et persistance restart. Vérifier commandes finales dans README sur environnement disponible. Toute limitation non testée indiquée.

### 12.3 Déploiement et démonstration sûre

Local-first pour projet académique, no public upload des données utilisateur. N'ouvrir pas de port public ni déployer externe sans accord. CORS, secrets, version model et mode dataset visibles. Exporter fichiers CSV/JSON et plots de résultats, pas credentials ni logs sensibles. Logs structurés, gestion des erreurs, cleanup des fichiers temporaires et jobs abandonnés.

Préparer session de soutenance hors ligne : cache dataset et modèles autorisés, clips locaux, precomputed results réellement obtenus avec traces, serveur local, fallback simulation reproductible si GPU/lecture impossible. Démo ne relance pas des heures d'entraînement. Smoke train court optionnel pour prouver interactivité. Une courbe illustrée doit porter label Schematic/Synthetic.

---

## 13. Plan de réalisation A à Z

Plan prévisionnel 9–10 semaines à deux, ajuster après benchmark matériel; livrable vertical fonctionnel tôt. L'ordre n'est pas une invitation à bloquer l'UI tant que le training complet n'est pas fini.

| Phase | Actions | Critère de sortie |
|---|---|---|
| P0 — cadrage/repo | lire spec, audit repo/env, commits, docs, bibliographie, protocol, architecture ADR | docs + outils + fixture et roadmap |
| P1 — data acquisition/EDA | downloader vérifié, audit réel si accès, dictionnaire, distributions, source/licences | manifest et rapport, erreurs visibles |
| P2 — data pipeline | splits, sessions, taxonomy, exposures initiales, streaming transitions, asserts | données fixture et réelles selon accès; non fuite |
| P3 — DB/backend foundation | Postgres, Alembic, DuckDB query service, schemas, health, catalogue/seed | migrations + endpoints + tests |
| P4 — baselines | popularity/greedy, CQL, GRU/SAS selon budget; pretraining semantic + state | checkpoint smoke puis run réel, manifests |
| P5 — AHSA | exposure causal, hierarchy sharing, tau learning, calibration, F, ablations | tests, prédiction de validation; gel module |
| P6 — CQL complet | reward, exact/approximated action scoring documenté, target Q, masks, train/resume, selection | checkpoint trained compatible, logs réels |
| P7 — Simulator/eval | indépendant, métriques, common protocol, comparison, ablations, rare/cold | traces et résultats reproductibles |
| P8 — Feed & API live | catalogue clips autorisés, embedding mapping, state/feedback, inference, media | session full avec vraie vidéo, provenance |
| P9 — Research UI | huit routes, charts, simulation, explain, training, model graph, results | UI branchée aux APIs; aucun fake score |
| P10 — validation | tests unit/intégration/E2E, benchmark, 3+ seeds, comparaisons, audit méthodologique | rapport réel et limites, démo reproductible |
| P11 — livraison & papier | Compose, guide, demo, figures, LaTeX/PDF max 12 pages si résultats disponibles | artefacts et article; relecture scientifique |

Paralléliser P3/P4 et P8/P9 avec fixture pendant training; deux personnes : data/AI et full stack/simulation, validation partagée. Vérifier intégration verticale dès P3 : un endpoint renvoie un résultat de baseline réelle/fixture, UI l'affiche, DB sauvegarde. Ensuite remplacer par checkpoint validé.

### 13.1 MVP, extensions et arbitrages

- **Obligatoire MVP scientifique** : pipeline + Popularity/greedy/CQL/AHSA, test de saturation flat vs hierarchy vs partage, evaluation historique/limites, logs réels, application feed + simulation + explain + results, DB, setup, tests. Démo live metadata-compatible ou fallback honnête.
- **Cible complète** : GRU4Rec/SASRec, DQN-style, CIRS/FRec comparaisons approfondies, simulateur contextuel validé, UX huit pages, monitoring training, 3+ seeds, article.
- **Optionnels après validation du coeur** : ensemble Q uncertainty, KuaiRand second dataset, candidate retrieval ANN si nécessaire, MinIO, mode multiuser public (légal/consentement), plus grand catalogue, contrôles de diversité conditionnés, musique seulement droit explicite. Pas d'extension avant critères critiques.
- En contrainte matériel/temps, demander décision (réduire dataset/architecture/seeds ou GPU externe), ne pas présenter run partiel comme complet. Documenter concessions et leur impact. Poster progrès/livrables véritables dans `docs/progress.md`.

### 13.2 Scénario de soutenance

1. Ouvrir Overview et EDA (effectifs réellement calculés).
2. Live Feed : professeur choisit thèmes, voit clip autorisé, joue/passe/like/non intéressé; observateur voit état, scores et décision en direct, mode/version explicite.
3. Architecture : inspecter module hiérarchique, sensibilité personnalisée, tau et partage de catégories, montrer exemple pédagogique puis véritable trace avec labels.
4. Comparatif Research : sélectionner même historique initial de KuaiRec, CQL vs AHSA, step par step sur feedback historiques ou contextuels étiquetés.
5. Résultats : montrer ablations, erreurs selon délai/support, diversité et pertinence avec CI/seeds, temps inference, limites et cas où modèle n'améliore pas.
6. Présenter article, code, manifests, README; aucun résultat mis en scène comme réel. Le professeur doit pouvoir terminer une session volontairement.

---

## 14. Article scientifique final (maximum 12 pages)

**À livrer à la toute fin, après exécution et validation.** Il est permis de préparer un squelette avant les expériences avec TODO explicitement marqués. Ne jamais générer un article de résultats fictifs, jamais prétendre publication/acceptation. Titre de travail :
*AHSA-CQL: Adaptive Hierarchical Saturation Modeling for Long-Term Sequential Recommendation with Offline Reinforcement Learning*.

Style IEEE/ACM double colonne selon consigne réelle du professeur, anglais académique recommandé, auteurs/affiliations/contributions vérifiés auprès de l'équipe (ne pas inventer noms). Source LaTeX, fichier .bib, PDF final compilé <= 12 pages avec références incluses sauf instruction contraire explicite, figures lisibles, tableaux, sources, suppléments externes optionnels sans contourner la limite. Consigner toolchain et commande de compilation; contrôler texte, figures, citations, sauts, nombre de pages.

| Section | Budget indicatif (pages) |
|---|---:|
| Abstract & keywords | 0.5 |
| Introduction | 1 |
| Related work (dont 3 articles récents + CIRS/FRec/FAN et autres proches) | 1.5 |
| Dataset & preprocessing | 1 |
| Proposed method (architecture, equations, learning, algorithm) | 2.5 |
| Experimental setup | 1 |
| Results, comparisons, ablations | 2 |
| Discussion, limitations and ethics | 0.75 |
| Conclusion | 0.25 |
| References | 1.5 |
| TOTAL | 12 |

Le texte final explique hypothèses, contribution précise et limites, les deux modes, le caractère prédictif/non causal de F, la sélectivité et la rétrospective de KuaiRec, le simulateur imparfait, l'absence de vrai test production et de satisfaction directe, les conditions de généralisation live, les décisions de split, features, action support, seeds et sélection. Décrire les résultats nuls et les compromis. Référencer le dépôt/artefacts si partage autorisé. Comparer les trois articles récents théoriquement et empiriquement seulement sous protocole comparable; traiter KuaiRecV2 comme benchmark distinct. Les travaux les plus proches priment sur simple récence. Inclure une figure de l'architecture et d'Explainability, tableaux/plots exportés depuis traces, et aucun exemple synthétique dans tableau de résultats réel.

**Pré-requis de rédaction** : manifests data/config/code, rapports EDA, figures architecture, logs runs, hyperparameters, hardware/temps mesurés, métriques agrégées avec n/seed/intervalle, ablation, protocole gelé et tests, bibliographie vérifiée, noms auteurs. Conserver `docs/paper/` et `artifacts/exports/` structurés dès maintenant. Si une expérience est impossible, documenter et rédiger honnêtement avec résultats disponibles + limites; pas de nombres suppléés. L'équipe valide la version finale.

---

## Annexe — Checklist de publication interne

- [ ] Repo et deux fichiers à la racine, conventions et versioning.
- [ ] Dataset/acquisition/licences documentés, EDA réel ou blocker explicite.
- [ ] Splits et transitions vérifiés, no leakage.
- [ ] Baselines et module AHSA implémentés, testés, entraînés selon ressources.
- [ ] CQL exact/approx explicitement identifié, checkpoints chargés.
- [ ] Benchmarks comparables, ablations, rare/cold start, analyse temps et limites.
- [ ] PostgreSQL migrations, DuckDB, API et worker fonctionnels.
- [ ] Vidéos autorisées, scroll/feedback/session, provenance et fallback clair.
- [ ] Architecture, training monitor, simulator, explainability, results opérationnels.
- [ ] Tests de bout en bout, CI, guide reproductible, Compose, démo stable.
- [ ] Article <=12 pages basé sur résultats mesurés, citations, authorship validés.

**Règle finale :** RecLab AI n'est réussi que si la démonstration exécute réellement le pipeline documenté, si les résultats sont honnêtes et reproductibles, et si le modèle proposé est évalué par rapport à ses antériorités — même si l'hypothèse n'est pas confirmée.
