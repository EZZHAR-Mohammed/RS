# AGENTS.md — Instructions de réalisation pour Codex

**Projet : RecLab AI | Modèle : AHSA-CQL | Master 2 IA**  
**Document de référence obligatoire : `PROJECT_SPEC.md` (v1.0, 22 décembre 2026).**

## 1. Mission et ordre de lecture

Tu es chargé d'implémenter, tester, documenter et livrer progressivement un projet complet de recherche appliquée : système de recommandation séquentielle de vidéos courtes, modèle AHSA-CQL, interface de recherche interactive, base de données, évaluations reproductibles et article scientifique final.

- Lis entièrement `PROJECT_SPEC.md` avant de commencer. Les équations, contrats API, schémas, tests, phases P0–P11, périmètres de recherche et de démonstration décrits dans ce fichier sont les références à respecter.
- Respecte les instructions spécifiques à chaque répertoire s'il existe des AGENTS.md imbriqués et les contraintes de l'environnement.
- Le dépôt, les données, les checkpoints et les expérimentations ne sont pas présumés existants. Inspecte et vérifie.
- Travaille par incréments fonctionnels, avec des tests à chaque phase. Ne te limite pas à proposer du code ou des plans ; implémente et exécute ce qui est possible dans l'environnement réel.
- Ne considère pas une étape réussie parce que des fichiers existent : vérifie les commandes, contrats, résultats et comportements.
- Ne déclare pas le projet terminé s'il manque les données, les entraînements réels, les tests ou l'article final.

En cas de conflit : contraintes de sécurité et de permissions applicables > instructions explicites du propriétaire > spécification scientifique/technique > préférences d'implémentation. Ne change pas silencieusement l'hypothèse, les splits, les métriques ou l'objectif scientifique. Documente les décisions nécessaires et demande un arbitrage lorsqu'elles compromettent le périmètre, la validité ou les ressources.

## 2. Démarrage obligatoire (P0)

Avant d'installer ou de modifier :
1. Auditer le dépôt : dossier courant, Git status, branches, fichiers existants, README, dépendances, consignes locales, états de travail et modifications de l'utilisateur.
2. Auditer l'environnement : OS, Python, Node, package manager, Docker, RAM, CPU, espace disque, GPU/CUDA/PyTorch, accès réseau, outils de test. Ne pas supposer GPU ni accès Internet.
3. Relever les données et artefacts disponibles, vérifier leur identité et version. Ne jamais remplacer silencieusement des fichiers existants.
4. Créer ou mettre à jour `docs/progress.md`, `docs/decisions.md`, `docs/literature_matrix.md`, `docs/protocol.md` et le README.
5. Transformer la table P0–P11 de PROJECT_SPEC en checklist : tâche, dépendance, critère de sortie, statut, commande de preuve, fichier/artefact, difficulté réelle.
6. Mettre en place une fixture synthétique minuscule, explicitement labellisée, couvrant sessions, plusieurs utilisateurs, catégories multi-label et hiérarchiques, items inconnus, timestamps, feedback et cas limites.
7. Définir les interfaces et conventions, puis construire dès que possible une tranche verticale : fixture → pipeline → baseline → API/DB → UI → action utilisateur. Remplacer ensuite les parties fixture par leurs contreparties réelles.

Si un environnement, une autorisation, une dépendance ou des données manquent, poursuivre le travail indépendant avec fixture si possible et noter les limites. Ne pas masquer le blocage. Regrouper les questions vraiment nécessaires au propriétaire ; les décisions ordinaires d'ingénierie peuvent être prises et documentées.

## 3. Architecture et conventions techniques

Respecter l'arborescence et les composants de PROJECT_SPEC. Adapter à un dépôt déjà établi seulement avec justification.

- Python + PyTorch pour l'IA, NumPy, Polars/Pandas selon besoin, Parquet/DuckDB pour les analyses. Typage des modules publics. Modules distincts : acquisition, validation, prétraitement, features/taxonomie, transitions, encodeurs, AHSA, CQL, baselines, entraînement, simulateurs, métriques, inférence et CLI.
- Backend FastAPI, Pydantic, SQLAlchemy + Alembic, PostgreSQL. Couche service indépendante des routes HTTP. Workers pour entraînements/évaluations ; pas de long entraînement bloquant une requête.
- Frontend React + TypeScript + Vite, Tailwind et composants accessibles, ECharts pour graphiques, React Flow pour le graph interactif ; respecter contrats et types API.
- Docker Compose local-first, profils CPU par défaut et GPU facultatif, volumes persistants, healthchecks, fichiers de configuration et dependencies verrouillées. Prévoir instructions Windows (PowerShell) et Linux.
- Configuration versionnée (YAML/TOML/env selon conventions). Aucun chemin machine ou secret dans le code. `.env.example`, `.gitignore`, migrations, README. Bonnes séparations train/inference/serve/data/frontend.
- Les données brutes sont immuables. Les données intermédiaires, clips et gros checkpoints sont hors Git avec manifest, checksums et instructions d'acquisition.
- Préférer composants simples, testables, types explicites, logs structurés, messages d'erreur actionnables et fonctions déterministes lorsque nécessaire. Éviter architecture surdimensionnée.

Chaque modèle et dataset doit avoir un identifiant, une version et un manifest (hash dataset/split/config/code, seed, dimensions, mode fixture/réel, métriques, hardware). Checkpoint sans manifest compatible : refus explicite ou fallback labellisé, jamais score inventé.

## 4. Contrat scientifique non négociable

### 4.1 Données et bibliographie

- Acquérir KuaiRec depuis les liens officiels et vérifier licence/conditions, archive/version, colonnes, tailles réellement lues et compatibilité des IDs. Ne jamais inventer le contenu d'un fichier inaccessible. Séparer KuaiRec 2.0 de KuaiRecV2.
- Créer audit EDA réel : couverture, sparsité, distributions, timestamps, score watch ratio, catégories, inconnus, duplicats, éventuel chevauchement big/small. Documenter toute correction et perte d'échantillons.
- Vérifier sources primaires, dates, auteurs et accès des références de la spécification, en particulier les trois publications récentes retenues ; actualiser recherche si nécessaire. Comparer prioritairement aux travaux les plus proches : CIRS, FRec, FAN, récupération temporelle, modèles de diversité et CQL. Conserver liens et analyse dans `docs/literature_matrix.md`.
- AHSA-CQL est une proposition de l'équipe, pas une nouveauté démontrée ni un algorithme publié. L'originalité potentielle est **l'apprentissage de la dynamique temporelle hiérarchique personnalisée avec partage parent–enfant, utilisé dans un CQL discret**, à éprouver contre les antériorités. Aucun superlatif ou affirmation de primauté sans preuve.

### 4.2 Protocole sans fuite

- Splits chronologiques validés ; train/validation/test isolés. Auditer les timestamps et les paires user–item des matrices officielles.
- Features, vocabulaire appris, normalisations, seuils, embedding entraînable, reward scale, modèles de feedback, candidats/apprentissage : construire ou ajuster sur le train selon le protocole, choisir sur validation uniquement. Pas de future information dans l'état, la saturation ou la sélection.
- État au temps t = historique observé avant l'action t ; calcul du score de saturation avant l'exposition ; update après l'action. Temps réels en secondes, explicitement documentés.
- Test final gelé avant choix finaux. Aucun hyperparamètre optimisé sur test. Si protocole modifié, versionner et expliquer ; ne pas recycler un test déjà vu comme holdout inédit.
- Éviter comparaison biaisée : mêmes profils, horizons, catalogues/action masks, splits, règles d'arrêt, simulateurs, budget et seeds comparables. Documenter unsupported actions, coverage, missing feedback, normalisations.

### 4.3 Implémentation du modèle

- Implémenter les équations détaillées dans PROJECT_SPEC : features candidates, représentation long/court terme, GRU/encodeurs, causalité temporelle ; gérer historique vide, items et catégories inconnus, embeddings versionnés.
- AHSA : état d'exposition par catégorie/niveau, décroissance en fonction du temps, tau positif et borné appris par profil et catégorie, agrégation prudente multi-label, partial pooling parent–enfant régularisé. Distinguer params globaux, individuels et fallback.
- Entraîner la prédiction de feedback et calibrer l'effet prédictif d'exposition suivant la spécification, sans interpréter la différence p0−p comme effet causal prouvé ; détacher/geler l'étape si prévu. Calculer la pénalité bornée et les signaux d'explication au moment de la décision.
- Implémenter CQL **discret** candidate-conditioned : score Q(s,a), Bellman avec target network, logsumexp sur actions admissibles ou approximation clairement spécifiée, masking, terminal, loss et reward shaping. Pas d'Actor séparé supposé, pas de continuous-action CQL déguisé.
- Baselines obligatoires selon périmètre et moyens : Popularity, greedy, CQL standard, AHSA-CQL. Prévoir GRU4Rec/SASRec, DQN-style, CIRS/FRec et autres comparaisons selon disponibilité des implémentations et équivalence expérimentale.
- Préparer ablations E0–E9 détaillées dans PROJECT_SPEC : supprimer saturation, aplatir taxonomie, tau global vs appris, partage parent–enfant vs indépendance, diversité et autres composantes, en gardant comparaison propre. La complexité ajoutée doit être quantifiée.
- Tester numerics, grad, bornes, update causale/mask, tau, partial pooling, cold-start, terminal, reload. L'architecture finale est celle effectivement entraînée, avec variantes et justification, et pas un diagramme fictif.

### 4.4 Entraînement : workflow et dépenses

- Commencer par CPU smoke runs sur fixture, puis petit sous-ensemble réel, puis benchmark/budget; estimer durée seulement après mesure (samples/s, batch, VRAM, I/O).
- Demander au propriétaire un arbitrage avant tout entraînement long/coûteux, téléchargement volumineux, usage GPU cloud payant ou envoi de données externe non autorisé. Ne pas déclencher de dépenses ou créer de ressources distantes sans accord.
- Sauvegarder `best` / `last` checkpoint et état pour reprise (optimizer, scheduler, RNG, epoch/step, configs), scaler/metadata compatibles. Early stopping sur validation, logs/monitoring réel, reproductibilité et possibilité d'annulation.
- Cibler au moins trois seeds pour résultats principaux ; réduire seulement si budget insuffisant, en documentant. Enregistrer matériel, durée réelle, paramètres et provenance.
- En inférence, charger un checkpoint validé une fois au démarrage puis utiliser `eval()` et `no_grad()`/inference_mode. Pas d'entraînement à chaque scroll ; mise à jour de l'état utilisateur uniquement. Réentraînement programmé/manual et conditionnel à nouvelles données ou dégradation, pas une promesse que les poids resteront pertinents pour toujours.
- Ne pas présenter sortie smoke/synthétique, run interrompu, poids aléatoires ou logs illustratifs comme résultat entraîné sur réel.

### 4.5 Evaluation et intégrité

- Mettre en oeuvre replay limité aux feedbacks observables et simulateur contextuel indépendant, validé et explicitement marqué. Distinguer feedback observé/prédit, paires manquantes, support, biais. Mêmes conditions pour toutes politiques.
- Horizon fixe (20 décisions par défaut), analyse des performances selon rareté, délais, profils, longueur, cold-start. Métriques et CI/bootstrap décrits dans PROJECT_SPEC ; engagement observé/proxy, pertinence, diversité, couverture, saturation estimée, temps/ressources.
- Sauvegarder traces, seeds, configs, checksums, résultats machine-readable, agrégats et figures reproductibles. Les pages de résultats lisent ces artefacts via API.
- Pas de données inventées, cherry-picking, conclusions prématurées, comparaisons chiffrées entre protocoles incompatibles. Un gain non constaté est un résultat valable à expliquer.

## 5. Contrat produit : interface, vidéos, données et API

- Deux modes **visiblement distincts**, à tous les niveaux (DB, API, interface, runs, export) :
  - Research Mode : historiques KuaiRec, métadonnées, feedbacks observés/prédits; résultats de recherche uniquement selon protocole.
  - Live Feed : clips propres/autorisés, événements réellement enregistrés, démonstration exploratoire. KuaiRec ne fournit pas les MP4 originaux ; ne jamais lier un média tiers à une interaction historique et prétendre qu'il est original.
- Fournir les huit espaces prévus : **Overview, Video Feed, Dataset, Architecture, Training, Simulation, Explainability et Results**. Navigation cohérente, responsive desktop/mobile, accessibilité clavier, contrôles et filtres reliés aux APIs.
- UI originale et moderne : layout de laboratoire, feed vertical scroll-snap, lecteur HTML natif, état actif/pause, like/dislike ou « non intéressé », skip, choix de thèmes, progression contrôlée, panneau inspecteur montrant vrai état/score/version/source et changement après feedback. Pas de copie pixel-à-pixel de plateforme existante.
- Sources vidéo autorisées avec licence documentée, crédits et droits vérifiés, catalogue et métadonnées cohérents, contrôles de fichiers média. Utiliser média fixture généré localement et correctement marqué pour E2E si catalogues indisponibles. Ne pas télécharger sans accord des fichiers lourds ou des vidéos non autorisées.
- Inférence Live : même espace sémantique compatible et candidate-conditioned, mapping catégories, OOD/unknown, fallback baseline explicite, aucun gain KuaiRec revendiqué sur clips tiers sans validation. Un score indisponible reste indisponible.
- Pour chaque session : choix/consentement, interaction idempotente, watch time mesuré seulement durant visibilité et lecture, calcul de scores causal, feedback persisté, reset/delete/end, limite de session. Pas de recommandations infinies ni de collecte cachée. Pas d'optimisation pour usage compulsif.
- DB : réaliser schéma/migrations de la spec (sessions/interactions, catalogue, modèles/runs/métriques/checkpoints, simulations/recommendations/explanations, évaluations/résultats). PostgreSQL transactionnel ; DuckDB/Parquet analytique ; médias et gros artefacts sur stockage fichiers/volume. Idempotence et isolation des sessions.
- API `/api/v1` conformément à la spec, validation, erreurs structurées, health, provenance explicite, pagination, worker/status/cancel, SSE ou polling, export. Pas de faux endpoint retournant des résultats arbitraires.
- Graphiques d'entraînement et métriques réels à partir des traces. Les illustrations pédagogiques ou synthétiques sont clairement étiquetées. États loading, no data, error, disabled, fallback accessibles et corrects. Ne pas remplir artificiellement de chiffres pour embellir.
- Tous les boutons/filtres/contrôles affichés doivent avoir une fonctionnalité réelle, y compris step/reset/cancel/export. Si fonctionnalité non prête, la cacher ou la signaler précisément, sans simuler une réussite.

## 6. Mode d'exécution par phase

Respecter l'ordre et les dépendances P0–P11 ci-dessous (détails dans PROJECT_SPEC), tout en construisant UI/API via fixture pendant que les entraînements réels sont bloqués/en cours.

| Phase | Preuve minimale avant de passer |
|---|---|
| P0 — Audit et init | Audit documenté, README, configs, fixture, checklist, environnement vérifié |
| P1 — Data acquisition/EDA | Manifest et rapport sur fichiers réels accessibles, ou blocage explicite |
| P2 — Préparation | Splits, sessions, taxonomy, features, transitions, tests anti-leakage |
| P3 — DB/API | Alembic migration + accès Postgres/DuckDB + intégration fixture |
| P4 — Baselines | Tests, checkpoint smoke/reload ; run réel selon moyens |
| P5 — AHSA | Equations, tests, calibration, prédiction validation et configurations d'ablation |
| P6 — AHSA-CQL | Loss, réseau cible et masques validés, entraînement/resume/reload, manifest |
| P7 — Evaluation | Simulateurs validés, métriques reproductibles, comparaisons/ablations |
| P8 — Live Feed | Catalogue licite et parcours vidéo interactif + persistance + sélection réelle/fallback |
| P9 — Research UI | Huit espaces, contrats API, charts, inspection, states, navigation |
| P10 — Validation | Unit/intégration/E2E, reproductibilité, audit, benchmark et limitations |
| P11 — Livraison | README/Compose, démo finale, exports, article réel <=12 pages si expériences disponibles |

A chaque phase :
1. Lire l'état/progression et identifier les dépendances.
2. Implémenter une unité intégrable et ajouter les tests pertinents.
3. Exécuter les commandes, conserver la preuve (chemin, statut, erreur ou résultat mesuré).
4. Mettre à jour docs, checklist et README. Les statuts sont `TODO`, `IN_PROGRESS`, `PASS`, `BLOCKED`, `PARTIAL`. Un PASS suppose preuve.
5. Si un test échoue, diagnostiquer et corriger ; si blocage réel, noter précisément puis avancer sur tâches indépendantes. Ne pas affaiblir les tests pour obtenir PASS.
6. Résumer en français ce qui a été construit, vérifié, reste à faire, risques et prochaine phase. Ne pas demander confirmation pour chaque petite étape.

## 7. Tests, qualité, sécurité et restrictions Git

- Écrire des tests unitaires, intégration et E2E sur les cas détaillés dans la spec. Fournir scripts réels de setup, data-audit, prepare, test, smoke-train, smoke-eval, run/eval/resume, UI dev, migrations et Compose.
- Tester une installation propre, exécuter lint/type-check/build, Pytest, tests de base de données et Playwright. Tester E2E les deux modes (data → modèle → API → UI), lecture/scroll du feed, double événement et reset/delete, démarrage/restart, model unavailable, export et erreurs. Capturer écran desktop/mobile et inspecter réellement l'interface, corriger overflow, erreurs console, contrôles et contraste. Ne pas prétendre tests navigateur réussis si le navigateur manque.
- CI CPU avec fixture courte, aucune dépendance à secrets ou entraînements lourds. Logs exploitables, healthchecks et messages utilisateurs.
- Utiliser uniquement des ressources autorisées. Pas de clés API en clair, pas de traçage caché, pas d'accès ou transfert de données sensibles hors cadre, pas d'exposition publique/deploy sans autorisation. Protéger SQL, fichiers, uploads, secrets, CORS, permissions, isolation, désérialisation de checkpoints non fiables.
- Préserver le travail de l'utilisateur. Ne pas supprimer, réinitialiser, écraser un dépôt, forcer push, réécrire historique, désinstaller globalement ou modifier des fichiers hors projet sans demande explicite. Créer commits seulement si autorisés/convention du dépôt. Pas de push ni publication non sollicitée. Pas de commit de données brutes confidentielles, logs identifiants, secrets, vidéos non autorisées ou gros checkpoints.
- Si commandes destructive, coût, conflit non résolu, accès bloqué ou ressources externes nécessaires : demander précisément l'autorisation. Pour un choix non bloquant, choisir raisonnablement, consigner et continuer.

## 8. Article scientifique et livraison finale

Ne rédiger les résultats de l'article qu'après entraînements et évaluations réels ; avant cela, squelette LaTeX, références vérifiables et schémas d'architecture clairement marqués comme conception. **12 pages maximum (références incluses sauf consigne explicite contraire)**. Anglais scientifique par défaut, valider template IEEE/ACM ou autre avec professeur.

- Livrer PDF + LaTeX/BibTeX, scripts figures/tableaux et artefacts de reproduction, conformément au plan de PROJECT_SPEC : résumé, introduction, related work, données, architecture et méthode, protocoles, résultats, ablations, discussion/limites, conclusion, références.
- Comparer explicitement les trois articles récents, les références fondamentales et les méthodes les plus proches. Séparer comparaison qualitative et quantitative reproductible. Vérifier chaque citation et chaque chiffre.
- Montrer la contribution réellement implémentée (la dynamique hiérarchique adaptative et le partage parent–enfant couplés à CQL), son évaluation et ses limites. Aucun article fictif, fausse affiliation, auteur inventé, preuve d'originalité abusive, causalité non prouvée, ni prétention de publication.
- Générer les figures et tableaux depuis les artefacts réels ; inclure paramètres, protocole, seeds, CI, hardware, durée mesurée et versions.
- Vérifier PDF final ouvert, lisible, comptage des pages, figures et références. Si expériences réelles manquantes, signaler et fournir un brouillon clairement incomplet, pas un article de résultats final.

### Définition de terminé du projet complet

- [ ] Acquisition et audit du dataset réel, splits/absence de fuite prouvés, données documentées.
- [ ] Baseline CQL et AHSA-CQL effectivement entraînés sur données réelles, chargement reproductible et compatibilité vérifiés.
- [ ] Contribution évaluée par protocoles équitables, ablations, résultats/limites, 3 seeds ou réduction justifiée.
- [ ] Base de données, migrations, API réelle et interface complète ; vidéo autorisée scrollable, feedback et recommandations inspectables.
- [ ] Séparation research/live, provenance, fallback/cold-start, droits/consentement, suppression session.
- [ ] Tests et commandes documentées vraiment exécutés, démo local-first stable, package/configs/Compose, instructions Windows/Linux.
- [ ] Article final maximum 12 pages, sources et preuves vérifiées, soumis à la validation de l'équipe.

A la livraison, fournir au propriétaire : inventaire des livrables et leur emplacement, commandes exactes de lancement, chemins des checkpoints/manifests et des résultats, tests exécutés avec statuts, temps d'entraînement mesurés, limites, décisions prises et travaux bloqués. Démontrer le parcours de soutenance de la spécification. Ne jamais dire « tout fonctionne » quand une partie importante n'a pas été exécutée.

**Règle directrice :** un projet scientifique convaincant associe un code réellement fonctionnel, une contribution testée avec rigueur et une démonstration honnête. Prioriser ces preuves sur des promesses ou des performances artificielles.
