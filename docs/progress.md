# Avancement du 22 décembre 2026

## 20 h 52 · vérification depuis GitHub

Le commit `dfd695f` a été publié sur `main`. Un clone anonyme puis le téléchargement ZIP ont fourni les mêmes 130 fichiers. Ruff et les dix tests de démarrage ont réussi dans le clone avec le Python du poste. La préparation et la vérification de la fixture ont donné 768 transitions train et 96 validation sans erreur. Les essais locaux de cette publication n’ont pas relancé les entraînements.

Le [premier passage de GitHub Actions](https://github.com/EZZHAR-Mohammed/RS/actions/runs/51166080138) a installé les dépendances puis échoué dans une étape regroupant tous les contrôles. Les journaux détaillés requièrent un accès authentifié. La CI sépare désormais les étapes et emploie un PostgreSQL 17 isolé, avec mot de passe éphémère et accès local au runner. Vérifier le dernier résultat dans [Actions](https://github.com/EZZHAR-Mohammed/RS/actions/workflows/fixture.yml). Les données et les poids du PC restent exclus.

## 20 h 45 · préparation du dépôt GitHub

Le propriétaire a demandé de publier les sources sur [EZZHAR-Mohammed/RS](https://github.com/EZZHAR-Mohammed/RS). Le [prompt](PROMPT_REPRISE.md) et la [transmission](REPRISE_AGENT.md#sur-un-clone-neuf) distinguent un clone neuf du PC d’origine. Prochaine priorité P7, synthèse appariée sur petits exports synthétiques. Campagne du PC maintenue en pause.

Contrôle sur une copie de l’index Git sans fichiers locaux, avec l’environnement Python existant. Ruff réussi et 10 tests réussis en 6,28 s. Le test du juge qui requiert le modèle de démo a été explicitement écarté. Les 14 sources signées sont identiques octet par octet à celles du poste. Leur empreinte correspond au checkpoint de reprise de la campagne complète. Le pilote E7-42 antérieur a sa propre empreinte. Aucun poids, donnée KuaiRec, média, fichier de connexion, répertoire PostgreSQL ou journal de session dans la copie. Les archives de transmission locales ne sont pas publiées.

## 20 h 38 · reprise prête et contrôles du replay

**Prochaine tâche P7** — développer la synthèse appariée des trois graines sur exports synthétiques temporaires. Consulter la [transmission active](REPRISE_AGENT.md), le [prompt à copier](PROMPT_REPRISE.md) et la [checklist](#audit-initial-et-checklist). Les anciennes transmissions de 17 h 43 et 18 h 46 sont conservées localement sur le PC d’origine.

- Dernier contrôle des processus et de `scripts/after_campaign.py --check` à 20 h 36. Campagne locale en pause, 0/6, suivi interrompu, aucune conversion ni commande d’entraînement active. SHA-256 de `checkpoint_last.pt` identique à celui de la pause. Aucune relance locale ou distante. Statut complet Colab inconnu. Aucun `frozen.json` réel, aucune lecture des retours Small réservés.
- `backend/app/replay.py` vérifie les paires gelées, le support, l’horizon, la graine et les poids. `/health` expose le contrat disponible. Les contrôles sont répétés à la mise en file et à chaque pas. Un changement du manifeste de validation invalide le cache. En simulation, la liste paginée des profils du replay et les politiques proposées suivent la graine et le contrat. Tests positifs du protocole sur données synthétiques. Tests négatifs HTTP 403 en mode réel, replay fermé.
- Ruff et Alembic réussis. Les commandes de la transmission ont donné 31 tests Python ciblés réussis en 6,29 s et 4 tests PostgreSQL en mode réel en 7,50 s. Typage, 5 tests Vitest et build de 2 351 modules réussis. Les 5 tests Edge sur ports temporaires ont réussi en 34,4 s, dont décodage des 14 films, interactions Live, tactile, E0 et simulation contextuelle. Journaux dans `artifacts/qa/pytest-replay-guard.log`, `pytest-films-replay-guard.log`, `frontend-*-replay-guard.log` et `e2e-pilot-replay-guard.log`. Les suites incluant un nouvel entraînement n’ont pas été relancées.
- Les services historiques sont restés actifs. 5174 fournit encore les deux rapports de l’ancienne API. La version avec trois rapports et le contrat de replay a été vérifiée via `scripts/lab.py check --real --e2e`. Le redémarrage du serveur permanent, le moteur Docker, la CI distante, la campagne complète, les évaluations finales et l’article définitif restent à vérifier.

## 20 h 29 · contrôles supervisés, interface et brouillon

- Le contrôle en lecture seule `scripts/after_campaign.py --check` retourne la pause. Cinq tests du suivi réussis en 0,15 s. Aucun calcul KuaiRec relancé.
- Les trois tests PostgreSQL avec le catalogue libre et le rapport E0 ont réussi en 5,89 s. Typage, 4 tests Vitest et build Vite de 2 351 modules réussis. Le contrôle automatique a bloqué la commande de redémarrage d’Uvicorn 8002. Le serveur historique sur 5174 fournit encore deux rapports. La commande ajoutée `python scripts/lab.py check --real --e2e` démarre le code actuel sur des ports libres, teste les services et ferme ses propres processus. Les cinq parcours Edge ont réussi en 26,3 s. Mesures des deux modèles et égalité du JSON téléchargé avec la réponse vérifiées. Capture inspectée dans `artifacts/qa/real/results-e0.png` et log dans `artifacts/qa/e2e-pilot-e0.log`.
- Le script `scripts/paper.py` lit et vérifie E0, les ablations, le pilote et le juge. Le [brouillon](paper/draft.pdf) inclut les six politiques, les intervalles appariés et le diagnostic de contexte. Tectonic a téléchargé deux polices manquantes après un échec initial en cache seul. PDFium a rendu les quatre pages, toutes inspectées, dans `artifacts/qa/paper-e0-*.png`. Aucune conclusion sur le test final.

## 20 h 23 · reprise sans entraînement

La campagne est en pause, le suivi arrêté et le SHA-256 du checkpoint reste `30b2497966eb92f3986dc204cdd6f33f7aed6441fc446d24ea91097f984d209f`. Le serveur 5174 fournit encore deux rapports à cette lecture. Les trois tests d’intégration sur la nouvelle API, dont la lecture de `pilot-e0`, ont réussi en 5,83 s avec TestClient. La commande de contrôle du suivi levait une exception sur une campagne en pause. Correction en cours avec test d’absence d’écriture.

## 20 h 17 · pause volontaire de la campagne locale

Le propriétaire a demandé l’arrêt de l’entraînement sur le PC. La campagne était déjà en pause au contrôle de 20 h 17 min 19 s. À 20 h 17 min 41 s, aucun processus local de campagne, d’entraînement ou de suivi. L’état `interrupted` du suivi reflète la pause de la campagne. Ne pas relancer avant une demande de reprise. `artifacts/runs/full-E7-42/checkpoint_last.pt` relu avec `weights_only=True`. Empreintes du code, de la configuration, des manifestes et des partitions vérifiées. Point de reprise AHSA, époque 1, train, 2 879 456 transitions. Les 57 521 transitions supplémentaires du dernier affichage seront recalculées.

## 19 h 52 · pilote KuaiRec sur Colab

Le propriétaire rapporte la fin de `colab-pilot-E7-2026`, mode réel, sur Tesla T4 avec CUDA. Le notebook a vérifié `checkpoint_best.pt` sous `Mon Drive/RecLab/colab-artifacts/runs/colab-pilot-E7-2026/`. Train de 10 000 lignes, validation de 1 024, durée 27,79284 s, pic alloué par PyTorch de 114 562 048 octets. Source de la mesure GPU uniquement dans la sortie transmise, sans inspection indépendante du Drive ni test de reprise après déconnexion.

Lecture des manifestes locaux `artifacts/runs/pilot-E7-{42,73,101}/manifest.json` pour le même nombre d’exemples. Durées CPU respectives de 22,68 s, 19,55 s et 18,89 s, moyenne 20,37 s. L'essai Colab prend 36,4 % de temps en plus que cette moyenne. Graines, stockage et environnements différents, une seule mesure GPU. Le pilote emploie des lots de 64, le calcul complet des lots de 192 avec lecture par partitions. Aucune extrapolation de durée ou de qualité. Campagne locale maintenue, sans lancement complet sur Colab par l’agent.

## 19 h 13 · essai synthétique sur Google Colab

Sortie communiquée par le propriétaire pour `colab-fixture-E7-2026` sur Tesla T4, `device=cuda`, 768 exemples synthétiques de train et 96 de validation, 10,932 s et 89 991 680 octets de mémoire CUDA maximale allouée. Le notebook indique avoir vérifié `checkpoint_best.pt` dans le stockage temporaire de la session. Aucun artefact distant récupéré ou inspecté sur le PC. Le pilote KuaiRec sur GPU, le stockage Drive et la reprise après coupure restent à vérifier. La campagne CPU locale poursuit `full-E7-42`, époque 2 du préentraînement.

## 18 h 59 · préparation facultative pour Google Colab

Le propriétaire a demandé comment entraîner sur Colab. `python scripts/colab_pack.py --data` a produit localement `artifacts/colab/RecLab_Colab.ipynb`, `RecLab-Code.zip` (moteur adapté et fixture) et `RecLab-Big.zip` (453 708 095 octets). Les 68 empreintes du dernier ZIP ont été vérifiées. Il contient les transitions train et validation Big et les caractéristiques nécessaires, sans événements de test, médias, sessions ni checkpoints. Aucune transmission à Google, aucune VM lancée. La campagne CPU et ses sources restent intactes.

Les deux essais synthétiques E7 et E2 de la copie isolée sur CPU ont atteint CQL avec recharge des meilleurs poids. Contrôle des 23 fichiers du ZIP de code par comparaison avec ceux testés, compilation des cellules Python hors magie pip, contrôle des paramètres et des refus de doublon. **CUDA, Drive et la reprise après déconnexion sont à vérifier sur Colab.** La graine indépendante 2026 permet un essai technique. Ne pas fusionner automatiquement ces poids avec la campagne locale. Le mode réel nécessite un dépôt privé autorisé. Pour régénérer sans écraser, choisir un nouveau dossier avec `--out artifacts/colab-v2`.

## Transmission de 18 h 46

Lire [la reprise actualisée](REPRISE_AGENT.md). Le train de la première époque de préentraînement de `full-E7-42` a parcouru les 9 248 492 événements en 4 207,69 s, puis la validation a démarré. Campagne active, aucun modèle complet terminé à ce relevé. Suivi `scripts/after_campaign.py` actif en attente des six modèles. Le replay réel reste fermé. Conversion des 14 films terminée.

Après correction du remontage React, Edge a validé cinq parcours réels en 39,2 s et cinq synthétiques en 26,1 s. Les contrôles `scripts/lab.py check` et `check --real` ont réussi. Les trois tests des références supervisées ont réussi. Les six essais E0 sur validation Big ont terminé en 103,99 s cumulées avec rechargement des checkpoints et contrôle des panneaux. Synthèse dans `artifacts/sequential/pilot-e0/aggregate.json`. Les nouvelles lignes E0 de l’API et de l’interface restent à tester et à incorporer à l’article. L’API active au dernier contrôle servait encore la version antérieure. Le brouillon PDF reste provisoire.

## Relais de 17 h 58 · campagne et médias

P6 et P8 en cours. Après lecture des trois documents, vérification par CIM, `artifacts/campaign.json` et deux lectures de `artifacts/runs/full-E7-42/progress.json`. Un seul entraîneur, PID 4444 sous le lanceur 3724 et la campagne 15060. Préentraînement, époque 1, de 3 052 177 à 3 109 777 sur 9 248 492. Aucun run complet terminé. Checkpoint présent, aucune relance. Windows 11, Python 3.11, PyTorch 2.10 CPU, environ 153 Go disponibles sur disque.

Conversion terminée, aucun processus films ou FFmpeg. En mode réel, `live.catalogue(db)` retourne 14 films et PostgreSQL contient 14 références de vecteurs pour ces films. `live.options()` accepte le pilote E7-42 (88 observations de validation sur items nouveaux). Premier appel direct de `predict` sur le catalogue à historique vide réussi. La lecture navigateur et la transaction avec ce modèle restent à contrôler. Les anciennes instances HTTP ne chargent pas les changements Python à chaud.

### 18 h 07 · parcours réel

Les API du projet 8000 et 8002 ont été redémarrées après vérification des processus. Les workers, la base, la campagne et les autres services sont restés en place. Le proxy 5174 expose 14 films, le pilote et la progression de la campagne. Le proxy 5173 ne montre que 12 animations. `FIXTURE_MODE=false python -m pytest -q backend/tests/test_films.py` a validé 3 tests en 6,33 s, dont les valeurs pré-action, les écritures, l’arrêt sans candidat supplémentaire, la reprise de connexion, la suppression des scores et le repli. `RECLAB_E2E=pilot npm --prefix frontend run e2e` a validé 4 parcours Edge en 33,9 s. Les 14 fichiers sont lisibles avec positionnement HTTP 206, durée à 120 ms près, vignettes et pistes audio conformes. Perte de réponse simulée après écriture réelle puis renvoi de l’événement unique. Captures inspectées dans `artifacts/qa/real/live-*.png`. L’IA en Live reste un pilote hors domaine. La campagne a atteint 4 510 850 transitions de la première époque, sans run complet terminé.

### 18 h 25 · évaluation, installation et livraison

- `python scripts/films.py --verify` a vérifié les 118 781 242 octets des 14 sources, les crédits du cache Commons, les empreintes des clips et vignettes, les durées, le manifeste et les vecteurs. Quatre pistes sonores. Deuxième passage Edge réel réussi en 24,9 s. Cinq parcours fixture réussis en 36,1 s. L’exécution PostgreSQL sous `TEST_WORKER=1` a donné 21 tests réussis et 3 tests du mode réel séparés. Alembic ne détecte aucune migration manquante.
- La CLI `readiness` a comparé le juge contextuel aux moyennes statiques du train sur trois graines. Les trois IC appariés englobent zéro. Le [protocole](evaluation_protocol.md) précise les limites. Le propriétaire a choisi le masque strict après validation Big. `python -m ai_engine.rec_lab.cli panel --real` mesure 1 379 profils avec 20 à 106 vidéos, 52 533 paires. Aucun retour de Small lu pour ce contrôle. Les neuf tests ciblés de validation et de protocole ont réussi. Le gel reste interdit tant que les poids et le rapport de validation complets manquent.
- Installation isolée depuis le cache Windows dans `.local/qa-install`. 56 paquets Python verrouillés, `pip check` réussi, `npm ci --offline` (202 paquets), TypeScript et Vite réussis. La commande `scripts/lab.py setup` a créé une fixture neuve avec un schéma PostgreSQL distinct, deux modèles et un export de 91 mesures. Huit tests API réussis. Journaux `artifacts/qa/offline-install.log` et `clean-python.log`.
- Client Docker Compose 5.8.1 vérifié par SHA-256. `config --quiet` réussit. Moteur Docker absent, WSL signale REGDB_E_CLASSNOTREG. Démarrage de conteneurs non vérifié. Source LaTeX et bibliographie provisoires dans `docs/paper`. `python scripts/paper.py` a vérifié les rapports du pilote puis produit les tableaux. Campagne encore au préentraînement de la première époque, 6 468 502 événements traités.

### 18 h 37 · persistance et diagnostic

La session de contrôle ouverte sur 5174 a retrouvé la même recommandation après changement de processus Uvicorn, puis suppression par API. Les deux services signalent PostgreSQL et un worker actif. Les 26 tests Pytest en mode fixture passent (3 tests réels ignorés), ainsi que les 3 tests réels séparés. Alembic à jour. Les 5 scénarios Edge réels passent en 45,3 s, dont le geste tactile sur écran émulé et le graphe avec les tenseurs mesurés. Inspection visuelle de `real/live-touch.png`, `real/live-posters.png` et `real/architecture.png` dans `artifacts/qa`. La seconde suite a détecté un double montage React pendant un changement de source, corrigé en conservant la racine Vite. Nouvelle exécution lancée. Build 2 351 modules, typage et 3 tests Vitest réussis.

`cli inspect` a mesuré les 12 pilotes et les deux modèles de démonstration. Exemple pour E7-42, un état et 128 actions, médiane 2,143 ms et p95 2,916 ms sur 40 passages CPU à chaud (hors HTTP, chargement et PostgreSQL). Fichiers `artifacts/forwards/<run>/summary.json`. Brouillon de trois pages compilé avec Tectonic 0.17 et BibTeX, rendu PDFium et inspection visuelle des trois pages dans `artifacts/qa/paper-*.png`. Validation complète et article final en attente. Le suivi de fin de campagne a trois tests unitaires réussis. À 18 h 36, 7 735 386 transitions de préentraînement traitées, aucun des six modèles complets terminé.

## Audit initial et checklist

Audit P0 avant installation. Dossier RS vide, sans Git, README, données, artefacts ou consignes locales. Documents lus intégralement puis copiés depuis Downloads. Git 2.56 initialisé main sans commit. Windows 11 Pro 26300, PowerShell 5.1, Python 3.11.0 sans PyTorch ni pytest, Node 24.21.0/npm 11.19.0, PostgreSQL 17.11 hors PATH, Edge détecté. Docker, pdflatex, ffmpeg et nvidia-smi absents du PATH. Intel 4 cœurs / 8 threads, Iris Xe, 8,25 Go RAM dont 0,93 Go disponible, disque libre 167,62 Go. CIM et DNS bloqués en bac à sable. HTTP 200 sur kuairec.com après autorisation. Commandes de contrôle dans scripts/audit.ps1.

|Phase et tâche|Dépendance|Sortie|Statut|Commande de preuve|Artefact|Difficulté|
|---|---|---|---|---|---|---|
|P0 initialisation|aucune|audit et fixture|PASS|scripts/audit.ps1|docs|mémoire|
|P1 acquisition|P0|intégrité et EDA|PARTIAL|cli verify --real|data/processed/real/audit.json|licence de redistribution à clarifier|
|P2 préparation|P1|splits et transitions causales|PARTIAL|cli verify --real, pytest|artifacts/verify-real.log|disponibilité historique des métadonnées|
|P3 stockage|P0–2|migration et API|PASS|alembic check, pytest backend/tests|backend/alembic|schéma PostgreSQL isolé testé|
|P4 références|P2|prédictions et recharge|PARTIAL|scripts/lab.py pilot|artifacts/runs/pilot-E2-*, artifacts/sequential/pilot-e0|GRU4Rec et SASRec adaptés au pilote, budgets complets distincts|
|P5 AHSA|P4|validation, bornes et strates|PARTIAL|cli validate --real|validation.json|support rare réduit|
|P6 CQL|P5|loss, reprise et checkpoints|PARTIAL|scripts/after_campaign.py --check|artifacts/campaign.json|en pause sur demande, 0/6 terminés localement|
|P7 évaluation|P6|replay et ablations|PARTIAL|pytest backend/tests/test_replay_gate.py ai_engine/tests/test_protocol.py|artifacts/exports, artifacts/qa/pytest-replay-guard.log|synthèse de trois graines à préparer, replay final fermé|
|P8 vidéo|P3|session avec vidéo sous licence, score, repli et persistance|PASS|pytest backend/tests/test_films.py, npm run e2e en mode pilot|media/films.csv, artifacts/live, artifacts/qa/real|transfert exploratoire uniquement|
|P9 interface|P3–8|huit routes|PARTIAL|npm run build, scripts/lab.py check --real --e2e|frontend, artifacts/qa/real/results-e0.png|E0 testé sur ports temporaires, replay réel fermé|
|P10 validation|P7–9|E2E et répétabilité|PARTIAL|pytest, Playwright, scripts/lab.py check|artifacts/qa|Windows testé, CI distante non exécutée|
|P11 livraison|P10|démo et papier|PARTIAL|scripts/lab.py setup, docker compose config, scripts/paper.py|README.md, docs/paper|moteur Docker absent, expériences finales manquantes|

## Journal P0–P6

- Lecture des documents, inventaire initial et création de la fixture réalisés. Les fichiers de la fixture sont explicitement synthétiques. Source dans ai_engine/rec_lab/data/fixture.py.
- Vérification des trois empreintes MD5 Zenodo réussie, y compris 261550d472c48eff4990fb13c0e5bcf7 pour KuaiRec.zip (431 964 858 octets). Source et sommes dans le module acquire.
- PyArrow 27 bloqué au chargement par Windows. Passage aux lectures Parquet par DuckDB 1.5.6. PyTorch 2.10.0+cpu, CUDA indisponible. MiniLM AVX2 vérifié par SHA-256, tokenizers épinglé à 0.22.2 pour compatibilité.
- Préparation synthétique effectuée via prepare(False), embed(False). 965 entrées Big brutes, 959 retenues (768/96/95), 184 Small. Une répétition exacte, deux ex æquo ambigus. Audit dans data/processed/fixture.
- P3 et P8 en parallèle. Cluster local 55432 distinct, migration Alembic, clips de test générés. Voir les commandes d’intégration dans le README.
- P4–P6 exécutées sur fixture via python -m ai_engine.rec_lab.cli train --model E2 --run-id demo-cql puis --model E7 --run-id demo-ahsa. Recharge vérifiée en sortie. Durées de 6,92 et 6,26 s respectivement, incluant initialisation. Aucun chiffre de la fixture n’évalue la qualité scientifique.
- Premier appel de bridge.decide sur demo-ahsa et utilisateur 0 réussi, profil vide et exposition initiale nulle. Replay synthétique terminé dans `artifacts/exports/demo`.

## Reprise et validations du 22 décembre

Le dépôt était déjà peuplé sur main sans commit. Les deux documents à la racine ont les mêmes SHA-256 que les copies de Downloads. Le propriétaire Windows de Git est différent du compte courant. Les commandes d’état ont utilisé une exception `safe.directory` limitée au dépôt et à chaque invocation. Aucune modification Git globale. L’environnement contient Python 3.11, PyTorch CPU, DuckDB, Node et PostgreSQL. La reprise a utilisé le réseau pour consulter les sources primaires, sans téléchargement de données volumineuses.

- P1–P2. Les [mesures EDA](protocol.md) et empreintes ont été relues sur les fichiers existants. `python -m ai_engine.rec_lab.cli verify --real` confirme les trois MD5 Zenodo et les SHA-256 du manifeste. 9 248 492 transitions train et 1 156 061 de validation contrôlées sans erreur détectée. Les caches du pilote correspondent aux séquences recalculées. Les labels de test sont restés fermés.
- P3–P7. Douze runs réels de deux époques par phase ont été entraînés puis rechargés. L’indexation CLI répétée n’a créé aucun doublon. Voir le [pilote](pilot.md) et le [protocole de validation](evaluation_protocol.md). La comparaison principale couvre trois graines et les ablations une seule. Les six fichiers de mesures, agrégats et traces sont identiques lors du second calcul dans `artifacts/qa/pilot-recheck`. E7 a une MAE légèrement plus basse, sans gain établi en classement.
- P8–P9. Les deux modes Playwright ont réussi dans Edge. Les cinq parcours synthétiques couvrent les huit pages, la lecture, la pause, les actions, la suppression, la simulation, les graphiques et les exports. Le parcours réel vérifie le rapport à trois graines, les ablations, l’export et deux décisions contextuelles sans retour brut. Captures bureau et mobile inspectées dans `artifacts/qa/fixture` et `artifacts/qa/real`.
- P10. `TEST_WORKER=1` puis `python -m pytest -q` a validé 19 tests, y compris une double migration sur schéma vide annulée en fin de test, l’équivalence des poids après reprise et le worker. Journal dans `artifacts/qa/pytest.log`. Ruff, pip check, Alembic check, TypeScript strict, Vitest (3 tests) et Vite build ont réussi. Les commandes prepare, train E2 et E7, evaluate et validate ont aussi tourné sur de nouveaux répertoires de données et artefacts sous `.local/clean`, en réutilisant les dépendances installées.
- P11. Les commandes `python scripts/lab.py setup` et `python scripts/lab.py pilot` ont validé la réutilisation du catalogue et des rapports. Les commandes `check` et `check --real` ont démarré des instances temporaires de l’API et de Vite, vérifié les workers actifs, puis arrêté ces instances. Le workflow CPU est enregistré dans `.github/workflows/fixture.yml`. Il reste à tester une installation de dépendances vierge et le workflow Linux, puis à préparer Compose.

Le relais en début de document complète ce journal historique. Le pilote seul ne remplit pas les critères du test final.
