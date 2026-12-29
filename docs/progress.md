# Avancement du 29 décembre 2026

## Remise universitaire

Le [rapport en anglais](paper/article.pdf) comprend neuf pages, douze références, deux captures d’écran commentées et une discussion des résultats publiés. Les deux membres et la FST de Marrakech figurent sur la première page. L’[annexe de reproduction](paper/README.md) décrit les contrôles. Le PDF de l’article, celui de la synthèse complémentaire et les diapositives ont été recompilés. La version antérieure de sept pages et les archives de reprise datées plus bas sont historiques.

**Contrôles sur le poste de recherche.** `python scripts/verify_submission.py` confirme les 84 mesures, leurs intervalles et les trois graines. `node frontend/scripts/standalone.mjs` génère un tableau de bord autonome. Vérification sous Edge avec le réseau désactivé aux largeurs 390 et 1 420 px, export JSON, filtres des quatre politiques et curseur de τ. Ruff, 61 tests Python ciblés, 10 tests Vitest, vérification des types et compilation Vite réussis. La consultation du rapport ne demande aucun accès à la base locale.

La demande de dépôt concerne la branche principale de [GitHub](https://github.com/EZZHAR-Mohammed/RS). L’archive de remise hors Git contient en supplément les 15 meilleurs poids et leurs manifestes et le fichier autonome de résultats. Les données réelles, les traces individuelles et la configuration privée restent sur le poste de recherche. La validation Docker sur une nouvelle installation et la décision académique du jury restent distinctes de cette remise.

## Test final et présentation du 29 décembre 2026

**P7 PASS sur le périmètre gelé.** Après l’accord explicite du propriétaire, la seule collecte v0.4 s’est déroulée entre 18 h 14 et 18 h 31 UTC sur le PC d’origine. Les 3 exports complets, les 84 mesures de synthèse et le contrôle indépendant valident le [bilan Small](resultats_small.md). Les trois traitements CPU se sont chevauchés. Le lanceur initial s’est arrêté avant tout doublon en rencontrant le dossier 73 déjà réservé. Les sommes de contrôle et les 16 fichiers du gel ont été vérifiés. Les résultats sont conservés. Aucune modification des modèles, aucun nouvel entraînement. Toute mention de test fermé plus bas décrit l’historique.

| Vérification | Statut | Preuve |
|---|---|---|
| Relecture des traces, poids et intervalles ajustés | PASS | `python -B scripts/review_final.py`, 16 548 sessions, 330 960 choix, `trade_off` |
| Tests ciblés | PASS | Ruff, 61 tests Pytest sur test_replay_plan, test_replay_summary, test_protocol, test_replay_gate, test_contextual_report et test_final_report |
| Interface | PASS | `npm --prefix frontend run lint`, `npm --prefix frontend test` (10 tests), `npm --prefix frontend run build` |
| Rapport et navigateur | PASS | Sur le serveur 5175, `$env:RECLAB_E2E='final'` puis `npm.cmd --prefix frontend run e2e`. Contrôle Edge des graines, des quatre politiques, de l’export JSON et du verrouillage du replay interactif. |
| Parcours manuel automatisé | PASS | Huit espaces sous Edge à 1 440 et 390 px. Comparaison de 20 décisions des deux politiques Colab à la graine 73, export fidèle après rechargement, navigation dans le temps, explication, réglages de τ et restauration. La session contextuelle créée pour ce contrôle et ses 40 recommandations ont été retirées après vérification de leur identité. Captures privées sous `artifacts/qa/final-20261229/`. |
| Manuscrits et soutenance | PARTIAL | `python scripts/final_tables.py`, Tectonic sur `docs/paper/article.tex`, `node frontend/scripts/render-defense.mjs`. PDFium et inspection des 7 pages de l’article, 8 pages de synthèse française et 9 diapositives. 12 références dans l’article. Auteurs et gabarit à valider. |

**Copie de reprise.** `artifacts/handoff/RecLab-Small-v04-20261229.zip` regroupe les sources, tests, configurations, l’[article](paper/article.pdf), le [mémoire de travail](memoire.pdf), le [diaporama](soutenance.pdf) et les chiffres agrégés. Les volumes privés et l’environnement local restent sur le PC d’origine. Lire [REPRISE_AGENT.md](REPRISE_AGENT.md) avant tout redémarrage.

## Historique antérieur à la lecture des retours

## Gel v0.4 effectué, retours Small fermés

**Gel PASS · P7 PARTIAL.** Le [relevé du gel](gel_replay.md) atteste de la validation de la règle commune et de la création de `data/processed/real/frozen.json`. Contrôle des poids et de la validation Big, masque identique sur 1 379 profils et 52 533 paires. La requête de support n’a sélectionné aucun retour de visionnage. La commande de gel exécutée une seule fois est consignée ci-dessous à titre historique.

`& $py -B -m ai_engine.rec_lab.cli freeze --real --validation full-main --runs colab-full-E2-42 colab-full-E7-42 colab-full-E2-73 colab-full-E7-73 colab-full-E2-101 colab-full-E7-101`

- **PASS.** Ruff et les 51 tests ciblés listés ci-dessous ont réussi avant le gel. `protocol.checked()` a confirmé le masque et le contrat dans un processus distinct après écriture. L’API et le proxy ont renvoyé `replay=false`. Les deux processus applicatifs gardent le replay désactivé.
- **En attente.** L’ouverture du test réel requiert encore une autorisation distincte. Aucun entraînement lancé. La [reprise](REPRISE_AGENT.md) utilise `artifacts/handoff/RecLab-P7-gel-20261229.zip`. La copie privée du gel reste séparée.

## Préparation du protocole final v0.4

**P7 · PARTIAL.** Le [projet de replay](evaluation_protocol.md#plan-du-test-final-proposé-le-29-décembre-2026) reprend les six checkpoints E2/E7 issus de Big, les deux références, les trois graines, les 1 379 profils prévus et les 20 choix distincts. La règle statistique proposée sépare les effets principaux ajustés des intervalles descriptifs. Le gel et la consultation des retours sont en attente de décisions distinctes.

- **PASS.** `python -B -m ai_engine.rec_lab.cli review-replay --real` a confirmé les identifiants, les budgets, les configurations et les empreintes des six checkpoints face à `artifacts/exports/full-main/manifest.json`. Les effectifs et l’empreinte du masque sont repris du relevé antérieur. Le contrôle n’a pas relu le fichier Small. La future vérification du masque refusera une modification des paires même à effectif identique.
- **PASS.** `python -m ruff check .` et `python -B -m pytest -q -p no:cacheprovider ai_engine/tests/test_replay_plan.py ai_engine/tests/test_replay_summary.py ai_engine/tests/test_protocol.py backend/tests/test_replay_gate.py backend/tests/test_contextual_report.py` ont réussi sur le PC d’origine, 51 tests. La suite vérifie les statistiques appariées, la règle conjointe, le traitement des mesures sans support, le refus des mauvais checkpoints et la fermeture du replay. Les essais du plan utilisent de faux fichiers de poids. Aucun entraînement.
- Le code de [l’export par graine](../ai_engine/rec_lab/evaluation/compare.py) conserve désormais les profils évaluables de chaque mesure. Les écarts portent sur l’intersection avec E2. La [synthèse des trois graines](../ai_engine/rec_lab/evaluation/replay_summary.py) publie aussi les valeurs par graine et la section `primary`. Le [relais](REPRISE_AGENT.md) indique comment reprendre le travail depuis `artifacts/handoff/RecLab-P7-protocole-20261229.zip` sans données ni poids.

## Revue scientifique avant le test final

**P7 · PARTIAL.** L’[audit scientifique](audit_scientifique.md) confronte les cinq questions aux résultats existants. Les cinq scripts de vérification indiqués dans le rapport ont réussi. Le tableau de MAE dans [la revue Big](big_validation.md) décrit maintenant correctement les 100 positions de l’état, à distinguer des 20 positions de l’exposition. Les poids, les sorties et le protocole d’évaluation restent inchangés.

- **PASS.** Ruff sur `ai_engine/tests/test_replay_summary.py` et 30 tests ciblés de synthèse, de fermeture du replay et de simulation. Le nouveau cas synthétique vérifie qu’épuiser un catalogue de 20 vidéos en 20 choix rend le ratio moyen et l’ILD invariants à l’ordre, même lorsque la répétition thématique change.
- **Suite.** Revoir ensemble les conclusions et l’interprétation des critères du replay. Aucun gel ni ouverture de Small. Copie locale pour le relais dans `artifacts/handoff/RecLab-P7-audit-20261229.zip`, sans données, poids, médias ni secrets.

## Relais P7 · séparation des effets et répétitions

**PARTIAL.** [Diagnostic sur Big](tau_separation.md) terminé sans entraînement. Les différences entre profils d’une même catégorie représentent 0,0204 % de la variance de log(τ), les différences entre états du même profil dans cette catégorie 0,0179 %. Les corrections examinées n’apportent pas de gain prédictif global. Sur 768 profils hors du pilote précédent, diviser par deux le terme d’exposition de E7 réduit la répétition simulée de 9,76 points et le NDCG@10 de 0,81 % en relatif. Aucune modification des poids, du service ou du test final.

- `python -B scripts/tau_v2_separation.py`, `python -B scripts/review_tau_separation.py`, puis `python -B scripts/review_tau_separation.py --verify` ont réussi. Les deux premiers essais ont détecté un écart d’arrondi. Le calcul séparé des réductions par condition conserve le contrôle d’égalité exacte. Seul le dossier `artifacts/tau_audits/tau-separation-42-v3/` est complet.
- `python -B scripts/replicate_half_exposure.py` et `python -B scripts/review_half_replication.py` ont réussi. Les rangs, les trajectoires avec historique et les comparaisons appariées sont conservés dans `artifacts/tau_evaluations/half-confirm-768-v1/`.
- Ruff et 46 tests réussis par `python -B -m pytest -q -p no:cacheprovider ai_engine/tests/test_tau_separation.py ai_engine/tests/test_receive_tau_v2.py ai_engine/tests/test_tau_sensitivity.py ai_engine/tests/test_exposure_probes.py ai_engine/tests/test_tau_pilot.py backend/tests/test_replay_gate.py -k "not tau_fixture_reload"`. Un test d’entraînement sur fixture écarté. [Copie de reprise](REPRISE_AGENT.md) sans données ni poids dans `artifacts/handoff/RecLab-P7-separation-20261229.zip`.

## Relais P7 · résultats des trois têtes τ V2

**PARTIAL.** [Bilan τ V2](tau_v2_results.md) des trois calculs T4 du propriétaire, 57 min 16 s cumulées. Archive Drive et export de vingt fichiers vérifiés. Recalcul local des trois têtes sur 1 156 061 observations Big. Gain relatif de MSE de 0,445 % et 0,235 % face aux témoins fixe et par catégorie. Il faut distinguer ce résultat de la personnalisation de τ et des performances de recommandation. Aucun nouvel entraînement, aucun changement des quinze politiques, Small fermé.

- `python -B scripts/receive_tau_v2.py`, `python -B scripts/review_tau_v2.py`, puis `python -B scripts/review_tau_v2.py --verify` ont réussi. Synthèse et traces dans `artifacts/tau_audits/colab-tau-42-v2/`. Contrôle complémentaire du profil moyen sur les échantillons historiques par `python -B scripts/probe_tau_v2_profile.py`. Le passage complet `python -B scripts/tau_v2_within_category.py` reproduit la MSE de V2. Seulement 0,0383 % de la variance de log(τ) subsiste au sein des catégories.
- Ruff et 50 tests ciblés réussis via `python -B -m pytest -q -p no:cacheprovider ai_engine/tests/test_receive_tau_v2.py ai_engine/tests/test_colab_tau_v2.py ai_engine/tests/test_tau_sensitivity.py ai_engine/tests/test_review_colab_tau.py ai_engine/tests/test_colab_tau.py ai_engine/tests/test_exposure_probes.py backend/tests/test_replay_gate.py -k "not colab_tau_fixture"`. Les deux tests d’entraînement sur fixture sont écartés. [Copie de reprise](REPRISE_AGENT.md) sans données ni poids dans `artifacts/handoff/RecLab-P7-bilan-v2-20261229.zip`.

## P7 · notebook τ V2 avant réception

**PARTIAL.** [Notebook Colab](../notebooks/RecLab_Tau_V2_42_Colab.ipynb) et [guide de lancement et de réception](colab_tau_v2.md) livrés. Aucun lancement distant. Au retour du ZIP privé `RecLab-Tau-V2-42-….zip`, vérifier les trois résultats AHSA séparément des quinze politiques. Small reste fermé.

- `python -B scripts/build_colab_tau_v2.py` reproduit le fichier. Format Jupyter valide, onze cellules. Mode Vérifier exécuté sur CPU avec un montage Drive simulé, les 68 fichiers Big réels et le checkpoint E7-42. Pour chacune des trois têtes, un lot de 192 événements lu sur train et validation. Empreinte de l’ordre des 32 partitions Big de validation contrôlée.
- Ruff et 46 tests réussis via `python -B -m pytest -q -p no:cacheprovider ai_engine/tests/test_colab_tau_v2.py ai_engine/tests/test_tau_sensitivity.py ai_engine/tests/test_review_colab_tau.py ai_engine/tests/test_colab_tau.py ai_engine/tests/test_exposure_probes.py backend/tests/test_replay_gate.py`. Entraînements sur fixture synthétique CPU, quatre interruptions, reprise identique au calcul continu, contrôle des vingt fichiers et refus des exports incomplets ou altérés. Dernier tableau testé sur export synthétique. CUDA et montage Drive réel restent à vérifier.
- [Archive de reprise](REPRISE_AGENT.md) sous `artifacts/handoff/RecLab-P7-colab-v2-20261229.zip`. Elle exclut les données, les poids et les sorties privées.

## Relais P7 · personnalisation et temps fixes

**PARTIAL.** Le [diagnostic à poids fixes](tau_sensitivity.md) est terminé. Sur 6 884 profils, la référence v1 est presque identique à 15 s fixes. Le décalage commun intègre une constante projetée de −1,907 et une contribution de l’historique long de −0,958 en moyenne par état actif. Aucun avantage robuste de la personnalisation démontré. Les quinze politiques restent intactes. Aucun entraînement. Small reste fermé.

- `python -B scripts/tau_sensitivity.py`, `python -B scripts/tau_offset_sources.py`, `python -B scripts/review_tau_sensitivity.py` puis `python -B scripts/review_tau_sensitivity.py --verify` ont réussi. Rapports et traces dans `artifacts/tau_audits/tau-sensitivity-42-v1/`. La commande de vérification reproduit l’empreinte du rapport.
- Ruff et 41 tests ciblés réussis via `python -B -m pytest -q -p no:cacheprovider ai_engine/tests/test_tau_sensitivity.py ai_engine/tests/test_review_colab_tau.py ai_engine/tests/test_colab_tau.py ai_engine/tests/test_exposure_probes.py backend/tests/test_replay_gate.py -k "not colab_tau_fixture"`. Un test d’entraînement synthétique écarté. [Copie de reprise](REPRISE_AGENT.md) sans données ni poids dans `artifacts/handoff/RecLab-P7-diagnostic-tau-20261229.zip`. Revue commune nécessaire avant de décider d’un éventuel pilote.

## Relais P7 · contrôle de τ v1 sur Big

**PARTIAL.** [Résultat et provenance](tau_validation.md) de l’archive Drive reçue. Les 96 372 mises à jour de la tête AHSA graine 42 ont pris 21 min 05 s sur T4. `python -B scripts/review_colab_tau.py` a reproduit les compteurs de Colab sur les 6 884 profils. À l’époque retenue, 22 624 603 des 22 626 807 couples actifs restent à 15 secondes. Le contrôle complémentaire `python -B scripts/probe_tau_offset.py` isole le décalage commun sur une copie de la tête. Les deux sorties restent dans `artifacts/tau_audits/`, séparées des quinze références.

- Ruff et 37 tests ciblés réussis via `python -B -m pytest -q -p no:cacheprovider ai_engine/tests/test_review_colab_tau.py ai_engine/tests/test_colab_tau.py ai_engine/tests/test_exposure_probes.py backend/tests/test_replay_gate.py -k "not colab_tau_fixture"`. Le test d’entraînement synthétique déjà vérifié au relais précédent est exclu. Aucun entraînement local ou distant lancé pendant la réception. Les tests finaux restent fermés.
- [Consignes de reprise](REPRISE_AGENT.md) et copie sans données ni poids dans `artifacts/handoff/RecLab-P7-bilan-tau-20261229.zip`. Revoir le résultat avant de décider d’un autre pilote. Aucun gel ni ouverture de Small.

## P7 · préparation du notebook avant réception

**PARTIAL.** [Notebook Colab](../notebooks/RecLab_Tau_42_Colab.ipynb) et [guide](colab_tau.md) livrés. Calcul limité à AHSA graine 42, mêmes données Big et même encodeur de référence. Aucun lancement distant. Le contrôle prévu portait sur le ZIP privé `RecLab-Tau-E7-42-….zip`, son empreinte et les mesures des deux époques. Petite [archive de reprise](REPRISE_AGENT.md) du code et des rapports dans `artifacts/handoff/RecLab-P7-colab-tau-20261229.zip`.

- Génération reproductible par `python -B scripts/build_colab_tau.py`. Jupyter valide les 11 cellules. Les 6 cellules exécutables ont passé le mode Vérifier sur CPU avec montage Drive simulé. Empreintes du moteur, des 68 fichiers Big et des poids E7-42 conformes. Lecture des deux lots de 192 interactions.
- Ruff et 44 tests réussis via `python -B -m pytest -q -p no:cacheprovider ai_engine/tests/test_colab_tau.py ai_engine/tests/test_tau_pilot.py ai_engine/tests/test_colab_ablations.py ai_engine/tests/test_ablations.py ai_engine/tests/test_exposure_probes.py backend/tests/test_replay_gate.py`. Sur fixture synthétique CPU, reprise après interruptions train et validation, poids et mesures identiques à l’exécution continue, export vérifié et refus d’une sortie altérée. CUDA et Drive réel restent à vérifier. Aucun gel ni ouverture de Small.

## Relais P7 · pilote de τ et score Q

**PARTIAL.** [Résultats et plan du pilote](tau_pilot.md). Deux bras appariés, trois graines, six entraînements courts des modules AHSA et CQL avec l’encodeur et le juge gelés. Les 106 mises à jour par phase ne reproduisent pas le blocage de τ du modèle complet. Sur 384 profils, réduire de moitié la contribution directe dans le score de E7 fait baisser la répétition immédiate de 33,93 % à 23,98 % au prix de 0,73 % de NDCG@10. E2 reste à 14,84 % de répétition sur ces mêmes profils.

- **Preuves.** `scripts/tau_pilot.py`, `scripts/evaluate_tau_pilot.py`, puis `python -B scripts/review_tau_pilot.py tau-decay-v1`. Sorties privées dans `artifacts/tau_pilots/tau-decay-v1/` et `artifacts/tau_evaluations/tau-decay-v1/`. Durées CPU de 47,1 s jusqu’au sixième entraînement et 95,1 s d’évaluation. Vérification des 68 166 événements de classement, 136 intervalles et 3 600 choix, retours et pénalités.
- **Tests.** Ruff et 46 tests réussis avec `python -B -m pytest -q -p no:cacheprovider ai_engine/tests/test_tau_pilot.py ai_engine/tests/test_exposure_probes.py ai_engine/tests/test_ablations.py ai_engine/tests/test_context_rollout_probe.py ai_engine/tests/test_contextual.py backend/tests/test_replay_gate.py`. Le test du pilote sur fixture utilise des poids synthétiques et entraîne uniquement des modules temporaires.
- **Suite.** Discuter une phase AHSA seule à budget complet pour la graine 42. Aucune relance distante, aucun changement du service ou des références. Campagne CPU complète en pause, aucun gel, Small fermé. [Archive de reprise](REPRISE_AGENT.md) sur le PC d’origine dans `artifacts/handoff/RecLab-P7-tau-20261229.zip`, sans données, traces privées ni poids.

## Relais P7 · diagnostic de l’exposition

**PARTIAL.** Les [quatre diagnostics](exposure_diagnostic.md) sont terminés, sans entraînement. L’analyse du train porte sur 92 788 événements. Les contributions à état fixé sont de +14,37 et +9,03 points de répétition pour les deux premiers niveaux de catégories. L’essai qui ignore la dernière exposition dans Q réduit la répétition immédiate, avec une hausse à deux positions. À la validation, les 22 626 807 couples état–catégorie actifs sont à la borne de 15 secondes pour E6 et E7 aux graines 42 et 101. La part aux bornes atteint 92,06 % pour E7 à la graine 73. La décroissance AdamW sur la base logarithmique est une explication possible à tester par un essai contrôlé.

- Les preuves sont dans `artifacts/exposure_probes/`. `python -B scripts/review_exposure.py` contrôle les empreintes, le signal de coût, les effectifs, les 51 intervalles, les recouvrements à historique fixé et un échantillon de 960 choix avec retour et pénalité. La vérification indépendante maintient désormais l’exclusion du préfixe après sa sortie de la fenêtre d’exposition. Nouvelle exécution de `python -B scripts/review_ablations.py context` réussie sur les 2 880 décisions et 90 intervalles précédents. Les sorties originales restent inchangées.
- Ruff et 41 tests réussis avec `python -B -m pytest -q -p no:cacheprovider ai_engine/tests/test_exposure_probes.py ai_engine/tests/test_ablations.py ai_engine/tests/test_context_rollout_probe.py ai_engine/tests/test_contextual.py backend/tests/test_replay_gate.py`.
- Le pilote proposé à ce stade est désormais documenté dans [le rapport](tau_pilot.md). [Archive antérieure](REPRISE_AGENT.md) dans `artifacts/handoff/RecLab-P7-exposition-20261229.zip` avec sources et rapports, sans poids, traces privées ou données.

## Relais P7 · revue des ablations sur Big

**PARTIAL.** Les [quinze entraînements Colab](ablations_big.md) sont vérifiés et les ablations E3, E6, E8 sont évaluées face à E2 et E7 aux graines 42, 73 et 101. Le [guide de reprise](REPRISE_AGENT.md) et le [message à copier](PROMPT_REPRISE.md) décrivent les contrôles locaux. Archive de reprise du code et des rapports sur le PC d’origine dans `artifacts/handoff/RecLab-P7-resultats-20261229.zip`. Les données, traces individuelles, poids, médias et secrets sont exclus. Aucune publication.

- **Import.** `scripts/import_ablations.py` a validé le ZIP 09/09 et importé les neuf sorties T4 en préservant les six références. Les neuf calculs représentent 12 h 44 min 45 s. Aucun nouvel entraînement local ou distant. Les durées, empreintes, chemins, requête pgAdmin et commandes sont dans le [rapport](ablations_big.md#consulter-et-reproduire).
- **Validation.** `scripts/ablation_ranks.py`, `scripts/ablation_context.py` et `scripts/ablation_report.py` ont produit le classement et les simulations. Seule la série complète de rangs `full-ablations-v1` est utilisée. Un premier essai de calcul de rangs, arrêté après la première partition avant la mise en forme du script, reste hors rapport. Les rangs de référence et les données du test restent inchangés. `python -B scripts/review_ablations.py` confirme les 84 intervalles de classement globaux et les 40 par groupe après tri des profils avant rééchantillonnage, ainsi que 144 sessions, 2 880 décisions et 90 intervalles de simulation.
- **Services.** Indexation PostgreSQL vérifiée avec 15 entraînements Colab et 30 checkpoints. Les évaluations de classement représentent 15 exécutions et 162 mesures pour `full-ablations`. L’export `full-main` reste à 12 et 234. API réelle sur 5174 avec 54 agrégats de classement, 30 écarts entre variantes et 90 indicateurs contextuels pour `full-ablations`. Aucun replay. `scripts/after_campaign.py --check` confirme la pause de la campagne CPU et le suivi interrompu. Empreinte de `full-E7-42` inchangée. Aucun gel.
- **Contrôles.** Ruff et 55 tests Python ciblés réussis, dont les vérifications des ablations, du classement, des simulations et de la fermeture du test. Côté interface, typage, 7 tests Vitest et compilation réussis. Le parcours Edge KuaiRec couvre les cinq politiques, les chiffres des tableaux, l’export et deux décisions simulées pour la graine 73. Débordement de la page sur mobile corrigé avec défilement limité aux tableaux. Captures vérifiées dans `artifacts/qa/real-ablations/`. Pour ce parcours, utiliser `$env:RECLAB_E2E='pilot'` et `$env:RECLAB_TEST_PORT='5174'` puis `npm.cmd --prefix frontend run e2e -- --grep "KuaiRec"` avec le service réel actif.

**Prochaine étape.** Discuter avec le propriétaire des 0,94 % gagnés en NDCG@10 par E7, des 18,96 points de répétition supplémentaires face à E2 et des faibles écarts face à E6 et E8. Aucune relance requise. Small reste fermé jusqu’à la revue et à une autorisation explicite.

## Historique du 28 décembre 2026

## Relais P7 · notebook des neuf ablations

Statut PARTIAL. [Notebook autonome](../notebooks/RecLab_Ablations_Colab.ipynb) livré avec son [guide Colab](colab_ablations.md). E8, E3 et E6 aux graines 42, 73 et 101 réutilisent le moteur et le budget de la campagne initiale. Le propriétaire a demandé le notebook et garde la main sur son lancement. Aucun nouvel entraînement Big ni transfert vers Google. Au retour de `RecLab-Ablations-09-sur-09-….zip`, vérifier l’empreinte, les 105 fichiers et l’index avant de préparer un import distinct. Small reste fermé.

Vérifications du 28 décembre. Génération reproductible avec `python -B scripts/build_colab_ablations.py`, SHA-256 du notebook `94554f35c8311e170a5e40374d3aebae9bea600b5c21e339210d96b4c100b32f`. Format Jupyter valide et six cellules de code vérifiées en mode vérification avec montage Drive simulé. Contrôle de l’archive Big locale, 68 fichiers vérifiés, effectifs et 64 partitions conformes, entrées du premier lot lues pour les trois variantes sur train et validation. Fixture synthétique CPU avec les 14 sources du paquet, interruption en phase CQL, reprise et égalité des poids face au calcul continu pour chacune des trois variantes. Ruff et 49 tests ciblés réussis, dont 5 contrôles autonomes du notebook. CUDA et Google Drive réels restent à tester.

## Relais P7 · classement et diversité

Le [classement sans terme direct d’exposition](big_validation.md#classement-sans-terme-direct-dexposition) a été vérifié sur les trois graines. Sur 6 884 profils et 1 156 061 événements, le NDCG@10 de l’essai atteint 0,110715 contre 0,111303 pour E2 et 0,112348 pour E7. La variante recule de 0,53 % face à E2 tout en répétant moins les thèmes en simulation. Les répétitions à 60 s dans les journaux expliquent le gain global de E7. Discuter du compromis et du budget avec le propriétaire avant tout entraînement.

Preuves locales du 28 décembre. `scripts/big_rank_probe.py full-main e7-no-direct-v1` en 273,76 s et `scripts/summarize_rank_probe.py e7-no-direct-v1` en 63,45 s. Les 32 partitions et les candidats reproduisent les deux empreintes de `full-main`. Vérification des 3 468 183 rangs de E2, des agrégats officiels de E2 et E7, des six checkpoints et de 28 intervalles appariés. Second calcul des scores de classement de E2 et de la variante pour les 6 884 profils aux trois seuils. Tri indépendant des 576 rangs de la variante du premier lot sur les trois graines. Ruff et 44 tests ciblés réussis. Campagne en pause, gel absent et `replay=false`.

Les [sessions simulées sur Big](contextual_validation.md) ont été calculées sans entraînement et sans accès au test. Statut P7 PARTIAL. Revoir le compromis entre classement et répétition avec le propriétaire. Discuter E8 puis E3, et E6 pour le partage hiérarchique. Le notebook est prêt à être lancé par le propriétaire. Small reste fermé. Le [guide](REPRISE_AGENT.md) et le [message à copier](PROMPT_REPRISE.md) décrivent la suite. Nouvelle archive du code et des rapports sous `artifacts/handoff/RecLab-P7-ablations-20261228.zip`.

Le diagnostic [sur trajectoires modifiées](contextual_validation.md#trajectoires-sans-terme-direct-dexposition) est terminé. `scripts/context_rollout_probe.py colab-v1 e7-no-direct-v1` a produit 41 304 sessions et 826 080 décisions en 135,81 s. Avec historique, retirer le terme direct d’exposition du score de E7 réduit la répétition à 14,22 % contre 34,15 % pour E7 et 15,19 % pour CQL. Le visionnage prédit baisse légèrement. Les six poids et les exports précédents ont été conservés.

Contrôles du diagnostic réussis sur le PC d’origine. Empreintes des sources de calcul, des six poids et des exports. Vérification du support des 826 080 décisions, recalcul indépendant des scores de sélection, choix, prédictions, pénalités et fenêtres de 60 secondes sur 384 sessions soit 7 680 décisions. Recalcul de 36 intervalles appariés à 95 %. Ruff et 27 tests ciblés réussis, dont les quatre nouveaux tests de `ai_engine/tests/test_context_rollout_probe.py`. Campagne CPU en pause, gel absent, `replay=false`.

Les commandes `cli contextual`, `cli summarize-contextual` et `scripts/context_probe.py` ont produit `artifacts/contextual/colab-v1/`. L’exécution couvre 3 304 320 décisions, 6 884 profils, quatre politiques, trois graines et deux scénarios. Avec historique, les répétitions consécutives passent de 15,19 % à 34,15 %. Les 826 080 choix E7 ont été reproduits pour le diagnostic du score. Le terme direct d’exposition modifie 266 285 choix à historiques constants. Le premier contrôle du protocole a révélé l’ordre de tri différent des clés entières après passage en JSON. Reconstruire les clés entières à la lecture a reproduit l’empreinte d’origine, sans modifier les traces. Un test couvre ce cas.

Vérifications sur le PC d’origine. Concordance de 240 choix réels du simulateur interactif avec le calcul par lots, sur les trois graines. Recalcul des mesures par le code de référence sur 768 trajectoires, des fenêtres de 60 s sur 15 360 décisions et des 18 intervalles E7 moins E2 par bootstrap indépendant. Ruff, 59 tests Python ciblés, 4 tests PostgreSQL en mode réel, typage, 7 tests Vitest, compilation Vite et 5 parcours Edge en 34,8 s réussis. Captures inspectées dans `artifacts/qa/real/contextual.png` et `contextual-mobile.png`. L’API locale sur 5174 fournit les 72 mesures de la synthèse, avec `replay=false`.

## Relais P7 antérieur à la simulation

Commencer par le [message de reprise](PROMPT_REPRISE.md) et le [guide de l’agent](REPRISE_AGENT.md). La prochaine tâche est de revoir les résultats Big avec le propriétaire et de discuter du budget des ablations. L’ouverture de Small reste en attente de son accord. La branche locale `travail/colab-p7` s’appuie sur `e976d9e` et inclut des changements non publiés. Pour un autre poste, utiliser la copie de reprise `artifacts/handoff/RecLab-P7-20261228.zip` préparée sans les données, les identifiants ni les poids.

Contrôle du relais sur le PC d’origine, `scripts/review_big.py` a confirmé les 78 agrégats. `scripts/after_campaign.py --check` a confirmé la pause. Aucun fichier de gel réel. Le service 5174 a retourné les quatre rapports Big, les deux diagnostics et zéro synthèse de replay. Ruff et les 26 tests autonomes ont réussi. Les deux tests qui requièrent des poids synthétiques sont exclus de cette commande et font partie des contrôles ciblés du poste d’origine.

## P6 et P7 · validation complète de Big

**Revue commune à faire avant toute ouverture de Small.** Le propriétaire a demandé de maintenir le test fermé. Aucun gel, aucune lecture de feedback réservé ni relance de la campagne locale. `scripts/after_campaign.py --check` indique la pause de `full-E7-42` et l’arrêt du suivi. Empreinte du dernier checkpoint inchangée. Le Live utilise toujours le pilote.

La [revue Big](big_validation.md) donne les commandes et les mesures complètes. Import de six modèles E2/E7 sur Tesla T4, graines 42, 73 et 101, soit 28 859,66 s cumulées. Deux passages de `scripts/import_colab.py` ont validé la même archive et préservé tous les fichiers. Les deux adaptations CUDA sont vérifiées avec le générateur Colab. Les 64 partitions et les six meilleurs checkpoints correspondent. Inférence des six modèles sur CPU par `cli inspect --real`. La reprise CUDA n’a pas été exercée.

Validation Big `full-main` en 957,96 s pour les trois graines et quatre politiques, 32 partitions par graine. Contrôle des chemins commun et indépendant sur 577 événements réels et sur fixture. Les résultats appariés sur 6 884 profils donnent un écart NDCG@10 de +0,001045 et un écart MAE de −0,000381 pour E7 face à E2. `python scripts/review_big.py` a recompté 13 872 732 traces et vérifié les poids, les empreintes, les 234 moyennes et les 78 agrégats, IC et écarts-types compris. Après `python -m backend.app.index` en mode réel, PostgreSQL contient pour cette campagne 6 entraînements, 12 checkpoints, 360 mesures d’entraînement et 12 évaluations. Les 234 lignes de résultats ont été comparées aux valeurs, intervalles, effectifs et empreintes de l’export.

Le contrôle `full-v1` et `scripts/judge_support.py` montrent une MAE du juge de 0,22514 contre 0,20988 pour la référence. Il fait mieux sur les vidéos présentes au train et moins bien sur les nouvelles. Cette ventilation est exploratoire. La simulation contextuelle utilise le juge E2 de la graine sélectionnée pour toute la paire Colab et ses références. La synthèse du replay sur trois graines est implémentée, contrôlée sur des exports synthétiques et protégée par le futur gel.

Ruff, Alembic check, 50 tests Python ciblés en mode fixture, 4 tests de persistance en mode réel, TypeScript, 7 tests Vitest et compilation Vite réussis. `python scripts/lab.py check --real --e2e` a vérifié 690 lignes API, dont 234 de la campagne Colab, puis 5 parcours Edge en 33,3 s. Export JSON complet identique à l’API. Captures inspectées dans `artifacts/qa/real/big-validation.png`, `big-mobile.png` et `campaign.png`. Les commandes ciblées figurent dans la [transmission](REPRISE_AGENT.md).

# Historique du 22 décembre 2026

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
|P6 CQL|P5|loss, reprise et checkpoints|PASS|cli inspect --real, scripts/review_big.py, tests de reprise CPU du 22/12|artifacts/runs/colab-full-*, artifacts/forwards|6/6 entraînements Colab, reprise prouvée sur fixture CPU seulement, campagne PC en pause|
|P7 évaluation|P6|replay et ablations|PASS|scripts/review_final.py, cli review-replay --real, scripts/review_big.py, scripts/review_ablations.py, scripts/ablation_report.py, scripts/review_exposure.py, scripts/review_tau_pilot.py, scripts/build_colab_tau.py, scripts/review_colab_tau.py, scripts/probe_tau_offset.py, scripts/tau_sensitivity.py, scripts/tau_offset_sources.py, scripts/review_tau_sensitivity.py, scripts/build_colab_tau_v2.py, scripts/receive_tau_v2.py, scripts/review_tau_v2.py, scripts/probe_tau_v2_profile.py, scripts/tau_v2_within_category.py, scripts/review_tau_separation.py, scripts/review_half_replication.py|artifacts/replays/small-v04, docs/resultats_small.md, artifacts/exports/full-main, artifacts/exports/full-ablations, artifacts/contextual/full-ablations, docs/gel_replay.md, docs/evaluation_protocol.md, docs/audit_scientifique.md, docs/ablations_big.md, docs/exposure_diagnostic.md, docs/tau_pilot.md, docs/colab_tau.md, docs/tau_validation.md, docs/tau_sensitivity.md, docs/colab_tau_v2.md, docs/tau_v2_results.md, docs/tau_separation.md, artifacts/tau_audits, artifacts/tau_evaluations|15 politiques préservées, τ v1 vérifié sur Big, 14 réglages à poids fixes contrôlés sans avantage robuste, trois têtes τ V2 et séparation vérifiées, coefficient 0,5 reproduit, audit terminé, v0.4 gelée et vérifiée, replay audité, compromis sur le support admissible|
|P8 vidéo|P3|session avec vidéo sous licence, score, repli et persistance|PASS|pytest backend/tests/test_films.py, npm run e2e en mode pilot|media/films.csv, artifacts/live, artifacts/qa/real|transfert exploratoire uniquement|
|P9 interface|P3–8|huit routes|PASS|npm run build, Playwright pilot et final, contrôles des huit espaces sous Edge|frontend, artifacts/qa/final-20261229|Big et Small agrégé, comparaison interactive et illustration de τ|
|P10 validation|P7–9|E2E et répétabilité|PARTIAL|pytest, Playwright, scripts/lab.py check|artifacts/qa|Windows testé, CI distante et installation Docker propre non validées|
|P11 livraison|P10|démo et manuscrits|PARTIAL|scripts/final_tables.py, Tectonic, frontend/scripts/render-defense.mjs|docs/paper/article.pdf, docs/memoire.pdf, docs/soutenance.pdf|article conforme aux rubriques communiquées, validation de l’équipe et Docker à confirmer|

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
