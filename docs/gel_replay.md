# Gel du protocole final v0.4

**Gel effectué le 29 décembre 2026 à 17 h 57 UTC sur le PC d’origine. Les retours Small restent fermés.** Le propriétaire a validé la recommandation de geler le protocole. L’autorisation de consulter les retours et de lancer le test final reste distincte. Aucune évaluation sur ces retours n’a été exécutée lors du gel.

Le [texte v0.4](evaluation_protocol.md#plan-du-test-final-proposé-le-29-décembre-2026) est conservé octet pour octet. Son en-tête décrit l’état antérieur au gel. Cette fiche et le [journal des décisions](decisions.md) attestent de l’état actuel. Ne pas réécrire le texte, les sources ou les configurations couverts par le gel.

## Périmètre retenu

- **Comparaison principale.** AHSA-CQL historique E7 contre CQL E2, chacun aux graines 42, 73 et 101. Les six meilleurs checkpoints proviennent de `full-main`. Popularity et Greedy dérivé d’E2 sont les références secondaires. Les ablations Big, les têtes τ V2, le score à exposition réduite et le fil Live restent hors de cette comparaison.
- **Critères principaux.** Ratio de visionnage brut moyen et diversité ILD. La [règle conjointe](evaluation_protocol.md#analyse-appariée-et-règle-de-lecture-à-valider) utilise 1 000 tirages appariés des profils et deux intervalles à 97,5 % selon Bonferroni. Les intervalles à 95 % restent descriptifs. Une hausse conjointe exige deux bornes inférieures strictement positives. Aucune marge de non-infériorité.
- **Catalogue vérifié.** Le contrôle d’intégrité a calculé les empreintes des fichiers. La sélection SQL a utilisé les identifiants, les dates strictement postérieures à la validation Big et la présence des vidéos dans le train. Aucune colonne de retour de Small n’a été interrogée. Le masque correspond à la référence antérieure pour 1 379 profils, 52 533 paires et 918 vidéos distinctes, avec 20 à 106 choix admissibles par profil.
- **Limite.** Pour 12 profils, les 20 décisions sans remplacement épuiseront exactement le catalogue. L’ordre peut modifier la répétition consécutive, mais le ratio moyen et l’ILD définie sont invariants à l’ordre pour ces profils. Ils restent inclus. Les 16 548 sessions et 330 960 choix sont des volumes prévus.

## Preuves de conservation

| Élément | SHA-256 |
|---|---|
| `data/processed/real/frozen.json` | `7253ab471dd4c20f59699dbcb1b52494ab4c01cce2518031b836138cc3f396c1` |
| `docs/evaluation_protocol.md` | `b56e3e2be1283fd78dbcc1fdbaf4e9efec84fb456c8a8a51a2745ba19721218c` |
| Masque d’admissibilité | `7ca5bfa807d1e6237bbcdf77efa060921c7e6f054975901e9cd55635d6c84bf8` |
| `artifacts/exports/full-main/manifest.json` | `e3044bce18c5b1bdf69aa5507f0141bd1df2fbaffb2906db504b381df73f1c0f` |
| Copie privée `artifacts/handoff/gel-prive-v04-20261229.zip` | `931fe4d81ce17930f298f918887e688ecb6aa8d8fd614cae0c0512bac53bb8ad` |

Le fichier de gel est hors Git. Les 16 fichiers de la copie privée ont été comparés aux originaux, y compris le fichier de gel, le texte du protocole, les deux configurations et les douze sources suivies. Les poids et les données restent sur le poste. Le ZIP de reprise du code ne contient pas la copie privée.

La commande de gel a été exécutée **une seule fois** avec la validation `full-main` et les six identifiants du tableau du protocole, dans l’ordre E2 puis E7 pour chacune des graines 42, 73 et 101. Une seconde lecture indépendante en processus neuf a validé le contrat avec `protocol.checked()` et confirmé les six empreintes face au manifeste Big. Les deux services HTTP ont répondu en mode réel, avec `replay=false` et `replay_contract=null`.

### Vérifications sans lecture des retours

Sur le poste d’origine, à la racine, ces commandes relisent le statut et les empreintes. La commande de revue ne recalcule pas le masque.

```powershell
$py = '.\.venv\Scripts\python.exe'
Get-FileHash -Algorithm SHA256 data/processed/real/frozen.json
Get-FileHash -Algorithm SHA256 docs/evaluation_protocol.md
& $py -B -m ai_engine.rec_lab.cli review-replay --real
Invoke-RestMethod http://127.0.0.1:5174/health | Select-Object mode, replay, replay_contract
```

Le champ `frozen_file_present` doit être vrai. Le champ `small_checked` est faux pour cette commande de revue, qui se limite aux entrées du plan. Si une empreinte diffère, conserver les fichiers pour diagnostic et suspendre le test. Ne pas recréer le gel. La présence du fichier suffit à lever le verrou technique de la CLI. Garder le replay réel et l’activation de l’interface en attente de l’accord explicite d’ouverture.
