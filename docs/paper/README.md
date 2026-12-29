# Article remis comme rapport

[Lire le PDF de neuf pages](article.pdf) · [Source LaTeX](article.tex) · [Références](references.bib) · [Mesures Small](small_metrics.csv)

**Mohammed EZZHAR et Oussama EZZAHRI**<br>
Faculté des Sciences et Techniques de Marrakech (FSTG), Université Cadi Ayyad, Marrakech, Maroc.

L’article est en anglais. Il présente l’objectif, l’état de l’art et la méthode, distingue les validations Big du test final Small et confronte les résultats à ceux de Yan, Di, Li et al., FRec et CIRS. La section 8 précise les différences de métriques, de témoins et de population. Les deux captures commentées de l’interface se trouvent en page 8. Le fichier `draft.pdf` est le brouillon historique du pilote CPU. Le document de référence est **article.pdf**.

## Reproduction sans données individuelles

Depuis la racine de la copie extraite, `python scripts/verify_submission.py` compare la [synthèse agrégée](small_summary.json) et le CSV. Le script utilise uniquement la bibliothèque standard de Python 3.11. Dans le ZIP de remise, il vérifie aussi les poids et les empreintes incluses sans les charger.

Les tableaux, le graphique, les images et la bibliographie sont fournis. Compiler avec `tectonic --untrusted docs/paper/article.tex` depuis la racine. La compilation vérifiée utilise Tectonic 0.17.0, XeTeX et BibTeX. Tectonic peut nécessiter une première connexion pour ses paquets TeX. Les 12 références sont comprises dans les neuf pages. Pour régénérer les tableaux depuis les agrégats et les manifestes du ZIP, exécuter `python scripts/final_tables.py` dans une copie de travail. Le contrôle des empreintes initiales suppose les fichiers d’origine intacts.

Avec Node 24, exécuter `npm ci --prefix frontend` puis `node frontend/scripts/standalone.mjs`. Le fichier autonome généré dans `artifacts/submission/standalone/Resultats.html` reprend les composants de résultats et de décroissance. La construction nécessite les dépendances npm. Le fichier obtenu fonctionne hors connexion.

## Reproduction sur le poste de recherche

Le contrôle approfondi `python -B scripts/review_final.py` utilise les traces privées du test et les poids originaux. Il n’exécute aucune politique. Pour refaire les seules captures de l’interface avec Playwright, le service de présentation doit déjà fonctionner sur 5175 avec une décision contextuelle E7, graine 73. Exécuter `node frontend/scripts/capture-paper.mjs` sur une copie de travail puis recompiler le PDF. La première image montre un exercice sur la décroissance. La seconde présente les mesures réelles agrégées. Les sources et modèles du test gelé restent inchangés.
