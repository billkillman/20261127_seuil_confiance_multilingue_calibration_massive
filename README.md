# Un seuil de confiance réglé en anglais tient-il en français, et que gagne un recalage sur 500 exemples ?

> **En bref.** Le défaut se reproduit : le seuil anglais laisse passer plus d'erreurs en français. Le recalage sur 500 exemples ne rétablit pas la cible, contrairement à la source ; seul l'encodeur français la tient, avec moins de couverture. Précision des réponses acceptées (%) : 92,1 [90,6 ; 93,4] pour XLM-R-en, recalé fr (500 items), contre 95,9 [94,8 ; 97,1] pour CamemBERT-fr, recalé fr (référence) (2974 exemples de test, échelle complète).

## Sommaire

1. [La question](#la-question)
2. [Le protocole](#le-protocole)
3. [Les résultats](#les-résultats)
4. [Ce qu'il faut retenir](#ce-quil-faut-retenir)
5. [Rejouer l'expérience](#rejouer-lexpérience)
6. [Contenu du dépôt](#contenu-du-dépôt)
7. [Références](#références)
8. [Glossaire](#glossaire)

## La question

Un classifieur d'intentions accepte une réponse quand sa confiance dépasse un seuil, réglé pour que 95 % des réponses acceptées soient justes. On se demande si ce seuil, réglé sur des requêtes anglaises, reste fiable quand on l'applique aux mêmes requêtes traduites en français. L'expérience entraîne un modèle multilingue (XLM-R) sur l'anglais seulement et lui applique le seuil anglais en français. On recale ensuite ce seuil avec quelques centaines d'exemples français, puis on compare le tout à un modèle français (CamemBERT) entraîné et recalé en français. La comparaison dit s'il faut recaler le seuil par langue, avec combien d'exemples, et si un modèle dans la langue cible accepte plus de réponses à précision égale.

**Hypothèse testée.** Sur items parallèles MASSIVE en/fr, un classifieur fine-tuné en anglais dont le seuil à 95 % de précision est appliqué tel quel au français délivre moins de 94,5 % de précision sur les réponses acceptées (confiance en baisse moins que la précision, Gap > 0). Un recalage (température + seuil) sur 500 items français ramène la précision acceptée à ≥ 94 % avec une couverture ≥ 60 %, et un encodeur français fine-tuné sur le train fr et recalé de la même façon atteint une couverture à 95 % supérieure ou égale d'au moins 5 points.

| | Référence | Nouvelle approche |
|---|---|---|
| **Approche** | CamemBERT fine-tuné sur français, seuil recalé en français | Encodeur multilingue réglé en anglais, seuil transféré puis recalé |
| **Principe** | Classifieur CamemBERT-base fine-tuné sur le train français de MASSIVE (60 intentions). Température et seuil visant 95 % de précision sont réglés sur 500 items de validation français, puis évalués sur le test français. | Classifieur XLM-R fine-tuné sur l'anglais uniquement ; son seuil à 95 % de précision, réglé sur l'anglais, est appliqué sans changement aux mêmes items en français (transfert interlingue), puis remplacé par un recalage par langue (température + seuil) sur 500 items français. Reproduit le défaut décrit (précision perdue > confiance perdue) et ses remèdes à échelle d'encodeur. |
| **Mise en œuvre** | transformers AutoModelForSequenceClassification, almanach/camembert-base, 3 époques, lr 5e-5, batch 32, max_length 64 ; confiance = probabilité softmax maximale ; température par minimisation de la NLL sur 500 items de validation ; seuil = plus petit seuil donnant ≥ 95 % de précision sur ces 500 items. | transformers, FacebookAI/xlm-roberta-base fine-tuné 3 époques sur le train en (lr 3e-5, batch 32, max_length 64). Mesures sur test en et fr (items alignés par id) : perte de précision, perte de confiance, Gap, précision/couverture au seuil anglais, ECE avant/après temperature scaling, précision/couverture après recalage sur 50, 200 et 500 items fr de validation. |
| **Modèles** | [`almanach/camembert-base`](https://huggingface.co/almanach/camembert-base) | [`FacebookAI/xlm-roberta-base`](https://huggingface.co/FacebookAI/xlm-roberta-base) |

## Le protocole

```mermaid
flowchart LR
    D["Jeu public<br/>mteb/amazon_massive_intent"] --> S["Même découpage<br/>2974 exemples de test"]
    S --> R["Référence<br/>CamemBERT fine-tuné sur français, seuil recalé en français"]
    S --> N["Nouvelle approche<br/>Encodeur multilingue réglé en anglais, seuil transféré puis…"]
    R --> M["Mêmes métriques<br/>Précision des réponses acceptées %, Couverture au seuil %, ECE %, Pré…"]
    N --> M
    M --> C["Comparaison<br/>intervalles de confiance à 95 %"]
```

- **Données** : [`mteb/amazon_massive_intent`](https://huggingface.co/datasets/mteb/amazon_massive_intent) (configuration `fr`), évaluation sur le découpage `test` (2974 exemples). Seul jeu chargeable avec items parallèles en/fr, intentions étiquetées proches (60 classes, arbre scénario/intention) et effectifs suffisants pour recaler sur 500 items puis tester sur plus de 1 000.
- **Écarts avec des données réelles** : Requêtes courtes d'assistant vocal (domotique, agenda), non des e-mails ni du domaine financier ; 60 classes et non ~300 ; français traduit, pas spontané ; classes équilibrées ; encodeurs de 110-270 M de paramètres et non des modèles de décision de 26-57 Md ; en/fr plus proches que les langues à faibles ressources, donc écarts attendus modestes.
- **Déroulé** : Les configurations en et fr de mteb/amazon_massive_intent (60 intentions) sont chargées, puis la validation et le test sont alignés par id : ce sont les mêmes requêtes dans les deux langues. CamemBERT-base est fine-tuné sur le train français (lr 5e-5) et XLM-R-base sur le train anglais (lr 3e-5), 3 époques chacun, avec un quota égal par classe quand on sous-échantillonne. La température (minimisation de la NLL) et le seuil visant 95 % de précision sont réglés sur 500 items de validation, en anglais pour le transfert et en français pour le recalage. Un repli explicite et signalé s'applique quand 95 % est hors d'atteinte. Tout est évalué sur le même test français : précision acceptée, couverture, ECE à 15 tranches, macro-F1, précision par scénario, et écarts fr − en appariés avec le Gap. Les intervalles viennent d'un bootstrap de 1 000 rééchantillons, et chaque configuration doit battre un prédicteur trivial pour être éligible. Une courbe de budget (50/200/500 items) mesure la stabilité du recalage.
- **Deux échelles, un seul code** : l'échelle réduite (300 exemples, CPU, 8 min) valide la mécanique ; l'échelle complète (GPU T4 (Google Colab), 7 min) donne les résultats.

![À gauche, nombre d'items de test par scénario](figures/data_overview.png)

*À gauche, nombre d'items de test par scénario (niveau 1 de l'arbre des intentions). À droite, longueur en mots des mêmes requêtes en anglais et en français.*

**Les métriques**

| Métrique | Ce qu'elle mesure | Meilleur si |
|---|---|---|
| Précision des réponses acceptées (%) ★ | Part de réponses justes parmi celles dont la confiance dépasse le seuil, sur le test français jamais vu au réglage (0 par convention si rien n'est accepté, cas déclaré inéligible). | plus haut |
| Couverture au seuil (%) | Part des requêtes de test acceptées automatiquement au seuil retenu ; le reste est escaladé vers un humain. | plus haut |
| ECE (%) | Écart moyen entre la confiance affichée et la précision réelle, sur 15 tranches de confiance. | plus bas |
| Précision brute (%) | Part de réponses justes sur tout le test, sans seuil. | plus haut |
| Macro-F1 (%) | Moyenne sur les classes du F1 (compromis précision/rappel), qui donne le même poids à chaque intention. | plus haut |
| Précision au niveau scénario (%) | Part de prédictions dont le scénario (niveau 1 de l'arbre des intentions) est juste. | plus haut |
| Écart de précision fr − en (points) | Précision de XLM-R en français moins en anglais sur les mêmes requêtes ; négatif si le français est moins bien traité. | — |
| Écart de confiance fr − en (points) | Confiance moyenne de XLM-R en français moins en anglais sur les mêmes requêtes. | — |
| Gap (points) | Écart de confiance moins écart de précision : positif quand la confiance baisse moins que la précision, signe d'un excès de confiance en français. | plus bas |
| Précision fr au seuil anglais (%) | Précision des réponses françaises acceptées avec le seuil et la température réglés en anglais. | plus haut |

★ métrique principale : c'est elle qui tranche la question.

## Les résultats

| Approche | Précision des réponses acceptées (%) ★ ↑ | Couverture au seuil (%) ↑ | ECE (%) ↓ | Précision brute (%) ↑ | Macro-F1 (%) ↑ | Précision au niveau scénario (%) ↑ | Écart de précision fr − en (points) | Écart de confiance fr − en (points) | Gap (points) ↓ | Précision fr au seuil anglais (%) ↑ | Latence médiane (ms) ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CamemBERT-fr, recalé fr (référence) (référence) | **95,9 [94,8 ; 97,1]** | 37,1 [35,5 ; 38,8] | 8,46 [7,29 ; 9,82] | **80,9 [79,5 ; 82,3]** | **63,8 [62,5 ; 66]** | **90,2 [89,2 ; 91,2]** | — | — | — | — | 10,2 |
| XLM-R-en, seuil anglais transféré (nouvelle approche) | 91,4 [90 ; 92,7] | **56,4 [54,6 ; 58,1]** | 5,72 [4,83 ; 7,36] | 77 [75,4 ; 78,5] | 62,3 [60,8 ; 64,6] | 85,4 [84,2 ; 86,7] | -7,06 [-8,24 ; -5,88] | -3,29 [-3,85 ; -2,71] | 3,77 [2,61 ; 4,94] | 91,4 [90 ; 92,7] | 10,4 |
| XLM-R-en, recalé fr (500 items) (nouvelle approche) | 92,1 [90,6 ; 93,4] | 50,1 [48,3 ; 51,9] | **3,4 [2,93 ; 5,18]** | 77 [75,4 ; 78,5] | 62,3 [60,8 ; 64,6] | 85,4 [84,2 ; 86,7] | -7,06 [-8,24 ; -5,88] | -3,29 [-3,85 ; -2,71] | 3,77 [2,61 ; 4,94] | 91,4 [90 ; 92,7] | 10,4 |

★ métrique principale · ↑ plus haut = meilleur · ↓ plus bas = meilleur · entre crochets : intervalle de confiance à 95 % (bootstrap) · en gras : la meilleure valeur.

![Valeur de chaque métrique par approche](figures/comparison.png)

*Valeur de chaque métrique par approche (★ : métrique principale, à maximiser) ; les barres d'erreur donnent l'intervalle de confiance à 95 % sur 2974 exemples de test.*

![Précision réelle en fonction de la confiance affichée, par tranche de confiance. Sous la…](figures/reliability.png)

*Précision réelle en fonction de la confiance affichée, par tranche de confiance. Sous la diagonale, le modèle est trop sûr de lui.*

![Moyenne et écart-type sur 10 tirages, pour chaque budget de recalage. La ligne pointillée…](figures/calibration_budget.png)

*Moyenne et écart-type sur 10 tirages, pour chaque budget de recalage. La ligne pointillée marque la précision visée ; à droite, part des tirages sans repli.*

![Précision brute par scénario sur le test, pour XLM-R en anglais et en français et pour Ca…](figures/scenario_accuracy.png)

*Précision brute par scénario sur le test, pour XLM-R en anglais et en français et pour CamemBERT en français. Les scénarios sont triés par écart fr − en de XLM-R.*

**Lecture** (confiance moyenne). À l'échelle complète (MASSIVE en/fr, 2 974 items de test, GPU T4), le défaut décrit par la source se retrouve. Le seuil réglé en anglais donne 91,4 % de précision acceptée en français (IC 90,0–92,7), contre 94,5 % en anglais. La précision chute de 7,1 points, la confiance de 3,3 seulement, soit un Gap de +3,8 (IC 2,6–4,9). Le sens est conforme à la source (93,5 % en français), mais l'ampleur est plus forte, avec un XLM-R fine-tuné sur l'anglais seul. Le recalage sur 500 items français n'atteint pas la cible : 92,1 % (IC 90,6–93,4) avec 50 % de couverture, alors que la source revient à 94,9 %. L'ECE passe de 5,7 % à 3,4 %. CamemBERT recalé tient 95,9 % (IC 94,8–97,1) avec 37 % de couverture. Il n'est pas comparable à XLM-R à précision égale, et il est probablement sous-entraîné. Un seul tirage de recalage et un seul entraînement par modèle limitent la portée. L'échelle réduite (300 exemples, CPU) ne mesure rien d'exploitable et son verdict sur la couverture s'inverse à l'échelle complète.

## Ce qu'il faut retenir

**Réserves**

- XLM-R recalé accepte davantage de réponses (50 % contre 37 %) parce qu'il tolère plus d'erreurs (92 % de précision contre 96 %). Cela ne prouve pas qu'il soit plus utile à précision égale.
- Les intervalles affichés sous-estiment l'incertitude : le recalage sur 500 items est un seul tirage et chaque modèle n'a été entraîné qu'une fois. Le fait que le recalage ne rétablisse pas 95 % ici n'est pas établi comme général, mais la règle de seuil utilisée est optimiste.
- La couverture de 37 % de CamemBERT à 95 % est vraisemblablement sous-estimée, et son avantage éventuel sur le modèle multilingue aussi. Cette valeur est celle d'une référence probablement peu entraînée, pas d'un encodeur français bien réglé.
- La perte de 7,1 points et le Gap de +3,8 points sont ceux d'un modèle entraîné en anglais seulement. Ils ne se comparent pas aux 1,8 et +0,9 point de la source. Ils montrent le sens du défaut, pas son ampleur pour un modèle multilingue. Une partie des « erreurs » tient à des étiquettes ambiguës.

**Limites**

- Requêtes courtes d'assistant vocal traduites, à 60 classes équilibrées : l'écart en/fr attendu est plus faible que sur des messages spontanés ou des langues peu dotées.
- Encodeurs de 110 à 280 M de paramètres au lieu de grands modèles de décision : le mécanisme du défaut peut différer.
- Les intervalles ne couvrent que l'aléa du test, pas celui du tirage des items de recalage ni celui de l'entraînement (une seule graine).
- Quand 95 % est hors d'atteinte au recalage, le seuil de repli ne garantit pas la précision visée, et une précision fixée à 0 quand rien n'est accepté est une convention, pas une mesure.
- À l'échelle réduite, les modèles sont sous-entraînés : les chiffres servent à valider la chaîne, pas à trancher l'hypothèse.

**Pistes d'amélioration**

- Les 95 % visés valent en moyenne sur les intentions fréquentes. Les intentions rares sont probablement escaladées beaucoup plus souvent ou moins bien traitées.
- Il ne faut pas lire la ligne à 94,0 % comme un seuil anglais qui tiendrait en français. Elle combine un seuil et des probabilités incompatibles.
- Les résultats de l'échelle réduite ne disent rien sur la comparaison. Seuls ceux de l'échelle complète comptent.

## Rejouer l'expérience

```mermaid
flowchart LR
    A["1. Jeu public<br/>se faire une conviction"] --> B["2. Vos données<br/>même protocole, même code"]
    B --> C["3. Décision<br/>sur vos métriques métier"]
```

### Sur le jeu public

```bash
pip install -r requirements.txt
jupyter lab experiment.ipynb
```

Dans la cellule de paramètres : `PHASE = "public"`, puis `SCALE = "reduced"` (quelques minutes sur CPU, pour vérifier) ou `SCALE = "full"` (résultats publiés ; GPU T4 (Google Colab), 7 min). Les résultats sont écrits dans `outputs/results_public.json`, les figures dans `outputs/figures/` (les résultats publiés en sont une copie, dans `results/` et `figures/`).

### Sur vos données (environnement de services financiers)

Le même protocole, sur vos données, dans votre environnement : seule la cellule `PRIVATE_CONFIG` s'adapte. Le code de cette phase a été exécuté de bout en bout sur un jeu factice écrit comme un vrai export (dossier de fichiers, CSV « ; » en Windows-1252, colonnes à faire correspondre), contre un service simulé à la convention OpenAI (clé lue dans un fichier de secret), modèles chargés hors ligne.

**1. Préparer le jeu de données.** Colonnes attendues (les noms peuvent différer : on les fait correspondre dans `PRIVATE_CONFIG["columns"]`) :

| Colonne attendue | Type | Contenu |
|---|---|---|
| `text` | str | Corps du message ou de l'e-mail, anonymisé |
| `reason` | str | Motif de niveau 1 (étiquette validée) |
| `sub_reason` | str | Sous-motif de niveau 2 (étiquette validée) |
| `received_at` | datetime | Date de réception, pour le découpage temporel |
| `language` | str | Langue du texte (fr, en…) |
| `text_en` | str | Traduction anglaise optionnelle (humaine de préférence) pour mesurer le transfert en/fr ; peut être vide |

Volume conseillé : ≥ 1 500 textes étiquetés par langue évaluée (500 pour recaler, 1 000 pour tester), et ≥ 5 000 pour entraîner ; ≥ 10 exemples par sous-motif dans le test

**Conditions pour que la comparaison soit concluante**

- Étiquettes validées par au moins deux annotateurs sur un échantillon, avec accord inter-annotateurs (kappa) documenté
- Découpage temporel : recalage sur la période la plus ancienne, test sur la plus récente, sans recouvrement ni doublons de fils d'e-mails
- Au moins 500 textes de recalage et 1 000 de test, disjoints, tirés de la même période et du même canal
- Couvrir toutes les classes proches de la taxonomie ; signaler à part les classes de moins de 10 exemples
- Textes anonymisés (noms, IBAN, numéros de carte, adresses) avant extraction
- Exclure les textes générés automatiquement, les accusés de réception et les e-mails à pièce jointe seule
- Si une traduction anglaise est utilisée, préférer une traduction humaine à une traduction par LLM, qui surestime la facilité

**Constituer l'extraction.** Extraire des messages et e-mails récents déjà routés et dont l'étiquette a été confirmée par un conseiller ou un annotateur. Dédoublonner par fil de conversation, anonymiser, puis échantillonner par sous-motif avec un plafond par classe pour garder des classes rares. Découper par date en recalage, test et entraînement.

**2. Rendre les modèles disponibles hors ligne** (si l'environnement n'a pas accès à Internet) :

```bash
python download_models.py ./models --scale full   # sur un poste connecté
```

puis copier le dossier dans l'environnement et le désigner par `LOCAL_MODELS_DIR`. Les révisions téléchargées sont celles des résultats publiés.

**3. Configurer** l'environnement du notebook à partir de `private.env.example` (ou directement la cellule `PRIVATE_CONFIG`). Jamais de clé dans le notebook : une variable, un fichier de secret monté ou la saisie masquée.

| Variable | Rôle |
|---|---|
| `PRIVATE_DATA` | jeu de données : fichier ou dossier (csv, tsv, parquet, jsonl, json, xlsx) ; `fake` pour tester le code sur un jeu factice |
| `LOCAL_MODELS_DIR` | (facultatif) dossier des poids copiés localement (`org--nom/`), pour travailler sans Internet |
| `HTTPS_PROXY, SSL_CERT_FILE, PIP_INDEX_URL` | (facultatif) proxy, autorité de certification et miroir PyPI d'entreprise |
| `SERVICE_TIMEOUT_S, SERVICE_MAX_RETRIES` | (facultatif) délai (120 s) et tentatives (3) par appel de service |

**4. Lancer** avec `PHASE = "private"` (et `SCALE = "full"`). La cellule d'initialisation affiche une liste de contrôle (jeu, colonnes, modèles, services) et s'arrête sur ce qui manque, avant tout calcul. Les résultats sont écrits dans `outputs/results_private.json` (avec versions, machine, graine et empreinte des données).

**5. Interpréter.** Métriques métier à suivre : Précision des routages acceptés automatiquement, taux d'acceptation (couverture) à 95 % de précision visée, ECE, taux d'escalade vers un humain

**Garde-fous.** Ne jamais régler le seuil sur le jeu de test ; recaler à chaque changement de taxonomie ou de période ; ne pas publier d'extraits de textes clients ; surveiller la précision par sous-motif rare En phase `private`, le notebook refuse les services publics (OpenAI, Anthropic, Mistral, Hugging Face…) et le HTTP non chiffré, n'affiche aucune donnée brute et coupe la télémétrie des bibliothèques ; avec `LOCAL_MODELS_DIR`, il travaille sans accès à Internet.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `experiment.ipynb` | le notebook : question, données, deux approches, évaluation, analyse, bilan (sorties incluses) |
| `helpers.py` | fonctions communes : phases et échelles, services internes, lecture des données, mesures, figures |
| `results/results.json` | résultats publiés (échelle complète) : métriques, intervalles, latences, versions et machine |
| `results/results_reduced_scale.json` | résultats de l'échelle réduite (validation de la mécanique, CPU) |
| `figures/` | figures du notebook reprises dans ce README |
| `requirements.txt` | versions exactes des bibliothèques utilisées |
| `private.env.example` | variables d'environnement pour exécuter le notebook sur vos données |
| `download_models.py` | téléchargement des poids des modèles, pour un environnement sans Internet |

## Références

**Sources de l'approche**

- [Lost in Translation, Not in Confidence: Benchmarking and Calibrating Multilingual Decision Models (arXiv)](https://arxiv.org/abs/2611.33307)
- [Decision Index : kit de reproduction du benchmark des modèles de décision (GitHub)](https://github.com/apolinario/decision-index)

**Autres jeux de données examinés**

| Jeu | Accès | Intérêt | Pourquoi pas ici |
|---|---|---|---|
| [facebook/xnli](https://huggingface.co/datasets/facebook/xnli) | Hugging Face, libre | NLI à 3 classes, test humain de 5 010 items parallèles. | Tâche à paires de phrases éloignée du routage, licence non indiquée (CC BY-NC d'origine) ; 3 classes seulement. |
| [facebook/belebele](https://huggingface.co/datasets/facebook/belebele) | Hugging Face, libre | QCM de lecture parallèle, ~900 items par langue. | Un seul split de 900 items : insuffisant pour 500 de recalage plus un vrai test ; pas de classification. |
| [CohereLabs/Global-MMLU-Lite](https://huggingface.co/datasets/CohereLabs/Global-MMLU-Lite) | Hugging Face, libre | QCM parallèles avec métadonnées culturelles, test de 400 items. | Trop petit (400 test) et QCM de connaissances hors routage. |
| [textdetox/multilingual_toxicity_dataset](https://huggingface.co/datasets/textdetox/multilingual_toxicity_dataset) | Hugging Face, libre | Toxicité binaire fr/en, 5 000 items par langue. | fr et en non parallèles (écart confondu avec la difficulté), licence openrail++. |
| [DeepPavlov/banking77_fr](https://huggingface.co/datasets/DeepPavlov/banking77_fr) | Hugging Face, libre | 77 intentions de clients en français, 3 080 test. | Alignement item par item avec l'anglais non démontré (ordres différents), licence non précisée ; reste utile en validation complémentaire du domaine. |
| [juletxara/xnli_mt](https://huggingface.co/datasets/juletxara/xnli_mt) | Hugging Face, libre | XNLI traduit par machine. | Script de chargement, non chargeable en parquet. |
| [AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive) | Hugging Face, libre | MASSIVE d'origine avec slots. | Dépôt à script de chargement ; mteb/amazon_massive_intent en est la version parquet. |

**Licences**

- Jeu de données `mteb/amazon_massive_intent` : apache-2.0
- `almanach/camembert-base` : mit
- `FacebookAI/xlm-roberta-base` : mit
- Vérifier la licence de chaque modèle avant tout usage au-delà de l'évaluation.

## Glossaire

| Terme | Définition |
|---|---|
| **Confiance** | Plus forte probabilité que le modèle donne à une classe ; on accepte la réponse si elle dépasse un seuil. |
| **Couverture** | Part des requêtes acceptées automatiquement, sans escalade vers un humain. |
| **Temperature scaling** | Division des scores du modèle par un nombre T avant le softmax, pour rendre les probabilités plus justes sans changer la classe prédite. |
| **Recalage** | Nouveau réglage de la température et du seuil sur des exemples étiquetés de la langue cible. |
| **Repli du seuil** | Quand aucun seuil n'atteint 95 % sur les items de recalage, on prend celui de meilleure précision qui accepte au moins 5 % des items, et on le signale. |
| **ECE** | Erreur de calibration attendue : écart moyen entre la confiance affichée et la précision réelle. |
| **Items parallèles** | Mêmes requêtes dans deux langues, ce qui permet de comparer les langues à difficulté égale. |
| **Bootstrap apparié** | Rééchantillonnage au hasard des requêtes, en tirant la même requête dans les deux langues, pour mesurer l'incertitude d'un écart. |
| **Fine-tuning** | Ré-entraînement d'un modèle pré-entraîné sur des exemples étiquetés de la tâche visée. |
