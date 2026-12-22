# CNN de zéro vs transfert d'apprentissage sur Animals-10

Mouhamed Ndiaye · Master IA

**Vidéo de présentation :** https://drive.google.com/file/d/1NkZLF8QlWc9_JHdeZgmngMQKjkVSe8CQ/view?usp=sharing

## Objectif
Comparer un CNN entraîné de zéro (famille A) et un ResNet-18 préentraîné à base gelée (famille B)
sur les 10 classes d'Animals-10 : convergence, performances par classe et coût d'entraînement.

## Environnement
- Matériel : Tesla T4, Google Colab
- Python et bibliothèques : voir `requirements.txt` (torch 2.14.1+cu130, torchvision 0.29.1+cu130)
- Installation : `pip install -r requirements.txt` (choisir torch/torchvision selon sa machine sur pytorch.org)

## Données
- Source : [Animals-10 sur Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10), `alessiocorrado99/animals10`, version 2, téléchargée le 2026-12-22.
- Organisation : un dossier par classe dans `raw-img/` (noms italiens, traduits en français dans les figures).
- Téléchargement : automatique avec KaggleHub dans le notebook (cellule « Option B »), ou manuel depuis Kaggle en plaçant `raw-img` dans `data/animals10/`. Les données ne sont pas dans le dépôt.
- 26179 images ; 0 exclues (images illisibles et doublons exacts détectés par MD5, liste dans `artifacts/exclusions.csv`) ; 26179 gardées.
- Split stratifié 70 / 15 / 15 avec la graine 42 : 18325 / 3927 / 3927 images. Fichiers : `artifacts/split.csv`, `artifacts/class_to_idx.json`, `artifacts/dataset_info.json`.

## Protocole
- Mêmes partitions pour toutes les expériences ; le test n'est utilisé qu'une fois, sur les deux modèles retenus.
- Images 224 x 224, batch size 32. Augmentation sur le train seulement : RandomResizedCrop(224, scale 0,8-1), retournement horizontal, ColorJitter(0,2 ; 0,2). Validation et test : Resize(256), CenterCrop(224), normalisation ImageNet.
- 10 époques maximum, arrêt anticipé après 3 époques sans amélioration du F1 macro de validation.
- Métriques à chaque époque (train et validation) : loss moyenne par image, accuracy, précision, rappel et F1 macro (scikit-learn, `average="macro"`, `labels=range(10)`, `zero_division=0`). Les métriques de train sont mesurées avec augmentation.
- Graine 42 remise à zéro avant chaque essai (Python, NumPy, PyTorch, générateur du DataLoader, workers).

## Modèles
- A : 3 blocs Conv3x3-BatchNorm-ReLU-MaxPool (32, 64, 128 filtres), pooling moyen global, Dropout 0,3, Linear 128 -> 10 ; initialisation aléatoire.
- B : ResNet-18 avec `ResNet18_Weights.IMAGENET1K_V1`, toute la base gelée et gardée en mode eval (BatchNorm figées), tête Dropout 0,3 + Linear 512 -> 10.
- Les deux sortent 10 logits ; perte `CrossEntropyLoss` sans Softmax ; prédiction = argmax des logits.

## Lancer les expériences
Tout est dans `notebook.ipynb`. Exécuter les cellules dans l'ordre :
1. Partie 1 (cellules du TP et cellules « Ajout ») : imports, réglages (`DEBUG = False`), téléchargement, exploration, contrôle qualité, split, transformations, DataLoaders.
2. Partie 2 : configuration, modèles, fonctions `fit` et `lancer_experience`.
3. Recherche du learning rate : 3 valeurs par combinaison famille x optimiseur, 2 époques chacune (`GRILLES_LR`).
4. Les cellules `A1`, `A2`, `B1`, `B2` (une cellule par expérience). Paramètres modifiables : `GRILLES_LR`, `MAX_EPOCHS`, `PATIENCE`, `SEED`.
Les checkpoints `checkpoints/*_best.pt` sont recréés par ces cellules ; ils ne sont pas versionnés.

## Sélection et évaluation
Pour chaque famille, l'expérience retenue est celle qui a le meilleur F1 macro de validation : A1, B2.
Pour réévaluer : exécuter la partie 1, les cellules de définition de la partie 2, puis la cellule « Sélection et test final », qui recharge les checkpoints avec `charger_checkpoint` et les évalue sur le test.

## Résultats
Recherche du learning rate (F1 macro de validation après 2 époques) :

| Famille | Optimiseur | lr | F1 val | Durée (min) |
|---|---|---|---|---|
| A | SGD | 0.003 | 0.235 | 4.032 |
| A | SGD | 0.01 | 0.23 | 3.832 |
| A | SGD | 0.03 | 0.238 | 3.81 |
| A | Adam | 0.0003 | 0.265 | 3.791 |
| A | Adam | 0.001 | 0.237 | 3.749 |
| A | Adam | 0.003 | 0.192 | 3.747 |
| B | SGD | 0.003 | 0.951 | 3.557 |
| B | SGD | 0.01 | 0.951 | 3.588 |
| B | SGD | 0.03 | 0.944 | 3.589 |
| B | Adam | 0.0003 | 0.947 | 3.584 |
| B | Adam | 0.001 | 0.954 | 3.609 |
| B | Adam | 0.003 | 0.948 | 3.633 |

Expériences complètes :

| Expérience | Optimiseur | lr | Paramètres entraînables | Meilleure époque | F1 val | Durée (min) |
|---|---|---|---|---|---|---|
| A1 | SGD | 0.03 | 94986 | 4 | 0.414 | 13.477 |
| A2 | Adam | 0.0003 | 94986 | 10 | 0.408 | 19.116 |
| B1 | SGD | 0.01 | 5130 | 3 | 0.958 | 10.832 |
| B2 | Adam | 0.001 | 5130 | 8 | 0.96 | 17.658 |

Test des deux modèles retenus :

| Modèle | Loss | Accuracy | Précision macro | Rappel macro | F1 macro | F1 macro val | Écart test - val |
|---|---|---|---|---|---|---|---|
| A1 | 1.48 | 0.502 | 0.494 | 0.42 | 0.428 | 0.414 | 0.014 |
| B2 | 0.132 | 0.958 | 0.954 | 0.953 | 0.953 | 0.96 | -0.007 |

Métriques par classe, matrices de confusion, courbes et erreurs : dossier `results/`.

## Contenu de `results/`
- `experiences.csv`, `resume_<exp>.json` : hyperparamètres, paramètres entraînables, meilleure époque, F1 val et durée des 4 expériences.
- `recherche_lr.csv` : les 12 essais de la recherche du learning rate.
- `historiques/*.csv` : journal de chaque entraînement, époque par époque (temps, loss train/val, F1 macro train/val).
- `test_metriques.csv`, `test_par_classe_A1.csv`, `test_par_classe_B2.csv`, `confusion_A1.csv`, `confusion_B2.csv` : test final.
- `courbes_train_val.png`, `comparaison_val_f1.png`, `matrices_confusion.png`, `repartition_classes.png` : figures.
- `erreurs_A1.*`, `erreurs_B2.*` : erreurs les plus confiantes au test (fichier, classe réelle, classe prédite, confiance).

Remarque : la session Colab a été fermée avant que je télécharge le dossier `results/` qu'elle avait produit.
Je l'ai donc reconstitué à partir des sorties enregistrées dans le notebook : les tableaux et le journal
des époques sont recopiés des sorties, les figures sont celles du notebook, et les deux matrices de
confusion ont été vérifiées contre les précisions, rappels et effectifs par classe. Le notebook calcule
aussi l'accuracy, la précision et le rappel macro à chaque époque (visibles sur les courbes), mais le
journal n'affiche que la loss et le F1. Pour B2, seules les erreurs de rang 6 à 10 sont listées.
Relancer le notebook régénère tous ces fichiers au complet.

## Analyse
*Dans chaque paragraphe, je sépare ce que j'observe dans mes mesures (**observation**) de ce que
je propose pour l'expliquer (**hypothèse**).*

**Convergence, surapprentissage et coût.** *Observation* : le transfert d'apprentissage atteint
un très bon score presque tout de suite. B1 et B2 dépassent 0,94 de F1 de validation dès la
première époque, et leurs meilleurs scores sont 0,958 et 0,960. Le CNN de zéro reste beaucoup
plus bas : 0,414 pour A1 et 0,408 pour A2. A2 progressait encore à la dixième époque. B entraîne
5 130 paramètres contre 94 986 pour A, mais une époque prend à peu près le même temps (environ
110 s) pour les deux, car il faut quand même passer chaque image dans tout le ResNet-18 et lire
les images sur le disque. En temps total, B1 a duré 10,8 min, A1 13,5 min, B2 17,7 min et A2
19,1 min. Le transfert donne donc un bien meilleur score pour un coût égal ou plus faible. Je ne
vois pas de surapprentissage net : le F1 du train (mesuré avec augmentation et Dropout) reste
sous celui de la validation, et seul A1 montre une loss de validation qui remonte après
l'époque 4. *Hypothèse* : ResNet-18 part de caractéristiques déjà apprises sur plus d'un million
d'images ImageNet, qui contient beaucoup d'animaux. Le CNN de zéro doit tout apprendre à partir de
18 325 images et 10 époques ne lui suffisent pas.

**Classes difficiles et effet de l'optimiseur.** *Observation* : au test, le CNN A1 a beaucoup
de mal avec le chat (F1 0,030 : il ne retrouve que 4 chats sur 250), l'écureuil (0,253) et la
vache (0,333). Il prédit trop souvent « Chien » : rappel de 0,741 pour une précision de 0,426.
Ses confusions les plus fréquentes vont vers les deux plus grandes classes : 145 chats, 108 poules
et 105 chevaux prédits « Chien », et 100 écureuils prédits « Araignée ». Pour B2, toutes les
classes dépassent 0,91 de F1. Les plus faibles sont la vache (0,913), le mouton (0,919) et le
cheval (0,931), et les confusions concernent des animaux proches : mouton → vache (12), cheval →
vache (12), chien → chat (11). Pour l'optimiseur, les écarts sont très petits : 0,414 (SGD)
contre 0,408 (Adam) pour A, et 0,958 (SGD) contre 0,960 (Adam) pour B. *Hypothèse* : le CNN de
zéro se rabat sur les classes majoritaires (chien et araignée représentent 37 % du train) quand
il hésite, et il confond les petits animaux à fourrure parce qu'il s'appuie surtout sur des
couleurs et des textures globales. Avec une seule graine, je ne peux pas dire qu'un optimiseur
est meilleur que l'autre. Je remarque seulement qu'avec SGD le CNN est plus instable, et
qu'Adam avec un petit learning rate progresse plus régulièrement.

**Validation et test, limites.** *Observation* : le F1 de test est très proche de celui de la
validation : 0,428 contre 0,414 pour A1 (+0,014), et 0,953 contre 0,960 pour B2 (−0,007). B2 fait
164 erreurs sur 3 927 images, A1 en fait 1 954. *Hypothèse* : pour B2, le score de validation est
un peu optimiste parce que j'ai choisi la meilleure époque parmi dix sur ces mêmes images. Pour
A1, la validation est très bruitée d'une époque à l'autre, donc un écart de 0,014 reste dans le
bruit. *Limites* : chaque expérience n'a été lancée qu'avec une seule graine (42). La recherche
du learning rate ne dure que 2 époques. Le budget de 10 époques freine le CNN de zéro. Le choix
entre A1 et A2 se joue à 0,006 près. Enfin, une partie des erreurs vient d'étiquettes fausses
dans le corpus. Les écarts entre optimiseurs sont plus petits que ce qu'on peut attendre d'un
changement de graine, donc mes conclusions sur l'optimiseur restent fragiles. La conclusion sur
les familles, elle, est solide : l'écart entre A et B est de plus de 0,5 de F1.

**Améliorations possibles.** Répéter chaque expérience avec 3 graines et donner la moyenne et
l'écart-type. Entraîner le CNN de zéro plus longtemps (30 époques par exemple) avec un scheduler
comme ReduceLROnPlateau. Pondérer la loss par l'inverse des effectifs pour aider les classes
rares comme le chat. Relire les images mal étiquetées. Pour ResNet-18, dégeler le dernier bloc
(`layer4`) avec un petit learning rate, et comparer avec la version gelée.

## Limites et pistes d'amélioration
Une seule graine par expérience ; recherche du learning rate courte ; budget de 10 époques ; étiquettes fausses dans le corpus.
Pistes : plusieurs graines, scheduler et entraînement plus long pour A, loss pondérée, relecture des étiquettes, fine-tuning partiel de ResNet-18.
