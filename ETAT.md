# État du projet — 19 décembre 2026, 19h

Où nous en sommes, et par où reprendre.

---

## Les 9 phases

| Phase | Code | Preuve (capture) | État |
|---|---|---|---|
| 1 · Définition du besoin et des objectifs | ✅ 6 critères, appliqués dans `train.py` | ✅ slide 1 | **terminée** |
| 2 · Acquisition et gestion des données | ✅ `app/data.py`, 13 tests | ✅ slide 2, 0 fuite | **terminée** |
| 3 · Conception du système | — | 🟡 architecture de déploiement seulement | partielle |
| 4 · Développement des composants intelligents | ✅ `app/distill.py` | ✅ courbes, val 7.24 | **terminée** (sans slide) |
| 5 · Développement et intégration | ✅ `app/main.py` | ✅ Swagger + prédiction réelle | **terminée** |
| 6 · Tests et validation | ✅ tout écrit | 🟡 ruff, black, pytest capturés | partielle |
| 7 · Déploiement | ✅ workflow écrit | ❌ jamais exécuté | code seulement |
| 8 · Exploitation et monitoring | ✅ configs écrites | ❌ jamais démarré | code seulement |
| 9 · Maintenance et amélioration continue | ❌ | ❌ | non commencée |

**Terminées : 1, 2, 4, 5.** Quatre sur neuf.

---

## Ce qui a été fait aujourd'hui

- Le dépôt `kdmythos-mlops/` créé à la structure exacte du TP1
- `kd_script_gpu.py` intégré comme `app/distill.py` — **15 erreurs Ruff corrigées**
- La logique de découpage dédupliquée : `app/distill.py` et `app/train.py` utilisent
  désormais le même `app/data.py`. Deux copies auraient dérivé, et la porte de
  validation aurait noté le modèle sur des lignes différentes de l'entraînement.
- Couverture passée de **19 % à 92 %**, avec un seuil bloquant à 80 %
- Métriques LLMOps ajoutées : taux de répétition, troncature, coût de calcul,
  débit en tokens/seconde, journalisation structurée sans le texte des prompts
- **38 tests passent**, Ruff propre, Black propre sur 9 fichiers
- Le service a servi une vraie prédiction en HTTP

---

## Ce que la première requête réelle a révélé

```json
{
  "repetition_rate": 0.3333,
  "truncated": true,
  "duration_ms": 2261.63,
  "tokens_per_second": 13.26
}
```

Trois constats, tous mesurés automatiquement :

1. **Le modèle boucle.** « French capital is France » répété trois fois.
   Attendu pour un modèle de 124M entraîné 7 122 pas. Ce qui compte :
   la métrique le détecte.
2. **Les jetons ChatML fuient.** `<|im_start|>` et `<|im_end|>` apparaissent
   dans la sortie : le tokenizer GPT-2 ne les connaît pas comme jetons
   spéciaux, le modèle a donc appris à les produire comme du texte ordinaire.
3. **2 261 ms par requête.** C'est la mesure qui justifie de remplacer le
   seuil P95 de 500 ms du TP : il suppose un classifieur, pas un modèle génératif.

---

## Par où reprendre demain

**1. Comprendre avant d'exécuter.** Reprendre fichier par fichier.
L'ordre utile : `main.py` (déjà vu), puis `train.py` (la porte de validation,
le fichier le plus important), puis `ci-cd.yml`.

**2. Terminer la phase 6** — trois choses jamais exécutées :

```powershell
python -m app.train                  # la porte de validation + MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

puis JMeter, dans deux terminaux :

```powershell
# terminal 1
uvicorn app.main:app --port 8000
# terminal 2
jmeter -n -t performance/test.jmx -l results.jtl -e -o jmeter-report
python performance/check_results.py
```

**3. Phase 7** — créer le dépôt GitHub, pousser, regarder les jobs s'exécuter.

---

## Décisions en attente

| Question | Pourquoi elle bloque |
|---|---|
| Nom du dépôt Hugging Face pour le modèle | Le pipeline le télécharge via `MODEL_HF_REPO` |
| URL du dépôt GitHub | Phase 7 |
| Organisation et clé projet SonarCloud | Job `sonarqube` |
| Azure App Service créé ? | Phase 7, job `deploy` |

---

## Captures déjà prises

Dans `KDMythos/illustrationn/` : `ruff check`, `black --check`, `pytest`,
couverture.

**À refaire** : la capture de couverture montrant 19 % est périmée — elle
affiche maintenant 92 %, et 19 % aurait échoué la Quality Gate de SonarQube.

---

## Deux améliorations proposées, non faites

- Filtrer les jetons ChatML de la sortie (cinq lignes dans `main.py`)
- Détection de dérive sur la distribution des prompts — **phase 8**, c'est
  elle qui déclenche le réentraînement de la phase 9
