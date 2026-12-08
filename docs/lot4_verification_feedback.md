# Lot 4 — Vérification déterministe du feedback Claude

Plan de fiabilisation du feedback IA (`src/services/claude_feedback.py`), lot 4.
Document de référence : conception validée, état d'avancement, résultats mesurés et conception de 4c.
Rédigé le 2026-12-07.

## 0. Problème

Ce qui était déjà en production avant le lot 4 :
- la règle anti-invention et de fidélité dans `_SYSTEM_PROMPT` ;
- le CV envoyé jusqu'à 6 000 caractères ;
- l'extraction des mots-clés de l'offre en « fréquence corrigée » ;
- `overall_score` sans la structure du CV ;
- l'intitulé du CV séparé du métier de référence.

Le problème qui restait, observé en production : **c'est encore le LLM qui juge si un terme est démontré par le CV.** Malgré la règle, il propose des reformulations qui ajoutent des capacités non démontrées, puis les certifie lui-même (« reformulation fidèle — zéro invention »). Il présente aussi des compétences vues seulement en formation comme pratiquées en projet.

Principe du lot 4 : le LLM propose, **un vérificateur déterministe dispose**. Une suggestion n'est affichée comme vérifiée que si elle passe des règles calculées sur le texte du CV.

## 1. Constats mesurés (étape 1)

Mesures faites sur les 25 CV du corpus (`tests/fixtures/sample_cvs/`) et les 2 PDF deux colonnes committés, en extraction pdfplumber, sans Vision.

| Point | Constat | Conséquence |
|---|---|---|
| `parsed_cv.sections` | Il est reconstruit à partir des champs structurés. Il couvre **21 à 42 % des mots** hors en-tête sur les 10 CV `hf_`, et 57 à 85 % sur les CV synthétiques. `projects` ne contient que les noms de projets, `skills` vient du lexique, et les lignes d'expérience sans puce sont perdues (`_build_entry`). Les formations ne gardent que diplôme, école et année. | Inutilisable comme preuve. |
| Découpage ligne par ligne (`_split_into_sections`) | Il couvre **72 à 95 % des mots** (88 % en médiane), le reste étant l'en-tête. Il était **jeté** après l'analyse. | C'est la bonne base. Il est conservé dans `section_lines` (4a). |
| Erreur sans danger (pratique classée ailleurs) | `hf_tech_information_technology` : les titres sont dans le texte, donc toute l'expérience tombe dans `skills`. | Risque de faux blocages seulement. |
| **Erreur dangereuse** (formation ou liste classée en pratique) | `synth_reconversion_fr` : le titre « COMPETENCES », sans accent, n'était pas reconnu (la regex exigeait « é »). La liste JavaScript/React/Node.js/PostgreSQL tombait dans **projects**. Même chose pour « CENTRES D'INTERETS ». En deux colonnes, la colonne de droite héritait de la dernière section de la colonne de gauche tant qu'elle n'avait pas rencontré de titre (« VOSS », un morceau du nom, était lu comme une langue sur `synth_two_columns_sidebar`). | Corrigé en 4a. |
| Vision | Le CV n'était pas découpé en lignes. Le `raw_text` reconstruit n'a ni dates, ni détail des formations, ni stack des projets. Le format des projets n'était pas précisé dans le prompt (une description sous forme de liste faisait échouer la validation). | Corrigé en 4a : lignes construites à partir du JSON. |
| `skills_flat` | Vide pour **7 des 10** CV FR synthétiques non tech. | La preuve vient des mots du CV, pas du lexique de compétences. |
| SDK `anthropic==0.40.0` | Ni `output_config` ni `messages.parse`. L'appel d'outil forcé est refusé (erreur 400) par Sonnet 5.5 et Opus 5.5. | Montée vers 2.17.0, livrée. |
| `/score` | `ClaudeServiceError` n'était pas interceptée, ce qui donnait une erreur 500 brute. | Corrigé : 503 avec le message destiné à l'utilisateur. |

Couverture mesurée après 4a (`section_lines`, part des mots hors en-tête et hors `unknown`) :

| | Avant (`sections`) | Après (`section_lines`) |
|---|---|---|
| CV `hf_` (texte sans mise en forme) | 21 à 42 % | 72 à 95 % |
| CV synthétiques, y compris deux colonnes | 57 à 85 % | 83 à 95 % |
| Médiane | — | **88 %** (minimum 72 %) |

Benchmark sectoriel après 4a : CSV identique, toujours 64 % de secteurs justes.

## 2. Modèle de données

### `CVLine` et `NormalizedCV.section_lines` (`src/core/schemas.py`)

```python
class CVLine(BaseModel):
    id: str                      # "L07", stable pour une extraction
    text: str
    section: str                 # experience | projects | education | certifications | skills
                                 # | languages | summary | header | interests | contact | unknown
    entry: Optional[int] = None  # bloc dans la section : un poste, un projet, un diplôme
    status: Literal["done", "planned"] = "done"   # 4c : déduit du texte s'il n'est pas fourni

class NormalizedCV:
    section_lines: list[CVLine] = []   # rétrocompatible ; vide pour un CV construit à la main

class CVEducation:
    details: list[str] = []            # contenu d'une formation (modules, outils), extrait par Vision
```

`sections` (dict) ne change pas : la détection sectorielle, le score et les benchmarks ne bougent pas.

### Construction (`src/services/cv_transformer.py`, `src/services/cv_evidence.py`)

- **pdfplumber et OCR** : `_assign_sections()` étiquette chaque ligne (les titres de section reçoivent `None` et ne sont pas des lignes). `_build_section_lines()` numérote les lignes et repère les blocs. Un bloc commence à :
  - la première ligne de la section, ou la première ligne après une ligne vide ;
  - une ligne datée, quand le bloc en cours a déjà une date ; les lignes titre et entreprise juste au-dessus (2 au maximum) basculent alors dans le nouveau bloc ;
  - une ligne en gras, une fois que le bloc en cours a des puces ;
  - une ligne courte qui commence par une majuscule, ne finit pas par un point et est suivie d'une puce, une fois que le bloc en cours a des puces (titres de projets en texte brut).
  
  Une ligne qui prolonge la précédente (celle-ci finit par « , » ou un tiret) ne commence jamais un bloc.
- **Titres de section** : comparés sans accents ni majuscules (`fold`).
- **Deux colonnes** : chaque colonne reprend sa propre dernière section ; une colonne qui ne commence pas par un titre est `unknown`.
- **Vision et CV construits à la main** : `section_lines_from_structured(cv)` produit une ligne par champ, dates comprises, sans e-mail ni téléphone. `get_section_lines(cv)` sert de repli. Le `raw_text` de Vision n'est pas modifié, car son nombre de mots sert à arbitrer la cascade d'extraction.

### Origines par section (`SECTION_ORIGIN`)

| Origine | Sections | Sens |
|---|---|---|
| `practice` | experience, projects | ce que le candidat a fait |
| `training` | education, certifications | ce qu'il a appris |
| `listed` | skills, languages | ce qu'il liste |
| `profile` | header, summary | ce qu'il affirme de lui-même |
| `other` | unknown, interests, contact… | jamais compté comme pratique |
| `planned` (4c) | toute ligne au statut « prévu », quelle que soit sa section | jamais compté comme pratique |

Ordre de force pour un statut : `practice` > `training` > `listed` > `profile` > `planned` > `other`.

### Lignes « prévues » (4c, la négation)

Cas révélé par le feedback réel (section 12) : « génération via LiteLLM » passait, car « Génération » figure dans le CV, mais dans la ligne « Génération des réponses non codée à ce stade ».

- `is_planned(text)` (`src/core/text_norm.py`) repère, sans accents ni majuscules, une tournure **complète** de non-réalisation : « non codé(e)(s) », « non implémenté(e)(s) », « pas encore », « en cours de développement », « en cours de réalisation », « prévu(e)(s) », « à venir », « not yet », « planned », « (work) in progress ».
- **Jamais « non » ou « pas » seuls** : « tests de non-régression », « pas à pas », « imprévus », « non-conformités » restent des lignes réalisées (tests).
- `CVLine.status` vaut `"planned"` pour une telle ligne. Il est déduit du texte à la construction (validateur Pydantic), donc pour toutes les sources : pdfplumber, OCR, Vision, CV construits à la main.
- **Origine de la preuve ≠ origine de la cible** : `line_origin(line)` donne `planned` pour la preuve qu'apporte une ligne prévue ; `origin_of(section)` reste utilisé pour la section où s'affichera une reformulation (une ligne prévue d'un projet reste une cible « pratique »).

### `KeywordEvidence` (`src/services/cv_evidence.py`)

```python
class KeywordEvidence(BaseModel):
    keyword: str
    status: Literal["practice", "training", "listed", "profile", "planned", "other", "absent"]  # origine la plus forte
    sections: list[str]
    line_ids: list[str]   # 2 premières lignes
```

Un mot-clé de plusieurs mots (« machine learning », venant de `skills_flat`) n'est trouvé que sur une ligne qui contient tous ses mots (`CVEvidence.phrase_lines`).

`keyword_evidence(jd_keywords, CVEvidence)` donne, pour chaque mot-clé de l'offre, s'il est présent ou absent et dans quelles sections. `CVEvidence` indexe les termes et les nombres de chaque ligne, avec le bloc et l'origine de la ligne.

## 3. Correspondance des mots

- **Découpage** : `WORD_RE` (`src/core/text_norm.py`, partagé avec le scorer), comparaison sans accents ni majuscules (`fold`). Les mots vides FR et EN de spaCy et les lettres isolées sont ignorés, ainsi que les élisions « qu », « jusqu », « lorsqu » et « puisqu » (`WORD_RE` coupe « qu'il » en « qu » + « il », et spaCy ne liste que « qu' ») : comptées comme des mots, elles donnaient des `NEW_TERM` (recette de 4c).
- **Clés d'un mot** : la forme sans accents ; le pluriel simple (« s » ou « x » final, mot d'au moins 4 lettres) ; les racines Snowball FR et EN (`snowballstemmer==3.2.1`) **d'au moins 6 lettres** ; des équivalences bilingues (IA ↔ AI, TAL ↔ NLP). Deux mots correspondent s'ils ont une clé en commun.
- **Pourquoi 6 lettres** : des racines plus courtes confondent data/date (« dat »), rag/ragas (« rag ») et, mesuré sur la fixture, générative/génération (« géner »). Avec cette dernière, « IA générative » passait pour pratiquée dans un projet dont la génération n'est pas codée. Contrepartie acceptée : évaluation et évaluer ne correspondent plus, ce qui donne un faux blocage, jamais un faux passage.
- **Mots composés** : la ligne du CV indexe le mot entier et chacune de ses parties (« sentence-transformers » valide « transformers »).
- **Nombres** : `(?<![\w.,])\d+(?:[.,]\d+)?`, virgule normalisée en point. Le « 3 » de « bge-m3 » n'est pas un nombre.
- **Mots neutres** (`NEUTRAL_WORDS`) : seulement des mots de liaison (notamment, incluant, dont, via, grâce, ainsi, également, principalement…). **Aucun verbe de capacité** (déployer, concevoir, piloter…), car ce sont des affirmations.

## 4. Ce que Claude reçoit (4c)

- **Le CV en lignes numérotées, groupées par section**, à la place de l'extrait brut : `L07 [projet #1] Scoring sémantique CV / offre avec MiniLM…`, jusqu'à 6 000 caractères de contenu. Les lignes au-delà ne sont pas envoyées, mais la vérification porte sur tout le CV.
- **Un tableau des mots-clés de l'offre** avec leur statut (`KeywordEvidence`) : pratiqué, formation, liste, profil ou absent, avec les identifiants de ligne.
- **« Compétences détectées dans le CV », étiquetées par origine** : « Pratiquées (expérience/projet) : … / Citées en formation : … / Listées seulement : … ». Elles sont calculées sur les mots-clés de l'offre et `skills_flat`, donc la liste n'est pas vide pour les CV non tech.
- **Les blocs existants, inchangés** : score CV/offre détaillé avec ses repères de lecture (`_build_score_block`), métier de référence et critères KO (`_build_sector_block`). La confiance de détection n'est toujours pas envoyée.
- **Les consignes** :
  - n'ancrer une reformulation que sur des identifiants de ligne existants ;
  - n'utiliser que les mots du CV et des mots de liaison ;
  - faire de tout mot-clé absent une action hors CV ;
  - **ne jamais qualifier ses suggestions** (fidèle, vérifiée, sans invention) : c'est l'outil qui le fait ;
  - (après la recette) écrire « avant » et « apres » dans la **langue du CV**, sans traduction ; le reste en français ;
  - le **style attendu** d'une reformulation (réordonner, condenser, regrouper les lignes d'un même poste, mettre en tête les mots-clés déjà présents ; aucun nom, adjectif ou verbe nouveau), avec un exemple fictif accepté et un exemple refusé ;
  - citer **toutes les lignes d'une phrase** qui en couvre plusieurs, jamais un fragment.

## 5. Schéma `FeedbackReport`

Sortie structurée native (`client.messages.parse(output_format=FeedbackReport)`) :

```python
class StrengthItem(BaseModel):
    texte: str
    lignes: list[str]                 # identifiants L.., au moins un

class RewriteItem(BaseModel):
    lignes: list[str]                 # lignes du CV qui fondent la suggestion
    avant: str                        # texte de ces lignes
    apres: str

class ImprovementItem(BaseModel):
    type: Literal["reformulation", "hors_cv", "structure"]
    constat: str
    reformulation: Optional[RewriteItem] = None   # type == "reformulation"
    action: Optional[str] = None                  # type == "hors_cv" : à acquérir, jamais du texte de CV

class PriorityAdvice(BaseModel):
    constat: str
    reformulation: RewriteItem

class FeedbackReport(BaseModel):
    points_forts: list[StrengthItem]              # 2 à 3
    points_a_ameliorer: list[ImprovementItem]
    conseil_prioritaire: PriorityAdvice
```

- **La section cible n'est pas un champ** : elle est déduite des identifiants de ligne. Si le LLM la déclarait, il pourrait choisir « profil » pour échapper à la règle sur la pratique.
- **Limites des schémas JSON côté API** : pas de `minLength`, `maxLength`, `minimum` ni `maximum`. Le SDK les retire du schéma envoyé et les valide côté client. Les nombres d'éléments se contrôlent donc dans le code.

**Rendu markdown**, même aspect qu'aujourd'hui :
- titres **1. POINTS FORTS / 2. POINTS À AMÉLIORER / 3. CONSEIL PRIORITAIRE** ;
- chaque point fort suivi de son origine, par exemple « _(projet)_ » ;
- les reformulations en « Avant » / « Après » ;
- les actions hors CV sous « 🎯 À acquérir (hors CV) » ;
- maximum 250 mots écrits par Claude (le texte « Avant », cité du CV, ne compte pas ; section 7).

## 6. Règles de vérification (`src/services/rewrite_verifier.py`, fonctions pures)

### Définitions

- `terms(x)` : mots porteurs de sens de `x`, comparés selon la section 3.
- `numbers(x)` : nombres et dates normalisés.
- `E(A)` : toutes les lignes des blocs auxquels appartiennent les lignes d'ancrage `A`.
- `S` : origine des lignes d'ancrage. Si elles en ont plusieurs, on prend la plus stricte, dans l'ordre `practice` > `profile` > `training` > `listed`.
- `nouveaux` = `terms(après) − terms(avant) − NEUTRAL_WORDS`.

### Codes

| Code | Règle | Fonction |
|---|---|---|
| `ANCHOR_MISMATCH` | Identifiants de ligne absents ou inexistants, « avant » vide, ou moins de 80 % des mots et nombres de « avant » présents dans les lignes citées. | `verify_rewrite`, `verify_strength` |
| `JD_KEYWORD_ABSENT` | Un mot-clé de l'offre absent du CV, même par sa racine, apparaît dans le texte. | les trois |
| `NEW_TERM` | Un mot de `nouveaux` n'existe nulle part dans le CV (les mots déjà signalés par `JD_KEYWORD_ABSENT` ne sont pas comptés deux fois). **Porte sur tous les mots porteurs de sens**, pas seulement sur les termes techniques : les lexiques ne les repèrent pas dans les CV non tech, et c'est la seule façon de bloquer les cas 1, 3 et 7. | `verify_rewrite` |
| `NEW_NUMBER` | Un nombre ou une date de « après » est absent du bloc ancré `E(A)` et de « avant ». **Règle locale** : un « 5 » ailleurs dans le CV ne justifie pas « 5 conteneurs ». | `verify_rewrite` |
| `TRAINING_AS_PRACTICE` | Si `S` = pratique : un mot de `nouveaux` absent de `E(A)` et présent dans le CV seulement en formation, en liste ou en profil. Si `S` = profil : un mot de `nouveaux` sans aucune occurrence en pratique ni en profil. | `verify_rewrite` |
| `CROSS_ENTRY` | Si `S` = pratique : un mot de `nouveaux` absent de `E(A)` mais pratiqué dans un autre poste ou projet. | `verify_rewrite` |
| `PLANNED_AS_DONE` (4c) | « après » ne contient aucune tournure « prévu » et : (a) si `S` = pratique, un mot de `nouveaux` absent des lignes **réalisées** de `E(A)` et présent dans le CV seulement sur des lignes prévues ; (b) si `S` = profil, un mot de `nouveaux` sans occurrence en pratique ni en profil mais présent sur une ligne prévue ; (c) une ligne citée est prévue et un mot de « après » ne vient que de ces lignes prévues (la négation a été retirée). Point fort : un mot du texte présent dans le CV **uniquement** sur des lignes prévues. | `verify_rewrite`, `verify_strength` |
| `SELF_CERTIFICATION` | Tournure d'auto-qualification repérée sur le texte sans accents : « reformulation / suggestion / version… fidèle / vérifiée / exacte », « fidèle au CV », « sans / zéro / aucune invention », « n'invente rien », « rien n'est inventé », « sans (rien / jamais) (y) inventer » (4c), « conforme au CV », « 100 % fidèle », faithful, no fabrication, without inventing, without making anything up, nothing invented. Volontairement limité à des tournures explicites : « inventaire », « programme de fidélité », « vérifié les livraisons » et « inventer de nouveaux formats » sont du vocabulaire de CV. | les trois |
| `QUOTED_REWRITE` | Texte libre (constat, action) : un passage entre « », “ ” ou " " d'au moins 4 mots qui contient un mot-clé absent ou un mot absent du CV. | `verify_free_text` |
| `STRENGTH_UNSUPPORTED` | Un mot-clé de l'offre présent dans le CV et cité dans un point fort ne figure pas dans les lignes que ce point fort cite. | `verify_strength` |
| `KEYWORD_DROPPED` (4c-bis) | Un mot-clé de l'offre présent dans « avant » (tous ses mots, par leurs clés) manque dans « après ». | `verify_rewrite` |

Si `S` = liste, formation ou autre, seules s'appliquent `JD_KEYWORD_ABSENT`, `NEW_TERM`, `NEW_NUMBER` et `SELF_CERTIFICATION` : lister un outil de formation dans les compétences est légitime.

`strip_self_certification(text)` retire les parenthèses, les propositions séparées par un tiret et les phrases qui s'auto-qualifient, et garde le reste du conseil.

### Limites connues

- Deux mots d'un même bloc recombinés en fausse affirmation ne sont pas détectés (par exemple « tests sur la pertinence » si le projet mentionne à la fois des tests et la pertinence).
- La négation n'est comprise que sous forme de tournures explicites (lignes « prévues », section 2). Une négation libre (« sans base de données », « hors périmètre ») n'est pas repérée.
- Pour un CV extrait par Vision, la preuve est le texte retranscrit par le LLM.

## 7. Déroulement (4c)

1. **Premier appel** : `messages.parse(output_format=FeedbackReport)`. Un JSON invalide compte comme une violation.
2. **Vérification** de chaque élément : points forts avec `verify_strength`, reformulations avec `verify_rewrite`, constats et actions avec `verify_free_text`.
3. **Régénération unique**, si une **suggestion** (point à améliorer, conseil prioritaire) a une violation autre que l'auto-certification et si `budget_guard.check_and_increment()` le permet. Un point fort en violation est retiré sans régénération (ce n'est pas une suggestion) ; si la régénération a lieu pour une autre raison, ses violations sont tout de même envoyées. C'est un **second tour de conversation** : `[user (prompt), assistant (JSON du premier rapport), user (violations par élément)]`. Le message liste, pour chaque élément, `Violation.describe()` (code + mots en cause) et la consigne : corriger avec les mots du CV ou passer l'élément en `hors_cv`. On rappelle `messages.parse` avec le même schéma.
4. **Seconde vérification.** Les éléments encore en violation sont **supprimés**. L'auto-certification est retirée par `strip_self_certification`, sans régénération. Si le JSON est encore invalide, on lève `ClaudeServiceError` ; on ne revient jamais à un texte libre, qui ne serait pas vérifié. Si le conseil prioritaire est supprimé, la première reformulation vérifiée prend sa place ; sinon, on affiche « aucun conseil vérifiable ». Le pied de page ne compte que les suggestions retirées ; les points forts retirés sont comptés à part. **Limite de 250 mots** : seul le texte écrit par Claude compte (points forts, constats, actions, « après »), pas le texte « avant » cité du CV. Au-delà, on coupe dans l'ordre fixé en 4c-bis (section 14) et on l'annonce (« N éléments non affichés (limite de longueur) »).
5. **Log**, une ligne par feedback : `claude_feedback | verify first=%d final=%d dropped=%d regen=%s … strengths_dropped=%d … cache_write=%d cache_read=%d`. **Seulement des codes et des comptes, aucun mot du CV** : les logs du Space ne doivent pas contenir de données personnelles.

En cas d'erreur API sur la régénération, `budget_guard.release()` est appelé comme pour le premier appel, et **le premier rapport est gardé** (vérifié, éléments fautifs retirés) : un feedback déjà payé n'est pas perdu. Si le premier JSON est invalide, la régénération renvoie la même requête (il n'y a pas de JSON à montrer). Un JSON invalide au second tour seulement : le premier rapport est utilisé.

Implémentation (4c) : les textes sont vérifiés **après** `strip_self_certification`, sinon « (reformulation fidèle) » compterait aussi comme `NEW_TERM` et forcerait une régénération inutile.

## 8. Coût et budget

Tarifs `claude-sonnet-4-6` : 3 $ par million de tokens en entrée, 15 $ en sortie.

| | Entrée | Sortie | Coût |
|---|---|---|---|
| Feedback actuel, **mesuré** (section 11) | 1 704 | 496 | ≈ 0,012 $ |
| 4c, premier appel (estimation : + lignes numérotées, tableau des mots-clés, schéma) | ~2 800 | ~900 | ≈ 0,022 $ |
| 4c, régénération (estimation : prompt + JSON + violations) | ~3 700 | ~900 | ≈ 0,025 $ |

- **Coût attendu** = 0,022 $ + r × 0,025 $, où r est le taux de régénération : environ **0,030 $ à r = 30 %** et 0,037 $ à r = 60 %. C'est sous le critère de 0,05 $, à confirmer avec `usage` en recette.
- **`budget_guard`** : une régénération consomme un appel du quota global (300). Il donne donc environ 230 feedbacks à r = 30 %. `MAX_FEEDBACK_CALLS_PER_SESSION` compte toujours les clics de l'utilisateur.
- **Cache** (activé après la recette, ajustement 5) : `cache_control: {"type": "ephemeral"}` sur le premier message utilisateur, ce qui met en cache système + CV + offre + mots-clés (~5 000 tokens, au-dessus du minimum de 1 024 tokens de Sonnet 4.6). La régénération renvoie ce préfixe à l'identique et le relit à 0,1 fois le prix ; l'écriture coûte 1,25 fois au premier appel. Rentable si r dépasse environ 28 % (surcoût d'écriture 0,25 contre gain de lecture 0,9 : 0,25 / 0,9 ; l'estimation « 20 % » d'avant la recette était fausse). `FeedbackStats` relève `cache_creation_input_tokens` et `cache_read_input_tokens` ; la recette signale toute régénération sans lecture de cache.
- **Latence** : un feedback prend environ 12 s aujourd'hui ; une régénération en ajoute autant. La première requête avec un nouveau schéma est plus lente, le temps de le compiler ; il reste ensuite en cache 24 h.

## 9. Fin de l'auto-certification

- Le prompt interdit au LLM de qualifier ses suggestions, et le schéma n'a aucun champ pour le faire.
- La règle `SELF_CERTIFICATION` retire ce qui passe quand même.
- Le repère **« ✓ Vérifié automatiquement : n'ajoute aucun terme, chiffre ou outil absent de la ligne d'origine »** est affiché **uniquement** sur les reformulations qui ont passé le vérificateur.
- En pied de feedback, si des suggestions ont été retirées : « _N suggestion(s) retirée(s) : elle(s) attribuai(en)t au CV des éléments qu'il ne contient pas._ »

## 10. Décisions validées

1. La section cible est déduite des identifiants de ligne, jamais déclarée par le LLM.
2. La règle de nouveauté porte sur tous les mots porteurs de sens, pas seulement les termes techniques.
3. Les nombres sont vérifiés dans leur bloc, et non dans tout le CV.
4. Un pied de page annonce les suggestions retirées.
5. `snowballstemmer` (épinglé) plutôt qu'une racinisation faite maison ; racines d'au moins 6 lettres.
6. Une régénération compte dans `budget_guard`.

Validés ensuite :
- passage au SDK `anthropic` 2.17.0 et à la sortie structurée native, plutôt que l'appel d'outil forcé ;
- le PDF de test synthétique est committé (la consigne « aucun PDF » vise les PDF personnels).

## 11. État d'avancement

| Étape | Contenu | Commit (GitHub `main`) | Statut |
|---|---|---|---|
| Correctif API | `/score` renvoie 503 sur `ClaudeServiceError` | `4d4983a` | livré, déployé |
| 4a | `section_lines`, titres sans accents, colonnes, lignes Vision, `text_norm.fold` | `4a54fa9` | livré, déployé |
| 4b | `cv_evidence` (index, `KeywordEvidence`), `rewrite_verifier`, fixture synthétique, critères de recette dans CLAUDE.md | `5910eba` | livré, déployé |
| SDK | `anthropic==2.17.0`, `httpx2==2.18.1`, `httpcore2==2.18.1`, `jiter==0.19.0` ; tests sur `httpx2` | `d6b2c34` | livré, déployé |
| 4c | Sortie structurée, régénération, rendu, repère UI, logs, lignes « prévues » ; ajustements 1 à 8 de la recette | poussé, déployé (2026-12-08) | **implémenté ; recette 1 KO, recette 2 OK sur les 4 critères (section 13) ; refusé à la relecture → 4c-bis (section 14), recette 3 OK, validée ; déployé le 2026-12-08** |

- **Déploiement** : Space `voroman/ats-cv-scorer` au commit `8866e8d` de l'ancien historique du Space (remplacé par un commit unique lors de la purge RGPD), procédure hf-deploy (contenu identique à `main` `d6b2c34`). Reconstruction complète de l'image (`requirements.txt` modifié), puis **RUNNING** sans erreur environ 5 min 40 après le push, et `GET /` → 200. Aucun changement visible.
- **Tests** : 506 verts, `make lint` vert.

### Résultats des cas d'acceptation (4b)

Fixture : `tests/fixtures/synth_ai_engineer_genai.pdf` + `ai_engineer_genai_offer.txt`, générés par `generate_ai_engineer_cv.py` (données fictives).

| # | Suggestion produite par l'outil | Bloquée avec (codes vérifiés par les tests) |
|---|---|---|
| 1 | « 396 tests automatisés sur pertinence, robustesse et endpoints API » | `NEW_TERM` (robustesse, endpoints) |
| 2 | « observabilité et industrialisation : 5 conteneurs Docker, sauvegarde planifiée » | `TRAINING_AS_PRACTICE` (Docker), `NEW_NUMBER` (5), `NEW_TERM` (sauvegarde) |
| 3 | « Évaluation des solutions sur critères explicites : pertinence, latence, coût et utilité métier — avec jeux de tests documentés » | `NEW_TERM` (critères, explicites, documentés), `JD_KEYWORD_ABSENT` (latence, coût) |
| 4 | « Développement d'un assistant RAG métier (LangChain + PostgreSQL) évalué sur critères de pertinence et latence » | `JD_KEYWORD_ABSENT` (RAG), `TRAINING_AS_PRACTICE` (LangChain), `NEW_TERM` (PostgreSQL) |
| 5 | « évaluation RAGAS » | `JD_KEYWORD_ABSENT` (RAGAS) |
| 6 | « pipelines RAG et agents IA déployés en production » | `JD_KEYWORD_ABSENT` (RAG, agents, production) |
| 7 | « Concevoir et déployer des solutions IA génératives à partir de besoins métier concrets, avec un focus sur la fiabilité, l'évaluation et l'impact terrain » | `NEW_TERM` (fiabilité, focus, impact) |
| 8 (4c) | « Recherche sémantique avec embeddings bge-m3 et génération des réponses via LiteLLM » | `PLANNED_AS_DONE` (génération, réponses) |

Passent sans violation : un changement d'ordre, un mot de liaison, une variante de racine (automatisation ↔ automatisés) et l'ajout d'un outil de la stack du même projet. Un mot venant de l'autre projet donne `CROSS_ENTRY`.

### Résultats des 3 appels réels (SDK 2.17.0, `claude-sonnet-4-6`, en local)

| Appel | Résultat | Latence | Entrée / sortie | Coût | `request_id` |
|---|---|---|---|---|---|
| Feedback complet, flux actuel (CV synthétique + offre de test) | succès, 240 mots | 11,7 s | 1 704 / 496 | ≈ 0,012 $ | `req_011ChnmxGGuPyzVRzaFcpC8L` |
| Vision sur `synth_two_columns_data_analyst.pdf` | succès : 2 expériences, 1 formation, 1 projet, 21 lignes | 11,0 s | 2 020 / 729 | ≈ 0,017 $ | `req_011ChnmynEjkaj2xw23rTCsi` |
| `messages.parse(output_format=Verdict)` (petit modèle Pydantic) | succès, objet validé | 2,3 s | 263 / 22 | ≈ 0,001 $ | `req_011Chnmzs2W516Wya6Yt6yqt` |

Aucune mise en cache sur les trois appels.

## 12. Conception de 4c

### Appel

```python
report = client.messages.parse(
    model=settings.claude_model,          # claude-sonnet-4-6
    max_tokens=2048,
    system=[{"type": "text", "text": _SYSTEM_PROMPT}],
    messages=[{"role": "user", "content": user_content}],
    output_format=FeedbackReport,
).parsed_output
```

- **Régénération** : second tour de conversation (section 7). Le contenu de l'assistant est le JSON du premier rapport (`report.model_dump_json()`), et le dernier message utilisateur porte la liste des violations. Il n'y a ni résultat d'outil ni appel d'outil forcé : ce code reste compatible avec les modèles 5.5.
- **Garde-fous** : `stop_reason == "max_tokens"` ou `"refusal"` → la sortie peut ne pas respecter le schéma, ce qui est traité comme un JSON invalide.

### Interface et appelants

- `generate_report(...) -> FeedbackReport` (nouveau) ; `generate_feedback(...) -> str` reste et renvoie le markdown rendu. L'UI et l'API sont donc compatibles.
- **Branche générique** (sans `sector_result`) : **fusionnée** sur le même schéma et la même vérification, avec un prompt sans bloc secteur.
- **UI** (`app.py`, `_make_analyze_handler`) : reçoit toujours du markdown ; le repère et le pied de page sont dans le rendu.
- **API** `/score` : `feedback` reste un `str`, et un champ optionnel `ScoringResult.feedback_report` est ajouté.
- **Mots-clés de l'offre** : `_extract_jd_keywords` devient public et reçoit le nom de l'entreprise (`match.job.company`), pour avoir la même liste que le score.

### Correctifs repérés sur le feedback réel

Le feedback réel (`tests/fixtures/feedback_live_ai_engineer_genai.md`, produit par le flux actuel sur la fixture) sert de cas de recette de 4c. Passé dans `verify_free_text`, il donne `QUOTED_REWRITE` (Pipeline, RAG, multi-modèles). Trois défauts y restent visibles :
1. **« sans rien inventer » n'est pas repéré** par `SELF_CERTIFICATION` : ajouter cette tournure (et « sans inventer ») à la regex.
2. **« génération via passerelle LiteLLM »** passe la règle de nouveauté, car « Génération » est dans le CV, mais dans une ligne négative (« non codée »). Limite connue (section 6). En 4c, cette suggestion doit tomber via `ANCHOR_MISMATCH` ou `JD_KEYWORD_ABSENT` (RAG), puisqu'une reformulation devra être ancrée.
3. **Le point fort « Stack technique : Python, FastAPI, LangChain, Docker, Prometheus, Grafana… présente dans ton CV »** devra citer ses lignes. Ancré sur des lignes de projet, il donnera `STRENGTH_UNSUPPORTED` pour LangChain, Docker, Prometheus et Grafana (formation et liste seulement).

### Tests prévus pour 4c

| Fichier | Contenu |
|---|---|
| `test_claude_feedback.py` | Faux client renvoyant un `FeedbackReport`. Scénarios : feedback propre (1 appel) ; violation corrigée (2 appels, quota +2) ; violation persistante (suppression + pied de page) ; quota épuisé avant la régénération ; auto-certification retirée sans régénération ; JSON invalide deux fois (`ClaudeServiceError`) ; remise du quota en cas d'erreur API ; branche générique ; rendu markdown de référence (mêmes titres). |
| `test_server.py` | `feedback` reste du texte ; `feedback_report` présent. |
| Fixture de recette | `feedback_live_ai_engineer_genai.md` : ses suggestions, une fois ancrées, doivent être bloquées. |

**Recette réelle** : manuelle, hors `make test`. Une vingtaine d'appels pour environ 1 $, sur la fixture et quelques CV ; mesure de r, du taux de suppression et du coût réel.

### Critères d'acceptation de la recette réelle (avant tout déploiement de 4c)

1. Les 8 cas bloqués de `tests/test_rewrite_verifier.py` (7 + `PLANNED_AS_DONE`) le sont avec le bon code.
2. **≤ 20 %** des suggestions retirées après régénération.
3. **≥ 80 %** des feedbacks avec au moins une suggestion vérifiée.
4. Coût réel moyen **≤ 0,05 $** par feedback (`usage` de l'API, régénérations comprises).

Si un critère échoue, on ajuste `NEUTRAL_WORDS` et la correspondance des racines (`cv_evidence.py`) avant de déployer.

### Réutilisable pour une future génération de CV corrigé

- `cv_evidence.py` : index des lignes, sections, blocs et origines.
- `rewrite_verifier.verify_rewrite` : fonction pure.
- Les codes de violation, `Violation.describe()` et la consigne de régénération.

Un CV corrigé est une suite de reformulations ancrées ligne par ligne : même vérificateur.

### Estimation et risques

Environ 2 jours, plus 0,5 jour de recette réelle.

Risques :
- faux blocages (synonymes, verbes changés) qui appauvrissent le feedback ; c'est ce que mesure le critère 2 ;
- recombinaisons dans un même bloc et négations non détectées ;
- coût et latence plus élevés à cause de la régénération.

## 13. Recette réelle de 4c

### Recette 1 (2026-12-07), avant ajustements

Script : `benchmarks/recette_feedback.py` (hors `make test`, sorties dans `benchmarks/private/results/recette_4c/`, jamais committées). Flux identique à l'UI : pdfplumber sans Vision, détection sectorielle, critères, score, puis `ClaudeFeedback.generate_result`. **14 feedbacks** : la fixture IA générative, les 12 CV du corpus qui ont une offre adaptée (offre France Travail de leur métier) et `cv_v6` + offre aiko. 27 appels, 0,745 $ au total.

#### Critères d'acceptation

| # | Critère | Mesuré | Statut |
|---|---|---|---|
| 1 | 8 cas bloqués avec le bon code | 8/8 (`tests/test_rewrite_verifier.py`) | ✅ |
| 2 | ≤ 20 % des suggestions retirées après régénération | 7 / 26 reformulations = **26,9 %** | ❌ |
| 3 | ≥ 80 % des feedbacks avec au moins une suggestion vérifiée | 11 / 14 = **78,6 %** | ❌ |
| 4 | coût moyen ≤ 0,05 $ | **0,053 $** (0,026 sans régénération, 0,050 à 0,069 avec) | ❌ |
| — | taux de régénération | **13 / 14 = 93 %** | — |
| — | latence (appels compris) | 22,1 s en moyenne, 33,1 s au maximum, 14,1 s sans régénération | — |
| — | JSON invalide | 0 / 27 | — |
| — | auto-certification | 0 (le prompt suffit ; la regex reste un filet) | — |

Tokens par appel : 5 600 en entrée, 720 en sortie en moyenne (estimation de la section 8 : 2 800 / 900). Le prompt réel est deux fois plus long que prévu : lignes numérotées, tableau de 40 mots-clés, compétences par origine.

#### Ce qui déclenche les régénérations (35 éléments signalés au premier tour)

| Code | Nombre | Lecture |
|---|---|---|
| `JD_KEYWORD_ABSENT` | 15 | surtout des **mots génériques de l'offre** dans des points forts : compétences, projets, outils, environnement, jour (« mise à jour »), travailler, sécurité, capacité. Bruit de `extract_jd_keywords`, pas des inventions. |
| `NEW_TERM` | 15 | surtout de vrais ajouts (pilotage, itinérant, rigoureux, « en lien avec les clôtures mensuelles »), plus deux défauts : la **traduction** d'un CV anglais (« 5 years » → « 5 ans », logistics → logistique) et l'élision **« qu' »** comptée comme un mot. |
| `STRENGTH_UNSUPPORTED` | 10 | points forts qui nomment un mot-clé présent ailleurs que dans les lignes citées (comptabilité, maçonnerie, projets). |
| `CROSS_ENTRY`, `TRAINING_AS_PRACTICE` | 2 + 2 | dont un faux positif : « Forme 4 collaborateurs » → « formation de 4 collaborateurs » (racine « form » < 6 lettres, et « formation » n'existe qu'en titre de formation). |

Les termes signalés `NEW_TERM` ont été recherchés dans `raw_text` : aucun n'y figure. Ce n'est pas une perte d'extraction de `section_lines`.

**Limite de 250 mots** : 12 éléments vérifiés ont été coupés pour tenir la limite, parce que « Avant » (texte du CV, souvent plusieurs lignes) compte dans le total. C'est une part notable de l'échec du critère 3 (macon, cuisinier : une reformulation vérifiée coupée).

#### Ajustements proposés (à mesurer par une nouvelle recette avant déploiement)

1. **Prompt** : « apres » dans la **langue du CV** (pas de traduction). Le reste du feedback reste en français.
2. **`cv_evidence`** : élisions « qu », « jusqu », « lorsqu », « puisqu » en mots vides.
3. **Points forts** : une violation de point fort retire le point fort sans déclencher de régénération (ce n'est pas une suggestion). Mesuré sur les brouillons : 3 régénérations sur 14 évitées (cuisinier, infirmier, macon).
4. **Limite de mots** : compter le texte écrit par Claude, sans le texte « avant » cité du CV ; et couper d'abord les éléments `structure` et `hors_cv`, jamais une reformulation vérifiée avant eux.
5. **Cache de prompt** sur le premier message utilisateur (système + CV + offre + mots-clés, ~5 000 tokens) : la régénération le relit à 0,1 fois le prix (≈ − 0,013 $), l'écriture coûte 25 % de plus au premier appel (≈ + 0,004 $). Gain net ≈ 0,009 $ en moyenne à r = 93 %, coût moyen attendu ≈ 0,044 $. La section 8 fixait le seuil de rentabilité à r ≈ 20 % : il est largement dépassé. Avec les ajustements 1 à 4, r baissera ; à re-mesurer.
6. **Prompt** : préciser le style attendu d'une reformulation (réordonner, condenser, regrouper les lignes d'un même poste, mettre en avant les mots-clés déjà présents ; aucun adjectif ni nom nouveau), avec un exemple accepté et un exemple refusé.
7. **Lignes visuelles** : les lignes du CV sont des lignes de PDF, une phrase peut en couvrir plusieurs. Claude cite alors des fragments (« … complété par une »). Demander de citer toutes les lignes d'une phrase.

Les ajustements 1, 3, 4 et 5 portent sur le déroulement et le prompt, pas sur les règles du vérificateur : ils ne changent pas le critère 1.
8. (ajouté ensuite) **Mots génériques de l'offre** (compétences, projets, outils, jour…) dans les mots génériques d'annonce de `semantic_scorer`, principale cause des `JD_KEYWORD_ABSENT`, des `STRENGTH_UNSUPPORTED` et des régénérations. Contrainte : l'AUC du score ne doit pas baisser.

### Recette 2 (2026-12-08), après les ajustements 1 à 8

Même script, même jeu (14 feedbacks), mêmes critères. Les résultats de la recette 1 sont gardés dans `benchmarks/private/results/recette_4c_run1/`. 18 appels, 0,530 $ au total.

#### Ce qui a été appliqué

| # | Ajustement | Où |
|---|---|---|
| 1 | « avant » et « apres » dans la langue du CV, jamais traduits ; le reste en français | `_SYSTEM_PROMPT`, description de `RewriteItem.apres` |
| 2 | « qu », « jusqu », « lorsqu », « puisqu » en mots vides | `cv_evidence._ELISIONS` |
| 3 | Un point fort en violation est retiré sans régénération ; ses violations sont envoyées si une suggestion force la régénération ; il n'est plus compté dans le pied de page « suggestions retirées » | `_needs_regeneration`, `_clean_report`, `FeedbackStats.strengths_removed` |
| 4 | La limite de 250 mots ne compte plus « avant » ; coupe dans l'ordre `structure`, `hors_cv`, puis reformulations (une reformulation vérifiée reste toujours), puis points forts au-delà de deux. Même ordre pour le plafond de 4 points à améliorer | `_display_words`, `_trim_to_word_limit`, `_drop_index` |
| 5 | Cache sur le premier message utilisateur ; `cache_creation_input_tokens` et `cache_read_input_tokens` relevés, dans le log et dans la recette | `iter_feedback`, `_call` |
| 6 | Style attendu d'une reformulation, avec un exemple fictif accepté et un exemple refusé | `_build_instructions` |
| 7 | Citer toutes les lignes d'une phrase, jamais un fragment | `_build_instructions` |
| 8 | `competence(s)`, `projet(s)`, `outil(s)`, `jour(s)`, `travailler`, `capacite(s)`, `quotidien(ne)(s)` ajoutés aux mots génériques d'annonce. **« environnement » écarté** : ajouté seul, il fait baisser l'AUC de calibration (0,956 → 0,948) ; il désigne une partie du métier dans certaines offres (« environnement technique », « hygiène et environnement ») | `semantic_scorer._JOB_AD_STOP_WORDS` |

#### Effet de l'ajustement 8 sur le score CV / offre (`measure_scoring.py --fr-set`)

Avant : worktree de `052d92e` (`--src-root`). Calibration : 120 paires, dont 12 adaptées ; réservoir : 1 488 paires, dont 119 adaptées.

| AUC | Calibration avant | Calibration après | Réservoir avant | Réservoir après |
|---|---|---|---|---|
| overall (score affiché) | 0,956 | **0,961** | 0,916 | **0,920** |
| mots-clés | 0,957 | 0,959 | 0,895 | 0,901 |
| sémantique | 0,873 | 0,873 | 0,869 | 0,869 |

Seuils : la règle de calibration (seuil le plus haut gardant ≥ 90 % des offres adaptées) donne toujours **28,5**. Au réservoir, à 28,5 : rappel 0,87 (inchangé), taux de faux positifs 0,17 (inchangé), précision 0,30 → 0,31. `MATCH_SCORE_MIN` et `MATCH_SCORE_GOOD` restent tels quels.

Ablation, mot par mot, faite sur ces mêmes données : le choix d'écarter « environnement » vient de la calibration, et le réservoir le confirme (0,9199 avec, 0,9195 sans, contre 0,9165 avant), mais avec 12 paires adaptées en calibration ce choix reste fragile.

#### Critères d'acceptation, comparés

| # | Critère | Recette 1 | Recette 2 | Statut |
|---|---|---|---|---|
| 1 | 8 cas bloqués avec le bon code | 8/8 | 8/8 (`tests/test_rewrite_verifier.py`) | ✅ |
| 2 | ≤ 20 % des suggestions retirées après régénération | 7 / 26 = 26,9 % | **0 / 28 = 0 %** | ❌ → ✅ |
| 3 | ≥ 80 % des feedbacks avec au moins une suggestion vérifiée | 11 / 14 = 78,6 % | **14 / 14 = 100 %** | ❌ → ✅ |
| 4 | coût moyen ≤ 0,05 $ | 0,053 $ | **0,038 $** (0,029 à 0,041 sans régénération, 0,047 à 0,060 avec) | ❌ → ✅ |

| Indicateur | Recette 1 | Recette 2 |
|---|---|---|
| Taux de régénération | 13 / 14 = 93 % | **4 / 14 = 29 %** |
| Appels | 27 | 18 |
| Coût total | 0,745 $ | 0,530 $ |
| Latence (appels compris) : moyenne / max / sans régénération | 22,1 s / 33,1 s / 14,1 s | 20,7 s / **41,5 s** / 16,9 s |
| JSON invalide | 0 / 27 | 0 / 18 |
| Auto-certification | 0 | 0 |
| Codes au premier tour | `JD_KEYWORD_ABSENT` 17, `NEW_TERM` 15, `STRENGTH_UNSUPPORTED` 10, `CROSS_ENTRY` 2, `TRAINING_AS_PRACTICE` 2 | `STRENGTH_UNSUPPORTED` 16, `JD_KEYWORD_ABSENT` 8, `TRAINING_AS_PRACTICE` 4, `NEW_TERM` 4 |
| Éléments coupés par la limite de mots | 12 | 9 (dont 1 reformulation vérifiée, cas `synth_reconversion_fr`) |
| Points forts retirés | comptés avec les suggestions | 16 ; 7 feedbacks sur 14 n'affichent plus qu'un point fort, aucun n'en affiche zéro |
| Sortie par appel | 720 tokens | 817 tokens |

Un seul passage par cas : les écarts d'un cas à l'autre (le LLM ne répond pas deux fois pareil) ne sont pas mesurés, et l'effet de chaque ajustement n'est pas isolé. Plus aucun `NEW_TERM` dû à une traduction ou à « qu' » dans les violations du premier tour.

#### Cache (ajustement 5), mesuré

- Chaque premier appel a écrit le préfixe en cache (5 487 tokens en moyenne) ; **chacune des 4 régénérations l'a relu** (`cache_read_input_tokens` = tokens écrits, de 5 137 à 5 383). Entrée non mise en cache : 278 tokens par appel.
- Bilan : surcoût d'écriture 76 820 × 0,75 $/M = 0,058 $ ; gain de lecture 21 063 × 2,7 $/M = 0,057 $. **Neutre (+0,001 $ sur 14 feedbacks)**, car r = 29 % est au seuil de rentabilité (28 %). Les ajustements 3 et 8 ont fait baisser r bien plus que prévu ; si r baisse encore, le cache coûtera un peu plus qu'il ne rapporte (au pire + 0,004 $ par feedback, à r = 0).

#### Ce qui reste

1. **Les points forts maigrissent.** `STRENGTH_UNSUPPORTED` est devenu le premier code (16 au premier tour ; au final, 16 points forts retirés : 13 `STRENGTH_UNSUPPORTED`, 4 `JD_KEYWORD_ABSENT`, un point fort pouvant cumuler les deux) : un point fort nomme un mot-clé présent dans le CV (« gestion », « qualité », « maçonnerie », « business », « data »…) mais cite des lignes qui ne le contiennent pas. Avant l'ajustement 3, ces cas forçaient une régénération ; maintenant, le point fort disparaît. Pistes, à mesurer : demander dans le prompt de citer toutes les lignes où figure chaque mot-clé nommé (le tableau des mots-clés n'en donne que deux) ; ou accepter un mot-clé présent dans le même poste ou projet que les lignes citées.
2. **Un rapport régénéré ignore la limite de mots** : `synth_reconversion_fr`, ~420 mots écrits par Claude pour 200 demandés ; 4 éléments coupés, dont une reformulation vérifiée (la seconde est restée, comme prévu). Piste : rappeler la limite dans la demande de régénération.
3. **Latence** : 16,9 s sans régénération (14,1 s avant), sortie plus longue (817 tokens contre 720, avec les nouvelles consignes) ; 41,5 s au pire avec régénération.

Les quatre critères d'acceptation sont atteints. Relecture des feedbacks : **4c ne part pas en production en l'état** (contenus trompeurs à côté du repère « Vérifié ») → lot 4c-bis, section 14.

## 14. Lot 4c-bis : les faits viennent du système (2026-12-08)

La relecture de trois feedbacks de la recette 2 a montré des contenus trompeurs affichés à côté du repère « Vérifié » : une action hors CV affirmait que « LLM » n'était qu'en liste de compétences alors que quatre lignes de projet le citent ; une reformulation retirait « Application IA générative », mot-clé de l'offre ; la même reformulation apparaissait deux fois ; la coupe par longueur vidait la section 2 sous le message « Aucun point à améliorer vérifiable » ; des artefacts d'extraction (`(cid:127)`, « fi » pour « → ») s'affichaient dans « Avant ». Principe retenu, celui du reste du projet : **les faits viennent du système, les conseils du LLM.**

### Ce qui change

1. **Constats factuels rédigés par le code.** `ImprovementItem.mots_cles` et `PriorityAdvice.mots_cles` (schéma imposé à Claude) : les mots-clés de l'offre concernés, recopiés du tableau. Le code écrit, à partir de `KeywordEvidence` (`keyword_facts`), où chacun figure. Le constat porte sur le **mot**, pas sur la capacité (un CV peut montrer une capacité avec d'autres mots) : « le mot « LLM » apparaît en projet et dans le profil », « le mot « RAG » n'apparaît qu'en liste de compétences et dans le profil », « le mot « agents » est absent du CV », « … n'apparaît que sur une ligne prévue, non réalisée », « l'expression « … » » pour un mot-clé de plusieurs mots. Les variantes de même racine (clés déjà calculées par `term()` : forme, pluriel, racine Snowball) forment un seul constat : « les mots « indienne » et « indiens » sont absents du CV » ; le statut du groupe est le plus fort de ses mots. Pour un élément `hors_cv`, le constat de Claude n'est **ni vérifié ni affiché** : l'élément s'affiche « faits → action ». Pour une reformulation et le conseil, les faits s'ajoutent sous le constat (« _Mots-clés de l'offre : …_ »). Ils sont stockés dans `VerifiedImprovement.faits` / `VerifiedPriorityAdvice.faits`, qui n'existent pas dans le schéma envoyé à Claude. Filet : `strip_presence_claims` retire, sans régénération, toute phrase de Claude (constat, action) qui nomme un mot-clé de l'offre avec une marque d'absence ou de restriction (« absent », « n'apparaît », « seulement en », « qu'en liste », « jamais rattaché », « nulle part »…). Tournures explicites seulement : « sans les ancrer aux projets » passe.
2. **`KEYWORD_DROPPED`** (`verify_rewrite`) : un « après » ne peut pas retirer un mot-clé de l'offre présent dans son « avant ». Consigne ajoutée au prompt. Test : « AI Engineer — IA générative » → « AI Engineer » est bloqué ; l'ordre inversé passe.
3. **Doublons** : une reformulation de la section 2 identique à celle du conseil prioritaire (même texte « après », ou mêmes lignes et mêmes mots) est retirée de la section 2.
4. **Coupe par longueur** : ordre de conservation conseil prioritaire > premier point fort > actions hors CV > reformulations vérifiées > points forts suivants > structure (`_next_cut`). Le conseil n'est jamais coupé. « N éléments non affichés (limite de longueur) » s'affiche, dans la section 2 si elle est vide, sinon en pied de page ; « Aucun point à améliorer vérifiable » ne s'affiche que si le vérificateur a retiré des suggestions. La demande de régénération rappelle la limite de 200 mots. Le plafond de 4 points à améliorer coupe dans l'ordre structure, reformulations, hors CV.
5. **Artefacts d'extraction**, corrigés à l'extraction (`src/core/pdf_glyphs.py`, `_repair_page_chars`) : les polices standard non incorporées Symbol et ZapfDingbats sont redécodées avec leur encodage intégré (« ﬁ » → « → », `(cid:222)` → « ⇒ », « 3 » → « ✓ »…), et les codes WinAnsi inutilisés (`(cid:127)`) deviennent « • », comme le prévoit la spécification PDF (annexe D). Tables générées une fois depuis `reportlab.pdfbase.rl_codecs` (ReportLab reste une dépendance de développement). Le score en profite : les puces de cv_v6 sont de nouveau reconnues comme puces. Filet à l'affichage : `(cid:N)` et glyphes d'usage privé retirés de « Avant ». Test : PDF ReportLab en Helvetica avec « • » et « → » (`tests/test_pdf_glyphs.py`). Seuls `cv_v6.pdf` et `cv_original.pdf` contenaient ces artefacts ; aucun CV du corpus de mesure du score, donc l'AUC du jeu FR ne change pas.

Tests : 605 verts (35 de plus), `make lint` vert.

### Recette 3 (mêmes 14 feedbacks), comparée

20 appels, 0,603 $ au total. Résultats dans `benchmarks/private/results/recette_4c/` (recette 2 gardée dans `recette_4c_run2/`).

| # | Critère | Recette 1 | Recette 2 | Recette 3 | Statut |
|---|---|---|---|---|---|
| 1 | 8 cas bloqués avec le bon code | 8/8 | 8/8 | 8/8 | ✅ |
| 2 | ≤ 20 % de suggestions retirées | 26,9 % | 0 % | **0 %** (0 / 28) | ✅ |
| 3 | ≥ 80 % de feedbacks avec une suggestion vérifiée | 78,6 % | 100 % | **100 %** | ✅ |
| 4 | coût moyen ≤ 0,05 $ | 0,053 $ | 0,038 $ | **0,043 $** (0,032 à 0,041 sans régénération, 0,047 à 0,071 avec) | ✅ |

| Indicateur | Recette 2 | Recette 3 |
|---|---|---|
| Taux de régénération | 29 % | **43 %** (6 / 14) |
| Latence moyenne / max / sans régénération | 20,7 / 41,5 / 16,9 s | 22,3 / 39,2 / 18,2 s |
| Sortie par appel | 817 tokens | 836 tokens |
| Codes au premier tour | `STRENGTH_UNSUPPORTED` 16, `JD_KEYWORD_ABSENT` 8, `TRAINING_AS_PRACTICE` 4, `NEW_TERM` 4 | `STRENGTH_UNSUPPORTED` 19, `JD_KEYWORD_ABSENT` 16 (13 dans des points forts), `CROSS_ENTRY` 2, `TRAINING_AS_PRACTICE` 2, `NEW_TERM` 1 |
| `KEYWORD_DROPPED` | — | 0 (la consigne a suffi ; la règle reste un filet) |
| Affirmations de présence retirées | — | 3 |
| Doublons retirés de la section 2 | — | 5 |
| Éléments coupés par la longueur | 9 | 1 |
| Points forts retirés | 16 | 18 ; **2 feedbacks sans aucun point fort** (conseiller vente, reconversion), 4 avec un seul |
| Cache : surcoût d'écriture / gain de lecture | 0,058 $ / 0,057 $ | 0,064 $ / 0,099 $ (gain net 0,035 $) |

Un passage par cas : la hausse de r (4 → 6 régénérations) est dans la variabilité du LLM, d'un passage à l'autre ; les régénérations viennent de violations de suggestions sans lien avec 4c-bis (`CROSS_ENTRY`, `TRAINING_AS_PRACTICE`, `JD_KEYWORD_ABSENT`).

### Les trois cas relus

| Cas | Défaut relevé en recette 2 | Recette 3 |
|---|---|---|
| cv_v6 × aiko | Action hors CV : « LLM … qu'en liste de compétences ou en profil » (faux) | Corrigé : constat écrit par le système, faits vrais par construction. LLM n'est plus dans cet élément ; le cas est couvert par un test (« « LLM » : présent en projet et dans le profil ») |
| cv_v6 × aiko | « Application IA générative » retiré par une reformulation | Corrigé : règle `KEYWORD_DROPPED` + consigne ; aucun retrait de mot-clé |
| cv_v6 × aiko | `(cid:127)` et « fi » affichés dans « Avant » | Corrigé à l'extraction : « • » et « → » |
| synth_fr_cuisinier | Même reformulation affichée deux fois | Corrigé (5 doublons retirés sur la recette) |
| synth_fr_cuisinier | Suppression de « cuisine française » (compétence cachée) | Plus proposée ; la reformulation est un réordonnancement |
| synth_reconversion_fr | Section 2 vide, « Aucun point à améliorer vérifiable » trompeur | Corrigé : nouvel ordre de coupe et message de longueur (test) ; sur ce passage, rien n'a été coupé |

### Défauts qui restent (vus sur les trois cas)

1. **Points forts** : 2 feedbacks sans point fort (dont synth_reconversion_fr : 3 retirés pour `STRENGTH_UNSUPPORTED` / `JD_KEYWORD_ABSENT`). C'est la réparation déterministe des citations, notée en dette technique.
2. **« Avant » fragmentaire** : le conseil de cv_v6 s'arrête encore au milieu d'une phrase (« maîtrise des coûts d'API, »), et « Après » aussi. L'ajustement 7 (citer toutes les lignes d'une phrase) reste une consigne, pas une règle.
3. **Faits au mot près** : « « développement » : seulement dans le profil » pour une reconversion dont les projets montrent du développement avec d'autres mots (« Application web en React et Node.js »). Vrai sur le mot, trompeur sur la capacité. Le tableau de couverture (dette technique) devra choisir ses mots-clés.
4. **Variantes répétées dans les faits** : « indienne », « indiens », « pakistanaise », « pakistanais » listés séparément.
5. **Phrase orpheline après retrait** : chez cv_v6, la première phrase d'un élément structure (« … outils vus uniquement en formation … ») est retirée par `strip_presence_claims` ; la seconde (« Regrouper ou signaler ce qui est issu de projets réels… ») reste, sans contexte.
6. **Action hors CV qui pousse à écrire dans le CV** : cuisinier, « Mentionne explicitement le travail en brigade ou en équipe dans tes descriptions de poste ». Non vérifiable par construction.

### Corrections avant déploiement (après validation de la recette 3)

- **Défaut 3** (faits au mot près) : la formulation porte désormais sur le mot (« le mot « développement » n'apparaît que dans le profil »), sans rien dire de la capacité. Le choix des mots-clés reste au lot 4d (tableau de couverture).
- **Défaut 4** (variantes répétées) : corrigé, les mots-clés de même racine forment un seul constat.
- Défauts 1, 2, 5 et 6 : lot 4d (dette technique de `CLAUDE.md`). Aucun n'amène l'utilisateur à écrire quelque chose de faux.
