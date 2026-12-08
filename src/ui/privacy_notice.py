"""Information sur les données personnelles et consentement, affichés avant le dépôt.

Deux niveaux : un résumé toujours visible au-dessus du dépôt, et le détail
(destinataires, durées, droits) dans un accordéon. Le texte décrit le
comportement réel du code : il doit être mis à jour avec lui (README, section
« Confidentialité », même contenu). Les marqueurs [À VALIDER] relèvent du
responsable du traitement.
"""

NOTICE_UPDATED = "8 décembre 2026"

PRIVACY_SUMMARY_MD = """\
### 🔒 Vos données — à lire avant de déposer votre CV

Votre CV sert uniquement à l'analyser, à chercher des offres correspondantes et, \
si vous le demandez, à rédiger un conseil personnalisé par IA.

- **Le fichier PDF est supprimé** dès que son texte est extrait. L'analyse reste \
en mémoire le temps de votre session : rien n'est enregistré en base de données.
- **Anthropic (États-Unis)** reçoit le texte de votre CV, **coordonnées comprises**, \
seulement quand vous cliquez sur « Analyser cette offre ». Il reçoit aussi \
l'intitulé de poste lu sur votre CV au dépôt, si le métier n'est pas reconnu. \
Selon sa politique publiée, Anthropic supprime ces données sous 30 jours.
- **Adzuna, Jooble et France Travail** reçoivent l'intitulé de poste et votre \
localisation quand vous lancez une recherche d'offres.

Vous pouvez retirer votre consentement à tout moment en décochant la case : \
l'analyse en cours est alors effacée. Détail des destinataires, des durées et \
de vos droits ci-dessous.
"""

PRIVACY_DETAILS_MD = f"""\
**Responsable du traitement :** [À VALIDER : nom ou pseudonyme, adresse de contact]

**Finalité :** évaluer la lisibilité de votre CV par les logiciels de recrutement \
(ATS), détecter votre secteur, rechercher des offres d'emploi correspondantes et, \
à votre demande, rédiger un conseil personnalisé pour une offre.

**Base légale :** [À VALIDER : consentement (article 6.1.a du RGPD), proposé]

**Données traitées :** le contenu du PDF que vous déposez (texte, et les \
coordonnées qu'il contient : nom, e-mail, téléphone, adresse, liens), l'intitulé \
de poste et la région que vous saisissez.

**Destinataires et ce que chacun reçoit :**

| Destinataire | Ce qu'il reçoit | Quand |
|---|---|---|
| **Hugging Face** (hébergeur de l'application, États-Unis) | le fichier PDF, le temps de l'extraction ; l'analyse, en mémoire | au dépôt, pendant la session |
| **Anthropic** (modèle Claude, États-Unis) | les 6 000 premiers caractères du texte de votre CV, **coordonnées comprises**, le texte de l'offre (2 000 caractères) et les scores calculés | à chaque clic sur « Analyser cette offre » |
| **Anthropic** (modèle Claude, États-Unis) | l'intitulé de poste lu en tête de votre CV, pour adapter les critères d'évaluation | au dépôt, seulement si le métier n'est pas reconnu |
| **Adzuna** (Royaume-Uni) | l'intitulé de poste (modifiable avant la recherche) et la localisation : code postal et ville du CV, ou région choisie | à chaque recherche, si la source est active |
| **Jooble** [À VALIDER : pays d'établissement] | l'intitulé de poste et la même localisation | à chaque recherche, si la source est active |
| **France Travail** (France) | l'intitulé de poste et le numéro de département | à chaque recherche, si la source est active |

La lecture des CV scannés par image (envoi d'une image de la première page à \
Anthropic) est **désactivée** sur ce service.

**Transferts hors de l'Union européenne :** Anthropic et Hugging Face sont établis \
aux États-Unis ; le Royaume-Uni (Adzuna) bénéficie d'une décision d'adéquation de \
la Commission européenne. [À VALIDER : mécanisme de transfert vers les États-Unis \
(Data Privacy Framework ou clauses contractuelles types)]

**Durées de conservation :**

- **Fichier PDF :** supprimé juste après l'extraction du texte. Tout fichier \
temporaire restant est effacé automatiquement au plus tard deux heures après le dépôt.
- **Analyse de votre CV** (texte extrait, scores, offres trouvées) : en mémoire \
uniquement, effacée une heure au plus après la fermeture de la page.
- **Journaux techniques :** ni le texte de votre CV, ni votre intitulé de poste, ni \
vos requêtes de recherche n'y sont écrits.
- **Anthropic :** selon sa politique publiée, les entrées et sorties de son API sont \
supprimées sous 30 jours, sauf contenu signalé comme contraire à ses règles \
d'utilisation (conservé jusqu'à 2 ans). Elles ne servent pas à entraîner ses modèles.
- **Adzuna, Jooble, France Travail :** selon leur propre politique de confidentialité.

**Vos droits :** accès, rectification, effacement, limitation, opposition, et retrait \
du consentement à tout moment (décocher la case efface l'analyse en cours). Pour les \
exercer : [À VALIDER : contact]. Vous pouvez adresser une réclamation à la CNIL \
(www.cnil.fr).

Ne déposez pas le CV d'une autre personne sans son accord.

*Dernière mise à jour : {NOTICE_UPDATED}.*
"""

CONSENT_LABEL = (
    "J'ai lu ces informations et j'accepte que mon CV soit analysé, et que les données "
    "décrites soient transmises à Anthropic (États-Unis), Hugging Face, Adzuna, Jooble "
    "et France Travail."
)

CONSENT_REQUIRED_MD = (
    "🔒 Cochez la case d'information sur les données (onglet « Analyse du CV ») "
    "pour utiliser ce service."
)
