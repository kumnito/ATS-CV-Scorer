"""Information sur les données personnelles et consentement, affichés avant le dépôt.

Deux niveaux : un résumé toujours visible au-dessus du dépôt, et le détail
(destinataires, durées, droits) dans un accordéon. Le texte décrit le
comportement réel du code : il doit être mis à jour avec lui (README, section
« Confidentialité », même contenu).
"""

from src.ui.icons import icon

NOTICE_UPDATED = "11 décembre 2026"

# Premier niveau, toujours visible à côté du dépôt : trois phrases courtes,
# exactes par rapport au code (relu le 2026-12-11) :
# - PDF : hébergeur Hugging Face (États-Unis), transform_then_delete ; état de
#   session effacé au plus tard une heure après la fermeture de la page (même
#   durée que le détail) ;
# - Claude : traitement aux États-Unis ; intitulé au dépôt si non_detecte
#   (_generate_ai_criteria), texte pseudonymisé à chaque « Analyser cette
#   offre » (pseudonymize_lines), annoncé aussi au moment de l'action
#   (ADVICE_NOTICE_MD, au-dessus des cartes d'offres) ;
# - sites d'emploi : intitulés (jamais de compétences : l'UI ne lance pas de
#   recherche sans intitulé) et SearchLocation (commune, département ou région).
# Titre de niveau 2, sans emoji (système de titres, CLAUDE.md).
PRIVACY_SUMMARY_TITLE = "Vos données"

PRIVACY_SUMMARY_MD = f"""\
## {PRIVACY_SUMMARY_TITLE}

- Votre PDF, lu sur notre hébergeur Hugging Face (États-Unis), est supprimé dès \
sa lecture. Votre analyse est effacée au plus tard une heure après la fermeture \
de la page.
- Claude, l'IA d'Anthropic (traitement aux États-Unis), reçoit votre intitulé de \
poste si votre métier n'est pas reconnu, et le texte de votre CV sans vos \
coordonnées seulement si vous demandez un conseil.
- Pour la recherche d'offres, seuls des intitulés de poste et votre ville (ou la \
région choisie) sont transmis aux sites d'emploi.
"""

PRIVACY_DETAILS_LABEL = "Détail : destinataires, durées, vos droits"

# Gradio 4.44 (client JS), sur une page servie depuis *.hf.space, interroge
# huggingface.co sur l'état du Space (self_hosted.HF_SPACE_STATUS_URL) :
# acceptée et annoncée (2026-12-11), le destinataire est l'hébergeur déjà nommé.
HOST_STATUS_SENTENCE = (
    "Hugging Face, hébergeur de l'application, reçoit aussi une requête technique "
    "qui vérifie l'état du service : à l'ouverture de la page, votre navigateur "
    "interroge huggingface.co avec le seul nom de l'application, rien de votre CV."
)

PRIVACY_DETAILS_MD = f"""\
**Responsable du traitement :** Kumnito PEN — contact : [kumnito@gmail.com](mailto:kumnito@gmail.com)

**Finalité :** évaluer la lisibilité de votre CV par les logiciels de recrutement \
(ATS), détecter votre secteur, rechercher des offres d'emploi correspondantes et, \
à votre demande, rédiger un conseil personnalisé pour une offre.

**Base légale :** consentement (article 6.1.a du RGPD), donné en cochant la case \
« J'accepte que mon CV soit analysé… » de la zone de dépôt, et retirable à tout moment.

**Données traitées :** le contenu du PDF que vous déposez (texte, et les \
coordonnées qu'il contient : nom, e-mail, téléphone, adresse, liens), les \
intitulés de poste et la région que vous saisissez.

**Destinataires et ce que chacun reçoit :**

| Destinataire | Ce qu'il reçoit | Quand |
|---|---|---|
| **Hugging Face** : hébergeur de l'application, établi aux États-Unis ; le fichier PDF y est traité le temps de l'extraction puis supprimé | le fichier PDF ; l'analyse, en mémoire | au dépôt, pendant la session |
| **Anthropic Ireland Limited** (modèle Claude ; traitement pouvant avoir lieu aux États-Unis) | le texte de votre CV, **coordonnées retirées avant l'envoi** (détail ci-dessous), l'intitulé de poste, les compétences repérées, le texte de l'offre (2 000 caractères), ses mots-clés et les scores calculés | à chaque clic sur « Analyser cette offre » (une seconde demande au plus, si une suggestion doit être corrigée) |
| **Anthropic Ireland Limited** (modèle Claude ; traitement pouvant avoir lieu aux États-Unis) | l'intitulé de poste lu sur votre CV, sans nom, chiffres, e-mail ni adresse web, pour adapter les critères d'évaluation | au dépôt, seulement si le métier n'est pas reconnu |
| **Adzuna** (Royaume-Uni) | les intitulés de poste recherchés (4 au plus, modifiables avant la recherche) et la localisation : code postal et commune du CV (rayon de 30 km), ou son département seul, ou la région choisie | à chaque recherche, si la source est active (une recherche identique dans l'heure ne lui est pas renvoyée) |
| **Jooble** (siège en Ukraine) | **le premier intitulé seulement** et la même localisation | à chaque recherche, **seulement si vous activez cette source** |
| **France Travail** (France) | les intitulés de poste recherchés et le code officiel (INSEE) de la commune du CV avec un rayon de 30 km, ou son numéro de département, ou le code de la région choisie | à chaque recherche, si la source est active (une recherche identique dans l'heure ne lui est pas renvoyée) |

{HOST_STATUS_SENTENCE}

**Intitulés et localisation envoyés pour la recherche :** le premier intitulé \
est celui que vous visez, lu dans l'en-tête de votre CV (à défaut, votre poste \
actuel), jamais un ancien poste. Jusqu'à 3 intitulés équivalents peuvent s'y \
ajouter : ils viennent de notre liste interne de métiers (par exemple « Ingénieur \
IA » pour « AI Engineer »), pas de votre CV, et ne sont envoyés que si le premier \
intitulé rapporte peu d'offres, ou peu d'offres proches de votre profil (calcul \
fait sur le serveur, rien de plus n'est transmis). Tous s'affichent en étiquettes : vous pouvez en \
retirer ou en ajouter avant la recherche. La \
localisation n'est envoyée que si elle est reconnue dans la liste officielle \
des communes françaises (code postal, numéro de département ou commune) et ne \
ressemble pas à votre nom ; sinon la recherche porte sur toute la France. La \
région que vous choisissez remplace toujours la localisation du CV.

**Jooble est désactivée par défaut :** elle ne reçoit rien tant que vous ne la \
cochez pas dans « Sources actives » (onglet « Offres d'emploi »).

**Ce que le texte envoyé à Anthropic contient :** les 6 000 premiers caractères de \
votre CV, ligne par ligne, sans l'en-tête : votre nom, vos coordonnées et la ville \
indiquée en en-tête ne sont pas envoyés ; seul votre intitulé de poste est gardé. Dans les autres lignes, \
e-mails, numéros de téléphone, adresses web, adresses postales et votre nom sont \
remplacés par [E-MAIL], [TÉL], [URL], [ADRESSE] et [NOM]. Votre parcours reste \
(postes, entreprises, lieux et dates, formations, compétences) : c'est ce sur quoi \
porte le conseil. Ce masquage est automatique : une coordonnée écrite sous une forme \
inhabituelle (par exemple collée à d'autres mots, sans ponctuation) peut lui échapper.

La lecture des CV scannés par image (envoi d'une image de la première page à \
Anthropic, sans masquage) est **désactivée** sur ce service.

**Transferts hors de l'Union européenne :**

- **Anthropic :** clauses contractuelles types de la Commission européenne, intégrées \
au contrat de sous-traitance (DPA) d'Anthropic.
- **Adzuna** (Royaume-Uni) : décision d'adéquation de la Commission européenne.
- **Hugging Face** (États-Unis) : hébergeur de l'application ; aucune garantie \
contractuelle spécifique n'est conclue à ce jour (offre gratuite). Le fichier PDF \
n'y reste que le temps de l'extraction.
- **Jooble** (Ukraine) : pas de décision d'adéquation de la Commission européenne ; \
aucun transfert tant que vous n'activez pas cette source.

**Durées de conservation :**

- **Fichier PDF :** supprimé juste après l'extraction du texte. Tout fichier \
temporaire restant est effacé automatiquement au plus tard deux heures après le dépôt.
- **Analyse de votre CV** (texte extrait, scores, offres trouvées) : en mémoire \
uniquement, effacée une heure au plus après la fermeture de la page.
- **Réponses des sources d'offres :** gardées une heure en mémoire du serveur, \
pour ne pas renvoyer une recherche identique (mêmes intitulés, même localisation) \
aux fournisseurs. Elles ne contiennent que des offres publiques, rangées sous une \
empreinte chiffrée de la recherche : ni intitulé, ni localisation en clair, et \
aucun lien avec votre CV.
- **Journaux techniques :** ni le texte de votre CV, ni vos intitulés de poste, ni \
votre localisation, ni vos requêtes de recherche n'y sont écrits : seulement des \
nombres (intitulés envoyés, appels, offres, durées).
- **Anthropic :** selon sa politique publiée, les entrées et sorties de son API sont \
supprimées sous 30 jours, sauf contenu signalé comme contraire à ses règles \
d'utilisation (conservé jusqu'à 2 ans). Elles ne servent pas à entraîner ses modèles.
- **Adzuna, Jooble, France Travail :** selon leur propre politique de confidentialité.

**Vos droits :** accès, rectification, effacement, limitation, opposition, et retrait \
du consentement à tout moment (décocher la case efface l'analyse en cours). Pour les \
exercer : [kumnito@gmail.com](mailto:kumnito@gmail.com). Vous pouvez adresser une réclamation \
à la CNIL ([https://www.cnil.fr](https://www.cnil.fr)).

Ne déposez pas le CV d'une autre personne sans son accord.

*Dernière mise à jour : {NOTICE_UPDATED}.*
"""

# Consentement éclairé : la case renvoie aux conditions affichées à côté
# (résumé, puis détail : destinataires nommés un à un, transferts hors UE et
# leurs garanties). L'envoi à Claude n'étant pas systématique, il est annoncé
# au moment de l'action (ADVICE_NOTICE_MD), pas dans la case (2026-12-11).
# « ci-contre » never cut at its hyphen (mobile): word joiners (U+2060,
# invisible) on both sides; the hyphen stays the font's own glyph.
CONSENT_LABEL = (
    "J'accepte que mon CV soit analysé et utilisé pour chercher des offres "
    "d'emploi, selon les conditions ci\u2060-\u2060contre."
)

CONSENT_REQUIRED_MD = icon("lock", tone="inherit") + (
    " Cochez la case « J'accepte que mon CV soit analysé… » (onglet « Analyse du CV ») "
    "pour utiliser ce service."
)

# Information au moment de l'envoi à Claude : une fois par liste d'offres,
# au-dessus des cartes et de leurs boutons « Analyser cette offre ».
ADVICE_NOTICE_MD = (
    "Le conseil est rédigé par Claude, l'IA d'Anthropic : le texte de votre CV lui "
    "est transmis sans vos coordonnées et traité aux États-Unis."
)

UPLOAD_LOCKED_MD = "Cochez la case ci-dessus pour déposer votre CV."

# Mention exigée par les conditions de réutilisation d'ESCO (FAQ d'ESCO,
# décision 2011/833/UE) pour un service qui l'intègre : les lexiques de
# compétences et de métiers en sont tirés (lexicon_builder, version adaptée).
# Phrase anglaise exacte, puis sa traduction ; pied de page de l'application.
ESCO_ATTRIBUTION_EN = "This service uses the ESCO classification of the European Commission."
ESCO_ATTRIBUTION_FR = (
    "Ce service utilise la classification ESCO de la Commission européenne (version adaptée)."
)


def esco_notice_html() -> str:
    """Pied de page : chaque phrase reste d'un bloc et passe à la ligne entière."""
    return (
        '<p class="esco-notice">'
        f'<span lang="en">{ESCO_ATTRIBUTION_EN}</span> '
        f'<span lang="fr">{ESCO_ATTRIBUTION_FR}</span>'
        "</p>"
    )
