"""Generates synthetic French CV PDFs for the sector / scoring evaluation set (lot 3).

Usage: python tests/fixtures/generate_fr_cvs.py

Writes tests/fixtures/sample_cvs/synth_fr_<profile_id>.pdf (git-ignored like
the rest of the corpus; this script is the source of truth). The expected job
for each CV is declared in tests/fixtures/corpus_labels.json.

Every person, employer and contact detail below is fictitious: e-mails use the
reserved domain example.com and phone numbers the range reserved by ARCEP for
fiction (06 39 98 xx xx). Cities and diplomas are real but carry no personal
data. Each CV is deliberately longer than 254 MiniLM tokens so that content
after the truncation point exists (hypothesis H1); the two *_long CVs reach
1000-1300 tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

W, H = A4
OUT_DIR = Path(__file__).parent / "sample_cvs"
MARGIN = 50.0
BODY = 10

# Vera (shipped with reportlab) is embedded as a TrueType font: unlike the
# standard Helvetica, its glyphs carry a Unicode mapping, so pdfplumber extracts
# "•" and "œ" as text instead of "(cid:127)".
pdfmetrics.registerFont(TTFont("Vera", "Vera.ttf"))
pdfmetrics.registerFont(TTFont("VeraBd", "VeraBd.ttf"))
FONT, FONT_BOLD = "Vera", "VeraBd"


@dataclass
class Job:
    title: str
    employer: str
    period: str
    bullets: list[str]


@dataclass
class SynthCV:
    profile_id: str
    name: str
    headline: str
    contact: str
    summary: str
    jobs: list[Job]
    education: list[str]
    skills: list[str]
    languages: str
    certifications: list[str] = field(default_factory=list)
    interests: str = ""
    slug: str = ""  # file name suffix; defaults to profile_id

    @property
    def filename(self) -> str:
        return f"synth_fr_{self.slug or self.profile_id}.pdf"


CVS: list[SynthCV] = [
    SynthCV(
        profile_id="data_analyst",
        name="Camille FONTAINE",
        headline="Data Analyst",
        contact="camille.fontaine@example.com · 06 39 98 00 01 · 59000 Lille",
        summary=(
            "Data analyst avec 4 ans d'expérience en analyse de données commerciales et "
            "logistiques. Maîtrise de SQL, Python et Power BI ; habituée à traduire les besoins "
            "métiers en indicateurs fiables et en tableaux de bord utilisés au quotidien."
        ),
        jobs=[
            Job(
                "Data Analyst",
                "Distrinord (grande distribution)",
                "03/2022 - Aujourd'hui · Lille",
                [
                    "Conception de 15 tableaux de bord Power BI suivis par les directions commerciale "
                    "et supply chain",
                    "Requêtes SQL sur un entrepôt PostgreSQL de 200 millions de lignes ; temps de "
                    "calcul réduits de 40 %",
                    "Automatisation des reportings hebdomadaires en Python (pandas) : 6 heures "
                    "gagnées par semaine",
                    "Analyse des ruptures de stock et modèle de prévision des ventes par magasin",
                ],
            ),
            Job(
                "Chargée d'études statistiques",
                "Institut Opinéo",
                "09/2020 - 02/2022 · Roubaix",
                [
                    "Traitement et redressement d'enquêtes sous R et Excel, synthèses pour les clients",
                    "Mise en place d'un contrôle qualité des données collectées sur le terrain",
                ],
            ),
            Job(
                "Stagiaire analyste BI",
                "Mutuelle Horizon Nord",
                "02/2020 - 08/2020 · Lille",
                [
                    "Modélisation d'un datamart sinistres et création de rapports Power BI",
                ],
            ),
        ],
        education=[
            "Master Statistique et science des données - Université de Lille, 2020",
            "Licence Mathématiques appliquées - Université de Lille, 2018",
        ],
        skills=[
            "SQL (PostgreSQL, BigQuery), Python (pandas, scikit-learn, matplotlib), R",
            "Power BI, DAX, Excel avancé, ETL Talend, Git",
            "Statistiques descriptives et inférentielles, data visualisation, modélisation",
        ],
        languages="Français (langue maternelle) · Anglais (courant, TOEIC 910)",
        interests="Course à pied, trésorière bénévole d'un club de basket",
    ),
    SynthCV(
        profile_id="infirmier",
        name="Thomas LEFÈVRE",
        headline="Infirmier diplômé d'État",
        contact="thomas.lefevre@example.com · 06 39 98 00 02 · 37000 Tours",
        summary=(
            "Infirmier DE depuis 6 ans, expérience en médecine polyvalente et en EHPAD. "
            "Rigoureux dans la préparation et l'administration des traitements, attentif à la "
            "relation avec les patients et leurs familles."
        ),
        jobs=[
            Job(
                "Infirmier en médecine polyvalente",
                "Centre hospitalier du Val de Cher",
                "2021 - Aujourd'hui · Tours",
                [
                    "Prise en charge de 12 patients par poste : évaluation clinique, surveillance "
                    "des constantes, transmissions ciblées",
                    "Préparation et administration des traitements, perfusions, pansements "
                    "complexes, prélèvements sanguins",
                    "Encadrement des étudiants infirmiers et des aides-soignants nouvellement "
                    "arrivés",
                    "Participation au groupe de travail sur la prévention des escarres",
                ],
            ),
            Job(
                "Infirmier",
                "EHPAD Les Glycines",
                "2018 - 2021 · Joué-lès-Tours",
                [
                    "Suivi des résidents dépendants, gestion du circuit du médicament, coordination "
                    "avec les médecins traitants",
                    "Mise à jour du dossier de soins informatisé",
                ],
            ),
            Job(
                "Infirmier intérimaire",
                "Missions en chirurgie et soins de suite",
                "2017 - 2018 · Indre-et-Loire",
                [
                    "Adaptation rapide à des services et des équipes différents",
                ],
            ),
        ],
        education=[
            "Diplôme d'État d'infirmier - IFSI de Tours, 2017",
            "DU Plaies et cicatrisation - Université de Tours, 2023",
        ],
        certifications=["AFGSU niveau 2 (2022)"],
        skills=[
            "Soins techniques, gestion de la douleur, hygiène et prévention des infections",
            "Transmissions ciblées, dossier patient informatisé, éducation thérapeutique",
            "Travail en équipe pluridisciplinaire, gestion des situations d'urgence",
        ],
        languages="Français · Anglais (scolaire)",
        interests="Escalade, secourisme bénévole",
    ),
    SynthCV(
        profile_id="macon",
        name="Mehdi HADDAD",
        headline="Maçon qualifié",
        contact="mehdi.haddad@example.com · 06 39 98 00 03 · 63000 Clermont-Ferrand",
        summary=(
            "Maçon qualifié avec 10 ans d'expérience en construction de maisons individuelles et "
            "en rénovation. Autonome sur la lecture de plans, le coffrage et le montage de murs "
            "en parpaings et en briques."
        ),
        jobs=[
            Job(
                "Maçon N3P2, chef d'équipe",
                "Bâtiments Dômes Construction",
                "2018 - Aujourd'hui · Clermont-Ferrand",
                [
                    "Réalisation des fondations, chaînages, dalles et élévations de murs en "
                    "parpaings et briques",
                    "Coffrage, ferraillage et coulage de voiles et de poteaux en béton armé",
                    "Encadrement de 2 ouvriers et d'un apprenti, organisation du chantier et "
                    "respect des règles de sécurité",
                    "Lecture de plans d'exécution et implantation des ouvrages",
                ],
            ),
            Job(
                "Maçon",
                "Rénov'Auvergne",
                "2014 - 2018 · Riom",
                [
                    "Reprises en sous-œuvre, ouvertures de murs porteurs, enduits à la chaux sur "
                    "bâti ancien",
                    "Pose de linteaux, réalisation de chapes et de dallages",
                ],
            ),
            Job(
                "Apprenti maçon",
                "Entreprise Roux et Fils",
                "2012 - 2014 · Issoire",
                [
                    "Montage de murs, préparation du mortier, nettoyage et repli de chantier",
                ],
            ),
        ],
        education=[
            "BP Maçon - CFA BTP du Puy-de-Dôme, 2014",
            "CAP Maçon - CFA BTP du Puy-de-Dôme, 2012",
        ],
        certifications=[
            "CACES R482 catégorie A (mini-engins)",
            "Travail en hauteur",
            "Permis B",
        ],
        skills=[
            "Maçonnerie traditionnelle, coffrage et béton armé, lecture de plans",
            "Enduits et rejointoiement, chapes, dallages, montage d'échafaudage",
            "Bétonnière, disqueuse, scie sur table, sécurité de chantier",
        ],
        languages="Français · Arabe",
        interests="Football en club, bricolage",
    ),
    SynthCV(
        profile_id="conseiller_vente",
        name="Sarah PETIT",
        headline="Conseillère de vente",
        contact="sarah.petit@example.com · 06 39 98 00 04 · 33000 Bordeaux",
        summary=(
            "Conseillère de vente avec 5 ans d'expérience en parfumerie et en prêt-à-porter. "
            "Sens du contact, goût pour le conseil personnalisé et habituée aux objectifs de "
            "chiffre d'affaires."
        ),
        jobs=[
            Job(
                "Conseillère de vente",
                "Parfumerie Belle Rive",
                "2022 - Aujourd'hui · Bordeaux",
                [
                    "Accueil et conseil d'une clientèle française et internationale",
                    "115 % de l'objectif de chiffre d'affaires annuel atteint en 2024",
                    "Encaissement, gestion des stocks, réception des livraisons et mise en valeur "
                    "de la vitrine",
                    "Fidélisation : création du fichier clients et animation des ventes privées",
                ],
            ),
            Job(
                "Vendeuse prêt-à-porter",
                "Boutique Atelier Garonne",
                "2019 - 2022 · Bordeaux",
                [
                    "Conseil en image, ventes additionnelles, merchandising selon les consignes "
                    "de l'enseigne",
                    "Tenue de caisse, inventaires et ouverture du magasin",
                ],
            ),
            Job(
                "Vendeuse saisonnière",
                "Galeries du Bassin",
                "Été 2018 · Arcachon",
                [
                    "Vente et encaissement en période de forte affluence",
                ],
            ),
        ],
        education=[
            "BTS Management commercial opérationnel (MCO) - Bordeaux, 2019",
            "Baccalauréat STMG - Bordeaux, 2017",
        ],
        skills=[
            "Accueil et conseil client, techniques de vente, ventes additionnelles",
            "Encaissement, logiciel de caisse, gestion des stocks, merchandising",
            "Fidélisation client, anglais commercial",
        ],
        languages="Français · Anglais (courant) · Espagnol (intermédiaire)",
        interests="Photographie, randonnée",
    ),
    SynthCV(
        profile_id="cuisinier",
        name="Antoine GIRARD",
        headline="Cuisinier",
        contact="antoine.girard@example.com · 06 39 98 00 05 · 14000 Caen",
        summary=(
            "Cuisinier polyvalent, 7 ans en restauration traditionnelle et collective. Maîtrise "
            "des bases de la cuisine française, des normes HACCP et de la gestion des commandes."
        ),
        jobs=[
            Job(
                "Cuisinier, chef de partie",
                "Restaurant Le Comptoir Normand",
                "2021 - Aujourd'hui · Caen",
                [
                    "Responsable du poste chaud : cuissons des viandes et poissons, sauces, "
                    "garnitures, 120 couverts par service",
                    "Mise en place, plats du jour, participation à la création de la carte "
                    "de saison",
                    "Application du plan de maîtrise sanitaire (HACCP), traçabilité, relevés "
                    "de températures",
                    "Commandes fournisseurs, gestion des stocks et réduction du gaspillage "
                    "alimentaire",
                ],
            ),
            Job(
                "Commis de cuisine puis cuisinier",
                "Brasserie du Port",
                "2018 - 2021 · Ouistreham",
                [
                    "Préparations froides, desserts simples, dressage et envoi pendant le coup "
                    "de feu",
                ],
            ),
            Job(
                "Cuisinier en restauration collective",
                "Cuisine centrale du Bessin",
                "2017 - 2018 · Bayeux",
                [
                    "Production de 800 repas par jour en liaison froide",
                ],
            ),
        ],
        education=[
            "CAP Cuisine - CFA de la restauration, Caen, 2017",
        ],
        certifications=["Formation hygiène alimentaire HACCP (2019)"],
        skills=[
            "Cuisine traditionnelle française, cuissons, sauces, pâtisserie de base",
            "HACCP, fiches techniques, gestion des stocks et des commandes",
            "Travail en brigade, rapidité pendant le service",
        ],
        languages="Français · Anglais (notions)",
        interests="Pêche, marchés de producteurs",
    ),
    SynthCV(
        profile_id="assistant_administratif",
        name="Nathalie ROUX",
        headline="Assistante administrative",
        contact="nathalie.roux@example.com · 06 39 98 00 06 · 21000 Dijon",
        summary=(
            "Assistante administrative polyvalente, 8 ans d'expérience en PME industrielle et "
            "en cabinet. Organisée, à l'aise avec les outils bureautiques et la gestion des "
            "priorités."
        ),
        jobs=[
            Job(
                "Assistante administrative",
                "Métallerie Bourguignonne (PME, 60 salariés)",
                "2019 - Aujourd'hui · Dijon",
                [
                    "Accueil physique et téléphonique, gestion du courrier et de l'agenda de "
                    "la direction",
                    "Saisie et suivi des commandes clients et fournisseurs dans l'ERP Sage, "
                    "relance des impayés",
                    "Préparation des éléments variables de paie, suivi des absences et des "
                    "visites médicales",
                    "Classement et archivage numérique des dossiers, comptes rendus de réunion",
                ],
            ),
            Job(
                "Secrétaire",
                "Cabinet d'architecture Ligne Claire",
                "2016 - 2019 · Beaune",
                [
                    "Constitution des dossiers d'appels d'offres et de permis de construire",
                    "Facturation et suivi des règlements",
                ],
            ),
        ],
        education=[
            "BTS Support à l'action managériale (SAM) - Dijon, 2016",
            "Baccalauréat professionnel Gestion-Administration - Dijon, 2014",
        ],
        skills=[
            "Pack Office : Word, Excel (tableaux croisés dynamiques), Outlook, PowerPoint",
            "ERP Sage, facturation, gestion d'agenda, rédaction de courriers",
            "Classement et archivage, accueil, confidentialité",
        ],
        languages="Français · Anglais (intermédiaire)",
        interests="Chorale, jardinage",
    ),
    SynthCV(
        profile_id="preparateur_commandes",
        name="Kévin LAMBERT",
        headline="Préparateur de commandes - Cariste",
        contact="kevin.lambert@example.com · 06 39 98 00 07 · 76600 Le Havre",
        summary=(
            "Préparateur de commandes et cariste, 6 ans en entrepôt logistique (grande "
            "distribution et e-commerce). Fiable sur la cadence et la qualité de préparation, "
            "titulaire des CACES 1, 3 et 5."
        ),
        jobs=[
            Job(
                "Préparateur de commandes et cariste",
                "LogiSeine (prestataire logistique)",
                "2020 - Aujourd'hui · Le Havre",
                [
                    "Préparation de commandes multi-références au scanner (picking vocal et RF), "
                    "180 colis par heure en moyenne",
                    "Conduite de chariots élévateurs, mise en stock et réapprovisionnement des "
                    "emplacements",
                    "Contrôle qualité des palettes, filmage, étiquetage et chargement des camions",
                    "Inventaires tournants ; taux d'erreur de préparation inférieur à 0,3 %",
                ],
            ),
            Job(
                "Agent logistique (intérim)",
                "Plateformes e-commerce",
                "2018 - 2020 · Rouen",
                [
                    "Réception des marchandises, contrôle des bons de livraison, emballage et "
                    "expédition",
                ],
            ),
        ],
        education=[
            "Titre professionnel Préparateur de commandes en entrepôt - AFPA Rouen, 2018",
        ],
        certifications=["CACES R489 catégories 1, 3 et 5 (renouvelés en 2023)"],
        skills=[
            "Préparation de commandes, picking, scanner RF, WMS",
            "Conduite de chariots, gestion des emplacements, inventaires",
            "Règles de sécurité en entrepôt, gestes et postures",
        ],
        languages="Français",
        interests="VTT, mécanique automobile",
    ),
    SynthCV(
        profile_id="comptable",
        name="Isabelle GARNIER",
        headline="Comptable générale",
        contact="isabelle.garnier@example.com · 06 39 98 00 08 · 44000 Nantes",
        summary=(
            "Comptable générale, 9 ans d'expérience en cabinet d'expertise comptable puis en "
            "entreprise. Autonome de la saisie jusqu'au bilan, à l'aise avec Sage et Cegid."
        ),
        jobs=[
            Job(
                "Comptable générale",
                "Atlantique Emballages (250 salariés)",
                "2020 - Aujourd'hui · Nantes",
                [
                    "Comptabilité générale, fournisseurs et clients, lettrage et rapprochements "
                    "bancaires",
                    "Clôtures mensuelles et annuelles, déclarations de TVA, participation à la "
                    "liasse fiscale",
                    "Relances clients et suivi du poste clients : délai de paiement réduit de "
                    "12 jours",
                    "Interlocutrice des commissaires aux comptes",
                ],
            ),
            Job(
                "Collaboratrice comptable",
                "Cabinet Brevet & Associés",
                "2015 - 2020 · Saint-Nazaire",
                [
                    "Portefeuille de 45 dossiers (TPE, artisans, SCI) : révision et établissement "
                    "des bilans",
                    "Déclarations fiscales et sociales",
                ],
            ),
        ],
        education=[
            "DCG (Diplôme de comptabilité et de gestion) - Nantes, 2015",
            "BTS Comptabilité et gestion - Nantes, 2013",
        ],
        skills=[
            "Comptabilité générale et auxiliaire, clôtures, TVA, liasse fiscale",
            "Rapprochements bancaires, Plan comptable général",
            "Sage 100, Cegid, Excel avancé",
        ],
        languages="Français · Anglais (lu, écrit)",
        interests="Voile, lecture",
    ),
]

# Long non-tech CVs (1000-1300 MiniLM tokens): the truncation at 254 tokens
# drops most of their content, which makes H1 testable outside tech.
LONG_CVS: list[SynthCV] = [
    SynthCV(
        profile_id="infirmier",
        slug="infirmier_long",
        name="Claire BONNET",
        headline="Infirmière diplômée d'État",
        contact="claire.bonnet@example.com · 06 39 98 00 09 · 31000 Toulouse",
        summary=(
            "Infirmière depuis 15 ans, avec un parcours en réanimation, aux urgences, en "
            "hospitalisation à domicile et en chirurgie. Je recherche un poste où la qualité "
            "de la relation avec le patient compte autant que la technicité du soin. Calme "
            "dans les situations critiques, j'aime transmettre et travailler avec des équipes "
            "pluridisciplinaires."
        ),
        jobs=[
            Job(
                "Infirmière en réanimation polyvalente",
                "Hôpital Garonne-Sud",
                "2019 - Aujourd'hui · Toulouse",
                [
                    "Surveillance continue de patients ventilés, sédatés ou sous amines, en "
                    "binôme avec les médecins réanimateurs",
                    "Gestion des pousse-seringues, des cathéters centraux et artériels, des "
                    "dialyses continues et de l'aspiration trachéale",
                    "Préparation des admissions en urgence et des transferts vers le bloc ou "
                    "l'imagerie",
                    "Accueil et soutien des familles, participation aux entretiens de fin de vie",
                    "Référente hémovigilance du service : formation de 30 collègues aux "
                    "procédures transfusionnelles",
                    "Tutrice des étudiants de troisième année et des nouveaux arrivants",
                ],
            ),
            Job(
                "Infirmière aux urgences adultes",
                "Centre hospitalier des Deux Rives",
                "2015 - 2019 · Montauban",
                [
                    "Infirmière organisatrice de l'accueil : tri des patients selon l'échelle "
                    "de gravité, orientation vers les circuits court ou long",
                    "Soins en salle d'accueil des urgences vitales : défibrillation, pose de "
                    "voies veineuses, prélèvements, électrocardiogrammes",
                    "Prise en charge des douleurs aiguës selon les protocoles validés",
                    "Coordination avec le SAMU, l'imagerie et les services d'hospitalisation",
                    "Participation au plan blanc et aux exercices de crise",
                ],
            ),
            Job(
                "Infirmière en hospitalisation à domicile",
                "HAD Occitanie Santé",
                "2013 - 2015 · Toulouse",
                [
                    "Soins palliatifs, nutrition parentérale, chimiothérapies orales et "
                    "pansements d'ulcères au domicile des patients",
                    "Évaluation de l'environnement du patient et lien avec le médecin traitant, "
                    "le pharmacien et les aidants",
                    "Organisation des tournées et traçabilité dans le dossier de soins partagé",
                    "Éducation des aidants à la prévention des chutes et des escarres",
                ],
            ),
            Job(
                "Infirmière en chirurgie orthopédique",
                "Clinique des Coteaux",
                "2011 - 2013 · Blagnac",
                [
                    "Préparation pré-opératoire et surveillance post-opératoire des patients "
                    "opérés de la hanche, du genou ou de l'épaule",
                    "Gestion de la douleur, prévention des thromboses et premiers levers avec "
                    "les kinésithérapeutes",
                    "Préparation des sorties et des retours à domicile",
                ],
            ),
            Job(
                "Infirmière remplaçante en cabinet libéral",
                "Cabinet de soins du Lauragais",
                "2010 - 2011 · Villefranche-de-Lauragais",
                [
                    "Tournées de soins à domicile : injections, pansements, prises de sang, "
                    "suivi des patients diabétiques",
                    "Facturation des actes avec la carte professionnelle de santé",
                ],
            ),
        ],
        education=[
            "Diplôme d'État d'infirmier - IFSI de Toulouse, 2010",
            "Diplôme universitaire Soins infirmiers en réanimation - Université de "
            "Toulouse, 2020",
            "Formation au tutorat des étudiants en soins infirmiers - 2016",
            "Formation à l'hypnose conversationnelle dans le soin - 2022",
        ],
        certifications=[
            "AFGSU niveau 2 (recyclage en 2024)",
            "Habilitation à la manipulation des chambres implantables",
        ],
        skills=[
            "Soins techniques : voies veineuses centrales et périphériques, ventilation, "
            "transfusion, surveillance hémodynamique",
            "Urgences : tri, gestes d'urgence vitale, gestion de crise",
            "Douleur et soins palliatifs, accompagnement des familles",
            "Hygiène, prévention des infections associées aux soins, identitovigilance",
            "Dossier de soins informatisé, transmissions ciblées, traçabilité",
            "Encadrement, tutorat et formation des pairs",
        ],
        languages="Français · Anglais (intermédiaire, B1) · Espagnol (notions)",
        interests="Trail en montagne, chorale, bénévolat dans une association de soutien "
        "aux aidants",
    ),
    SynthCV(
        profile_id="comptable",
        slug="comptable_long",
        name="Olivier MERCIER",
        headline="Comptable unique",
        contact="olivier.mercier@example.com · 06 39 98 00 10 · 69003 Lyon",
        summary=(
            "Comptable depuis 17 ans, passé par le cabinet, la distribution et le transport. "
            "Je tiens seul la comptabilité d'une entreprise de taille moyenne, de la pièce "
            "jusqu'aux comptes annuels, et j'apprécie d'améliorer les processus : "
            "dématérialisation, automatisation des rapprochements, tableaux de suivi pour la "
            "direction."
        ),
        jobs=[
            Job(
                "Comptable unique",
                "Rhodanienne de Transports Frigorifiques (180 salariés)",
                "2018 - Aujourd'hui · Vénissieux",
                [
                    "Tenue complète de la comptabilité générale, auxiliaire et analytique de "
                    "trois sociétés du groupe",
                    "Clôtures mensuelles en cinq jours ouvrés : provisions, charges à payer, "
                    "produits constatés d'avance, rapprochements",
                    "Déclarations de TVA, CVAE, CFE et taxe sur les véhicules de société",
                    "Préparation du dossier de révision et des annexes pour le commissaire aux "
                    "comptes",
                    "Gestion de la trésorerie : prévisionnel sur 13 semaines, relations avec "
                    "trois banques",
                    "Mise en place de la dématérialisation des factures fournisseurs : 4 000 "
                    "factures par an traitées sans papier",
                    "Suivi des immobilisations (parc de 140 véhicules) et des contrats de "
                    "crédit-bail",
                    "Construction d'un tableau de bord mensuel pour la direction : marge par "
                    "client, coût du gasoil, délais de paiement, encours clients",
                    "Recouvrement : relances graduées, plans d'échelonnement, dossiers "
                    "transmis à l'assureur-crédit",
                    "Interlocuteur de l'expert-comptable pour les opérations exceptionnelles "
                    "et les contrôles fiscaux",
                ],
            ),
            Job(
                "Comptable général",
                "Groupe Lumen Distribution",
                "2012 - 2018 · Lyon",
                [
                    "Comptable fournisseurs pendant deux ans, puis comptable général",
                    "Comptabilisation des achats, des notes de frais et des écritures de paie",
                    "Lettrage des comptes de tiers et justification mensuelle des soldes",
                    "Préparation des liasses fiscales et participation aux arrêtés semestriels",
                    "Remontées de consolidation mensuelles vers le siège selon le calendrier "
                    "groupe",
                    "Formation de deux assistants comptables aux procédures internes",
                ],
            ),
            Job(
                "Collaborateur comptable",
                "Fiduciaire des Monts du Lyonnais",
                "2008 - 2012 · Brignais",
                [
                    "Portefeuille de 60 dossiers : artisans, commerçants, professions "
                    "libérales, SCI",
                    "Saisie, révision et établissement des bilans et des comptes de résultat",
                    "Déclarations fiscales annuelles et déclarations de résultats des BNC",
                    "Rendez-vous de présentation des comptes avec les clients",
                    "Conseil de premier niveau sur le choix du régime fiscal",
                ],
            ),
            Job(
                "Aide-comptable en alternance",
                "Imprimerie Vauban",
                "2006 - 2008 · Villeurbanne",
                [
                    "Saisie des factures, pointage des relevés bancaires et classement des "
                    "pièces",
                    "Préparation des relances clients",
                ],
            ),
        ],
        education=[
            "DCG (Diplôme de comptabilité et de gestion) - cours du soir, Lyon, 2011",
            "BTS Comptabilité et gestion des organisations en alternance - Lyon, 2008",
            "Baccalauréat STG option comptabilité et finance - Villeurbanne, 2006",
            "Formation continue : initiation aux normes IFRS (2021), Power Query et "
            "automatisation dans Excel (2023)",
        ],
        skills=[
            "Comptabilité générale, auxiliaire et analytique, clôtures mensuelles et "
            "annuelles",
            "Fiscalité des entreprises : TVA, CVAE, CFE, liasse fiscale",
            "Immobilisations, crédit-bail, provisions, régularisations",
            "Trésorerie : prévisions, rapprochements bancaires, relations bancaires",
            "Logiciels : Cegid XRP, Sage 100, SAP FI (utilisateur), outil de "
            "dématérialisation des factures",
            "Excel avancé : tableaux croisés dynamiques, RECHERCHEX, Power Query",
            "Rigueur, discrétion, sens de l'organisation, pédagogie avec les services "
            "opérationnels",
        ],
        languages="Français · Anglais (intermédiaire, lecture de documents financiers)",
        interests="Cyclisme, trésorier d'une association de quartier, jeux de société",
    ),
]

CVS += LONG_CVS


class _Writer:
    def __init__(self, path: Path) -> None:
        self.c = canvas.Canvas(str(path), pagesize=A4)
        self.y = H - MARGIN

    def _ensure(self, needed: float) -> None:
        if self.y - needed < MARGIN:
            self.c.showPage()
            self.y = H - MARGIN

    def line(
        self, text: str, size: int = BODY, bold: bool = False, x: float = MARGIN
    ) -> None:
        font = FONT_BOLD if bold else FONT
        for part in simpleSplit(text, font, size, W - x - MARGIN):
            self._ensure(size * 1.35)
            self.c.setFont(font, size)
            self.c.drawString(x, self.y, part)
            self.y -= size * 1.35

    def gap(self, h: float = 8) -> None:
        self.y -= h

    def section(self, title: str) -> None:
        self.gap(6)
        self._ensure(40)
        self.line(title, size=12, bold=True)
        self.gap(2)

    def bullet(self, text: str) -> None:
        self.line(f"• {text}", x=MARGIN + 10)

    def save(self) -> None:
        self.c.save()


def render(cv: SynthCV, out_dir: Path = OUT_DIR) -> Path:
    path = out_dir / cv.filename
    w = _Writer(path)
    w.line(cv.name, size=18, bold=True)
    w.line(cv.headline, size=12)
    w.line(cv.contact)
    w.section("PROFIL")
    w.line(cv.summary)
    w.section("EXPÉRIENCES PROFESSIONNELLES")
    for job in cv.jobs:
        w.line(f"{job.title} - {job.employer}", bold=True)
        w.line(job.period)
        for b in job.bullets:
            w.bullet(b)
        w.gap(6)
    w.section("FORMATION")
    for e in cv.education:
        w.line(e)
    if cv.certifications:
        w.section("CERTIFICATIONS")
        for e in cv.certifications:
            w.bullet(e)
    w.section("COMPÉTENCES")
    for s in cv.skills:
        w.bullet(s)
    w.section("LANGUES")
    w.line(cv.languages)
    if cv.interests:
        w.section("CENTRES D'INTÉRÊT")
        w.line(cv.interests)
    w.save()
    return path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for cv in CVS:
        print(f"✓ {render(cv).name}")


if __name__ == "__main__":
    main()
