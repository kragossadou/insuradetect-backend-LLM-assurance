"""Génération du rapport PDF d'aide à la décision (résultat + SHAP/LIME + recommandations)."""
import time
from datetime import datetime
from io import BytesIO

from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.core.features import RISK_COLORS, RISK_DISPLAY
from app.monitor.metrics import REPORT_LATENCY, REPORTS
from app.schemas.schemas import ExplanationResponse, FeatureContribution, PredictionResponse

OLIVE, ORANGE = colors.HexColor("#4e4816"), colors.HexColor("#c67522")
LABELS = {"id": "Identifiant", "categorie": "Catégorie", "sous_type": "Sous-type", "region": "Région",
          "date_sinistre": "Date du sinistre", "montant_declare": "Montant déclaré (€)",
          "qualite_preuves": "Qualité des preuves", "plainte": "Plainte", "nb_anomalies": "Anomalies relevées",
          "risque_fraude": "Risque de fraude (expert)", "incertitude": "Incertitude", "fichier": "Fichier source"}

STYLES = {
    "base": ParagraphStyle("base", fontName="Helvetica", fontSize=9.5, leading=13, spaceAfter=4),
    "h": ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=12.5, textColor=ORANGE, spaceBefore=12, spaceAfter=6),
    "small": ParagraphStyle("small", fontName="Helvetica", fontSize=7.5, textColor=colors.grey, leading=10),
}


def decision_guidance(prediction: PredictionResponse, drivers: list[FeatureContribution]) -> list[str]:
    """Recommandations en langage simple pour le décideur (règles métier, pas du ML)."""
    label, conf = prediction.predicted_label.value, prediction.confidence
    actions = {
        "FAIBLE": "Décision recommandée : traitement standard et indemnisation selon le barème, sans contrôle approfondi.",
        "MODERE": "Décision recommandée : vérifications complémentaires avant paiement (pièces manquantes, "
                  "contre-expertise ciblée, confirmation des témoignages).",
        "ELEVE": "Décision recommandée : suspendre l'indemnisation et transmettre le dossier à la cellule "
                 "anti-fraude pour une enquête approfondie.",
    }
    lines = [actions[label], f"Niveau de confiance du modèle : {conf:.1f} % pour « {RISK_DISPLAY[label]} »."]
    if prediction.requires_manual_review:
        lines.append("Validation humaine requise : " + " ; ".join(prediction.review_reasons) + ".")
    pushing = [d.feature for d in drivers if d.direction == "augmente"][:3]
    easing = [d.feature for d in drivers if d.direction == "diminue"][:2]
    if pushing:
        lines.append("Facteurs qui poussent vers ce niveau : " + ", ".join(pushing) + ".")
    if easing:
        lines.append("Facteurs rassurants : " + ", ".join(easing) + ".")
    lines.append("Cette analyse est une aide à la décision : elle ne remplace pas le jugement du gestionnaire.")
    return lines


def _bars(items: list[tuple[str, float]], width=470, signed=True) -> Drawing:
    """Diagramme à barres horizontales (rouge = augmente, vert = diminue)."""
    row, label_w = 16, 190
    height = max(row * len(items) + 6, 20)
    drawing = Drawing(width, height)
    biggest = max((abs(v) for _, v in items), default=1) or 1
    zone = width - label_w - 50
    origin = label_w + (zone / 2 if signed else 0)
    for i, (name, value) in enumerate(items):
        y = height - (i + 1) * row
        drawing.add(String(0, y + 3, name[:42], fontName="Helvetica", fontSize=7.5))
        length = abs(value) / biggest * (zone / 2 if signed else zone)
        x = origin if value >= 0 else origin - length
        color = colors.HexColor("#d62d2d") if value >= 0 else colors.HexColor("#2e9e4f")
        drawing.add(Rect(x, y + 1, max(length, 1), 10, fillColor=color, strokeColor=None))
        drawing.add(String(label_w + zone + 6, y + 3, f"{value:+.3f}" if signed else f"{value:.1f} %",
                           fontName="Helvetica", fontSize=7.5))
    return drawing


def _prob_bars(prediction: PredictionResponse) -> Drawing:
    drawing = Drawing(470, 3 * 20 + 4)
    for i, key in enumerate(["FAIBLE", "MODERE", "ELEVE"]):
        value, y = prediction.probabilities.get(key, 0.0), 3 * 20 - (i + 1) * 20 + 6
        drawing.add(String(0, y + 4, RISK_DISPLAY[key], fontName="Helvetica", fontSize=8.5))
        drawing.add(Rect(110, y, 280, 12, fillColor=colors.HexColor("#ece7d6"), strokeColor=None))
        drawing.add(Rect(110, y, 280 * value / 100, 12, fillColor=colors.HexColor(RISK_COLORS[key]), strokeColor=None))
        drawing.add(String(398, y + 3, f"{value:.1f} %", fontName="Helvetica-Bold", fontSize=8.5))
    return drawing


def build_report_pdf(prediction: PredictionResponse, explanation: ExplanationResponse | None) -> bytes:
    start = time.perf_counter()
    try:
        story = []
        label = prediction.predicted_label.value
        s = STYLES
        story.append(Paragraph("InsuraFraud - Rapport d'aide à la décision", ParagraphStyle(
            "t", parent=s["base"], fontName="Helvetica-Bold", fontSize=17, leading=22, textColor=OLIVE, spaceAfter=4)))
        story.append(Paragraph(f"Détection des risques dans l'assurance - dossier {prediction.dossier_id or 'non identifié'}", s["small"]))

        story.append(Paragraph("1. Résultat de l'analyse", s["h"]))
        badge = ParagraphStyle("b", parent=s["base"], fontName="Helvetica-Bold", fontSize=15,
                               textColor=colors.HexColor(RISK_COLORS[label]))
        story.append(Paragraph(f"{prediction.risk_level} - probabilité {prediction.confidence:.1f} %", badge))
        story.append(_prob_bars(prediction))

        story.append(Paragraph("2. Données du dossier", s["h"]))
        data = prediction.variables.model_dump(mode="json")
        rows = [[LABELS[k], str(data[k])] for k in LABELS if data.get(k) not in (None, "")]
        table = Table(rows, colWidths=[6 * cm, 10.5 * cm])
        table.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "Helvetica"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                                   ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"), ("TEXTCOLOR", (0, 0), (0, -1), OLIVE),
                                   ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#e4dcc4")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(table)

        drivers: list[FeatureContribution] = []
        if explanation and (explanation.shap or explanation.lime):
            story.append(Paragraph("3. Explicabilité de la prédiction", s["h"]))
            story.append(Paragraph("Rouge : le facteur augmente la probabilité du niveau prédit. Vert : il la diminue.", s["small"]))
            for title, items in (("SHAP", explanation.shap), ("LIME", explanation.lime)):
                if items:
                    drivers = drivers or items
                    story.append(Paragraph(f"<b>{title}</b>", s["base"]))
                    story.append(_bars([(i.feature, i.contribution) for i in items]))
            for warning in explanation.warnings:
                story.append(Paragraph(warning, s["small"]))

        story.append(Paragraph("4. Aide à la décision", s["h"]))
        for line in decision_guidance(prediction, drivers):
            story.append(Paragraph("• " + line, s["base"]))

        def footer(canvas, doc):
            canvas.saveState()
            canvas.setFillColor(OLIVE)
            canvas.rect(0, A4[1] - 0.6 * cm, A4[0], 0.6 * cm, stroke=0, fill=1)
            canvas.setFont("Helvetica", 7)
            canvas.setFillColor(colors.grey)
            canvas.drawString(2 * cm, 1 * cm, f"Généré le {datetime.now():%d/%m/%Y %H:%M} - modèle {prediction.model.name} - requête {prediction.request_id}")
            canvas.drawRightString(A4[0] - 2 * cm, 1 * cm, f"Page {doc.page}")
            canvas.restoreState()

        buffer = BytesIO()
        SimpleDocTemplate(buffer, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                          bottomMargin=1.8 * cm, title="Rapport InsuraFraud").build(story, onFirstPage=footer, onLaterPages=footer)
        REPORTS.labels(status="success").inc()
        return buffer.getvalue()
    except Exception:
        REPORTS.labels(status="error").inc()
        raise
    finally:
        REPORT_LATENCY.observe(time.perf_counter() - start)
