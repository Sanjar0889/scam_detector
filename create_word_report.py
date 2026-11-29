"""Generate the concise English final report from actual results."""
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from src import config
from src.dataset import load_splits

NAMES = {"word_tfidf_lr": "Word TF-IDF + LR", "char_tfidf_lr": "Character TF-IDF + LR",
         "char_tfidf_mlp": "Character TF-IDF + MLP", "char_cnn": "Character CNN",
         "sentence_state_lstm": "Sentence-State LSTM", "word_char_ensemble": "Word + Character Ensemble"}

def main():
    frame = pd.read_csv(config.REPORT)
    if set(frame.data_fingerprint) != {load_splits().fingerprint}:
        raise ValueError("Results do not match current data.")
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)
    doc.add_heading("SMS Scam Detection: Final Results", 0)
    doc.add_paragraph("Dataset: 1,000 SMS (400 scam, 600 normal). Train/validation/test: 800/100/100; seed 2026. Identical normalized messages stay within one split.")
    doc.add_heading("Individual model threshold selection", level=1)
    doc.add_paragraph("Thresholds were tuned on validation using 0.3, 0.4, 0.5, 0.6 and 0.7. Selection maximized scam F1, then Recall; remaining ties favored the threshold closest to 0.5. These choices were fixed before test evaluation. No models were retrained.")
    doc.add_heading("Test comparison", level=1)
    table = doc.add_table(rows=1, cols=7)
    table.style = "Light Shading Accent 1"
    for cell, label in zip(table.rows[0].cells, ("Model", "Role", "Threshold", "Accuracy", "Precision", "Recall", "F1")):
        cell.text = label
    for row in frame.itertuples():
        values = [NAMES[row.model], row.role.title(), f"{row.threshold:.2f}",
                  *[f"{getattr(row, 'test_' + metric):.1%}" for metric in ("accuracy", "precision", "recall", "f1")]]
        for cell, value in zip(table.add_row().cells, values):
            cell.text = value
    doc.add_heading("Final model", level=1)
    final = frame[frame.model.eq(config.FINAL_MODEL)].iloc[0]
    from src.ensemble import load_spec
    spec = load_spec()
    doc.add_paragraph("The ensemble combines word-level TF-IDF + Logistic Regression with character-level TF-IDF + MLP to reduce false positives while preserving complementary word and nonlinear character patterns. Its score is a weighted average of the two scam scores, not a vote over thresholded labels.")
    doc.add_paragraph(f"Validation-only search: word weight 0.05–0.95 in steps of 0.05, character weight = 1 − word weight; threshold 0.10–0.90 in steps of 0.01. Candidates could not increase validation false positives or reduce recall compared with MLP. Among eligible candidates, selection maximized F1, then fewer false positives, higher recall, threshold nearest 0.5 and weight nearest 0.5. The unconstrained F1 optimum was rejected because it increased false positives. Test was not used for these choices.")
    doc.add_paragraph(f"Selected weights: Word LR {spec['weights']['word_tfidf_lr']:.0%}, Character MLP {spec['weights']['char_tfidf_mlp']:.0%}; threshold {spec['threshold']:.2f}. Validation F1 increased from MLP's 0.907 to {spec['validation']['f1']:.3f}, false positives fell from 1 to {spec['validation']['false_positives']}, and recall stayed at 0.85. This validation decision promotes the ensemble; original models and checkpoints remain unchanged.")
    doc.add_paragraph(f"{NAMES[config.FINAL_MODEL]} is the final model. Test Accuracy {final.test_accuracy:.1%}, Precision {final.test_precision:.1%}, Recall {final.test_recall:.1%}, F1 {final.test_f1:.1%}; FP={int(final.test_false_positives)}, FN={int(final.test_false_negatives)}. This is a precision–recall trade-off, not a guarantee that the ensemble wins every test metric.")
    doc.add_picture(str(config.REPORT.with_name("metrics.png")), width=Inches(6.3))
    doc.add_heading("Confusion matrices: all five models and ensemble", level=1)
    doc.add_paragraph("Rows show actual labels; columns show predicted labels. Each matrix uses the model's validation-selected threshold.")
    doc.add_picture(str(config.REPORT.with_name("confusion_matrices.png")), width=Inches(6.3))
    doc.add_paragraph("Precision, Recall and F1 refer to scam. Sources: comparison.csv and thresholds/selected_thresholds.json. The previously inspected test provides a descriptive comparison, not a fresh independent validation.")
    output = config.REPORT.with_name("report.docx")
    doc.save(output)
    print(output)

if __name__ == "__main__":
    main()
