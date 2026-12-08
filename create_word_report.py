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
    splits = load_splits()
    doc.add_paragraph(f"Dataset v2: 3,000 SMS (1,200 scam, 1,800 normal), including 2,000 synthetic rows. Supplied train/validation/test: {len(splits.train)}/{len(splits.validation)}/{len(splits.test)}; split seed 42, training seed 2026. All 13 supplied columns are preserved. Normalized text supplies features; labels supply targets; inverse-group-size weights drive training and validation loss. Remaining metadata supplies integrity checks and slice reports. Metrics and threshold searches count messages equally.")
    doc.add_heading("Individual model threshold selection", level=1)
    doc.add_paragraph("Thresholds were tuned on validation using 0.3, 0.4, 0.5, 0.6 and 0.7. Selection maximized scam F1, then Recall; remaining ties favored the threshold closest to 0.5. These choices were fixed before test evaluation. All five models were trained from scratch on v2.")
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
    doc.add_paragraph("Validation-only ensemble search: word weight 0.05 to 0.95, step 0.05; threshold 0.10 to 0.90, step 0.01. Adoption requires higher F1 without increased false positives or reduced recall versus MLP. The final main model is the highest validation F1 candidate among all five individual models and the eligible ensemble; ties favor fewer false positives, higher recall, then a single model. Test is excluded from selection.")
    doc.add_paragraph(f"Word LR weight: {spec['weights']['word_tfidf_lr']:.0%}; MLP weight: {spec['weights']['char_tfidf_mlp']:.0%}; threshold: {spec['threshold']:.2f}; adopted: {spec['adopted']}. Validation F1: {spec['validation']['f1']:.3f}.")
    doc.add_paragraph(f"{NAMES[config.FINAL_MODEL]} is the final model. Test Accuracy {final.test_accuracy:.1%}, Precision {final.test_precision:.1%}, Recall {final.test_recall:.1%}, F1 {final.test_f1:.1%}; FP={int(final.test_false_positives)}, FN={int(final.test_false_negatives)}. This is a precision–recall trade-off, not a guarantee that the ensemble wins every test metric.")
    doc.add_picture(str(config.REPORT.with_name("metrics.png")), width=Inches(6.3))
    doc.add_heading("Confusion matrices: all five models and ensemble", level=1)
    doc.add_paragraph("Rows show actual labels; columns show predicted labels. Each matrix uses the model's validation-selected threshold.")
    doc.add_picture(str(config.REPORT.with_name("confusion_matrices.png")), width=Inches(6.3))
    doc.add_paragraph("Precision, Recall and F1 refer to scam. Sources: comparison.csv and thresholds/selected_thresholds.json. The supplied split contains synthetic examples. Scores do not establish performance on independent real messages. The v2 normalizer implementation was not supplied; unseen raw-text inference requires it.")
    output = config.REPORT.with_name("report.docx")
    doc.save(output)
    print(output)

if __name__ == "__main__":
    main()
