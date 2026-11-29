"""Generate the concise English final report from actual results."""
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from src import config
from src.dataset import load_splits

NAMES = {"word_tfidf_lr": "Word TF-IDF + LR", "char_tfidf_lr": "Character TF-IDF + LR",
         "char_tfidf_mlp": "Character TF-IDF + MLP", "char_cnn": "Character CNN",
         "sentence_state_lstm": "Sentence-State LSTM"}

def main():
    frame = pd.read_csv(config.REPORT)
    if set(frame.data_fingerprint) != {load_splits().fingerprint}:
        raise ValueError("Results do not match current data.")
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)
    doc.add_heading("SMS Scam Detection: Final Results", 0)
    doc.add_paragraph("Dataset: 1,000 SMS (400 scam, 600 normal). Train/validation/test: 800/100/100; seed 2026. Identical normalized messages stay within one split.")
    doc.add_heading("Threshold selection", level=1)
    doc.add_paragraph("Thresholds were tuned on validation using 0.3, 0.4, 0.5, 0.6 and 0.7. Selection maximized scam F1, then Recall; remaining ties favored the threshold closest to 0.5. These choices were fixed before test evaluation. No models were retrained.")
    doc.add_heading("Test comparison", level=1)
    table = doc.add_table(rows=1, cols=7)
    table.style = "Light Shading Accent 1"
    for cell, label in zip(table.rows[0].cells, ("Model", "Role", "Threshold", "Accuracy", "Precision", "Recall", "F1")):
        cell.text = label
    for row in frame.itertuples():
        values = [NAMES[row.model], row.role.title(), f"{row.threshold:.1f}",
                  *[f"{getattr(row, 'test_' + metric):.1%}" for metric in ("accuracy", "precision", "recall", "f1")]]
        for cell, value in zip(table.add_row().cells, values):
            cell.text = value
    doc.add_heading("Final model", level=1)
    final = frame[frame.model.eq(config.FINAL_MODEL)].iloc[0]
    doc.add_paragraph(f"Character TF-IDF + MLP is the final selected model; the other four models are baselines. At threshold {final.threshold:.1f}, it achieves test Accuracy {final.test_accuracy:.1%}, Precision {final.test_precision:.1%}, Recall {final.test_recall:.1%} and F1 {final.test_f1:.1%}. Its compact 16-unit hidden layer and character features provide strong scam recall with a small architecture. This is the project's model choice, not a claim of superiority on every metric.")
    doc.add_picture(str(config.REPORT.with_name("metrics.png")), width=Inches(6.3))
    doc.add_heading("Confusion matrices: all five models", level=1)
    doc.add_paragraph("Rows show actual labels; columns show predicted labels. Each matrix uses the model's validation-selected threshold.")
    doc.add_picture(str(config.REPORT.with_name("confusion_matrices.png")), width=Inches(6.3))
    doc.add_paragraph("Precision, Recall and F1 refer to scam. Sources: comparison.csv and thresholds/selected_thresholds.json. The previously inspected test provides a descriptive comparison, not a fresh independent validation.")
    output = config.REPORT.with_name("report.docx")
    doc.save(output)
    print(output)

if __name__ == "__main__":
    main()
