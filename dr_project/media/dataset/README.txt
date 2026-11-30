Place your dataset here with this exact layout:

media/dataset/
├── train_1.csv                       (columns: id_code, diagnosis)
├── valid.csv                         (columns: id_code, diagnosis)
├── test.csv
├── train_images/train_images/*.png
└── val_images/val_images/*.png

Trained model (created by the Train page, or copy your own):
media/model/edrdcm_squeezenet_cpu_final.pth

Optional pre-computed reports for the "Saved Reports" page:
media/evalution/classification_report.txt
media/evalution/auc_scores.txt
media/evalution/confusion_matrix.png
media/evalution/roc_auc_curve.png
