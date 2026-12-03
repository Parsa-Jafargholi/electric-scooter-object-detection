# Private dataset setup

The original Colab notebook expects the following in `/content/drive/MyDrive/`:

- `scooter_labels_Final2_1.csv` — original classification labels and scooter/scene groups.
- `Dataset_Images_Final.zip` — original source photographs.
- `Task 2 DL-Uploaded on 11-18-26 at 1-18 pm.coco.zip` — archive used for the duplicate checks.
- Authorised access to the original Roboflow YOLO exports (original annotated version and training-only augmented version). The notebook retains their project identifiers and prompts for an API key. Never commit credentials.

The code rebuilds the group-based partitions from the original export. It uses generated local paths under `/content/`. The dataset is not publicly distributed; access and sharing permissions must be arranged independently. No downloadable model weights are supplied.
