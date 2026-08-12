# Document Layout Recognition

A deep learning-based document layout analysis project that performs **pixel-level segmentation of document images** into different layout regions. The project uses the **PubLayNet dataset** and a **U-Net segmentation model with a ResNet34 encoder pretrained on ImageNet**.

## Overview

Document layout analysis is an important step in document understanding and OCR pipelines. Before extracting text or other information from a document, it is useful to identify the different structural regions such as text blocks, titles, tables, and figures.

This project explores semantic segmentation for document layout recognition by converting PubLayNet annotations into segmentation masks and training a U-Net model to predict the layout regions of document images.

### Pipeline

```text
PubLayNet Annotations
        ↓
JSON Annotation Processing
        ↓
Bounding Boxes → Segmentation Masks
        ↓
Image & Mask Preprocessing
        ↓
U-Net + ResNet34 Encoder
        ↓
Model Training
        ↓
Predicted Layout Mask
        ↓
Visualization / Evaluation
```

## Features

* Processes PubLayNet document annotations
* Converts bounding-box annotations into pixel-level segmentation masks
* Supports multiple document layout classes
* Resizes images and masks to `256 × 256`
* Uses PyTorch for model training
* Uses U-Net for semantic segmentation
* Uses a pretrained ResNet34 encoder
* Supports GPU acceleration with CUDA when available
* Visualizes input images, ground-truth masks, and predicted masks

## Model Architecture

The project uses a **U-Net** architecture with:

* **Encoder:** ResNet34
* **Encoder weights:** ImageNet pretrained weights
* **Decoder:** U-Net decoder
* **Number of classes:** 6
* **Input size:** 256 × 256
* **Framework:** PyTorch

The encoder extracts hierarchical visual features from document images, while the U-Net decoder reconstructs a pixel-level segmentation map.

## Dataset

This project uses **PubLayNet**, a large-scale dataset for document layout analysis.

The dataset provides document images together with annotations describing different layout regions.

The notebook processes the annotation JSON file and converts the bounding-box annotations into segmentation masks suitable for semantic segmentation.

### Dataset classes

The project uses six layout categories from the dataset.

The exact category IDs are preserved in the generated masks and used as segmentation targets during training.

> **Note:** The original PubLayNet dataset is not included in this repository because of its size. The dataset should be downloaded separately and the paths in the notebook should be updated accordingly.

## 🛠️ Technologies

* Python
* PyTorch
* torchvision
* segmentation-models-pytorch
* OpenCV
* NumPy
* Matplotlib
* tqdm
* Jupyter Notebook

## Project Structure

```text
Document-Layout-Recognition/
│
├── Document_Layout_Recognition.ipynb
├── requirements.txt
├── README.md
│
├── masks/
│   └── Generated segmentation masks
│
└── results/
    └── Example predictions
```

The `masks/` and dataset directories are generated/used locally and should generally **not be uploaded to GitHub if they contain large numbers of images**.

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Document-Layout-Recognition.git
cd Document-Layout-Recognition
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

You can also create a virtual environment:

```bash
python -m venv venv
```

Activate it on macOS/Linux:

```bash
source venv/bin/activate
```

Then install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Notebook

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
Document_Layout_Recognition.ipynb
```

Before running the notebook, update the dataset paths:

```python
IMAGE_DIR = "path/to/images"
ANNOTATION_FILE = "path/to/train.json"
```

The original notebook used local machine paths, so these should be replaced with relative paths or your own dataset location before sharing the project.

## Data Processing

The annotation pipeline performs the following steps:

1. Loads the PubLayNet JSON annotation file.
2. Groups annotations by image.
3. Reads image metadata.
4. Extracts bounding boxes and category IDs.
5. Creates a pixel-level mask for each document.
6. Saves the generated masks as PNG files.
7. Associates each image with its corresponding mask.

Example:

```text
Document Image
      ↓
Bounding Boxes
      ↓
Category IDs
      ↓
Segmentation Mask
```

## Training

The model is trained using:

```text
Model: U-Net
Encoder: ResNet34
Encoder weights: ImageNet
Loss: Cross Entropy Loss
Optimizer: Adam
Learning rate: 0.001
Batch size: 4
Input resolution: 256 × 256
Epochs: 3
```

The training loop uses CUDA when a compatible GPU is available:

```python
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
```

The trained model weights are saved using:

```python
torch.save(model.state_dict(), "model.pth")
```

## Training Results

During the training run shown in the notebook, the loss decreased across the three epochs:

| Epoch |    Loss |
| ----: | ------: |
|     1 | 31.6662 |
|     2 | 19.5352 |
|     3 | 16.3470 |

The decreasing loss indicates that the model was learning from the training data during the experiment.

> These results are from an initial training experiment and should not be interpreted as a final benchmark. More epochs, validation data, and stronger evaluation metrics would be useful for a complete evaluation.

## Prediction

After training, the model is switched to evaluation mode and used to generate a predicted segmentation mask.

The notebook compares:

```text
Ground Truth Mask
        vs.
Predicted Mask
```

This provides a visual way to assess how well the model identifies different regions of the document.

## Example

The project produces visualizations similar to:

```text
┌─────────────────────┬─────────────────────┐
│   Document Image    │   Segmentation Mask │
│                     │                     │
│   Original page     │   Layout regions    │
│                     │   represented by    │
│                     │   class IDs         │
└─────────────────────┴─────────────────────┘
```

For the final GitHub repository, a few representative prediction images can be placed in a `results/` directory and added here.

## Future Improvements

Possible improvements include:

* Train for more epochs
* Add a validation dataset
* Calculate proper IoU / Dice / F1 metrics
* Add per-class evaluation
* Implement data augmentation
* Handle overlapping document regions more carefully
* Improve mask generation from bounding-box annotations
* Experiment with different encoders
* Compare U-Net with other segmentation architectures
* Add inference support for new document images
* Create a simple web interface for document layout analysis

## Limitations

This is an experimental implementation and has several limitations:

* The current training experiment uses only a limited subset of the available data.
* Only a small number of epochs were used.
* There is no dedicated validation/test pipeline in the current notebook.
* The generated masks are derived from bounding-box annotations rather than original pixel-level segmentation annotations.
* The current evaluation is primarily visual and should be extended with standard segmentation metrics.

## References

* PubLayNet — A large-scale dataset for document layout analysis.
* U-Net — Convolutional Networks for Biomedical Image Segmentation.
* ResNet — Deep Residual Learning for Image Recognition.
* PyTorch — Deep learning framework used for model development.
* segmentation-models-pytorch — Library used for the U-Net implementation.

## Author

**Naman Prabhat Sinha**

If you found this project useful, feel free to ⭐ the repository.
