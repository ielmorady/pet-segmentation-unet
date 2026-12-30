# Cat or Dog? — Classification and segmentation on the Oxford-IIIT Pet dataset
 
A complete computer vision project on the **Oxford-IIIT Pet** dataset (37 cat and dog breeds): binary and fine-grained classification, unsupervised clustering, **pixel-level segmentation with U-Net**, and a **multi-task model** that segments and classifies at the same time.
 
> Team project carried out as part of the deep learning course of the ModIA engineering programme (INSA Toulouse / INP-ENSEEIHT).
 
---
 
## 📊 Key results
 
| Task | Model | Result |
|---|---|---|
| **Segmentation** (animal / border / background) | U-Net from scratch | **Dice 0.87 · IoU 0.78** (test set) |
| **Segmentation + classification** (cat vs dog) | Multi-task U-Net | **99.0% accuracy**, Dice 0.85 (test set) |
| Fine-grained classification (37 breeds) | ResNet-18, transfer learning + fine-tuning | **87.7% accuracy** |
| Unsupervised cat / dog clustering | ResNet features + agglomerative clustering | **ARI 0.89** |
 
![Segmentation examples: original image, true mask, predicted mask](docs/segmentation_examples.png)
 
*U-Net predictions on test images: animal in green, border in red, background in black.*
 
## 🔎 1. Data exploration
 
- **37 breeds**, about 200 images each, with a 3-class segmentation mask for every image.
- **Class imbalance**: 2,371 cat images vs 4,978 dog images, about twice as many dogs.
- Checks on mask quality, image sizes and brightness distribution to spot potential visual biases.
 
## 🐱🐶 2. Binary classification (cat vs dog)
 
- **CNN from scratch**: without correction, the model predicted "dog" for every image because of the imbalance. Weighting the loss (`BCEWithLogitsLoss` with `pos_weight`) fixed this behaviour.
- **Improved CNN**: deeper network with batch normalisation.
- **Pretrained VGG-16**: last layer replaced and fine-tuned.
 
**Unsupervised approach**: images encoded into a latent space, then clustered into 2 groups and visualised with t-SNE.
A convolutional autoencoder trained from scratch did not separate cats from dogs well; features from a **pretrained ResNet** did: K-Means ARI 0.75, **agglomerative clustering ARI 0.89**.
 
## 🧬 3. Fine-grained classification (37 breeds)
 
| Step | Approach | Lesson |
|---|---|---|
| Baseline | Simple CNN (LeNet / AlexNet style) | Measures how hard the task is |
| Deeper CNN | 6 convolution layers (VGG style) | Deeper plain networks become hard to optimise |
| Residual blocks | Learning F(x) + x | Much easier to optimise |
| Transfer learning | ResNet-18 (ImageNet), only the last layer trained, lr 5e-5 | Strong gain at low cost |
| Fine-tuning | Layers 3 and 4 unfrozen, lr 5e-6 | **87.7% accuracy** |
 
Most confused breeds are visually very close: Russian Blue vs British Shorthair, Abyssinian vs Bengal, Staffordshire Bull Terrier vs American Pit Bull Terrier.
 
## ✂️ 4. Segmentation with U-Net
 
Goal: classify **every pixel** as animal, border or background to cut out the animal precisely.
 
- **Architecture**: symmetric encoder-decoder. The encoder captures global context, the decoder rebuilds precise locations, and **skip connections** keep the spatial details needed for sharp contours.
- **Loss**: pixel-wise multi-class cross-entropy.
- **Training**: images resized to 256×256, Adam, learning rate 1e-4, batch size 16, 10 epochs; the checkpoint with the best validation Dice is kept.
- **Metrics**: Dice coefficient (overlap between predicted and true masks) and IoU (intersection over union).
 
**Results on the test set**
 
| Class | Dice | IoU |
|---|---|---|
| Animal | 0.93 | 0.86 |
| Background | 0.96 | 0.93 |
| Border | 0.72 | 0.56 |
| **Mean** | **0.87** | **0.78** |
 
The thin border is the hardest class, as expected. Performance is the same for cats and dogs (Dice 0.86 for both) and stays between 0.83 (Miniature Pinscher) and 0.89 (Newfoundland) across breeds.
 
## 🔗 5. Joint segmentation and classification (multi-task)
 
- A **shared U-Net encoder** extracts common features.
- The **decoder** produces the segmentation mask.
- A **classification head** (global average pooling + fully connected layer) on the bottleneck predicts the class of the image.
- **Loss**: segmentation cross-entropy + 0.5 × classification cross-entropy.
- **Training**: same setup as the U-Net (256×256, Adam 1e-4, batch 16, 10 epochs).
 
| Classification task | Classification accuracy | Segmentation Dice | Segmentation IoU |
|---|---|---|---|
| Cat vs dog | **99.0%** | 0.85 | 0.76 |
| 37 breeds | 60.9% | 0.85 | 0.75 |
 
Adding the classification head barely changes the segmentation quality. Cat vs dog is almost solved (only 37 errors out of 3,669 test images), while breeds are much harder for a network trained from scratch than for the pretrained ResNet-18 (87.7%).
 
## 📁 Repository structure
 
```
pet-segmentation-unet/
├── notebooks/
│   ├── 01_exploration_fine_grained_classification.ipynb
│   ├── 02_binary_classification.ipynb
│   ├── 03_unsupervised_clustering.ipynb
│   ├── 04_segmentation_unet.ipynb
│   └── 05_multitask_unet.ipynb
├── docs/
│   ├── presentation.pdf          # project slides
│   └── segmentation_examples.png
└── README.md
```
 
## 🚀 Run it
 
1. Download the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (`images.tar.gz` and `annotations.tar.gz`) and extract both archives into one folder, which then contains `images/` and `annotations/`.
2. Install the dependencies:
```bash
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn opencv-python torchmetrics torchsummary tqdm jupyter
```
3. In each notebook, set `ROOT_DIR` to the dataset folder, then run the cells in order:
```bash
jupyter notebook notebooks/04_segmentation_unet.ipynb
```
A GPU is recommended for training.
 
## 🛠️ Tech stack
 
PyTorch · torchvision · CNN · ResNet-18 · VGG-16 · U-Net · autoencoder · K-Means · agglomerative clustering · t-SNE · scikit-learn
 
## 👥 Team
 
Ikram El Morady, Sarah Procope, Yasmine Ennaceur.
**My main contribution: the segmentation part (U-Net) and the multi-task model**, while contributing to the whole project.
 
