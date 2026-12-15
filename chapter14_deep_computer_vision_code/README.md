# Chapter 14 — Deep Computer Vision Using Convolutional Neural Networks

This package contains independent, hands-on Python labs aligned with Chapter 14 of *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow (3rd Edition)*. The code is original teaching implementation, not a verbatim copy of the book's notebook.

## Contents

| File | Topic | Runtime data |
|---|---|---|
| `00_cnn_convolution_shapes.py` | CNN tensor shapes, Conv2D padding/stride, pooling, parameter counts | Random tensors |
| `01_convolution_filters_feature_maps.py` | Simple filters and feature maps | Synthetic image |
| `02_lenet5_mnist.py` | LeNet-5-style classifier | MNIST download |
| `03_fashion_mnist_cnn_augmentation.py` | Practical CNN, pooling, dropout, augmentation | Fashion-MNIST download |
| `04_architecture_building_blocks.py` | Inception, residual, squeeze-excitation, dense-connectivity, and separable-convolution blocks | Random tensors |
| `05_resnet34_from_scratch.py` | ResNet-34-style model using residual units | No dataset; model summary |
| `06_compare_separable_convolutions.py` | Conv2D vs SeparableConv2D parameter count | No dataset |
| `07_transfer_learning_xception_flowers.py` | Xception transfer learning and fine-tuning | TFDS `tf_flowers` + ImageNet weights |
| `08_pretrained_keras_application_inference.py` | Pretrained Xception/ResNet50/MobileNetV2/EfficientNetB0/VGG16/InceptionV3/DenseNet121 inference | User image + ImageNet weights |
| `09_classification_and_localization_toy.py` | Multi-output classification + normalized bounding-box regression | Generated shapes |
| `10_iou_and_non_max_suppression.py` | IoU and Non-Maximum Suppression | Synthetic boxes; NumPy only |
| `11_fully_convolutional_dense_conversion.py` | Exact Dense-to-Conv equivalence and sliding output grid | Random tensors |
| `12_semantic_segmentation_mini_fcn.py` | FCN-style segmentation, transpose convolution, skip connections | Generated masks |
| `13_object_detection_grid_head.py` | Grid-based detector output-head shape | Random tensors; not a full YOLO model |
| `14_neural_style_transfer_optional.py` | Optional Chapter exercise: neural style transfer with VGG19 | Two local images + ImageNet weights |
| `chapter14_blocks.py` | Shared custom residual layers used by Lab 05 | Imported by Lab 05 |

## Linux setup

Python 3.10–3.12 is recommended. Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For a CPU-only machine, install the TensorFlow package appropriate for your OS/Python version. For GPU acceleration, follow the current TensorFlow installation instructions for your platform rather than assuming that CUDA is configured automatically.

## Run the self-contained labs first

```bash
python 00_cnn_convolution_shapes.py
python 01_convolution_filters_feature_maps.py
python 04_architecture_building_blocks.py
python 05_resnet34_from_scratch.py --image-size 128
python 06_compare_separable_convolutions.py
python 10_iou_and_non_max_suppression.py
python 11_fully_convolutional_dense_conversion.py
python 13_object_detection_grid_head.py
```

The plotting lab saves an image under `outputs/`.

## Train the classifiers

```bash
python 02_lenet5_mnist.py --epochs 5 --limit-train 10000
python 03_fashion_mnist_cnn_augmentation.py --epochs 5 --limit-train 10000
```

Remove `--limit-train` to use the full training set.

## Transfer learning and inference

```bash
python 07_transfer_learning_xception_flowers.py --head-epochs 3 --fine-tune-epochs 5
python 08_pretrained_keras_application_inference.py --image ./my_photo.jpg --model xception
```

These labs download datasets and/or pretrained weights on first use. Fine-tuning Xception is computationally expensive; a GPU is recommended.

## Localization and segmentation

```bash
python 09_classification_and_localization_toy.py --epochs 8
python 12_semantic_segmentation_mini_fcn.py --epochs 5
```

The two labs generate small synthetic datasets so you can run them without collecting bounding-box or pixel-mask annotations.

## Optional style transfer exercise

```bash
python 14_neural_style_transfer_optional.py --content content.jpg --style style.jpg --steps 300
```

This downloads VGG19 ImageNet weights on first use and can be slow on CPU.

## Notes and limitations

- Lab 13 demonstrates the tensor layout of a grid-based detection head. It is **not** a complete, trained YOLO implementation, and it does not decode predictions into production detections.
- Lab 10 implements the chapter's IoU/NMS post-processing concepts for axis-aligned boxes; it is class-agnostic for clarity.
- Lab 09 and Lab 12 use synthetic shapes. They teach multi-output localization and per-pixel segmentation, but they are not substitutes for real annotated datasets.
- The exact performance of training labs depends on hardware, TensorFlow version, seeds, and downloaded dataset versions. No accuracy target is guaranteed.
- TensorFlow Hub object detection and DeepSORT are discussed in the chapter as related tools/systems; this package focuses its runnable detection labs on the chapter's IoU/NMS, fully convolutional, YOLO-grid, and semantic-segmentation concepts rather than bundling a third-party detector/tracker runtime.

## Suggested study order

`00 → 01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09 → 10 → 11 → 13 → 12 → 14`

The core sequence is convolution mechanics → CNN classification → architecture blocks → transfer learning → localization/detection → fully convolutional networks and segmentation.
