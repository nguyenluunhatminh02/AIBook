"""Chapter 14 / Lab 08: run ImageNet inference with a pretrained Keras CNN.

Usage: python 08_pretrained_keras_application_inference.py --image path/to/image.jpg
The model weights are downloaded on first use.
"""
import argparse
import tensorflow as tf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True)
    parser.add_argument('--model', choices=['xception', 'resnet50', 'mobilenetv2', 'efficientnetb0', 'vgg16', 'inceptionv3', 'densenet121'], default='xception')
    args = parser.parse_args()
    constructors = {
        'xception': (tf.keras.applications.Xception, tf.keras.applications.xception.preprocess_input,
                     tf.keras.applications.xception.decode_predictions, 299),
        'resnet50': (tf.keras.applications.ResNet50, tf.keras.applications.resnet50.preprocess_input,
                     tf.keras.applications.resnet50.decode_predictions, 224),
        'mobilenetv2': (tf.keras.applications.MobileNetV2, tf.keras.applications.mobilenet_v2.preprocess_input,
                        tf.keras.applications.mobilenet_v2.decode_predictions, 224),
        'efficientnetb0': (tf.keras.applications.EfficientNetB0, tf.keras.applications.efficientnet.preprocess_input,
                           tf.keras.applications.efficientnet.decode_predictions, 224),
        'vgg16': (tf.keras.applications.VGG16, tf.keras.applications.vgg16.preprocess_input,
                  tf.keras.applications.vgg16.decode_predictions, 224),
        'inceptionv3': (tf.keras.applications.InceptionV3, tf.keras.applications.inception_v3.preprocess_input,
                        tf.keras.applications.inception_v3.decode_predictions, 299),
        'densenet121': (tf.keras.applications.DenseNet121, tf.keras.applications.densenet.preprocess_input,
                        tf.keras.applications.densenet.decode_predictions, 224),
    }
    ctor, preprocess, decode, size = constructors[args.model]
    model = ctor(weights='imagenet')
    image = tf.keras.utils.load_img(args.image, target_size=(size, size))
    x = tf.keras.utils.img_to_array(image)[None, ...]
    predictions = model.predict(preprocess(x), verbose=0)
    for _, label, score in decode(predictions, top=5)[0]:
        print(f'{label:30s} {score:.4f}')


if __name__ == '__main__':
    main()
