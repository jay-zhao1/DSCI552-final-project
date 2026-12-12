"""Original ImageNet penultimate layers; exactly one trainable Dense classifier."""

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras

from .data import resolve_image_path

MODEL_NAMES = ["resnet50", "efficientnetb0", "vgg16", "resnet101"]


def make_head(inputs, features, name, seed=552, learning_rate=1e-3, l2=1e-4):
    # ReLU operates on features. This avoids adding a second trainable Dense layer.
    x = keras.layers.ReLU(name="feature_relu")(features)
    x = keras.layers.BatchNormalization(name="head_bn")(x)
    x = keras.layers.Dropout(0.2, seed=seed, name="head_dropout")(x)
    x = keras.layers.Dense(
        7, kernel_regularizer=keras.regularizers.L2(l2), name="scene_logits"
    )(x)
    outputs = keras.layers.Softmax(name="scene_probabilities")(x)
    model = keras.Model(inputs, outputs, name=name + "_scene")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    assert (
        sum(
            isinstance(layer, keras.layers.Dense) and layer.trainable
            for layer in model.layers
        )
        == 1
    )
    return model


def make_model(name, seed=552, learning_rate=1e-3, l2=1e-4):
    keras.utils.set_random_seed(seed)
    constructors = dict(
        resnet50=keras.applications.ResNet50,
        resnet101=keras.applications.ResNet101,
        resnet152=keras.applications.ResNet152,
        efficientnetb0=keras.applications.EfficientNetB0,
        vgg16=keras.applications.VGG16,
    )
    original = constructors[name](weights="imagenet", include_top=True)
    penultimate = original.layers[-2]
    backbone = keras.Model(original.input, penultimate.output, name="frozen_backbone")
    backbone.trainable = False
    inputs = keras.Input((224, 224, 3), name="preprocessed_rgb")
    features = backbone(inputs, training=False)
    model = make_head(inputs, features, name, seed, learning_rate, l2)
    assert not backbone.trainable_variables
    metadata = dict(
        backbone=name,
        feature_layer=penultimate.name,
        feature_shape=list(penultimate.output.shape),
        trainable_parameters=sum(int(tf.size(v)) for v in model.trainable_variables),
        frozen_parameters=backbone.count_params(),
        backbone_inference_mode=True,
        trainable_dense_layers=1,
        head="ReLU -> BatchNormalization -> Dropout(0.2) -> Dense(7, L2) -> Softmax",
        preprocessing="identity [0,255]; built-in rescaling"
        if name == "efficientnetb0"
        else "RGB to BGR, ImageNet mean subtraction; no scaling",
    )
    if name == "efficientnetb0":
        rescalings = [
            layer
            for layer in backbone.layers
            if isinstance(layer, keras.layers.Rescaling)
        ]
        assert rescalings and abs(float(rescalings[0].scale) - 1 / 255) < 1e-9
        metadata["built_in_rescaling_layers"] = [layer.name for layer in rescalings]
    return model, metadata


def preprocessing(name, x):
    if name == "efficientnetb0":
        return x  # Do NOT divide by 255: the pretrained model does that itself.
    if name == "vgg16":
        return keras.applications.vgg16.preprocess_input(x)
    return keras.applications.resnet.preprocess_input(x)


def dataset(
    rows,
    base,
    name,
    batch_size,
    seed,
    augment=False,
    epoch=0,
    *,
    shuffle=True,
    index_offset=0,
):
    """Stateless per-image augmentation: reproducible across restarts and backbones."""
    paths = [str(resolve_image_path(base, r["path"])) for r in rows]
    labels = [r["label"] for r in rows]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if augment and shuffle:
        ds = ds.shuffle(len(rows), seed=seed + epoch, reshuffle_each_iteration=False)
    ds = ds.enumerate(start=index_offset)

    def load(index, item):
        path, label = item

        def decode_webp(filename):
            filename = filename if isinstance(filename, bytes) else filename.item()
            with Image.open(filename.decode()) as image:
                return np.asarray(image.convert("RGB"))

        x = tf.cond(
            tf.strings.regex_full_match(tf.strings.lower(path), r".*\.webp"),
            lambda: tf.numpy_function(decode_webp, [path], tf.uint8),
            lambda: tf.io.decode_image(
                tf.io.read_file(path), channels=3, expand_animations=False
            ),
        )
        x.set_shape([None, None, 3])
        x = tf.image.resize(tf.cast(x, tf.float32), [224, 224])
        if augment:
            seeds = tf.random.experimental.stateless_split(
                tf.stack(
                    [tf.cast(seed + epoch * 1009, tf.int32), tf.cast(index, tf.int32)]
                ),
                8,
            )
            # Crop 90% of each side, then restore 224px. All six transforms train-only.
            x = tf.image.stateless_random_crop(x, [202, 202, 3], seed=seeds[0])
            x = tf.image.resize(x, [224, 224])
            x = tf.image.stateless_random_flip_left_right(x, seed=seeds[1])
            x = tf.image.stateless_random_contrast(x, 0.8, 1.2, seed=seeds[2])
            angle = tf.random.stateless_uniform([], seeds[3], -0.1, 0.1) * 6.283185307
            zoom = tf.random.stateless_uniform([], seeds[4], 0.85, 1.15)
            dx = tf.random.stateless_uniform([], seeds[5], -22.4, 22.4)
            dy = tf.random.stateless_uniform([], seeds[6], -22.4, 22.4)
            c, s = tf.cos(angle) / zoom, tf.sin(angle) / zoom
            center = tf.constant(111.5)
            transform = tf.stack(
                [
                    c,
                    -s,
                    center - c * center + s * center + dx,
                    s,
                    c,
                    center - s * center - c * center + dy,
                    0.0,
                    0.0,
                ]
            )
            x = tf.raw_ops.ImageProjectiveTransformV3(
                images=x[None],
                transforms=transform[None],
                output_shape=tf.constant([224, 224]),
                interpolation="BILINEAR",
                fill_mode="REFLECT",
                fill_value=0.0,
            )[0]
            x = tf.clip_by_value(x, 0.0, 255.0)
        return preprocessing(name, x), tf.one_hot(label, 7)

    ds = (
        ds.map(load, num_parallel_calls=2, deterministic=True)
        .batch(batch_size)
        .prefetch(1)
    )
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    return ds.with_options(options)
