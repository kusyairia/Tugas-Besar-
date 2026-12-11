import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import tensorflow as tf


IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
CLASS_NAMES = ["Sangat Segar", "Segar", "Tidak Segar"]
CLASS_BY_FOLDER_LABEL = {
    "highly fresh": 0,
    "fresh": 1,
    "not fresh": 2,
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def collect_images(data_dir: Path, seed: int):
    images_by_class = defaultdict(list)

    for path in data_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        source_label = path.parent.name.rsplit("-", 1)[-1].strip().lower()
        if source_label not in CLASS_BY_FOLDER_LABEL:
            raise ValueError(f"Label folder tidak dikenal: {path.parent.name}")
        images_by_class[CLASS_BY_FOLDER_LABEL[source_label]].append(str(path))

    if set(images_by_class) != set(range(len(CLASS_NAMES))):
        found = [CLASS_NAMES[index] for index in sorted(images_by_class)]
        raise ValueError(
            "Dataset harus mencakup ketiga kelas FFE "
            f"(Sangat Segar, Segar, Tidak Segar); ditemukan: {found}"
        )

    rng = random.Random(seed)
    train_records = []
    validation_records = []
    test_records = []

    for label, paths in images_by_class.items():
        if len(paths) < 3:
            raise ValueError(f"Kelas {CLASS_NAMES[label]} memiliki kurang dari 3 gambar.")

        rng.shuffle(paths)
        test_count = max(1, round(len(paths) * 0.15))
        validation_count = max(1, round(len(paths) * 0.15))
        test_records.extend((path, label) for path in paths[:test_count])
        validation_records.extend(
            (path, label)
            for path in paths[test_count:test_count + validation_count]
        )
        train_records.extend(
            (path, label) for path in paths[test_count + validation_count:]
        )

    return train_records, validation_records, test_records, images_by_class


def make_dataset(records, training: bool, seed: int):
    paths = [record[0] for record in records]
    labels = [record[1] for record in records]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load_image(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE, antialias=True)
        image = image / 255.0
        return image, label

    dataset = dataset.map(load_image, num_parallel_calls=2)
    if training:
        dataset = dataset.shuffle(
            buffer_size=len(records),
            seed=seed,
            reshuffle_each_iteration=True,
        )
    return dataset.batch(BATCH_SIZE).prefetch(1)


def build_model():
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    augmented = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )(inputs)
    normalized = tf.keras.layers.Rescaling(
        scale=2.0,
        offset=-1.0,
        name="mobilenet_normalization",
    )(augmented)

    backbone = tf.keras.applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3),
    )
    backbone.trainable = False

    features = backbone(normalized, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dropout(0.3)(features)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(features)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def fine_tune(model, train_data, validation_data, epochs):
    backbone = model.get_layer("mobilenetv2_1.00_224")
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_data,
        validation_data=validation_data,
        epochs=epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=2,
                restore_best_weights=True,
            )
        ],
        verbose=1,
        shuffle=False,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train the fish-eye freshness classifier on the FFE dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Extracted FFE dataset directory containing the class folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "model" / "fish_freshness_model.keras",
        help="Path for the trained Keras model.",
    )
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--fine-tune-epochs", type=int, default=3)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue fine-tuning an existing model at --output.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.data_dir.is_dir():
        parser.error(f"Dataset directory does not exist: {args.data_dir}")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.fine_tune_epochs < 1:
        parser.error("--fine-tune-epochs must be at least 1")

    tf.keras.utils.set_random_seed(args.seed)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    train_records, validation_records, test_records, images_by_class = (
        collect_images(args.data_dir, args.seed)
    )
    print("Images by class:")
    for index, paths in sorted(images_by_class.items()):
        print(f"  {CLASS_NAMES[index]}: {len(paths)}")
    print(
        "Split sizes: "
        f"train={len(train_records)}, "
        f"validation={len(validation_records)}, "
        f"test={len(test_records)}"
    )

    train_data = make_dataset(train_records, training=True, seed=args.seed)
    validation_data = make_dataset(
        validation_records,
        training=False,
        seed=args.seed,
    )
    test_data = make_dataset(test_records, training=False, seed=args.seed)

    if args.resume:
        if not args.output.is_file():
            parser.error(f"Model to resume does not exist: {args.output}")
        model = tf.keras.models.load_model(args.output)
    else:
        model = build_model()
        model.fit(
            train_data,
            validation_data=validation_data,
            epochs=args.epochs,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=2,
                    restore_best_weights=True,
                )
            ],
            verbose=1,
            shuffle=False,
        )

    fine_tune(model, train_data, validation_data, args.fine_tune_epochs)

    test_metrics = model.evaluate(test_data, return_dict=True, verbose=0)
    print(
        "Holdout test metrics: "
        + ", ".join(f"{key}={value:.4f}" for key, value in test_metrics.items())
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    (args.output.parent / "labels.json").write_text(
        json.dumps({"classes": CLASS_NAMES}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    predictions = model.predict(test_data, verbose=0).argmax(axis=1)
    actual = tf.concat([labels for _, labels in test_data], axis=0).numpy()
    confusion = tf.math.confusion_matrix(
        actual,
        predictions,
        num_classes=len(CLASS_NAMES),
    ).numpy()
    metrics_path = args.output.parent / "training_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "dataset": "Freshness of the Fish Eyes (FFE)",
                "dataset_doi": "10.17632/xzyx7pbr3w.1",
                "test_metrics": {
                    key: float(value) for key, value in test_metrics.items()
                },
                "class_names": CLASS_NAMES,
                "test_confusion_matrix": confusion.tolist(),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved model: {args.output}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
