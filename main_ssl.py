import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch
import CNNs as cnn
import dataManager as dm
import training as tr


if __name__ == "__main__":

    # ------------------------------------------------------------
    # 1. Data preparation
    # ------------------------------------------------------------
    manager = dm.BreaKHisDataManager(
        batch_size=64,
        num_workers=4,
        base_seed=200,
        magnification=0
    )

    manager.prepare_data()
    manager.get_dataloaders()
    manager.print_stats()

    # Χρήση ΟΛΟΥ του dataset για self-supervised learning.
    # Δεν χρησιμοποιούνται labels σε αυτό το στάδιο.
    all_ssl_paths = (
        manager.train_paths +
        manager.val_paths +
        manager.test_paths
    )

    ssl_loader = dm.get_simclr_loader(
        file_paths=all_ssl_paths,
        batch_size=64,
        num_workers=4
    )

    # ------------------------------------------------------------
    # 2. Self-supervised pretraining encoder
    # ------------------------------------------------------------
    encoder = cnn.CustomDeepEncoder()

    simclr_model = cnn.SimCLRModel(
        encoder=encoder,
        feature_dim=256,
        projection_dim=128
    )

    ssl_trainer = tr.SimCLRTrainer(
        model=simclr_model,
        ssl_loader=ssl_loader,
        learning_rate=1e-4,
        num_epochs=50,
        temperature=0.5,
        save_path="pretrained_encoder.pth"
    )

    pretrained_encoder = ssl_trainer.train()

    # ------------------------------------------------------------
    # 3. Fine-tuning με labels Benign/Malignant
    # ------------------------------------------------------------
    classifier_model = cnn.SSLClassifier(
        encoder=pretrained_encoder,
        feature_dim=256,
        num_classes=2
    )

    fine_tuner = tr.ModelTrainer(
        model=classifier_model,
        train_loader=manager.train_loader,
        val_loader=manager.val_loader,
        learning_rate=1e-4,
        num_epochs=30,
        balanced_validation_path="best_ssl_balanced_model.pth",
        last_model_path="last_ssl_model.pth",
        best_validation_path="best_ssl_validation_model.pth"
    )

    trained_model = fine_tuner.train()
    fine_tuner.plot_history(save_path="ssl_finetuning_curves.png")

    # ------------------------------------------------------------
    # 4. Evaluation στο test set
    # ------------------------------------------------------------
    tester = tr.ModelTester(
        trained_model,
        manager.test_loader,
        manager.test_dataset
    )

    tester.evaluate()
    tester.show_examples(n=12, save_path="ssl_prediction_examples.png")