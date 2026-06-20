import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import CNNs as cnn
import dataManager as dm
import training as tr

if __name__ == '__main__':
    # 1. Διαχείριση Δεδομένων
    manager = dm.BreaKHisDataManager(batch_size=32, num_workers=4)
    manager.prepare_data()
    manager.get_dataloaders()
    manager.print_stats()

    # 2. Αρχικοποίηση Μοντέλου (π.χ. CustomDeepCNN ή ShallowCNN)
    model = cnn.CustomDeepCNN()

    # 3. Αρχικοποίηση και Εκκίνηση του Trainer
    trainer = tr.ModelTrainer(
        model=model,
        train_loader=manager.train_loader,
        val_loader=manager.val_loader,
        learning_rate=0.0001,
        num_epochs=5,
        checkpoint_path="best_model.pth"
    )

    # Έναρξη του training loop
    trained_model = trainer.train()
    trainer.plot_history()

    # 4. Αξιολόγηση του καλύτερου μοντέλου στο test set
    tester = tr.ModelTester(trained_model, manager.test_loader, manager.test_dataset)
    tester.evaluate()
    tester.show_examples(n=5, save_path="prediction_examples.png")