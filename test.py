import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import CNNs as cnn
import dataManager as dm
import training as tr
import torch

PATH = "best_validation_model.pth"

if __name__ == '__main__':
    
    # 2. Αρχικοποίηση Μοντέλου (π.χ. CustomDeepCNN ή ShallowCNN)
    model = cnn.CustomDeepCNN()
    trained_model = cnn.CustomDeepCNN()

    # 1. Διαχείριση Δεδομένων
    manager = dm.BreaKHisDataManager(batch_size=128 if isinstance(model, cnn.ShallowCNN) else 96, num_workers=4, base_seed=0)
    manager.prepare_data()
    manager.get_dataloaders()
    manager.print_stats()


    # 3. Αρχικοποίηση και Εκκίνηση του Trainer
    # trainer = tr.ModelTrainer(
    #     model=model,
    #     train_loader=manager.train_loader,
    #     val_loader=manager.val_loader,
    #     learning_rate=0.0003 if isinstance(model, cnn.ShallowCNN) else 0.0002,
    #     num_epochs=20 if isinstance(model, cnn.ShallowCNN) else 50,
    #     balanced_validation_path=PATH
    # )

    # # Έναρξη του training loop
    # trained_model = trainer.train()
    # trainer.plot_history()
    trained_model.load_state_dict(torch.load(PATH))

    # 4. Αξιολόγηση του καλύτερου μοντέλου στο test set
    tester = tr.ModelTester(trained_model, manager.test_loader, manager.test_dataset)
    tester.evaluate()
    tester.show_examples(n=12, save_path="prediction_examples.png")