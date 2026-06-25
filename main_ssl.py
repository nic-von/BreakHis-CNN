import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch
import CNNs as cnn
import dataManager as dm
import training as tr

'''
Βασικό script για την εκπαίδευση ενός μοντέλου encoder στο dataset BreaKHis.
Πριν την εκτέλεση, βεβαιωθείτε ότι έχετε ορίσει σωστά τη διαδρομή του dataset και ότι τα δεδομένα είναι διαθέσιμα στη σωστή διαδρομή.

Mπορείτε να ρυθμίσετε το batch size, learning rate και τον αριθμό των epochs ανάλογα με τις ανάγκες σας.
Αυτά που χρησιμοποιούνται είναι αυτά που βρήκαμε πως είναι τα καταληλότερα για το συγκεκριμένο dataset και μοντέλο.

Μπορείτε να αλλάξετε το seed ανα 100 για να αποφύγετε δύσκολους ασθενείς. Επίσης μπορείτε να προσθέσετε magnification ώστε να εκπαιδευτεί σε συγκεκριμένο magnification.
magnification - 40,100,200,400 ή 0 για όλα τα magnifications'''

SAVE_PATH = "trainings/encoder/magnification_100/base_seed-100"

if __name__ == "__main__":

    # ------------------------------------------------------------
    # 1. Data preparation
    # ------------------------------------------------------------
    manager = dm.BreaKHisDataManager(batch_size=64,num_workers=4,base_seed=100,magnification=100)
    manager.prepare_data()
    manager.get_dataloaders()
    manager.print_stats()

    # Χρήση ΟΛΟΥ του dataset για self-supervised learning.
    # Δεν χρησιμοποιούνται labels σε αυτό το στάδιο.
    all_ssl_paths = (manager.train_paths + manager.val_paths + manager.test_paths)
    ssl_loader = dm.get_simclr_loader(file_paths=all_ssl_paths,batch_size=64,num_workers=4)

    # 2. Self-supervised pretraining encoder
    encoder = cnn.CustomDeepEncoder()
    simclr_model = cnn.SimCLRModel(encoder=encoder,feature_dim=256,projection_dim=128)

    ssl_trainer = tr.SimCLRTrainer( model=simclr_model, ssl_loader=ssl_loader, learning_rate=1e-4,num_epochs=20,temperature=0.5,save_path="pretrained_encoder.pth")

    pretrained_encoder = ssl_trainer.train()
      

    # 3. Fine-tuning με labels Benign/Malignant
    classifier_model = cnn.SSLClassifier(encoder=pretrained_encoder,feature_dim=256,num_classes=2)

    fine_tuner = tr.ModelTrainer(
        model=classifier_model,
        train_loader=manager.train_loader,
        val_loader=manager.val_loader,
        learning_rate=1e-4,
        num_epochs=30,
        save_path=SAVE_PATH,
        balanced_validation_path="best_ssl_balanced_model.pth",
        last_model_path="last_ssl_model.pth",
        best_validation_path="best_ssl_validation_model.pth"
    )

    trained_model = fine_tuner.train()
    fine_tuner.plot_history()


    # 4. Evaluation στο test set
    tester = tr.ModelTester(trained_model, manager.test_loader,manager.test_dataset, save_path=SAVE_PATH)
    tester.evaluate()
    tester.show_examples(n=12)