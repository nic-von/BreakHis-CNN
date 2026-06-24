import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import CNNs as cnn
import dataManager as dm
import training as tr

'''
Βασικό script για την εκπαίδευση ενός μοντέλου CNN στο dataset BreaKHis.
Πριν την εκτέλεση, βεβαιωθείτε ότι έχετε ορίσει σωστά τη διαδρομή του dataset και ότι τα δεδομένα είναι διαθέσιμα στη σωστή διαδρομή.

Μπορείτε να επιλέξετε μεταξύ δύο μοντέλων: CustomDeepCNN ή ShallowCNN. Επίσης, μπορείτε να ρυθμίσετε το batch size, learning rate και τον αριθμό των epochs ανάλογα με τις ανάγκες σας.
Αυτά που χρησιμοποιούνται είναι αυτά που βρήκαμε πως είναι τα καταληλότερα για το συγκεκριμένο dataset και μοντέλο.

Μπορείτε να αλλάξετε το seed ανα 100 για να αποφύγετε δύσκολους ασθενείς. Επίσης μπορείτε να προσθέσετε magnification ώστε να εκπαιδευτεί σε συγκεκριμένο magnification.
magnification - 40,100,200,400 ή 0 για όλα τα magnifications'''

SAVE_PATH = "trainings/ShallowCNN/magnification_100/base_seed-200"

if __name__ == '__main__':
    # Αρχικοποίηση Μοντέλου (choose between: CustomDeepCNN ή ShallowCNN)
    model = cnn.ShallowCNN()

    '''Διαχείρηση δεδομένων. Εδω μπορείτε να αλλάξετε το seed ανα 100 για να αποφύγετε δύσκολους ασθενείς. 
    Επίσης μπορείτε να προσθε΄σετε magnification ωστε να εκπαιδευτή σε συγκεκριμένο magnification. 
    magnification - 40,100,200,400 ή 0 για όλα τα magnifications.''' 
    manager = dm.BreaKHisDataManager(batch_size=128 if isinstance(model, cnn.ShallowCNN) else 64, num_workers=4, base_seed=200, magnification=100)
    manager.prepare_data()
    manager.get_dataloaders()
    manager.print_stats()
    
    # Εκκίνηση του Trainer, ορισμός του lr και του αριθμού των epochs ανάλογα με το μοντέλο
    trainer = tr.ModelTrainer(
        model=model,
        train_loader=manager.train_loader,
        val_loader=manager.val_loader,
        learning_rate=0.0003 if isinstance(model, cnn.ShallowCNN) else 0.0001,
        num_epochs=20 if isinstance(model, cnn.ShallowCNN) else 30,
        save_path=SAVE_PATH,
        balanced_validation_path="best_balanced_model.pth",
        last_model_path="last_model.pth",
        best_validation_path="best_validation_model.pth"
    )

    # Έναρξη του training loop
    trained_model = trainer.train()
    trainer.plot_history()

    # Αξιολόγηση του καλύτερου μοντέλου στο test set
    tester = tr.ModelTester(trained_model, manager.test_loader, manager.test_dataset, save_path=SAVE_PATH)
    tester.evaluate()
    tester.show_examples(n=12, save_path=SAVE_PATH + "/prediction_examples.png")