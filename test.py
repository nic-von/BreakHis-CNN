import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import CNNs as cnn
import dataManager as dm
import training as tr
import torch

'''
Αυτό το script χρησιμοποιείται για την αξιολόγηση ενός προεκπαιδευμένου μοντέλου στο test set. 
Το μοντέλο που θα αξιολογηθεί πρέπει να έχει εκπαιδευτεί προηγουμένως και να έχει αποθηκευτεί σε ένα αρχείο .pth.
Πριν την εκτέλεση, βεβαιωθείτε ότι έχετε ορίσει σωστά τη διαδρομή του αρχείου του μοντέλου (PATH) και ότι το dataset είναι διαθέσιμο στη σωστή διαδρομή.

ΣΗΜΑΝΤΙΚΟ το model πρέπει να είναι το ίδιο με αυτό που χρησιμοποιήθηκε κατά την εκπαίδευση (CustomDeepCNN ή ShallowCNN ή SSLClassifier). 
Επίσης, βεβαιωθείτε ότι το base seed είναι ίδιο με αυτό που χρησιμοποιήθηκε κατά την εκπαίδευση του μοντέλου για να διασφαλιστεί η συνέπεια στα splits των δεδομένων..'''

PATH = "last_model.pth"

if __name__ == '__main__':
    
    # Αρχικοποίηση Μοντέλου (choose between: CustomDeepCNN ή ShallowCNN)
    model = cnn.CustomDeepCNN()

    trained_model = cnn.CustomDeepCNN() if isinstance(model, cnn.CustomDeepCNN) else cnn.ShallowCNN()

    # Διαχείριση Δεδομένων
    manager = dm.BreaKHisDataManager(batch_size=128 if isinstance(model, cnn.ShallowCNN) else 64, num_workers=4, base_seed=100)
    manager.prepare_data()
    manager.get_dataloaders()
    manager.print_stats()


    # Φόρτωση του επιλεγμ΄΄ενου μοντέλου
    trained_model.load_state_dict(torch.load(PATH))

    # Αξιολόγηση του μοντέλου στο test set
    tester = tr.ModelTester(trained_model, manager.test_loader, manager.test_dataset)
    tester.evaluate()
    tester.show_examples(n=12, save_path="prediction_examples.png")