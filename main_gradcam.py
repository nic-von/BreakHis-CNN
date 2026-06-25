import os
import torch

import CNNs as cnn
import dataManager as dm
from gradcam import save_gradcam_examples

PATH = "trainings/encoder/magnification_all/base_seed-100"

'''
Αυτό το script χρησιμοποιείται για την δημιουργία Grad-CAM heatmaps για τα μοντέλα CustomDeepCNN, ShallowCNN και SSLClassifier.
Πριν την εκτέλεση, βεβαιωθείτε ότι έχετε ορίσει σωστά τη διαδρομή του αρχείου του μοντέλου (PATH) και ότι το dataset είναι διαθέσιμο στη σωστή διαδρομή.
ΣΗΜΑΝΤΙΚΟ το model πρέπει να είναι το ίδιο με αυτό που χρησιμοποιήθηκε κατά την εκπαίδευση (CustomDeepCNN ή ShallowCNN ή SSLClassifier).
Επίσης, βεβαιωθείτε ότι το base seed είναι ίδιο με αυτό που χρησιμοποιήθηκε κατά την εκπαίδευση του μοντέλου για να διασφαλιστεί η συνέπεια στα splits των δεδομένων.
Μπορείτε να κάνετε comment out τα τμήματα του κώδικα που δεν θέλετε να εκτελέσετε (π.χ. αν θέλετε μόνο Grad-CAM για το SSLClassifier, μπορείτε να κάνετε comment out τα τμήματα για CustomDeepCNN και ShallowCNN).
'''

if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------------------------------------
    # 1. Φόρτωση dataset
    # -------------------------------------------------------
    manager = dm.BreaKHisDataManager(batch_size=64,num_workers=4,base_seed=100)

    manager.prepare_data()
    manager.get_dataloaders()
    manager.print_stats()

    test_dataset = manager.test_dataset
    gradcam_save_path = os.path.join(PATH, "gradcam_results")
    os.makedirs(gradcam_save_path, exist_ok=True)

    # -------------------------------------------------------
    # 2. Grad-CAM για CustomDeepCNN
    # -------------------------------------------------------
    # deep_model = cnn.CustomDeepCNN()
    # model_path = os.path.join(PATH, "best_balanced_model.pth")
    # deep_model.load_state_dict(torch.load(model_path, map_location=device))

    # deep_target_layer = deep_model.block4[2]

    # save_gradcam_examples(model=deep_model,
    #     target_layer=deep_target_layer,
    #     test_dataset=test_dataset,
    #     model_name="CustomDeepCNN",
    #     save_path=os.path.join(gradcam_save_path, "gradcam_custom_deep_cnn.png"),
    #     n=2,
    #     device=device
    # )

    # # -------------------------------------------------------
    # # 3. Grad-CAM για ShallowCNN
    # # -------------------------------------------------------
    # shallow_model = cnn.ShallowCNN()
    # model_path = os.path.join(PATH, "best_balanced_model.pth")
    # shallow_model.load_state_dict(torch.load(model_path, map_location=device))

    # shallow_target_layer = shallow_model.features[6]

    # save_gradcam_examples(
    #     model=shallow_model,
    #     target_layer=shallow_target_layer,
    #     test_dataset=test_dataset,
    #     model_name="ShallowCNN",
    #     save_path=os.path.join(gradcam_save_path, "gradcam_shallow_cnn.png"),
    #     n=2,
    #     device=device
    # )

    # # -------------------------------------------------------
    # # 4. Grad-CAM για SSLClassifier
    # # -------------------------------------------------------
    ssl_encoder = cnn.CustomDeepEncoder()
    ssl_model = cnn.SSLClassifier(
        encoder=ssl_encoder,
        feature_dim=256,
        num_classes=2
    )

    model_path = os.path.join(PATH, "best_ssl_balanced_model.pth")
    ssl_model.load_state_dict(torch.load(model_path, map_location=device))

    ssl_target_layer = ssl_model.encoder.block4[2]

    save_gradcam_examples(
        model=ssl_model,
        target_layer=ssl_target_layer,
        test_dataset=test_dataset,
        model_name="SSLClassifier",
        save_path=os.path.join(gradcam_save_path, "gradcam_ssl_classifier.png"),
        n=2,
        device=device
    )