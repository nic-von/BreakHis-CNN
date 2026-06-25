ΟΔΗΓΙΕΣ ΕΚΤΕΛΕΣΗΣ ΚΩΔΙΚΑ BreaKHis CNN

1. Δομή φακέλων
Βάλτε όλα τα βασικά αρχεία Python στον ίδιο φάκελο του project:

- main.py
- main_ssl.py
- main_gradcam.py
- gradcam.py
- test.py
- CNNs.py
- dataManager.py
- training.py

Μέσα στον ίδιο φάκελο πρέπει να υπάρχει και το dataset με τη διαδρομή που χρησιμοποιεί ο κώδικας:

archive/BreaKHis_v1/BreaKHis_v1/histology_slides/breast

Αν το dataset βρίσκεται σε άλλη θέση, αλλάξτε τη μεταβλητή DATA_DIR μέσα στο dataManager.py.

------------------------------------------------------------

2.Εγκατάσταση βιβλιοθηκών

Εγκαταστήστε τις απαραίτητες βιβλιοθήκες:

pip install torch torchvision torchaudio
pip install scikit-learn matplotlib pillow numpy

Αν χρησιμοποιείται GPU με CUDA, εγκαταστήστε την κατάλληλη έκδοση PyTorch από το επίσημο site:
https://pytorch.org/get-started/locally/

------------------------------------------------------------

3. Ρυθμίσεις

Η επιλογή μοντέλου γίνεται στο main.py.

Για Deep CNN: model = cnn.CustomDeepCNN()

Για Shallow CNN: model = cnn.ShallowCNN()

Επιπλέον θα πρέπει να επιλέξεται και το path στο οποίο θα θέλετε να αποθηκευτούν τα δεδομένα σας. 
Εαν τρέχεται κάποιο test ή δημιουργείτε gradcam μέσω των αρχείων test.py και main_gradcam.py 
διαβεβαιωθείτε οτι οι ρυθμίσεις σας ταιριάζουν αυτές που υπήρχαν κατα την δημιουργία του αρχικού μοντέλου σας


Οι βασικές ρυθμίσεις αλλάζουν στο main.py, στο σημείο που δημιουργείται ο ModelTrainer.

Προτεινόμενες τιμές:

Για ShallowCNN:
- batch_size = 128
- learning_rate = 0.0003
- num_epochs = 20
- magnification = 100 ή 0

Για CustomDeepCNN:
- batch_size = 64
- learning_rate = 0.0001
- num_epochs = 30
- magnification = 100 ή 0



Για πιο αξιόπιστα συμπεράσματα, τρέξτε το ίδιο setup με περισσότερα από ένα base_seed και συγκρίνετε τα αποτελέσματα.

------------------------------------------------------------

4. Βασική εντολή εκτέλεσης

training: python main.py
test: python test.py
training ssl: python main_ssl.py
gradcam creation: python main_gradcam.py

Σε περίπτωση test ή gradcam creation
διαβεβαιωθείτε οτι οι ρυθμίσεις σας ταιριάζουν αυτές που υπήρχαν κατα την δημιουργία του αρχικού μοντέλου σας