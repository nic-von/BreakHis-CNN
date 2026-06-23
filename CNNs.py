import torch
import torch.nn as nn
import torch.nn.functional as F

class CustomDeepCNN(nn.Module):
    '''Βαθύ δίκτυο: 4 συνελικτικά blocks με residual connections. 
    Κρατάει χωρικά χαρακτηριστικά 1x1 στο τέλος, ώστε να έχει μεγάλη χωρητικότητα μάθησης 
    και να μπορεί να μάθει πολύπλοκα χαρακτηριστικά από τις εικόνες.'''
    def __init__(self):
        super(CustomDeepCNN, self).__init__()

        # 1ο Block: Είσοδος (3, 224, 224) -> Έξοδος (32, 112, 112)
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.shortcut1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(32)
        )

        # 2ο Block: Έξοδος (64, 56, 56)
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.shortcut2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(64)
        )

        # 3ο Block: Έξοδος (128, 28, 28)
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.shortcut3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(128)
        )

        # 4ο Block: Έξοδος (256, 14, 14)
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.shortcut4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(256)
        )

        # Πλήρως Διασυνδεδεμένο Επίπεδο (Classifier)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2) 
        )

        # ReLU για χρήση μετά την πρόσθεση των residual connections
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.block1(x) + self.shortcut1(x))
        x = self.relu(self.block2(x) + self.shortcut2(x))
        x = self.relu(self.block3(x) + self.shortcut3(x))
        x = self.relu(self.block4(x) + self.shortcut4(x))
        x = self.classifier(x)
        return x



class ShallowCNN(nn.Module):
    """Ρηχό δίκτυο: μόνο 2 συνελικτικά blocks (σε αντίθεση με τα 6 conv του βαθιού).
    Κρατάει χωρικά χαρακτηριστικά 4x4 (αντί να τα συμπιέζει σε 1x1) ώστε να έχει
    πραγματική χωρητικότητα μάθησης χωρίς να γίνεται «βαθύ»."""

    def __init__(self):
        super(ShallowCNN, self).__init__()
        # 1ο Block: (3, 224, 224) -> (32, 112, 112)
        # 2ο Block: -> (64, 56, 56)
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        # Πλήρως Διασυνδεδεμένο Επίπεδο (Dense)
        # AdaptiveAvgPool σε 4x4 -> κρατάει 64*4*4 = 1024 χαρακτηριστικά
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 2) 
        )


    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x



#==================================================================================
#SECTION FOR THE ENCODER AND SSL MODEL

#----------------------------------------------------------------------------------
class CustomDeepEncoder(nn.Module):
    """
    Encoder βασισμένος στο υπάρχον CustomDeepCNN.
    Κρατάμε μόνο τα convolutional/residual blocks και αφαιρούμε τον classifier.
    Χρησιμοποιείται στο self-supervised pretraining.
    """

    def __init__(self):
        super(CustomDeepEncoder, self).__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.shortcut1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(32)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.shortcut2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(64)
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.shortcut3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(128)
        )

        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.shortcut4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(256)
        )

        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.relu(self.block1(x) + self.shortcut1(x))
        x = self.relu(self.block2(x) + self.shortcut2(x))
        x = self.relu(self.block3(x) + self.shortcut3(x))
        x = self.relu(self.block4(x) + self.shortcut4(x))

        x = self.pool(x)
        x = self.flatten(x)

        return x   # embedding διάστασης 256


class SimCLRModel(nn.Module):
    """
    Self-supervised μοντέλο.
    Encoder + projection head.
    Το projection head χρησιμοποιείται μόνο στο SSL pretraining.
    """

    def __init__(self, encoder, feature_dim=256, projection_dim=128):
        super(SimCLRModel, self).__init__()
        self.encoder = encoder

        self.projector = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, projection_dim)
        )

    def forward(self, x):
        features = self.encoder(x)
        projections = self.projector(features)
        projections = F.normalize(projections, dim=1)
        return projections


class SSLClassifier(nn.Module):
    """
    Fine-tuning μοντέλο.
    Παίρνει τον pretrained encoder και προσθέτει classification head
    για Benign/Malignant.
    """

    def __init__(self, encoder, feature_dim=256, num_classes=2):
        super(SSLClassifier, self).__init__()
        self.encoder = encoder

        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        features = self.encoder(x)
        logits = self.classifier(features)
        return logits