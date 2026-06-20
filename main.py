import dataManager as dm
import training as tr

if __name__ == '__main__':
    # 1. Αρχικοποίηση του Data Manager
    manager = dm.BreaKHisDataManager(batch_size=32, num_workers=4)
    
    # 2. Προετοιμασία δεδομένων και dataloaders
    manager.prepare_data()
    manager.get_dataloaders()
    manager.print_stats()
    
    # 3. Εκκίνηση εκπαίδευσης περνώντας το instance
    tr.train_model(manager)