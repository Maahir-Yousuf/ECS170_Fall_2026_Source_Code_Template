import sys
sys.path.append("../../")

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Result_Saver import Result_Saver
from local_code.stage_5_code.Evaluate_Accuracy import Evaluate_Accuracy
from local_code.stage_5_code.Setting_Train_Test_Split import Setting_Train_Test_Split

import numpy as np
import torch

# ---- Graph Convolutional Neural Network script ----
if 1:
    # ---- parameter section -------------------------------
    np.random.seed(2)
    torch.manual_seed(2)

    #79.61

    #Cora : 79.6 - 80.6  -> 79.7
    #pubmed 78.2 - 79.6  -> 82.2
    #Citeseer: 67.4 - 68.4  -> 67.8
    dataset_name = 'cora' # Choose 'citeseer', 'cora', or 'pubmed'
    dataset_configs = {
        'cora': {'nfeat': 1433, 'nclasses': 7, 'nhid': 16, 'dropout': 0.5, 'lr': 0.01, 'weight_decay': 9e-3},
        'citeseer': {'nfeat': 3703, 'nclasses': 6, 'nhid': 64, 'dropout': 0.5, 'lr': 0.01, 'weight_decay': 5e-4},
        'pubmed': {'nfeat': 500, 'nclasses': 3, 'nhid': 64, 'dropout': 0.5, 'lr': 0.01, 'weight_decay': 5e-4},
    }
    cfg = dataset_configs[dataset_name]

    method_obj = Method_GCN('GCN', '2-layer GCN',
                            nfeat=cfg['nfeat'],
                            nhid=cfg['nhid'],
                            nclasses=cfg['nclasses'],
                            dropout=cfg['dropout'],
                            learning_rate=cfg['lr'],
                            weight_decay=cfg['weight_decay'])
    print(dataset_name, method_obj.learning_rate, method_obj.weight_decay, method_obj.dropout)

    # ------------------------------------------------------

    # ---- objection initialization section ---------------
    data_obj = Dataset_Loader(seed=2, dName=dataset_name, dDescription='Citation graph')
    data_obj.dataset_name = dataset_name
    data_obj.dataset_source_folder_path = f'../../data/stage_5_data/{dataset_name}'

    result_obj = Result_Saver('saver', '')
    result_obj.result_destination_folder_path = '../../result/stage_5_result/'
    result_obj.result_destination_file_name = f'gcn_{dataset_name}_prediction_result'

    setting_obj = Setting_Train_Test_Split('train test split', '')

    evaluate_obj = Evaluate_Accuracy('accuracy', '')
    # ------------------------------------------------------

    # ---- running section ---------------------------------
    print('************ Start ************')
    setting_obj.prepare(data_obj, method_obj, result_obj, evaluate_obj)
    setting_obj.print_setup_summary()
    mean_score, std_score = setting_obj.load_run_save_evaluate()
    print('************ Overall Performance ************')
    print('Accuracy: ' + str(mean_score))
    print('************ Finish ************')
    # ------------------------------------------------------


