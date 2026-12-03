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

    dataset_name = 'citeseer' # Choose 'citseer', 'cora', or 'pubmed'
    dataset_configs = {'cora':     {'nfeat': 1433, 'nclasses': 7},
        'citeseer': {'nfeat': 3703, 'nclasses': 6},
        'pubmed':   {'nfeat': 500,  'nclasses': 3},
    }
    cfg = dataset_configs[dataset_name]

    # ------------------------------------------------------

    # ---- objection initialization section ---------------
    data_obj = Dataset_Loader(seed=2, dName=dataset_name, dDescription='Citation graph')
    data_obj.dataset_name = dataset_name
    data_obj.dataset_source_folder_path = f'../../data/stage_5_data/{dataset_name}'

    method_obj = Method_GCN('GCN','2-layer Graph Convolutional Network',
        nfeat=cfg['nfeat'], nhid=16, nclasses=cfg['nclasses'], dropout=0.5)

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
    print('Accuracy: ' + str(mean_score) + ' +/- ' + str(std_score))
    print('************ Finish ************')
    # ------------------------------------------------------


