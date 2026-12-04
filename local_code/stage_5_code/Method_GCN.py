# GCN Model copied from RNN stage 4
import math
from torch import nn

from local_code.base_class.method import method
from local_code.stage_5_code.Evaluate_Accuracy import Evaluate_Accuracy
import torch
import torch.nn.functional as F
import copy
import matplotlib.pyplot as plt

# GCN Layer
class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.weights = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    # Using Xavier initialization
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weights)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        support = torch.mm(x, self.weights)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

class Method_GCN(method, nn.Module):

    data = None
    max_epoch = 500
    learning_rate = 0.03
    weight_decay =9e-3 # Curbing overfitting and stabilizing training 0.009

    def __init__(self, mName, mDescription,nfeat,nhid = 32,nclasses = 7,dropout = 0.5, learning_rate= 0.05, weight_decay=5e-4):
        # print('INIT GOT:', nfeat, nhid, dropout, learning_rate, weight_decay)
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)

        # The two layers and dropout
        self.gc1 = GraphConvolution(nfeat, nhid)
        self.gc2 = GraphConvolution(nhid, nclasses)
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        # Forward Propagation
    def forward(self, x, adj):
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gc2(x, adj)
        return x

    # Training
    def train(self, X, adj, y, idx_train, idx_val=None):
        # CPU is faster for these graphs
        device = torch.device('cpu')
        self.to(device)
        X = X.to(device)
        adj = adj.to(device)
        y = y.to(device)
        idx_train = idx_train.to(device)
        # print('TRAIN USING:', self.learning_rate, self.weight_decay, self.dropout, self.gc1.weights.shape)

        # check here for the torch.optim doc: https://pytorch.org/docs/stable/optim.html
        optimizer = torch.optim.Adam([
            {'params': self.gc1.parameters(), 'weight_decay': self.weight_decay},
            {'params': self.gc2.parameters(), 'weight_decay': 0.0}
        ], lr=self.learning_rate)
        # check here for the nn.CrossEntropyLoss doc: https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
        loss_function = nn.CrossEntropyLoss()
        # for training accuracy investigation purpose
        accuracy_evaluator = Evaluate_Accuracy('training evaluator', '')

        # For applying learned model to testing set, we need to include keep track of the loss values
        # A list for the lost values
        loss_history = []

        best_val_loss = float('inf')
        best_weights = copy.deepcopy(self.state_dict())

        # it will be an iterative gradient updating process
        # we don't do mini-batch, we use the whole input as one batch
        # you can try to split X and y into smaller-sized batches by yourself
        for epoch in range(self.max_epoch):  # you can do an early stop if self.max_epoch is too much...                # get the output, we need to covert X into torch.tensor so pytorch algorithm can operate on it
            nn.Module.train(self, True)

            y_pred = self.forward(X, adj)
            loss = loss_function(y_pred[idx_train], y[idx_train])

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(),max_norm=1.0)
            optimizer.step()

            # Recording loss for each epoch
            loss_history.append(loss.item())

            if idx_val is not None:
                nn.Module.train(self, False)
                with torch.no_grad():
                    val_pred = self.forward(X, adj)
                    val_loss = loss_function(val_pred[idx_val], y[idx_val]).item()
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_weights = copy.deepcopy(self.state_dict())

            # check here for the loss.backward doc: https://pytorch.org/docs/stable/generated/torch.Tensor.backward.html
            # update the variables according to the optimizer and the gradients calculated by the above loss.backward function



            if (epoch + 1) % 100 == 0 or epoch == 0:
                accuracy_evaluator.data = {'true_y': y[idx_train].cpu(), 'pred_y': y_pred[idx_train].cpu().max(1)[1]}
                print('Epoch:', epoch, 'Accuracy:', accuracy_evaluator.evaluate(), 'Loss:', round(loss.item(), 4))

        self.load_state_dict(best_weights)

        # The Convergence Curve Plot
        plt.figure(figsize=(8, 6))
        plt.plot(range(self.max_epoch), loss_history, color='red')  # X axis are the epochs, Y axis are the loss values
        plt.title('Training Loss Curve')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True)
        # plt.show()

    def test(self, X, adj, idx_test):
        device = torch.device('cpu')
        nn.Module.train(self, False)
        X = X.to(device)
        adj = adj.to(device)
        idx_test = idx_test.to(device)

        with torch.no_grad():
            y_pred = self.forward(X, adj)
            return y_pred[idx_test].cpu().max(1)[1]

    def run(self):
        print('method running...')
        graph = self.data['graph']
        splits = self.data['train_test_val']

        X = graph['X']
        adj = graph['utility']['A']
        y = graph['y']
        idx_train = splits['idx_train']
        idx_val = splits['idx_val']
        idx_test = splits['idx_test']

        print('--start training...')
        self.train(X, adj, y, idx_train, idx_val)
        print('--start testing...')
        pred_y = self.test(X, adj, idx_test)
        return {'pred_y': pred_y, 'true_y': y[idx_test]}











