import torch
import torch.nn as nn
import torch.nn.functional as F
from layers import *
from utils import *


class MOIGNN(nn.Module):
    def __init__(self, n, num_view, num_class, nfeats, nhid, threshold, max_iter, gamma, dropout=0.5):
        super(MOIGNN, self).__init__()
        self.dropout = dropout
        self.MGNNIs = torch.nn.ModuleList()
        self.Project = torch.nn.ModuleList()
        # self.W = nn.Parameter(torch.randn(n, num_view), requires_grad=True)
        self.W = nn.Parameter(torch.randn(num_view, 1), requires_grad=True)
        for dv in nfeats:
            self.Project.append(nn.Linear(dv, nhid))
            self.MGNNIs.append(MOIGNN_m_iter(n, nhid, threshold, max_iter, gamma))
            # self.Project.append(MLP(dv, nhid))
        self.B = nn.Parameter(1. / np.sqrt(nhid) * torch.randn(nhid, num_class), requires_grad=True)

    def reset_parameters(self):
        for i in range(len(self.MGNNIs)):
            self.MGNNIs[i].reset_parameters()

    def forward(self, X, adj):
        IMNN_outputs = []
        for idx, model in enumerate(self.MGNNIs):
            tmp_output = self.Project[idx](X[idx])
            tmp_output = model(tmp_output, adj[idx])

            P = torch.softmax(tmp_output, dim=1)
            entropy = -torch.sum(P * torch.log(P.clamp(min=1e-10)), dim=1)
            tmp_output = tmp_output * entropy.unsqueeze(1)

            IMNN_outputs.append(tmp_output)

        output = torch.stack(IMNN_outputs, dim=1)
        output = output.sum(1)

        output = F.dropout(output, self.dropout, training=self.training)
        output = output @ self.B
        return F.log_softmax(output, dim=1)


class MOIGNN_pre(nn.Module):
    def __init__(self, n, num_view, num_class, nfeats, nhid, threshold, max_iter, gamma, dropout=0.5):
        super(MOIGNN_pre, self).__init__()
        self.dropout = dropout
        self.MGNNIs = torch.nn.ModuleList()
        self.Project = torch.nn.ModuleList()
        for dv in nfeats:
            self.Project.append(nn.Linear(dv, nhid))
            self.MGNNIs.append(pre_m_iter(n, nhid, threshold, max_iter, gamma))
        self.B = nn.Parameter(1. / np.sqrt(nhid) * torch.randn(nhid, num_class), requires_grad=True)

    def reset_parameters(self):
        for i in range(len(self.MGNNIs)):
            self.MGNNIs[i].reset_parameters()

    def forward(self, X, adj):
        IMNN_outputs = []
        entropy_list = []
        for idx, model in enumerate(self.MGNNIs):
            tmp_output = self.Project[idx](X[idx])
            tmp_output = model(tmp_output, adj[idx])

            P = torch.softmax(tmp_output, dim=1)
            entropy = -torch.sum(P * torch.log(P.clamp(min=1e-10)), dim=1)
            entropy_list.append(entropy)
            tmp_output = tmp_output * entropy.unsqueeze(1)
            IMNN_outputs.append(torch.exp(-tmp_output))

        output = torch.stack(IMNN_outputs, dim=1)
        output = output.sum(1)

        output = F.dropout(output, self.dropout, training=self.training)
        output = output @ self.B
        return F.log_softmax(output, dim=1), entropy_list