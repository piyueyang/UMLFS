from __future__ import division
from __future__ import print_function

import torch
import time
from DataLoader import LoadMatData, generate_permutation
import torch.nn.functional as F
import torch.optim as optim
from utils import accuracy, f1_test, draw_plt
from models import MOIGNN_pre
from tqdm import tqdm
from sklearn.preprocessing import normalize


def pre_train(args, device):
    adj, features, labels, nfeats, num_view, num_class = LoadMatData(args.dataset, args.k, args.path)
    idx_train, idx_test = generate_permutation(labels, args)
    model = MOIGNN_pre(adj[0].shape[0], num_view, num_class, nfeats, args.nhid, args.threshold, args.max_iter,
                        args.gamma)
    total_para = sum(x.numel() for x in model.parameters())
    print("Total number of paramerters in networks is {}  ".format(total_para / 1e6))
    optimizer = optim.Adam(model.parameters(),
                           lr=args.lr, weight_decay=args.weight_decay)

    for i in range(num_view):
        exec("features[{}]= normalize(features[{}])".format(i, i))
        exec("features[{}]= torch.Tensor(features[{}] / 1.0).to(device)".format(i, i))
        exec("adj[{}]=adj[{}].float().to(device)".format(i, i))

    if args.cuda:
        model.cuda()
        labels = labels.cuda()
        idx_train = idx_train.cuda()  # [:10]
        idx_test = idx_test.cuda()
    t1 = time.time()
    with tqdm(total=args.epoch) as pbar:
        pbar.set_description('Training:')
        for i in range(args.epoch):
            t = time.time()
            model.train()
            optimizer.zero_grad()
            output, entropy_list = model(features, adj)
            loss_train = F.nll_loss(output[idx_train], labels[idx_train])
            acc_train = accuracy(output[idx_train], labels[idx_train])
            f1_train = f1_test(output[idx_train], labels[idx_train])
            loss_train.backward()
            optimizer.step()

            if not args.fastmode:
                # Evaluate validation set performance separately,
                # deactivates dropout during validation run.
                model.eval()
                output, entropy_list = model(features, adj)

            loss_test = F.nll_loss(output[idx_test], labels[idx_test])
            acc_test = accuracy(output[idx_test], labels[idx_test])
            f1 = f1_test(output[idx_test], labels[idx_test])

            outstr = 'Epoch: {:04d} '.format(i + 1) + \
                     'loss_train: {:.4f} '.format(loss_train.item()) + \
                     'acc_train: {:.4f} '.format(acc_train.item()) + \
                     'loss_test: {:.4f} '.format(loss_test.item()) + \
                     'acc_test: {:.4f} '.format(acc_test.item()) + \
                     'f1_test: {:.4f} '.format(f1.item()) + \
                     'time: {:.4f}s'.format(time.time() - t)
            pbar.set_postfix_str(outstr)
            pbar.update(1)
    print('total_time:', time.time() - t1)
    rescon_adj_list = []
    for idx, adj_ in enumerate(adj):
        u = torch.sigmoid(entropy_list[idx])
        row, col = adj_.coalesce().indices()
        new_values = adj_.coalesce().values() * u[col]
        rescon_adj = torch.sparse_coo_tensor(adj_.coalesce().indices(), new_values, adj_.coalesce().size())
        degree = torch.sparse.sum(rescon_adj, dim=1).to_dense()
        D_inv_sqrt = torch.diag(torch.pow(degree, -0.5).clamp(min=1e-12))
        D_inv_sqrt = D_inv_sqrt.to_sparse()
        rescon_adj = torch.sparse.mm(D_inv_sqrt, torch.sparse.mm(rescon_adj, D_inv_sqrt))
        rescon_adj_list.append(rescon_adj)
    return rescon_adj_list, adj, num_view, num_class, nfeats, features, idx_train, idx_test, labels

