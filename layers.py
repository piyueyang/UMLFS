import torch.sparse
import torch.autograd as autograd
from solvers import *



class MOIGNN_m_iter(nn.Module):
    def __init__(self, n, nhid, threshold, max_iter, gamma):
        super(MOIGNN_m_iter, self).__init__()
        self.F = nn.Parameter(torch.FloatTensor(nhid, nhid), requires_grad=True)
        self.I = nn.Parameter(torch.eye(nhid))
        self.gamma = nn.Parameter(torch.tensor(gamma, dtype=torch.float), requires_grad=False)
        self.max_iter = max_iter
        self.n = n
        self.nhid = nhid
        self.threshold = threshold
        self.f_solver = fwd_solver
        self.b_solver = fwd_solver


        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.F)
        # torch.nn.init.xavier_uniform_(self.T)

    def _inner_func(self, Z, X, adj):

        S_v = adj.requires_grad_(False)
        Z = torch.sparse.mm(S_v, Z)
        Z_new = self.gamma * Z @ g(self.F) + X
        del Z
        return Z_new

    def forward(self, X, adj):
        with torch.no_grad():
            Z, abs_diff = self.f_solver(lambda Z: self._inner_func(Z.cuda(), X, adj), z_init=torch.zeros((self.n, self.nhid)).cuda(),
                                        threshold=self.threshold,
                                        max_iter=self.max_iter)
        # print(f'Z[:, :10]: {Z[:, :10]}')
        new_Z = Z
        if self.training:
            new_Z = self._inner_func(Z.requires_grad_(), X, adj)

            def backward_hook(grad):
                if self.hook is not None:
                    self.hook.remove()
                    torch.cuda.synchronize()
                result, b_abs_diff = self.b_solver(lambda y: autograd.grad(new_Z, Z.cuda(), y, retain_graph=True)[0] + grad,
                                                   z_init=torch.zeros((self.n, self.nhid)).cuda(), threshold=self.threshold,
                                                   max_iter=self.max_iter)
                # print(f'b_solver_nstep: {result["nstep"]}')
                return result

            self.hook = new_Z.register_hook(backward_hook)
        return new_Z


class pre_m_iter(nn.Module):
    def __init__(self, n, nhid, threshold, max_iter, gamma):
        super(pre_m_iter, self).__init__()
        self.F = nn.Parameter(torch.FloatTensor(nhid, nhid), requires_grad=True)
        self.I = nn.Parameter(torch.eye(nhid))
        self.gamma = nn.Parameter(torch.tensor(gamma, dtype=torch.float), requires_grad=False)
        self.max_iter = max_iter
        self.n = n
        self.nhid = nhid
        self.threshold = threshold
        self.f_solver = fwd_solver
        self.b_solver = fwd_solver


        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.F)
        # torch.nn.init.xavier_uniform_(self.T)

    def _inner_func(self, Z, X, adj):

        S_v = adj.requires_grad_(False)
        # Z = torch.sparse.mm(S_v, Z)
        Z_new = self.gamma * Z @ g(self.F) + X
        del Z
        return Z_new

    def forward(self, X, adj):
        with torch.no_grad():
            Z, abs_diff = self.f_solver(lambda Z: self._inner_func(Z.cuda(), X, adj), z_init=torch.zeros((self.n, self.nhid)).cuda(),
                                        threshold=self.threshold,
                                        max_iter=self.max_iter)
        # print(f'Z[:, :10]: {Z[:, :10]}')
        new_Z = Z
        if self.training:
            new_Z = self._inner_func(Z.requires_grad_(), X, adj)

            def backward_hook(grad):
                if self.hook is not None:
                    self.hook.remove()
                    torch.cuda.synchronize()
                result, b_abs_diff = self.b_solver(lambda y: autograd.grad(new_Z, Z.cuda(), y, retain_graph=True)[0] + grad,
                                                   z_init=torch.zeros((self.n, self.nhid)).cuda(), threshold=self.threshold,
                                                   max_iter=self.max_iter)
                # print(f'b_solver_nstep: {result["nstep"]}')
                return result

            self.hook = new_Z.register_hook(backward_hook)
        return new_Z



epsilon_F = 10 ** (-12)


def g(F):
    FF = F.t() @ F
    FF_norm = torch.norm(FF, p='fro')
    return (1 / (FF_norm + epsilon_F)) * FF

def ortho(F, I):
    temp1 = I - F + F.t()
    temp2 = torch.inverse(I + F - F.t())
    return temp1 @ temp2


def get_G(Lambda_F, Lambda_S, gamma):
    G = 1.0 - gamma * Lambda_F @ Lambda_S.t()
    G = 1 / G
    return G
