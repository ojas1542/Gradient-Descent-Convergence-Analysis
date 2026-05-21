import torch


def orthogonal_data(n,d,m,sigma,seed=101,U = None):
    torch.manual_seed(seed)

    if U is None:
        U = torch.randn(d,m)

    Q,_ = torch.linalg.qr(torch.randn(d,d))
    X = Q[:n,:]

    y = ((X @ U) ** 2).sum(dim=1) / ((m ** 0.5)*d)
    y += ((sigma ** 0.5) * torch.randn(n))

    return {"X": X, "y": y,"U": U}


def gaussian_data(n, d, m, sigma, seed=101, U=None):
    torch.manual_seed(seed)

    if U is None:
        U = torch.randn(d, m)

    X = torch.randn(n, d)

    y = ((X @ U) ** 2).sum(dim=1) / ((m ** 0.5) * d)
    y += (sigma ** 0.5) * torch.randn(n)

    return {"X": X, "y": y, "U": U}