import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional
import copy


def quadratic_loss(pred, y):
  n = y.shape[0]

  return torch.sum((pred - y) ** 2) / (2*n)
  
 
def train(model,X,y,eta,epochs,X_test,y_test):
    optimizer = torch.optim.SGD(model.parameters(), lr=eta)
 
    checkpoints  = []
    train_losses = []
    test_losses  = [] if (X_test is not None) else None
 
    model.train()
    for _ in range(epochs):
        
        optimizer.zero_grad()

        y_hat = model(X)
        loss  = quadratic_loss(y_hat, y)
 
        loss.backward()
        optimizer.step()
 
        train_losses.append(loss.item())
        checkpoints.append(copy.deepcopy(model.state_dict()))
 
        if X_test is not None:
            model.eval()
            with torch.no_grad():
                y_test_hat = model(X_test)
                test_loss  = quadratic_loss(y_test_hat, y_test)
            test_losses.append(test_loss.item())
 
 
    return {
        "checkpoints":  checkpoints,
        "train_losses": torch.tensor(train_losses),
        "test_losses":  torch.tensor(test_losses) if test_losses else None
    }
 


 
 
def ergodic_predict_trajectory(model,checkpoints,X):
    model.eval()
    t            = len(checkpoints)
    n            = X.shape[0]
    running_sum  = torch.zeros(n)
    y_hats       = torch.zeros(t, n)
 
    with torch.no_grad():
        for i, state_dict in enumerate(checkpoints):
            model.load_state_dict(state_dict)
            y_hat       = model(X)
            running_sum = running_sum + y_hat
            y_hats[i]   = running_sum / (i + 1)
 
    return y_hats
 
 
def ergodic_losses(model,checkpoints,X,y):
    y_hats    = ergodic_predict_trajectory(model, checkpoints, X)
 
    losses = torch.stack([
        quadratic_loss(y_hats[i], y) for i in range(len(checkpoints))
    ])
 
    return losses
 