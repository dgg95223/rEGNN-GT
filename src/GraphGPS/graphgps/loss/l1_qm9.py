import torch.nn as nn
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_loss


@register_loss('l1_qm9')
def l1_losses(pred, true):
    '''
    This is a l1 loss function for predicting E_HOMO, E_LUMO, E_L-H with qm9 dataset.
    Which has the following form:
        Loss = 1/3 * (l1(pred[:,0], true[:,0]) + \
                      l1(pred[:,1], true[:,1]) + \
                      l1((pred[:,1]-pred[:,0], true[:,2]))
                      )

    pred, true are both n * 3 tensors

    The constain: E_L-H = E_LUMO - E_HOMO, is considered.
    '''
    if cfg.model.loss_fun == 'l1_qm9':
        weight = 1 # weight controling the constrain on pred[:,2] = pred[:,1] - pred[:,0]
        l1_loss = nn.L1Loss()
        loss  = l1_loss(pred[:,0], true[:,0])
        loss += l1_loss(pred[:,1], true[:,1])
        loss *= 1/2
        constrain = weight * (l1_loss(pred[:,2], (pred[:,1]-pred[:,0])) \
                           + l1_loss((pred[:,1]-pred[:,0]), true[:,2]) \
                            )
        loss += constrain
        # loss *= 1/4

        return loss, pred
        
    elif cfg.model.loss_fun == 'smoothl1':
        l1_loss = nn.SmoothL1Loss()
        loss = l1_loss(pred, true)
        return loss, pred
