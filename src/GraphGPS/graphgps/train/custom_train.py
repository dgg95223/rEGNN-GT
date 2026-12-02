import logging
import time, os
import os.path as osp

import numpy as np
import torch
from torch_geometric.graphgym.checkpoint import load_ckpt, save_ckpt, clean_ckpt
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.loss import compute_loss
from torch_geometric.graphgym.register import register_train
from torch_geometric.graphgym.utils.epoch import is_eval_epoch, is_ckpt_epoch

from graphgps.loss.subtoken_prediction_loss import subtoken_cross_entropy
from graphgps.utils import cfg_to_dict, flatten_dict, make_wandb_name

def train_epoch(logger, loader, model, optimizer, scheduler, batch_accumulation):
    model.train()
    optimizer.zero_grad()
    time_start = time.time()
    for iter, batch in enumerate(loader):
        batch.split = 'train'
        batch.to(torch.device(cfg.accelerator))
        # print('custom_train.py debug the shape of batch.y: ', batch.y.shape)
        pred, true = model(batch)
        if cfg.dataset.name == 'ogbg-code2':
            loss, pred_score = subtoken_cross_entropy(pred, true)
            _true = true
            _pred = pred_score
        else:
            loss, pred_score = compute_loss(pred, true)
            # _true = true.detach().to('cpu', non_blocking=True)
            # _pred = pred_score.detach().to('cpu', non_blocking=True)
            _pred_score_log = pred_score.detach()
            _true_log = true

            if loader.dataset.target_norm is not None:
                _pred_score_log = loader.dataset.target_norm.inverse_transform(_pred_score_log)
                _true_log = loader.dataset.target_norm.inverse_transform(_true_log)

            _true = _true_log.detach().to('cpu', non_blocking=True)
            _pred = _pred_score_log.detach().to('cpu', non_blocking=True)
        loss.backward()

        # Parameters update after accumulating gradients for given num. batches.
        if ((iter + 1) % batch_accumulation == 0) or (iter + 1 == len(loader)):
            if cfg.optim.clip_grad_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               cfg.optim.clip_grad_norm_value)
            optimizer.step()
            optimizer.zero_grad()
            
        # match the shape of '_pred' with '_true' to make sure no index mismatch in update_stats
        _pred = _pred.view_as(_true)
        logger.update_stats(true=_true,
                            pred=_pred,
                            loss=loss.detach().cpu().item(),
                            lr=scheduler.get_last_lr()[0],
                            time_used=time.time() - time_start,
                            params=cfg.params,
                            dataset_name=cfg.dataset.name)
        time_start = time.time()


@torch.no_grad()
def eval_epoch(logger, loader, model, split='val'):
    model.eval()
    time_start = time.time()
    for batch in loader:
        batch.split = split
        batch.to(torch.device(cfg.accelerator))
        if cfg.gnn.head == 'inductive_edge':
            pred, true, extra_stats = model(batch)
        else:
            pred, true = model(batch)
            extra_stats = {}

        # Target normalization
        if loader.dataset.target_norm is not None:
            pred = loader.dataset.target_norm.inverse_transform(pred)
            true = loader.dataset.target_norm.inverse_transform(true)

        if cfg.dataset.name == 'ogbg-code2':
            loss, pred_score = subtoken_cross_entropy(pred, true)
            _true = true
            _pred = pred_score
        else:
            loss, pred_score = compute_loss(pred, true)
            _true = true.detach().to('cpu', non_blocking=True)
            _pred = pred_score.detach().to('cpu', non_blocking=True)

        # match the shape of '_pred' with '_true' to make sure no index mismatch in update_stats
        _pred = _pred.view_as(_true)

        logger.update_stats(true=_true,
                            pred=_pred,
                            loss=loss.detach().cpu().item(),
                            lr=0, time_used=time.time() - time_start,
                            params=cfg.params,
                            dataset_name=cfg.dataset.name,
                            **extra_stats)
        time_start = time.time()

@torch.no_grad()
def infer_epoch(logger, loader, model, split='val'):
    model.eval()
    time_start = time.time()
    for batch in loader:
        batch.split = split
        batch.to(torch.device(cfg.accelerator))
        if cfg.gnn.head == 'inductive_edge':
            pred, true, extra_stats = model(batch)
            mol_name = None
        else:
            pred, true = model(batch)
            # add index to each data point
            mol_name = batch.name
            extra_stats = {}

        # Target inverse normalization
        if loader.dataset.target_norm is not None:
            pred = loader.dataset.target_norm.inverse_transform(pred)
            true = loader.dataset.target_norm.inverse_transform(true)

        # match the shape of 'true' with 'pred' to make sure 'true' is always 2-D for dumping results
        true = true.view_as(pred)

        if cfg.dataset.name == 'ogbg-code2':
            loss, pred_score = subtoken_cross_entropy(pred, true)
            _true = true
            _pred = pred_score
        elif cfg.dataset.name in ['QM9','QM9_extend','Chromophore','CSD']: # do inference on the QM9 targets separately
            loss, pred_score = compute_loss(pred, true)
            # if (cfg.train.dump_file is True) and (split != 'train'): # dump results other than training
            if (cfg.train.dump_file is True): # dump results for all data
                out_path = logger.out_dir + '/results.csv'
                with open(out_path,'a+') as out:
                    for idx in range(pred.shape[0]):
                        pred_write, true_write= f'{mol_name[idx]},', ''
                        for prop in pred[idx]:
                            pred_write += '%8.5f,'%prop
                        for prop in true[idx]:
                            true_write += ',%8.5f'%prop

                        out.write(pred_write+true_write+'\n')
            
            _true = true.detach().to('cpu', non_blocking=True)
            _pred = pred_score.detach().to('cpu', non_blocking=True)
        else:
            loss, pred_score = compute_loss(pred, true)
            _true = true.detach().to('cpu', non_blocking=True)
            _pred = pred_score.detach().to('cpu', non_blocking=True)
        # match the shape of '_pred' with '_true' to make sure no index mismatch in update_stats
        _pred = _pred.view_as(_true)

        logger.update_stats(true=_true,
                            pred=_pred,
                            loss=loss.detach().cpu().item(),
                            lr=0, time_used=time.time() - time_start,
                            params=cfg.params,
                            dataset_name=cfg.dataset.name,
                            **extra_stats)
        time_start = time.time()



@register_train('custom')
def custom_train(loggers, loaders, model, optimizer, scheduler):
    """
    Customized training pipeline.

    Args:
        loggers: List of loggers
        loaders: List of loaders
        model: GNN model
        optimizer: PyTorch optimizer
        scheduler: PyTorch learning rate scheduler

    """
    start_epoch = 0
    if cfg.train.auto_resume:
        start_epoch = load_ckpt(model, optimizer, scheduler,
                                cfg.train.epoch_resume)
    if start_epoch == cfg.optim.max_epoch:
        logging.info('Checkpoint found, Task already done')
    else:
        logging.info('Start from epoch %s', start_epoch)

    if cfg.wandb.use:
        try:
            import wandb
        except:
            raise ImportError('WandB is not installed.')
        if cfg.wandb.name == '':
            wandb_name = make_wandb_name(cfg)
        else:
            wandb_name = cfg.wandb.name
        run = wandb.init(entity=cfg.wandb.entity, project=cfg.wandb.project,
                         name=wandb_name)
        run.config.update(cfg_to_dict(cfg))

    num_splits = len(loggers)
    split_names = ['val', 'test']
    full_epoch_times = []
    perf = [[] for _ in range(num_splits)]
    for cur_epoch in range(start_epoch, cfg.optim.max_epoch):
        start_time = time.perf_counter()
        train_epoch(loggers[0], loaders[0], model, optimizer, scheduler,
                    cfg.optim.batch_accumulation)
        perf[0].append(loggers[0].write_epoch(cur_epoch))

        if is_eval_epoch(cur_epoch):
            for i in range(1, num_splits):
                eval_epoch(loggers[i], loaders[i], model,
                           split=split_names[i - 1])
                perf[i].append(loggers[i].write_epoch(cur_epoch))
        else:
            for i in range(1, num_splits):
                perf[i].append(perf[i][-1])

        val_perf = perf[1]
        if cfg.optim.scheduler == 'reduce_on_plateau':
            scheduler.step(val_perf[-1]['loss'])
        else:
            scheduler.step()
        full_epoch_times.append(time.perf_counter() - start_time)
        # Checkpoint with regular frequency (if enabled).
        if cfg.train.enable_ckpt and not cfg.train.ckpt_best \
                and is_ckpt_epoch(cur_epoch):
            save_ckpt(model, optimizer, scheduler, cur_epoch)

        if cfg.wandb.use:
            run.log(flatten_dict(perf), step=cur_epoch)

        # Log current best stats on eval epoch.
        if is_eval_epoch(cur_epoch):
            best_epoch = np.array([vp['loss'] for vp in val_perf]).argmin()
            best_train = best_val = best_test = ""
            if cfg.metric_best != 'auto':
                # Select again based on val perf of `cfg.metric_best`.
                m = cfg.metric_best
                best_epoch = getattr(np.array([vp[m] for vp in val_perf]),
                                     cfg.metric_agg)()
                if m in perf[0][best_epoch]:
                    best_train = f"train_{m}: {perf[0][best_epoch][m]:.4f}"
                else:
                    # Note: For some datasets it is too expensive to compute
                    # the main metric on the training set.
                    best_train = f"train_{m}: {0:.4f}"
                best_val = f"val_{m}: {perf[1][best_epoch][m]:.4f}"
                best_test = f"test_{m}: {perf[2][best_epoch][m]:.4f}"

                if cfg.wandb.use:
                    bstats = {"best/epoch": best_epoch}
                    for i, s in enumerate(['train', 'val', 'test']):
                        bstats[f"best/{s}_loss"] = perf[i][best_epoch]['loss']
                        if m in perf[i][best_epoch]:
                            bstats[f"best/{s}_{m}"] = perf[i][best_epoch][m]
                            run.summary[f"best_{s}_perf"] = \
                                perf[i][best_epoch][m]
                        for x in ['hits@1', 'hits@3', 'hits@10', 'mrr']:
                            if x in perf[i][best_epoch]:
                                bstats[f"best/{s}_{x}"] = perf[i][best_epoch][x]
                    run.log(bstats, step=cur_epoch)
                    run.summary["full_epoch_time_avg"] = np.mean(full_epoch_times)
                    run.summary["full_epoch_time_sum"] = np.sum(full_epoch_times)
            # Checkpoint the best epoch params (if enabled).
            if cfg.train.enable_ckpt and cfg.train.ckpt_best and \
                    best_epoch == cur_epoch:
                save_ckpt(model, optimizer, scheduler, cur_epoch)
                if cfg.train.ckpt_clean:  # Delete old ckpt each time.
                    clean_ckpt()
            logging.info(
                f"> Epoch {cur_epoch}: took {full_epoch_times[-1]:.1f}s "
                f"(avg {np.mean(full_epoch_times):.1f}s) | "
                f"Best so far: epoch {best_epoch}\t"
                f"train_loss: {perf[0][best_epoch]['loss']:.4f} {best_train}\t"
                f"val_loss: {perf[1][best_epoch]['loss']:.4f} {best_val}\t"
                f"test_loss: {perf[2][best_epoch]['loss']:.4f} {best_test}"
            )
            if hasattr(model, 'trf_layers'):
                # Log SAN's gamma parameter values if they are trainable.
                for li, gtl in enumerate(model.trf_layers):
                    if torch.is_tensor(gtl.attention.gamma) and \
                            gtl.attention.gamma.requires_grad:
                        logging.info(f"    {gtl.__class__.__name__} {li}: "
                                     f"gamma={gtl.attention.gamma.item()}")
    logging.info(f"Avg time per epoch: {np.mean(full_epoch_times):.2f}s")
    logging.info(f"Total train loop time: {np.sum(full_epoch_times) / 3600:.2f}h")
    for logger in loggers:
        logger.close()
    if cfg.train.ckpt_clean:
        clean_ckpt()
    # close wandb
    if cfg.wandb.use:
        run.finish()
        run = None

    logging.info('Task done, results saved in %s', cfg.run_dir)


@register_train('inference-only')
def inference_only(loggers, loaders, model, optimizer=None, scheduler=None):
    """
    Customized pipeline to run inference only.

    Args:
        loggers: List of loggers
        loaders: List of loaders
        model: GNN model
        optimizer: Unused, exists just for API compatibility
        scheduler: Unused, exists just for API compatibility
    """
    num_splits = len(loggers)
    split_names = ['train', 'val', 'test']
    perf = [[] for _ in range(num_splits)]
    cur_epoch = 0
    start_time = time.perf_counter()

    for i in range(0, num_splits):
        eval_epoch(loggers[i], loaders[i], model,
                   split=split_names[i])
        perf[i].append(loggers[i].write_epoch(cur_epoch))

    best_epoch = 0
    best_train = best_val = best_test = ""
    if cfg.metric_best != 'auto':
        # Select again based on val perf of `cfg.metric_best`.
        m = cfg.metric_best
        if m in perf[0][best_epoch]:
            best_train = f"train_{m}: {perf[0][best_epoch][m]:.4f}"
        else:
            # Note: For some datasets it is too expensive to compute
            # the main metric on the training set.
            best_train = f"train_{m}: {0:.4f}"
        best_val = f"val_{m}: {perf[1][best_epoch][m]:.4f}"
        best_test = f"test_{m}: {perf[2][best_epoch][m]:.4f}"

    logging.info(
        f"> Inference | "
        f"train_loss: {perf[0][best_epoch]['loss']:.4f} {best_train}\t"
        f"val_loss: {perf[1][best_epoch]['loss']:.4f} {best_val}\t"
        f"test_loss: {perf[2][best_epoch]['loss']:.4f} {best_test}"
    )
    logging.info(f'Done! took: {time.perf_counter() - start_time:.2f}s')
    for logger in loggers:
        logger.close()


@register_train('PCQM4Mv2-inference')
def ogblsc_inference(loggers, loaders, model, optimizer=None, scheduler=None):
    """
    Customized pipeline to run inference on OGB-LSC PCQM4Mv2.

    Args:
        loggers: Unused, exists just for API compatibility
        loaders: List of loaders
        model: GNN model
        optimizer: Unused, exists just for API compatibility
        scheduler: Unused, exists just for API compatibility
    """
    from ogb.lsc import PCQM4Mv2Evaluator
    evaluator = PCQM4Mv2Evaluator()

    num_splits = 3
    split_names = ['valid', 'test-dev', 'test-challenge']
    assert len(loaders) == num_splits, "Expecting 3 particular splits."

    # Check PCQM4Mv2 prediction targets.
    logging.info(f"0 ({split_names[0]}): {len(loaders[0].dataset)}")
    assert(all([not torch.isnan(d.y)[0] for d in loaders[0].dataset]))
    logging.info(f"1 ({split_names[1]}): {len(loaders[1].dataset)}")
    assert(all([torch.isnan(d.y)[0] for d in loaders[1].dataset]))
    logging.info(f"2 ({split_names[2]}): {len(loaders[2].dataset)}")
    assert(all([torch.isnan(d.y)[0] for d in loaders[2].dataset]))

    model.eval()
    for i in range(num_splits):
        all_true = []
        all_pred = []
        for batch in loaders[i]:
            batch.to(torch.device(cfg.accelerator))
            pred, true = model(batch)
            all_true.append(true.detach().to('cpu', non_blocking=True))
            all_pred.append(pred.detach().to('cpu', non_blocking=True))
        all_true, all_pred = torch.cat(all_true), torch.cat(all_pred)

        if i == 0:
            input_dict = {'y_pred': all_pred.squeeze(),
                          'y_true': all_true.squeeze()}
            result_dict = evaluator.eval(input_dict)
            logging.info(f"{split_names[i]}: MAE = {result_dict['mae']}")  # Get MAE.
        else:
            input_dict = {'y_pred': all_pred.squeeze()}
            evaluator.save_test_submission(input_dict=input_dict,
                                           dir_path=cfg.run_dir,
                                           mode=split_names[i])

@register_train('log-attn-weights')
def log_attn_weights(loggers, loaders, model, optimizer=None, scheduler=None):
    """
    Customized pipeline to inference on the test set and log the attention
    weights in Transformer modules.

    Args:
        loggers: Unused, exists just for API compatibility
        loaders: List of loaders
        model (torch.nn.Module): GNN model
        optimizer: Unused, exists just for API compatibility
        scheduler: Unused, exists just for API compatibility
    """
    import os.path as osp
    from torch_geometric.loader.dataloader import DataLoader
    from graphgps.utils import unbatch, unbatch_edge_index

    start_time = time.perf_counter()

    # The last loader is a test set.
    l = loaders[-1]
    # To get a random sample, create a new loader that shuffles the test set.
    loader = DataLoader(l.dataset, batch_size=l.batch_size,
                        shuffle=True, num_workers=0)

    output = []
    # batch = next(iter(loader))  # Run one random batch.
    for b_index, batch in enumerate(loader):
        bsize = batch.batch.max().item() + 1  # Batch size.
        if len(output) >= 128:
            break
        print(f">> Batch {b_index}:")

        X_orig = unbatch(batch.x.cpu(), batch.batch.cpu())
        batch.to(torch.device(cfg.accelerator))
        model.eval()
        model(batch)

        # Unbatch to individual graphs.
        X = unbatch(batch.x.cpu(), batch.batch.cpu())
        edge_indices = unbatch_edge_index(batch.edge_index.cpu(),
                                          batch.batch.cpu())
        graphs = []
        for i in range(bsize):
            graphs.append({'num_nodes': len(X[i]),
                           'x_orig': X_orig[i],
                           'x_final': X[i],
                           'edge_index': edge_indices[i],
                           'attn_weights': []  # List with attn weights in layers from 0 to L-1.
                           })

        # Iterate through GPS layers and pull out stored attn weights.
        for l_i, (name, module) in enumerate(model.model.layers.named_children()):
            if hasattr(module, 'attn_weights'):
                print(l_i, name, module.attn_weights.shape)
                for g_i in range(bsize):
                    # Clip to the number of nodes in this graph.
                    # num_nodes = graphs[g_i]['num_nodes']
                    # aw = module.attn_weights[g_i, :num_nodes, :num_nodes]
                    aw = module.attn_weights[g_i]
                    graphs[g_i]['attn_weights'].append(aw.cpu())
        output += graphs

    logging.info(
        f"[*] Collected a total of {len(output)} graphs and their "
        f"attention weights for {len(output[0]['attn_weights'])} layers.")

    # Save the graphs and their attention stats.
    save_file = osp.join(cfg.run_dir, 'graph_attn_stats.pt')
    logging.info(f"Saving to file: {save_file}")
    torch.save(output, save_file)

    logging.info(f'Done! took: {time.perf_counter() - start_time:.2f}s')

@register_train('qm9-inference')
def inference_only(loggers, loaders, model, optimizer=None, scheduler=None):
    """
    Customized pipeline to run inference only.

    Args:
        loggers: List of loggers
        loaders: List of loaders
        model: GNN model
        optimizer: Unused, exists just for API compatibility
        scheduler: Unused, exists just for API compatibility
    """
    num_splits = len(loggers)
    split_names = ['train', 'val', 'test']
    perf = [[] for _ in range(num_splits)]
    cur_epoch = 0
    start_time = time.perf_counter()
    if cfg.dataset.name == 'QM9':
        prop_list_ = ['mae_E_HOMO', 'mae_E_LUMO', 'mae_E_L-H']
    elif cfg.dataset.name in ['QM9_extend', 'Chromophore','CSD']:
        prop_list_ = ['mae_E_HOMO', 'mae_E_LUMO', 'mae_E_GS_tot', 
                'mae_E_S1_tot', 'mae_E_T1_tot', 'mae_E_S1', 'mae_E_T1']
    prop_list  = [prop_list_[i] for i in cfg.dataset.target]
    # print('debug: using qm9-inference')

    for i in range(0, num_splits):
        # print('check', cfg.train.dump_file , (split_names[i] != 'train'))
        # if (cfg.train.dump_file is True) and (split_names[i] != 'train'):
        if (cfg.train.dump_file is True):
            out_path = loggers[i].out_dir + '/results.csv'
            logging.info('> Dumping the results of %s to %s'%(split_names[i], out_path))

        infer_epoch(loggers[i], loaders[i], model,
                   split=split_names[i])
        perf[i].append(loggers[i].write_epoch(cur_epoch))

    best_epoch = 0
    best_train = best_val = best_test = ""
    if cfg.metric_best != 'auto':
        # Select again based on val perf of `cfg.metric_best`.
        m = cfg.metric_best
        if m in perf[0][best_epoch]:
            best_train = f"train_{m}: {perf[0][best_epoch][m]:.4f}"
        else:
            # Note: For some datasets it is too expensive to compute
            # the main metric on the training set.
            best_train = f"train_{m}: {0:.4f}"
        best_val = f"val_{m}: {perf[1][best_epoch][m]:.4f}"
        best_test = f"test_{m}: {perf[2][best_epoch][m]:.4f}"

    for i in range(len(prop_list)):

        logging.info(
            f"> Inference {prop_list[i][4:]:6s} | "
            f"train_MAE: {perf[0][best_epoch][prop_list[i]]:.4f} \t"
            f"val_MAE: {perf[1][best_epoch][prop_list[i]]:.4f} \t"
            f"test_MAE: {perf[2][best_epoch][prop_list[i]]:.4f} "
        
        )
    logging.info(
        f"> Inference Total  | "
        f"train_MAE: {perf[0][best_epoch]['mae']:.4f} \t"
        f"val_MAE: {perf[1][best_epoch]['mae']:.4f} \t"
        f"test_MAE: {perf[2][best_epoch]['mae']:.4f}"
    )

    logging.info(f'Done! took: {time.perf_counter() - start_time:.2f}s')
    for logger in loggers:
        logger.close()

# t-SNE module starts hereimport logging
def extract_latent_features(model, loader, device):
    """
    Universally extracts latent graph embeddings, inverse-normalized targets, 
    and molecular names without ANY task-specific chemical logic.
    """
    import torch
    import numpy as np
    from tqdm import tqdm
    from torch_geometric.nn import global_mean_pool, global_add_pool, global_max_pool

    graph_embeddings = []
    all_targets = []
    all_names = []

    # Case A: If hooked directly to a Linear layer (takes standard Tensors)
    def hook_fn_tensor(module, inp, out):
        graph_embeddings.append(inp[0].detach().cpu().numpy())

    # Case B: If hooked to post_mp (takes PyG Batch objects)
    def hook_fn_batch(module, inp, out):
        batch = inp[0]
        node_emb = batch.x
        batch_idx = batch.batch
        
        # Manually pool node embeddings to graph embeddings based on config
        pool_type = cfg.model.graph_pooling
        if pool_type in ['add', 'sum']:
            graph_emb = global_add_pool(node_emb, batch_idx)
        elif pool_type == 'max':
            graph_emb = global_max_pool(node_emb, batch_idx)
        else:
            graph_emb = global_mean_pool(node_emb, batch_idx)
            
        graph_embeddings.append(graph_emb.detach().cpu().numpy())

    # Attempt to attach to the first Linear layer of the prediction head
    try:
        handle = model.post_mp.layer_post_mp.model[0].register_forward_hook(hook_fn_tensor)
        logging.info("[*] Hook attached to model.post_mp.layer_post_mp.model[0]")
    except AttributeError:
        # Fallback to the entire post_mp module
        handle = model.post_mp.register_forward_hook(hook_fn_batch)
        logging.info("[*] Hook attached to model.post_mp (using manual pooling)")

    # --- Inference Loop ---
    with torch.no_grad():
        for batch in tqdm(loader, desc="Extracting Features"):
            batch_device = batch.to(device)
            
            # Forward pass matching your standard infer_epoch
            if cfg.gnn.head == 'inductive_edge':
                pred, true, _ = model(batch_device)
            else:
                pred, true = model(batch_device)

            # Strict Target Inverse Normalization
            if hasattr(loader.dataset, 'target_norm') and loader.dataset.target_norm is not None:
                true = loader.dataset.target_norm.inverse_transform(true)
            
            # Ensure shape consistency
            true = true.view_as(pred)
            all_targets.append(true.detach().cpu().numpy())

            # Extract molecule names for exact ID tracking (Zero VRAM/CPU blocking)
            if hasattr(batch_device, 'name'):
                names = batch_device.name
                if isinstance(names, torch.Tensor):
                    names = names.cpu().numpy().astype(str).tolist()
                elif isinstance(names, list):
                    names = [str(n) for n in names]
                all_names.extend(names)

    handle.remove()
    
    X_features = np.concatenate(graph_embeddings, axis=0)
    Y_targets = np.concatenate(all_targets, axis=0)
    
    logging.info(f"[*] Extraction complete. Latent shape: {X_features.shape}, Targets shape: {Y_targets.shape}")
    return X_features, Y_targets, all_names

# ==============================================================================
# Module 2: t-SNE Dimensionality Reduction Engine (With Spatial Normalization)
# ==============================================================================
def compute_tsne(X_features):
    """
    Computes the 2D t-SNE projection and normalizes the coordinates to a standard 
    [-1, 1] interval to enable rigorous cross-model topological comparisons.
    """
    import pandas as pd
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import MinMaxScaler
    import umap

    logging.info("[*] Computing t-SNE reduction (this may take a minute)...")
    # t-SNE 降维
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,          # 类似 perplexity
        min_dist=0.1,
        random_state=42
    )

    X_tsne_raw = reducer.fit_transform(X_features)
    # tsne = TSNE(n_components=2, perplexity=40, random_state=42, init='pca')
    # X_tsne_raw = tsne.fit_transform(X_features)

    # 🌟 核心升级：将 t-SNE 的无意义绝对坐标强制归一化到 [-1, 1] 空间
    # scaler = MinMaxScaler(feature_range=(-1, 1))
    # X_tsne_norm = scaler.fit_transform(X_tsne_raw)

    df_tsne = pd.DataFrame({
        't-SNE 1': X_tsne_raw[:, 0],
        't-SNE 2': X_tsne_raw[:, 1]
    })
    print('x range: ', min(df_tsne['t-SNE 1']), max(df_tsne['t-SNE 1']))
    print('y range: ', min(df_tsne['t-SNE 2']), max(df_tsne['t-SNE 2']))
    
    return df_tsne


# ==============================================================================
# Module 3: Publication-Grade Rendering Engine (With Colorimetric Anchoring)
# ==============================================================================
def render_tsne_plot(df, hue_data, cbar_label, save_dir, filename, is_categorical=False):
    """
    Dynamically renders high-quality scatter plots with strictly bounded axes 
    and anchored colormaps for exact cross-model visual comparisons.
    """
    import os
    import numpy as np
    import seaborn as sns
    import matplotlib.pyplot as plt
    import logging

    df = df.copy()
    df['Target'] = hue_data
    
    logging.info(f"[*] Rendering normalized plot: {filename}...")
    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 12,
        'axes.linewidth': 1.2,
        'axes.edgecolor': '#333333',
        'figure.dpi': 300
    })

    fig, ax = plt.subplots(figsize=(7, 5.5))

    if is_categorical:
        # 离散分类配色
        custom_palette = {"Conjugated (Aromatic)": "#E64B35", "Non-Conjugated": "#4DBBD5", "Unknown": "#CCCCCC"}
        sns.scatterplot(
            data=df, x='t-SNE 1', y='t-SNE 2', hue='Target',
            palette=custom_palette, s=20, alpha=0.75, edgecolor='none', ax=ax
        )
        ax.legend(title='Chemical Substructure', title_fontsize=12, fontsize=11, 
                  loc='best', frameon=True, framealpha=0.9, edgecolor='#333333')
    else:
        # 🌟 核心升级：动态截断色标，避免少数离群点导致颜色发灰，并锚定绝对色域
        vmin = np.percentile(df['Target'], 2)  # 取下 2% 分位数
        vmax = np.percentile(df['Target'], 98) # 取上 98% 分位数
        
        scatter = ax.scatter(
            df['t-SNE 1'], df['t-SNE 2'], c=df['Target'], 
            cmap='coolwarm', s=15, alpha=0.85, edgecolors='none',
            vmin=vmin, vmax=vmax  # 强制锁死色域
        )
        cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
        cbar.set_label(cbar_label, fontsize=14, fontweight='bold', labelpad=10)
        cbar.ax.tick_params(labelsize=11)

    # 🌟 核心升级：严格锁死 X 轴和 Y 轴的画幅为 [-1.1, 1.1]，确保跨模型对比时视口尺寸绝对一致
    # ax.set_xlim(-80, 230)
    # ax.set_ylim(-70, 120)

    # 坐标轴美化
    ax.set_xlabel('t-SNE 1', fontsize=14, fontweight='bold')
    ax.set_ylabel('t-SNE 2', fontsize=14, fontweight='bold')
    ax.set_title('Latent Space Topologies', fontsize=15, fontweight='bold', pad=15)
    
    # 隐藏无物理意义的坐标刻度数字，保持图面高级感
    ax.set_xticks([])
    ax.set_yticks([])
    sns.despine(ax=ax)

    # 保存图片
    os.makedirs(save_dir, exist_ok=True)
    save_path_png = os.path.join(save_dir, f"{filename}.png")
    save_path_pdf = os.path.join(save_dir, f"{filename}.pdf")
    
    plt.tight_layout()
    plt.savefig(save_path_png, bbox_inches='tight')
    plt.savefig(save_path_pdf, bbox_inches='tight')
    plt.close()

    logging.info(f"[*] Successfully saved bounded plot to: {save_path_png}")

@register_train('plot-tsne-property')
def plot_tsne_properties(loggers, loaders, model, optimizer=None, scheduler=None):
    """
    Pipeline 1: Generates individual t-SNE plots for every target property 
    in the multi-target learning manifold.
    """
    import re
    
    # Target formatting configuration
    target_names = [
        r"$E_{\rm HOMO}$ (eV)", r"$E_{\rm LUMO}$ (eV)", 
        r"$E_{\rm GS,tot}$ (eV)", r"$E_{\rm S_1,tot}$ (eV)", r"$E_{\rm T_1,tot}$ (eV)", 
        r"$E_{\rm S_1}$ (eV)", r"$E_{\rm T_1}$ (eV)"
    ]
    
    device = torch.device(cfg.accelerator)
    loader = loaders[-1]  # Use test set loader
    model.eval()

    X_feats, Y_targets, _ = extract_latent_features(model, loader, device)
    df_tsne = compute_tsne(X_feats)
    
    save_dir = osp.join(cfg.run_dir, "visualizations")
    num_targets_available = Y_targets.shape[1]
    
    # Render all available target properties dynamically
    for idx in range(min(len(target_names), num_targets_available)):
        prop_vals = Y_targets[:, idx]
        # Clean filename strings (e.g., "$E_{\rm HOMO}$ (eV)" -> "EHOMO")
        raw = ''.join(target_names[idx].split()[0:2])
        clean_name = re.sub(r'[^a-zA-Z0-9]', '', raw).replace('rm','')  
        
        render_tsne_plot(
            df=df_tsne, 
            hue_data=prop_vals, 
            cbar_label=target_names[idx], 
            save_dir=save_dir, 
            filename=f"tsne_{clean_name}", 
            is_categorical=False
        )

@register_train('plot-tsne-aromatic')
def plot_tsne_aromatic(loggers, loaders, model, optimizer=None, scheduler=None):
    """
    Pipeline 2: Generates a single categorical t-SNE plot to analyze 
    conjugated vs. non-conjugated topological separation via look-up table.
    """
 
    device = torch.device(cfg.accelerator)
    loader = loaders[-1]  
    dataset = loader.dataset  # Raw dataset for look-up
    model.eval()

    # 1. High-speed feature extraction
    X_feats, _, extracted_names = extract_latent_features(model, loader, device)
    
    # 2. Look-up table construction for chemical topologies (Decoupled logic)
    logging.info("[*] Mapping chemical topologies from the original dataset...")
    
    def is_aromatic(data):
        return 3 in data.edge_attr

    name_to_label = {}
    for data in dataset:
        name_str = str(data.name) if not isinstance(data.name, list) else str(data.name[0])
        label = "Conjugated (Aromatic)" if is_aromatic(data) else "Non-Conjugated"
        name_to_label[name_str] = label

    # Align labels strictly using the extracted identifiers
    Y_aromatic = np.array([name_to_label.get(str(n), "Unknown") for n in extracted_names])

    # 3. Projection and rendering
    df_tsne = compute_tsne(X_feats)
    save_dir = osp.join(cfg.run_dir, "visualizations")
    
    render_tsne_plot(
        df=df_tsne, 
        hue_data=Y_aromatic, 
        cbar_label=None, 
        save_dir=save_dir, 
        filename="tsne_conjugation_clustering", 
        is_categorical=True
    )

## ==============================================================================
# Pipeline 3: Molecular Size (Max Pairwise Distance) t-SNE Plotter
# ==============================================================================
@register_train('plot-tsne-molsize')
def plot_tsne_molsize(loggers, loaders, model, optimizer=None, scheduler=None):
    """
    绘制以“分子最大空间跨度 (Maximum Interatomic Distance)”着色的 t-SNE 图。
    """

    target_name = r"Max Spatial Distance ($\mathrm{\AA}$)"
    
    device = torch.device(cfg.accelerator)
    loader = loaders[-1]
    dataset = loader.dataset  # 获取原始未 batch 化的数据集
    model.eval()

    # 1. 极速提取基础特征
    X_feats, _, extracted_names = extract_latent_features(model, loader, device)
    
    # 2. 查表法：计算原数据集中每个分子的最大跨度
    logging.info("[*] Computing maximum spatial distances from the dataset...")
    name_to_size = {}
    for data in dataset:
        name_str = str(data.name) if not isinstance(data.name, list) else str(data.name[0])
        pos = data.pos
        if pos is not None and pos.size(0) > 1:
            # 计算所有原子间的成对欧氏距离，取最大值
            max_dist = torch.pdist(pos).max().item()
        else:
            max_dist = 0.0
        name_to_size[name_str] = max_dist

    # 通过 extracted_names 严格对齐数据
    extracted_sizes = np.array([name_to_size.get(str(n), 0.0) for n in extracted_names])

    # 3. 计算 t-SNE 并绘图
    df_tsne = compute_tsne(X_feats)
    
    save_dir = osp.join(cfg.run_dir, "visualizations")
    render_tsne_plot(
        df=df_tsne, 
        hue_data=extracted_sizes, 
        cbar_label=target_name, 
        save_dir=save_dir, 
        filename="tsne_molecular_size", 
        is_categorical=False
    )


# ==============================================================================
# Pipeline 4: Conjugation Length (Topological via RDKit) t-SNE Plotter
# ==============================================================================
@register_train('plot-tsne-conj')
def plot_tsne_conjugation(loggers, loaders, model, optimizer=None, scheduler=None):
    """
    绘制以“最大共轭网络长度 (Max Conjugated System Size)”着色的 t-SNE 图。
    严格基于 SMILES 通过 RDKit 的图拓扑计算。
    """

    from rdkit import Chem
    import networkx as nx
    from tqdm import tqdm

    target_name = "Max Conjugation Length (Atoms)"

    def get_max_conjugation_length(smiles):
        """辅助函数：通过 RDKit 获取分子中最大的连续共轭原子数"""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: 
            return 0
        
        # 1. 找出所有具有共轭属性的原子
        conjugated_atoms = {atom.GetIdx() for atom in mol.GetAtoms() if atom.GetIsConjugated()}
        if not conjugated_atoms: 
            return 0
        
        # 2. 构建共轭子图
        G = nx.Graph()
        for bond in mol.GetBonds():
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if u in conjugated_atoms and v in conjugated_atoms and bond.GetIsConjugated():
                G.add_edge(u, v)
                
        if len(G.nodes) == 0: 
            return 1
        
        # 3. 寻找最大连通子图
        largest_cc = max(nx.connected_components(G), key=len)
        return len(largest_cc)

    device = torch.device(cfg.accelerator)
    loader = loaders[-1]
    dataset = loader.dataset
    model.eval()

    # 1. 极速提取基础特征
    X_feats, _, extracted_names = extract_latent_features(model, loader, device)
    
    # 2. 查表法：利用 RDKit 在 CPU 上解析共轭长度
    logging.info("[*] Extracting conjugation lengths via RDKit from SMILES...")
    name_to_conj = {}
    for data in tqdm(dataset, desc="RDKit Parsing"):
        name_str = str(data.name) if not isinstance(data.name, list) else str(data.name[0])
        
        # 兼容 PyG 的 attributes 命名
        try:
            smiles_str = data.smiles[0] if isinstance(data.smiles, list) else str(data.smiles)
        except AttributeError:
            logging.error("Dataset does not contain 'smiles' attribute!")
            return
            
        name_to_conj[name_str] = get_max_conjugation_length(smiles_str)

    # 严格对齐
    extracted_conj = np.array([name_to_conj.get(str(n), 0.0) for n in extracted_names])

    # 3. 计算 t-SNE 并绘图
    df_tsne = compute_tsne(X_feats)
    
    save_dir = osp.join(cfg.run_dir, "visualizations")
    render_tsne_plot(
        df=df_tsne, 
        hue_data=extracted_conj, 
        cbar_label=target_name, 
        save_dir=save_dir, 
        filename="tsne_conjugation_length", 
        is_categorical=False
    )