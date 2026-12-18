import torch
import argparse
import random
from datetime import datetime
from types import SimpleNamespace
import os
from utils import split_dataset, load_dill, rmse, rmse_dim, PolyLR, save_model
from model_mb import IceSheetModel_Multibranch_ablation1
from torch_geometric.loader import DataLoader
from model_gt import STGRIT, GRIT
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, CosineAnnealingLR, ExponentialLR, StepLR, ReduceLROnPlateau

from accelerate import Accelerator
from accelerate.utils import set_seed, broadcast_object_list
from accelerate import DataLoaderConfiguration
from torch_geometric import seed_everything
from torch.utils.data import Subset

'''
Finetune 
'''

import torch.nn as nn
import math

def reset_linear(m, fanin_scale=1.0):
    if isinstance(m, nn.Linear):
        # Kaiming uniform for ReLU-like activations (you use hardswish)
        nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
        if m.bias is not None:
            nn.init.zeros_(m.bias)

def reset_temporal_proj(layer):
    # temporal_proj maps 5 -> 15; use Xavier (balanced) and small scale
    nn.init.xavier_uniform_(layer.weight, gain=1.0)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)

def reset_head(model, mode="small"):  # "last" or "small"
    with torch.no_grad():
        if mode == "last":
            reset_linear(model.lin3)
            reset_temporal_proj(model.temporal_proj)
        elif mode == "small":
            reset_temporal_proj(model.temporal_proj)
            reset_linear(model.lin1)
            reset_linear(model.lin2)
            reset_linear(model.lin3)
        else:
            raise ValueError("mode must be 'last' or 'small'")


def parse_args() -> argparse.Namespace:
    '''
    Get Command Line Arguments
    '''

    script_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description='Internal Ice Layer')
    parser.add_argument('--model', type=str, choices=['Ablation1', 'STGRIT', 'GRIT'], default='Ablation1', help='Model Name')
    parser.add_argument('--seed', type=int, default=42, help='Random Seed')
    parser.add_argument('--ft_ratio', type=float, default=1.0, help='Fraction of fully traced A1 training data to use (default 1.0)')
    parser.add_argument('--batch', type=int, default=1, help='Batch Size')
    parser.add_argument('--epoch', type=int, default=450, help='Epoch')
    parser.add_argument('--adaptive', default="False", help='Use Adaptive')
    parser.add_argument('--ablation', default="False", help='Ablation')
    parser.add_argument('--lr', type=float, default=0.01, help='Initial learning rate (default %(default)s)')
    parser.add_argument('--weight_decay', type=float, default=0.0001, help='Adam weight decay (default %(default)s)')
    parser.add_argument('--interval', type=int, default=75, help='StepLR interval if --schedulerargs is omitted (default %(default)s epochs)')
    parser.add_argument('--ratio', type=float, default=0.5, help='StepLR decay factor (default 0.5)')
    parser.add_argument('--featureablation', default='0000000', help="Feature Ablation")
    parser.add_argument('--input_dir', type=os.path.abspath,
                        help='Directory with 5to15_x3_A1 to A3 files (default: ../Converted/train_<seed>)')
    parser.add_argument('--output_dir', '--folder', type=os.path.abspath,
                        default=os.path.join(script_dir, 'result'),
                        help='Parent directory for timestamped runs (default: Downstream/result)')
    parser.add_argument('--ckpt', '--ckpt_path', type=os.path.abspath, required=True, metavar='FILE',
                        help='Path to pretrained weights (baseline uses model_0_epoch100.pt)')
    parser.add_argument('--ckpt_selection', metavar='EPOCH|Best',
                        help='Check the pretraining run and include its checkpoint in the run name')
    parser.add_argument('--scheduler', choices=['step', 'none', 'poly', 'cosine', 'warmup', 'exp', 'plateau'],
                        default='step', help='Learning rate scheduler (default step, use none for constant LR)')
    parser.add_argument('--schedulerargs', type=float, help='Scheduler argument, e.g. the number of epochs between StepLR decays')

    args = parser.parse_args()
    if not 0.0 < args.ft_ratio <= 1.0:
        parser.error('--ft_ratio must satisfy 0.0 < ft_ratio <= 1.0')
    if not os.path.isfile(args.ckpt):
        parser.error(f'No checkpoint file found at {args.ckpt}')
    if args.scheduler == 'poly' and args.schedulerargs is None:
        args.schedulerargs = 0.5
    if args.scheduler == 'step' and args.schedulerargs is None:
        args.schedulerargs = args.interval
    if args.scheduler in ('step', 'cosine', 'warmup', 'plateau'):
        minimum = 0 if args.scheduler == 'plateau' else 1
        if args.schedulerargs is None or not float(args.schedulerargs).is_integer() or args.schedulerargs < minimum:
            parser.error(f'--scheduler {args.scheduler} requires an integer --schedulerargs >= {minimum}')
    if args.input_dir is None:
        args.input_dir = os.path.join(os.path.dirname(script_dir), 'Converted', f'train_{args.seed}')
    # Opt in for named checkpoint comparisons. Legacy runs keep their original names.
    if args.ckpt_selection is not None:
        choice = args.ckpt_selection
        if choice.lower() == 'best':
            args.ckpt_selection = 'Best'
            expected = 'model_0.pt'
        elif choice.isdecimal():
            expected = f'model_0_epoch{choice}.pt'
        else:
            parser.error('--ckpt_selection must be a pretraining epoch index or Best')
        parent, filename = os.path.split(args.ckpt)
        prefix = f'Pretrain-{args.model}-seed{args.seed}-lr'
        if not os.path.basename(parent).startswith(prefix) or filename != expected:
            parser.error(f'Expected {prefix}*/{expected} for this model, seed and checkpoint selection')
        if os.path.basename(args.input_dir) != f'train_{args.seed}':
            parser.error(f'Expected the data folder train_{args.seed} for --seed {args.seed}')
    return args


def sample_training_subset(dataset, ratio, seed, dataset_name):
    if ratio == 1.0:
        return dataset

    n_total = len(dataset)
    if n_total == 0:
        raise ValueError("Training dataset is empty")

    n_selected = max(1, int(round(n_total * ratio)))
    rng = random.Random(f"{dataset_name}|{seed}|{ratio.hex()}")
    indices = sorted(rng.sample(range(n_total), n_selected))
    return Subset(dataset, indices)


def main():
    ###########
    #Set up the parameters
    ###########
    args_cml = parse_args() # Load CML arguments
    seed = args_cml.seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    seed_everything(seed)
    set_seed(seed)

    dataloader_config = DataLoaderConfiguration(use_seedable_sampler=True)
    accelerator = Accelerator(device_placement=True, step_scheduler_with_optimizer= False, dataloader_config = dataloader_config)
    accelerator.print("Args:", args_cml)
    device = accelerator.device

    #Create experiment arguments
    arg = SimpleNamespace()
    arg.FEATURE_ABLATION = args_cml.featureablation 
    arg.REMOVE_ALL_PHYSICAL_PARAMS = True
    arg.NODE_COUNT = 256 # Node counts in our graph
    arg.FEATURE_COUNT = 10 # Latitude, longitude, thickness and 7 physics parameters
    # How many layer thicknesses to predict.
    arg.LAYER_PREDICT_COUNT = 15
    # How many "feature layers" to use.
    arg.LAYER_FEATURE_COUNT = 5
    # Whether to predict deep-to-shallow (False) or shallow-to-deep (True)
    arg.PREDICT_HISTORIC = False

    arg.ADAPTIVE = args_cml.adaptive.lower() == 'true'

    # Which model to use.
    arg.USE_Ablation1 = False
    arg.USE_STGRIT = False
    arg.USE_GRIT = False

    if args_cml.model == 'Ablation1':
        arg.USE_Ablation1 = True
        accelerator.print("USE Ablation1 Model")

    elif args_cml.model == 'STGRIT':
        arg.USE_STGRIT = True
        accelerator.print("USE STGRIT Model")

    elif args_cml.model == 'GRIT':
        arg.USE_GRIT = True
        accelerator.print("USE GRIT Model")

    # The number of channels within each of the three linear layers in the model.
    arg.DIMENSIONALITIES = [ 256, 128, 64 ]

    # The initial learning rate for the model.
    arg.INITIAL_LEARNING_RATE = args_cml.lr
    # Whether or not to use a dynamic learning rate.
    arg.DYNAMIC_LEARNING_RATE = args_cml.scheduler != 'none'
    # How often (in epochs) to reduce the learning rate.
    arg.DYNAMIC_LEARNING_RATE_INTERVAL = args_cml.interval 
    # By what ratio to multiply the learning rate every DYNAMIC_LEARNING_RATE_INTERVAL epochs.
    arg.DYNAMIC_LEARNING_RATE_RATIO = args_cml.ratio 
    # Whether or not to run a physical parameter ablation study.
    # Each feature is marked as 1 (included) or 0 (excluded) in --featureablation.
    # The order of the features is as follows:
    # 1: Snow mass balance
    # 2: Average yearly surface temp
    # 3: Height change due to refreezing
    # 4: Height change due to melt
    # 5: Amount of snow pack
    # 6: Snow density
    # 7: Elevation
    #args.RUN_ABLATION_STUDY = args_cml.ablation #False
    #print(args_cml.ablation.lower(), type(args_cml.adaptive.lower()))
    arg.RUN_ABLATION_STUDY = args_cml.ablation.lower() == 'true'
    # Batch Size:
    arg.BATCH_SIZE = args_cml.batch
    # Epoch
    arg.epoch = args_cml.epoch
    ############ END HERE !

    arg.REMOVE_ALL_PHYSICAL_PARAMS = not arg.RUN_ABLATION_STUDY
    if arg.REMOVE_ALL_PHYSICAL_PARAMS:
        accelerator.print("Change Feature Counts")
        arg.FEATURE_COUNT = 3

    ############################
    #Step 1: Loading Whole Dataset
    ############################
    training_dataset = load_dill(os.path.join(args_cml.input_dir, "5to15_x3_A1.dill"))
    val_dataset = load_dill(os.path.join(args_cml.input_dir, "5to15_x3_A2.dill"))
    testing_dataset = load_dill(os.path.join(args_cml.input_dir, "5to15_x3_A3.dill"))
    accelerator.print("Dataset Loaded", len(training_dataset), len(val_dataset), len(testing_dataset))

    # Create one run directory shared by all processes.
    run_dir = None
    if accelerator.is_main_process:
        now = datetime.now()
        ckpt_tag = f"-ckpt{args_cml.ckpt_selection}" if args_cml.ckpt_selection else ""
        run_name = f"Finetune-{args_cml.model}-seed{seed}-lr{args_cml.lr}{ckpt_tag}-{now:%Y%m%d-%H%M%S}"
        run_dir = os.path.join(args_cml.output_dir, run_name)
        try:
            os.makedirs(run_dir)
        except FileExistsError:
            run_dir += f"-{now:%f}"
            os.makedirs(run_dir)
    arg.EXPERIMENT_NAME = broadcast_object_list([run_dir])[0]
    accelerator.print("Output directory:", arg.EXPERIMENT_NAME)

    ############################
    #Step 2: Training
    ############################
    for i in range(1): 
        SPLIT = i
        # Get datasets
        accelerator.print("Training: ", len(training_dataset))
        accelerator.print("Validation: ", len(val_dataset))
        accelerator.print("Testing: ", len(testing_dataset))

        all_features = None
        for graph_collection in tqdm(training_dataset, disable=not accelerator.is_local_main_process):
            for graph in graph_collection:
                if all_features is None:
                    all_features = graph.x
                else:
                    all_features = torch.cat((all_features, graph.x), 0)

        train_features_mean = torch.mean(all_features, dim=0)
        train_features_std = torch.std(all_features, dim=0)
        accelerator.print("Normalized means and stds:")
        accelerator.print(train_features_mean)
        accelerator.print(train_features_std)
        # Normalize Training Dataset
        for graph_collection in training_dataset:
            for graph in graph_collection:
                graph.x -= train_features_mean
                graph.x /= train_features_std
        # Normalize Validation Dataset
        for graph_collection in val_dataset:
            for graph in graph_collection:
                graph.x -= train_features_mean
                graph.x /= train_features_std
        # Normalize Testing Dataset
        for graph_collection in testing_dataset:
            for graph in graph_collection:
                graph.x -= train_features_mean
                graph.x /= train_features_std

        if not arg.REMOVE_ALL_PHYSICAL_PARAMS:
            accelerator.print("Removing Unnecessary Physical Features")
            for gc in training_dataset:
                for i in range(len(gc)):
                    for j in range(len(arg.FEATURE_ABLATION)):
                        if arg.FEATURE_ABLATION[j] == "0":
                            gc[i].x[:, 3+j] = 0

            for gc in val_dataset:
                for i in range(len(gc)):
                    for j in range(len(arg.FEATURE_ABLATION)):
                        if arg.FEATURE_ABLATION[j] == "0":
                            gc[i].x[:, 3+j] = 0

            for gc in testing_dataset:
                for i in range(len(gc)):
                    for j in range(len(arg.FEATURE_ABLATION)):
                        if arg.FEATURE_ABLATION[j] == "0":
                            gc[i].x[:, 3+j] = 0

        original_train_size = len(training_dataset)

        training_dataset = sample_training_subset(
            training_dataset,
            args_cml.ft_ratio,
            seed,
            "A1"
        )

        accelerator.print(
            f"FT ratio: {args_cml.ft_ratio}, "
            f"selected: {len(training_dataset)}/{original_train_size}"
        )

        #Generate Data Loader
        train_dataloader = DataLoader(training_dataset, shuffle=False, batch_size=arg.BATCH_SIZE)
        val_dataloader = DataLoader(val_dataset, shuffle=False, batch_size=arg.BATCH_SIZE)
        test_dataloader = DataLoader(testing_dataset, shuffle=False, batch_size=arg.BATCH_SIZE)
        accelerator.print("Train Loader", len(train_dataloader))
        accelerator.print("Val Loader", len(val_dataloader))
        accelerator.print("Test Loader", len(test_dataloader))
        
        #Create Model
        if arg.USE_Ablation1:
            model = IceSheetModel_Multibranch_ablation1(arg).to(accelerator.device)
        elif arg.USE_STGRIT:
            model = STGRIT(arg).to(accelerator.device)
            accelerator.print("Use Model STGRIT")
        elif arg.USE_GRIT:
            model = GRIT(arg).to(accelerator.device)
            accelerator.print("Use Model GRIT")

        #Load Pretrained Model
        accelerator.print("Loading pretrained weights from", args_cml.ckpt)
        model.load_state_dict(torch.load(args_cml.ckpt, map_location="cpu", weights_only=True))
        # reset_head(model, mode="last")

        #Create Optimizer
        optimizer = torch.optim.Adam(model.parameters(), lr=arg.INITIAL_LEARNING_RATE, weight_decay=args_cml.weight_decay)
        if args_cml.scheduler == 'none':
            lr_scheduler = None
        elif args_cml.scheduler == 'poly':
            lr_scheduler = PolyLR(optimizer, max_iters=arg.epoch, power=args_cml.schedulerargs)
        elif args_cml.scheduler == 'cosine':
            lr_scheduler = CosineAnnealingLR(optimizer, T_max=int(args_cml.schedulerargs), eta_min=1e-6)
        elif args_cml.scheduler == 'warmup':
            lr_scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=int(args_cml.schedulerargs), eta_min=1e-6)
        elif args_cml.scheduler == 'exp':
            lr_scheduler = ExponentialLR(optimizer, gamma=0.99)
        elif args_cml.scheduler == 'step':
            lr_scheduler = StepLR(optimizer, step_size=int(args_cml.schedulerargs), gamma=args_cml.ratio)
        elif args_cml.scheduler == 'plateau':
            lr_scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=int(args_cml.schedulerargs))

        accelerator.print(f"Optimizer: {type(optimizer).__name__}, initial lr: {optimizer.param_groups[0]['lr']}, "
                          f"weight decay: {optimizer.param_groups[0]['weight_decay']}")
        if lr_scheduler is None:
            model, optimizer, train_dataloader = accelerator.prepare(model, optimizer, train_dataloader)
        else:
            model, optimizer, lr_scheduler, train_dataloader = accelerator.prepare(model, optimizer, lr_scheduler, train_dataloader)
        accelerator.print(f"Model wrapper: {type(model).__name__}, processes: {accelerator.num_processes}, device: {accelerator.device.type}")

        #Training Function
        accelerator.print("Everything is Ready! Let's train our model!")

        TRAINING_LOSSES = []
        TRAINING_EPOCHS = 0
        VALIDATION_LOSSES = []
        TRAINING_RMSE = []
        VALIDATION_RMSE = []

        TEST_RMSE = []
        LR = []

        best_val_loss = 999999
        best_model = None
        best_model_epoch = 0
        seed_everything(seed)
        set_seed(seed)

        for epoch in tqdm(range(arg.epoch), disable=not accelerator.is_local_main_process):
            tr_all_preds = np.zeros(( len(train_dataloader) * arg.NODE_COUNT * arg.BATCH_SIZE, arg.LAYER_PREDICT_COUNT ))
            tr_all_reals = np.zeros(( len(train_dataloader) * arg.NODE_COUNT * arg.BATCH_SIZE, arg.LAYER_PREDICT_COUNT ))

            tr_index_offset = 0
            total_loss = 0
            
            #Train loop
            model.train()
            for batch in train_dataloader:
                batch = [comp.to(accelerator.device) for comp in batch]
                optimizer.zero_grad()

                pred = model(batch)
                real = batch[0].y 

                loss = F.mse_loss(pred.float(), real.float())
                total_loss += loss.item()

                tr_all_preds[tr_index_offset : tr_index_offset + len(pred)] = pred.cpu().detach().numpy()
                tr_all_reals[tr_index_offset : tr_index_offset + len(real)] = real.cpu().detach().numpy()

                accelerator.backward(loss) #.backward()
                optimizer.step()
                
                tr_index_offset += arg.NODE_COUNT * arg.BATCH_SIZE

            accelerator.wait_for_everyone()
            train_rmse = rmse(np.array(tr_all_preds), np.array(tr_all_reals))
            total_loss = total_loss/len(train_dataloader)
            accelerator.print(f"Epoch #{epoch} Device #{device} Training RMSE: ", train_rmse, "; Loss: ", total_loss)

            TRAINING_LOSSES.append(total_loss)
            TRAINING_RMSE.append(train_rmse)

            # Validation on validation set
            val_all_preds = np.zeros(( len(val_dataloader) * arg.NODE_COUNT * arg.BATCH_SIZE, arg.LAYER_PREDICT_COUNT ))
            val_all_reals = np.zeros(( len(val_dataloader) * arg.NODE_COUNT * arg.BATCH_SIZE, arg.LAYER_PREDICT_COUNT ))
            model.eval()

            with torch.no_grad():
                val_loss = 0
                total_val_loss = 0
                val_index_offset = 0

                for batch in val_dataloader:
                    batch = [comp.to(accelerator.device) for comp in batch]
                    pred = model(batch)
                    real = batch[0].y 

                    val_loss = F.mse_loss(pred.float(), real.float())
                    total_val_loss += val_loss

                    val_all_preds[val_index_offset : val_index_offset+len(pred)] = pred.cpu().detach().numpy()
                    val_all_reals[val_index_offset : val_index_offset+len(real)] = real.cpu().detach().numpy()

                    val_index_offset += arg.NODE_COUNT * arg.BATCH_SIZE

            accelerator.wait_for_everyone()
            LR.append(optimizer.param_groups[0]['lr'])
            
            model.train()
            val_rmse = rmse(np.array(val_all_preds), np.array(val_all_reals))
            total_val_loss = total_val_loss/len(val_dataloader)
            accelerator.print(f"Epoch #{epoch} Validation RMSE: ", val_rmse, "; Loss: ", total_val_loss.item())
            VALIDATION_RMSE.append(val_rmse)
            VALIDATION_LOSSES.append(total_val_loss.item())
            TRAINING_EPOCHS += 1
            if args_cml.scheduler == 'plateau':
                lr_scheduler.step(total_val_loss)
            elif lr_scheduler is not None:
                lr_scheduler.step()

            # Save Best Results
            if total_val_loss < best_val_loss:
                best_val_loss = total_val_loss
                best_model = model.state_dict()
                best_model_epoch = epoch
                if accelerator.is_main_process:
                    save_model(model, arg, SPLIT, accelerator)
                accelerator.print("Best model! Val loss = ", best_val_loss)

            accelerator.print("Best epoch so far: ", best_model_epoch)

            # Test on testing dataset
            model.eval()

            all_preds = np.zeros(( len(test_dataloader) * arg.NODE_COUNT * arg.BATCH_SIZE, arg.LAYER_PREDICT_COUNT ))     
            all_reals = np.zeros(( len(test_dataloader) * arg.NODE_COUNT * arg.BATCH_SIZE, arg.LAYER_PREDICT_COUNT ))
            te_index_offset = 0

            with torch.no_grad():
                for batch in test_dataloader:
                    batch = [comp.to(accelerator.device) for comp in batch]

                    pred = model(batch)
                    real = batch[0].y 

                    all_preds[te_index_offset : te_index_offset + len(pred)] = pred.cpu().detach().numpy()
                    all_reals[te_index_offset : te_index_offset + len(real)] = real.cpu().detach().numpy()

                    te_index_offset += arg.NODE_COUNT * arg.BATCH_SIZE

            test_rmse = rmse(np.array(all_preds), np.array(all_reals))
            model.train()
            accelerator.print("RMSE on Testing Set", test_rmse)
            TEST_RMSE.append(test_rmse)

        accelerator.wait_for_everyone()
        accelerator.print("*" * 30)
        accelerator.print("Finish Training! Start Final Testing Evaluation!")
        accelerator.print("*" * 30)

        # Load best model
        if arg.USE_Ablation1:
            best_model = IceSheetModel_Multibranch_ablation1(arg).to(accelerator.device)
        elif arg.USE_STGRIT:
            best_model = STGRIT(arg).to(accelerator.device)
        elif arg.USE_GRIT:
            best_model = GRIT(arg).to(accelerator.device)

        best_model.load_state_dict(torch.load(arg.EXPERIMENT_NAME + "/model_" + str(SPLIT) + ".pt", map_location="cpu"))
        best_model.eval()

        all_preds = np.zeros(( len(test_dataloader) * arg.NODE_COUNT * arg.BATCH_SIZE, arg.LAYER_PREDICT_COUNT ))     

        all_reals = np.zeros(( len(test_dataloader) * arg.NODE_COUNT * arg.BATCH_SIZE, arg.LAYER_PREDICT_COUNT ))
        te_index_offset = 0

        with torch.no_grad():
            for batch in test_dataloader:
                batch = [comp.to(accelerator.device) for comp in batch]

                pred = best_model(batch)
                real = batch[0].y 

                all_preds[te_index_offset : te_index_offset + len(pred)] = pred.cpu().detach().numpy()
                all_reals[te_index_offset : te_index_offset + len(real)] = real.cpu().detach().numpy()

                te_index_offset += arg.NODE_COUNT * arg.BATCH_SIZE

        rmse_pred = rmse(np.array(all_preds), np.array(all_reals))

        accelerator.print("===================================")
        accelerator.print("Experiment: ", arg.EXPERIMENT_NAME)
        accelerator.print("RMSE: ", rmse_pred)
        accelerator.print("Pred Mean: ", np.mean(all_preds))
        accelerator.print("Pred Std: ", np.std(all_preds))
        accelerator.print("Real Mean: ", np.mean(all_reals))
        accelerator.print("Real Std: ", np.std(all_reals))

        accelerator.print("Dim RMSE: ", rmse_dim(np.array(all_preds), np.array(all_reals), 0))
            
        if accelerator.is_main_process:
            np.save(arg.EXPERIMENT_NAME + "/preds" + str(SPLIT) + ".npy", all_preds)
            np.save(arg.EXPERIMENT_NAME + "/reals" + str(SPLIT) + ".npy", all_reals)
            np.save(arg.EXPERIMENT_NAME + "/lr.npy", LR)
            np.save(arg.EXPERIMENT_NAME + "/losses" + str(SPLIT) + ".npy", np.array([TRAINING_LOSSES, VALIDATION_LOSSES]))
            np.save(arg.EXPERIMENT_NAME + "/rmse" + str(SPLIT) + ".npy", np.array([TRAINING_RMSE, VALIDATION_RMSE, TEST_RMSE]))


if __name__ == "__main__":
    main()
