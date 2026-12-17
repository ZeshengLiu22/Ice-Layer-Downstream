import torch
import argparse
from types import SimpleNamespace
import os
from utils import split_dataset, load_dill, rmse, rmse_dim, PolyLR, save_model
from model_mb import IceSheetModel_Multibranch_ablation1
from torch_geometric.loader import DataLoader
from model_gt import STGRIT, GRIT
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, CosineAnnealingLR, ExponentialLR, StepLR, ReduceLROnPlateau, LinearLR, SequentialLR

from accelerate import Accelerator
from accelerate.utils import set_seed
from accelerate import DataLoaderConfiguration
from torch_geometric import seed_everything
from torch.utils.data import Subset

'''
Pretraining code for A4 only
'''

def parse_args() -> argparse.Namespace:
    '''
    Get Command Line Arguments
    '''

    parser = argparse.ArgumentParser(description='Internal Ice Layer')   
    parser.add_argument('--model', type=str, default='GCN', help='Model Name')
    parser.add_argument('--batch', type=int, default=1, help='Batch Size')
    parser.add_argument('--epoch', type=int, default=450, help='Epoch')
    parser.add_argument('--adaptive', default="False", help='Use Adaptive')
    parser.add_argument('--ablation', default="False", help='Ablation')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning Rate')
    parser.add_argument('--interval', type=int, default=75, help='Learning Rate Interval')
    parser.add_argument('--ratio', type=float, default=0.5, help='Learning Rate Ratio')
    parser.add_argument('--featureablation', default='0000000', help="Feature Ablation")
    parser.add_argument('--folder', default='Experiment', help="Folder Name For Saving")
    parser.add_argument('--scheduler', default='poly', help='Learning Rate Scheduler')
    parser.add_argument('--schedulerargs', type=float, help='Learning Rate Scheduler Argument')

    args = parser.parse_args()
    return args


def main():
    ###########
    #Set up the parameters
    ###########
    seed = 1337
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    seed_everything(seed)
    set_seed(seed)

    args_cml = parse_args() # Load CML arguments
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
    # The name of the folder to save results to.
    arg.EXPERIMENT_NAME = args_cml.folder 
    # How many layer thicknesses to predict.
    arg.LAYER_PREDICT_COUNT = 15
    # How many "feature layers" to use.
    arg.LAYER_FEATURE_COUNT = 5
    # Whether to predict deep-to-shallow (False) or shallow-to-deep (True)
    arg.PREDICT_HISTORIC = False

    # Whether or not to add an adaptive layer to the GCN-LSTM or GraphSAGE-LSTM.
    arg.ADAPTIVE = args_cml.adaptive.lower() == 'true'

    # Which model to use.
    arg.USE_GAT = False
    arg.USE_SAGE = False
    arg.USE_Multi1 = False
    arg.USE_Ablation1 = False
    arg.USE_Ablation2 = False
    arg.USE_Ablation3 = False
    arg.USE_Ablation4 = False
    arg.USE_Ablation5 = False
    arg.USE_Ablation6 = False
    arg.USE_STGRIT = False
    arg.USE_GRIT = False

    #arg.Model_Name = args_cml.model + "_" + str(args_cml.batch)
    if args_cml.model == "GAT":
        arg.USE_GAT = True
        accelerator.print("USE GAT LSTM")

    elif args_cml.model == "SAGE":
        arg.USE_SAGE = True
        accelerator.print("USE SAGE LSTM")

    elif args_cml.model == 'Multi1':
        arg.USE_Multi1 = True
        accelerator.print("USE Multi Branch 1")

    elif args_cml.model == 'Ablation1':
        arg.USE_Ablation1 = True
        accelerator.print("USE Multi Branch 1 Ablation Study 1")

    elif args_cml.model == 'Ablation2':
        arg.USE_Ablation2 = True
        accelerator.print("USE Multi Branch 1 Ablation Study 2")

    elif args_cml.model == 'Ablation3':
        arg.USE_Ablation3 = True
        accelerator.print("USE Multi Branch 1 Ablation Study 3")

    elif args_cml.model == 'Ablation4':
        arg.USE_Ablation4 = True
        accelerator.print("USE Multi Branch 1 Ablation Study 4")

    elif args_cml.model == 'Ablation5':
        arg.USE_Ablation5 = True
        accelerator.print("USE Multi Branch 1 Ablation Study 5")

    elif args_cml.model == 'Ablation6':
        arg.USE_Ablation6 = True
        accelerator.print("USE Multi Branch 1 Ablation Study 6")
    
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
    arg.DYNAMIC_LEARNING_RATE = True
    # How often (in epochs) to reduce the learning rate.
    arg.DYNAMIC_LEARNING_RATE_INTERVAL = args_cml.interval 
    # By what ratio to multiply the learning rate every DYNAMIC_LEARNING_RATE_INTERVAL epochs.
    arg.DYNAMIC_LEARNING_RATE_RATIO = args_cml.ratio 
    # Whether or not to run a physical parameter ablation study.
    # In the output experiment name, each feature is shown as either a 1 (included) or 0 (excluded).
    # The order of the features is as follows:
    # 1: Snow mass balance
    # 2: Average yearly surface temp
    # 3: Height change due to refreezing
    # 4: Height change due to melt
    # 5: Amount of snow pack
    # 6: Snow density
    # 7: Elevation
    # As an example, an experiment named GAT_TEST_100001 means that snow mass balance and elevation were used but no others.
    #args.RUN_ABLATION_STUDY = args_cml.ablation #False
    #print(args_cml.ablation.lower(), type(args_cml.adaptive.lower()))
    arg.RUN_ABLATION_STUDY = args_cml.ablation.lower() == 'true'
    # The name of the experiment that generated the desired dataset.
    #arg.DATASET_EXPERIMENT = arg.EXPERIMENT_NAME
    # Batch Size:
    arg.BATCH_SIZE = args_cml.batch
    # Epoch
    arg.epoch = args_cml.epoch
    ############ END HERE !

    arg.REMOVE_ALL_PHYSICAL_PARAMS = not arg.RUN_ABLATION_STUDY
    if arg.REMOVE_ALL_PHYSICAL_PARAMS:
        accelerator.print("Change Feature Counts")
        arg.FEATURE_COUNT = 3

    if not os.path.exists(arg.EXPERIMENT_NAME + "/"):
        os.mkdir(arg.EXPERIMENT_NAME + "/")

    ############################
    #Step 1: Loading Whole Dataset
    ############################
    A4_dataset = load_dill("./converted/5to15_x3_A4.dill")
    A1_dataset = load_dill("./converted/5to15_x3_A1.dill")
    accelerator.print("Dataset Loaded", len(A4_dataset), len(A1_dataset))
    ############################
    #Step 2: Training
    ############################
    for i in range(1): 
        SPLIT = i
        # Get datasets
        accelerator.print("Synthetic Dataset: ", len(A4_dataset))
        accelerator.print("Dataset for Normalization: ", len(A1_dataset))

        all_features = None
        for graph_collection in tqdm(A1_dataset, disable=not accelerator.is_local_main_process):
            for graph in graph_collection:
                if all_features is None:
                    all_features = graph.x
                else:
                    all_features = torch.cat((all_features, graph.x), 0)

        A1_features_mean = torch.mean(all_features, dim=0)
        A1_features_std = torch.std(all_features, dim=0)
        accelerator.print("Normalized means and stds:")
        accelerator.print(A1_features_mean)
        accelerator.print(A1_features_std)
        
        # Normalize Training Dataset
        for graph_collection in A4_dataset:
            for graph in graph_collection:
                graph.x -= A1_features_mean
                graph.x /= A1_features_std

        if not arg.REMOVE_ALL_PHYSICAL_PARAMS:
            accelerator.print("Removing Unnecessary Physical Features")
            for gc in A4_dataset:
                for i in range(len(gc)):
                    for j in range(len(arg.FEATURE_ABLATION)):
                        if arg.FEATURE_ABLATION[j] == "0":
                            gc[i].x[:, 3+j] = 0

        val_ratio, seed = 0.05, 1337
        n = len(A4_dataset)
        n_val = max(1, int(round(n * val_ratio)))
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=g)
        val_idx  = perm[:n_val].tolist()
        train_idx = perm[n_val:].tolist()

        A41 = Subset(A4_dataset, train_idx)  # train split
        A42 = Subset(A4_dataset, val_idx)    # val split

        #Generate Data Loader
        train_dataloader = DataLoader(A41, shuffle=False, batch_size=arg.BATCH_SIZE)
        val_dataloader = DataLoader(A42, shuffle=False, batch_size=arg.BATCH_SIZE)

        accelerator.print("Train Loader", len(train_dataloader))
        accelerator.print("Val Loader", len(val_dataloader))

        #Create Model
        if arg.USE_GAT:
            pass
        elif arg.USE_SAGE:
            pass
        elif arg.USE_Multi1:
            model = IceSheetModel_Multibranch1(arg).to(accelerator.device)
        elif arg.USE_Ablation1:
            model = IceSheetModel_Multibranch_ablation1(arg).to(accelerator.device)
        elif arg.USE_Ablation2:
            model = IceSheetModel_Multibranch_ablation2(arg).to(accelerator.device)
        elif arg.USE_Ablation3:
            model = IceSheetModel_Multibranch_ablation3(arg).to(accelerator.device)
        elif arg.USE_Ablation4:
            model = IceSheetModel_Multibranch_ablation4(arg).to(accelerator.device)
        elif arg.USE_Ablation5:
            model = IceSheetModel_Multibranch_ablation5(arg).to(accelerator.device)
        elif arg.USE_Ablation6:
            model = IceSheetModel_Multibranch_ablation6(arg).to(accelerator.device)
        elif arg.USE_STGRIT:
            model = STGRIT(arg).to(accelerator.device)
        elif arg.USE_GRIT:
            model = GRIT(arg).to(accelerator.device)
        else:
            accelerator.print("No Model Selected")
        

        #Create Optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=arg.INITIAL_LEARNING_RATE, weight_decay=0.0001)
        warmup = LinearLR(optimizer, start_factor=0.1, total_iters=20)
        if args_cml.scheduler == 'poly':
            scheduler = PolyLR(optimizer, max_iters=arg.epoch, power=args_cml.schedulerargs)
        elif args_cml.scheduler == 'cosine':
            scheduler = CosineAnnealingLR(optimizer, T_max=430, eta_min=1e-6)
        elif args_cml.scheduler == 'warmup':
            scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=int(args_cml.schedulerargs), eta_min=1e-6)
        elif args_cml.scheduler == 'exp':
            scheduler = ExponentialLR(optimizer, gamma=0.99)
        elif args_cml.scheduler == 'step':
            scheduler = StepLR(optimizer, step_size=int(args_cml.schedulerargs), gamma=0.5) #
        elif args_cml.scheduler == 'plateau':
            scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=int(args_cml.schedulerargs), verbose=True)
        
        if args_cml.scheduler == 'cosine':
            lr_scheduler = SequentialLR(optimizer, schedulers=[warmup, scheduler], milestones=[20])
        else:
            lr_scheduler = scheduler

        model, optimizer, lr_scheduler, train_dataloader = accelerator.prepare(model, optimizer, lr_scheduler, train_dataloader)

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
        seed_everything(1337)
        set_seed(1337)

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
                # loss = F.smooth_l1_loss(pred.float(), real.float(), beta=1.0, reduction='mean')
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
                    # val_loss = F.smooth_l1_loss(pred.float(), real.float(), beta=1.0, reduction='mean')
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
            else:
                lr_scheduler.step()

            # Save Best Results
            if total_val_loss < best_val_loss:
                best_val_loss = total_val_loss
                best_model = model.state_dict()
                best_model_epoch = epoch
                save_model(model, arg, SPLIT, accelerator)
                accelerator.print("Best model! Val loss = ", best_val_loss)

            # Save middle checkpoint every 100 epochs without overwriting the previous best
            if epoch % 50 == 0 and epoch > 0:
                # Do not use save_model function here to avoid overwriting
                torch.save(accelerator.unwrap_model(model).state_dict(), arg.EXPERIMENT_NAME + "/model_" + str(SPLIT) + "_epoch" + str(epoch) + ".pt")
                accelerator.print("Checkpoint model at epoch ", epoch)


            accelerator.print("Best epoch so far: ", best_model_epoch)


        accelerator.wait_for_everyone()
        accelerator.print("*" * 30)
        accelerator.print("Finish Training!")
        accelerator.print("*" * 30)



if __name__ == "__main__":
    main()