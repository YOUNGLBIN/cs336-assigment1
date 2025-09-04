import torch
import numpy as np
from pathlib import Path 
from tqdm import tqdm
import os
import argparse
from tests.adapters import run_get_batch, run_gradient_clipping, run_get_lr_cosine_schedule
from cs336_basics.Transformer import transformer_lm
from cs336_basics.Optimizter import AdamW
from cs336_basics.Checkpointing import load_checkpoint, save_checkpoint
from cs336_basics.Loss import cross_entropy
def train(args):
    '''
    Args:
        train_data(str): 
            path to the training dataset(1D numpy array of integers)
        val_data(str): 
            path to the validation dataset
        batch_size(int, default=32):
            number of training sample per mini-batch
        clip_grad_norm(float, default=1):
            max_norm in gradient clipping
        lr(float, default=1e-3):
            learning rate of the optimizer
        weight_decay(float, default=1e-2):
            hyperparameter of adamW
        min_lr(float, default=1e-5):
            hyperparameter of cosine annealing learning rate schedule, typically 1/10~1/100 of lr
        warmup_iters(int, default=500):
            hp of cosine annealing lr schedule, typically 1%~5% of total iterations
        cosine_iters(int, default=50000)
        train_iters(int, default=60000)
            total of training iterations
        vocab_size(int, default=10000):
            size of BPETokenizer vocabulary
        context_length(int, default=256)
            number of tokens in each training sequence (the model input length)
        d_model(int, default=512)
        num_layers(int, default=4)
        num_heads(int, default=16)
        d_ff(int, default=1344)
        rope_theta(int, default=10000)
        device(str, mps|cuda|cpu)

        val_interval(int, default=100):
            frequency of logging validation loss
        save_interval(int, default=10000):
            frequency of saving a checkpoint
        save_dir(str, defaults="../checkpoints"):
            directory where checkpoints will be saved
        
        resume(str, defaults=""):
            path to an existing checkpoint to resume training from.
    '''

    # select device 
    if args.device:
        device = torch.device(args.device)
    else:
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

    # load data
    # robustness check
    if not args.train_data or not Path(args.train_data).exists():
        raise FileNotFoundError(f"Training data file not found: {args.train_data}")

    train_data = np.load(args.train_data, mmap_mode='r')

    if not args.val_data or not Path(args.val_data).exists():
        raise FileNotFoundError(f"Validation data file not found: {args.val_data}")
    
    val_data = np.load(args.val_data, mmap_mode='r')

    # build model
    model = transformer_lm(vocab_size=args.vocab_size,
                           context_length=args.context_length,
                           d_model=args.d_model,
                           num_layers=args.num_layers,
                           num_heads=args.num_heads,
                           d_ff=args.d_ff,
                           rope_theta=args.rope_theta,)
    model = model.to(device)

    # initialize optimizer
    AdamW_optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # if checkpoints
    if args.resume:
        if not Path(args.resume).exists():
            FileNotFoundError(f"checkpoint file not found: {args.resume}")
        else:
            print(f"Resuming from checkpoint {args.resume_checkpoint}")
            start_iter = load_checkpoint(args.resume, model, AdamW_optimizer)
            print(f"Resumed at iteration {start_iter}")

    # train loop
    progress_bar = tqdm(range(start_iter, args.train_iters), desc="Training")
    for iteration in progress_bar:
        model.train()

        # get data
        x, y = run_get_batch(train_data, args.batch_size, args.context_length, device)
        x, y = x.to(device), y.to(device)

        # calculate loss
        logits = model(x)
        loss = cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1))
        
        # calculate gradient
        AdamW_optimizer.zero_grad()
        loss.backward()

        # gradient clip
        run_gradient_clipping(model.parameters(), args.clip_grad_norm)

        # lr schedule
        lr = run_get_lr_cosine_schedule(iteration, max_learning_rate=args.lr, min_learning_rate=args.min_lr,
                                        warmup_iters=args.warmup_iters, cosine_cycle_iters=args.cosine_iters)
        for param_group in AdamW_optimizer.param_groups:
            param_group['lr'] = lr

        # optimizer updates paramters
        AdamW_optimizer.step()

        # printf info
        progress_bar.set_postfix({"train_loss": f"{loss.item():.4f}", "lr":f"{lr}"})

        # validation and log
        if (iteration+1) % args.log_interval == 0:
            model.eval()
            with torch.no_grad():
                x_val, y_val = run_get_batch(val_data, args.batch_size, args.context_length)
                x_val, y_val = x_val.to(device), y_val.to(device)
                logits_val = model(x_val)
                loss_val = cross_entropy(
                    logits_val.reshape(-1, logits_val.shape[-1]),
                    y_val.reshape(-1))
                print(f"iter {iteration:05d}: VALID loss = {loss_val:.4f}")

        # save checkpoints
        if (iteration+1) % args.save_interval == 0:
            ckpt_name = os.path.join(args.save_dir, f"ckpt_iter{iteration+1}.pt")
            save_checkpoint(model, AdamW_optimizer, iteration+1, ckpt_name)
            print(f"Checkpoint saved to {ckpt_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--val_data", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--clip_grad_norm", type=float, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--warmup_iters", type=int, default=500)
    parser.add_argument("--cosine_iters", type=int, default=50000)
    parser.add_argument("--train_iters", type=int, default=60000)
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--d_ff", type=int, default=1344)
    parser.add_argument("--rope_theta", type=int, default=10000)
    parser.add_argument("--device", type=str)
    parser.add_argument("--val_interval", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=10000)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    train(args)


    

    