import os
import argparse
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler

from modules.tokenizers import Tokenizer
from modules.dataloaders import R2DataLoader
from modules.metrics import compute_scores
from modules.optimizers import build_optimizer, build_lr_scheduler
from modules.trainer import Trainer
from modules.loss import compute_loss
from models.ct2rep import CT2RepModel
from modules.data_ct import CTReportDataset


# -----------------------------
# args
# -----------------------------
def parse_args():
    parser = argparse.ArgumentParser()

    # DDP
    parser.add_argument("--local_rank", type=int, default=int(os.environ["LOCAL_RANK"]))

    # Data
    parser.add_argument('--max_seq_length', type=int, default=64)
    parser.add_argument('--threshold', type=int, default=3)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=8)

    # Model
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--d_ff', type=int, default=512)
    parser.add_argument('--d_vf', type=int, default=512)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--dropout', type=float, default=0.1)

    # Training
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--save_dir', type=str, default='results/')
    parser.add_argument('--record_dir', type=str, default='records/')
    parser.add_argument('--save_period', type=int, default=1)

    # Optim
    parser.add_argument('--optim', type=str, default='Adam')
    parser.add_argument('--lr_ve', type=float, default=5e-5)
    parser.add_argument('--lr_ed', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=5e-5)

    # Scheduler
    parser.add_argument('--lr_scheduler', type=str, default='StepLR')
    parser.add_argument('--step_size', type=int, default=50)
    parser.add_argument('--gamma', type=float, default=0.1)

    # Paths
    parser.add_argument('--xlsxfile', type=str,
                        default="/scratch/sjaferia/CT2Rep/dataset/radiology_text_reports/train_reports.csv")
    parser.add_argument('--trainfolder', type=str,
                        default="/scratch/sjaferia/CT2Rep/dataset/train")
    parser.add_argument('--validfolder', type=str,
                        default="/scratch/sjaferia/CT2Rep/dataset/valid")

    return parser.parse_args()


# -----------------------------
# main
# -----------------------------
def main():
    args = parse_args()

    # -----------------------------
    # init DDP
    # -----------------------------
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(args.local_rank)
    device = torch.device(f"cuda:{args.local_rank}")

    is_main = dist.get_rank() == 0

    # -----------------------------
    # tokenizer
    # -----------------------------
    tokenizer = Tokenizer(args)

    # -----------------------------
    # datasets
    # -----------------------------
    train_ds = CTReportDataset(
        args,
        data_folder=args.trainfolder,
        xlsx_file=args.xlsxfile,
        tokenizer=tokenizer,
        num_frames=2
    )

    valid_ds = CTReportDataset(
        args,
        data_folder=args.validfolder,
        xlsx_file=args.xlsxfile,
        tokenizer=tokenizer,
        num_frames=2
    )

    # -----------------------------
    # samplers (CRITICAL)
    # -----------------------------
    train_sampler = DistributedSampler(train_ds, shuffle=True)
    valid_sampler = DistributedSampler(valid_ds, shuffle=False)

    # -----------------------------
    # dataloaders
    # -----------------------------
    train_loader = R2DataLoader(
        args,
        train_ds,
        tokenizer,
        split="train",
        shuffle=False   # MUST be False when using sampler
    )
    train_loader.sampler = train_sampler

    valid_loader = R2DataLoader(
        args,
        valid_ds,
        tokenizer,
        split="val",
        shuffle=False
    )
    valid_loader.sampler = valid_sampler

    # -----------------------------
    # model
    # -----------------------------
    model = CT2RepModel(args, tokenizer).to(device)
    model = DDP(model, device_ids=[args.local_rank], output_device=args.local_rank)

    # -----------------------------
    # optim / sched
    # -----------------------------
    criterion = compute_loss
    metrics = compute_scores
    optimizer = build_optimizer(args, model)
    lr_scheduler = build_lr_scheduler(args, optimizer)

    # -----------------------------
    # trainer
    # -----------------------------
    trainer = Trainer(
        model,
        criterion,
        metrics,
        optimizer,
        args,
        lr_scheduler,
        train_loader,
        valid_loader,
        valid_loader
    )

    # -----------------------------
    # train
    # -----------------------------
    trainer.train()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
