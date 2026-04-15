import gc
import logging
import os
import time
from pathlib import Path

import torch

from config import get_config
from data_loader import MMDataLoader
from trains import ATIO
from trains.singleTask.model import emoe
from utils import assign_gpu, setup_seed

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:2"

logger = logging.getLogger("EMOE")
if torch.cuda.is_available():
    torch.cuda.set_device(0)


def _set_logger(log_dir, model_name, dataset_name, verbose_level):
    log_file_path = Path(log_dir) / f"{model_name}-{dataset_name}.log"
    logger = logging.getLogger("EMOE")
    logger.setLevel(logging.DEBUG)

    fh = logging.FileHandler(log_file_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(name)s [%(levelname)s] - %(message)s"))
    logger.addHandler(fh)

    stream_level = {0: logging.ERROR, 1: logging.INFO, 2: logging.DEBUG}
    ch = logging.StreamHandler()
    ch.setLevel(stream_level[verbose_level])
    ch.setFormatter(logging.Formatter("%(name)s - %(message)s"))
    logger.addHandler(ch)
    return logger


def EMOE_run(
    model_name="emoe",
    dataset_name="emo_data",
    config=None,
    config_file="",
    seeds=None,
    model_save_dir="",
    res_save_dir="",
    log_dir="",
    gpu_ids=None,
    num_workers=4,
    verbose_level=1,
    mode="train",
):
    model_name = model_name.lower()
    dataset_name = dataset_name.lower()
    if dataset_name != "emo_data":
        raise ValueError("This project only supports dataset_name='emo_data'.")

    config_file = Path(config_file) if config_file else Path(__file__).parent / "config" / "config.json"
    if not config_file.is_file():
        raise ValueError(f"Config file {str(config_file)} not found.")

    model_save_dir = Path(model_save_dir) if model_save_dir else Path("./pt")
    res_save_dir = Path(res_save_dir) if res_save_dir else Path("./result")
    log_dir = Path(log_dir) if log_dir else Path("./log")
    model_save_dir.mkdir(parents=True, exist_ok=True)
    res_save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    if seeds is None:
        seeds = [1111]
    if gpu_ids is None:
        gpu_ids = [0]

    _set_logger(log_dir, model_name, dataset_name, verbose_level)

    args = get_config(model_name, dataset_name, config_file)
    args.mode = mode
    args["model_save_path"] = model_save_dir / f"{args['model_name']}-{args['dataset_name']}.pth"
    args["device"] = assign_gpu(gpu_ids)
    args["train_mode"] = "classification"
    if config:
        args.update(config)

    for i, seed in enumerate(seeds):
        setup_seed(seed)
        args["seed"] = seed
        args["cur_seed"] = i + 1
        _run(args, num_workers)


def _run(args, num_workers=4):
    dataloader = MMDataLoader(args, num_workers)
    model = getattr(emoe, "EMOE")(args).to(args.device)
    trainer = ATIO().getTrain(args)

    if args.mode == "test":
        model.load_state_dict(torch.load(args["model_save_path"], map_location=args.device))
        trainer.do_test(model, dataloader["test"], mode="TEST")
    else:
        trainer.do_train(model, dataloader, return_epoch_results=False)
        model.load_state_dict(torch.load(args["model_save_path"], map_location=args.device))
        trainer.do_test(model, dataloader["test"], mode="TEST")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        time.sleep(1)
