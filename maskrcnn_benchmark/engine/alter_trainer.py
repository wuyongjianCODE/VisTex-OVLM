# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
import datetime
import logging
import os
import time

import torch
import torch.distributed as dist

from maskrcnn_benchmark.utils.comm import get_world_size
from maskrcnn_benchmark.utils.metric_logger import MetricLogger
from .inference import create_queries_and_maps_from_dataset


def reduce_loss_dict(all_loss_dict):
    """
    Reduce the loss dictionary from all processes so that process with rank
    0 has the averaged results. Returns a dict with the same fields as
    loss_dict, after reduction.
    """
    world_size = get_world_size()
    with torch.no_grad():
        loss_names = []
        all_losses = []
        for loss_dict in all_loss_dict:
            for k in sorted(loss_dict.keys()):
                loss_names.append(k)
                all_losses.append(loss_dict[k])
        all_losses = torch.stack(all_losses, dim=0)
        if world_size > 1:
            dist.reduce(all_losses, dst=0)
            if dist.get_rank() == 0:
                # only main process gets accumulated, so only divide by
                # world_size in this case
                all_losses /= world_size

        reduced_losses = {}
        for k, v in zip(loss_names, all_losses):
            if k not in reduced_losses:
                reduced_losses[k] = v / len(all_loss_dict)
            reduced_losses[k] += v / len(all_loss_dict)

    return reduced_losses


def do_train(
        model,
        data_loader,
        optimizer,
        scheduler,
        checkpointer,
        device,
        checkpoint_period,
        arguments,
):
    logger = logging.getLogger("maskrcnn_benchmark.trainer")
    logger.info("Start training")
    debug_anomaly = os.environ.get("ALT_DEBUG_ANOMALY", "0") == "1"
    if debug_anomaly:
        logger.warning("ALT_DEBUG_ANOMALY=1 enabled; autograd anomaly detection is on")
        torch.autograd.set_detect_anomaly(True)
    meters = MetricLogger(delimiter="  ")
    max_iter = min(len(task_loader) for task_loader in data_loader)
    start_iter = arguments["iteration"]
    model.train()
    cfg = model.module.cfg if hasattr(model, "module") else model.cfg
    try:
        _, all_positive_map_label_to_token = create_queries_and_maps_from_dataset(data_loader[0].dataset, cfg)
    except Exception as exc:
        logger.warning("Failed to build reference map for alternative training: %s", exc)
        all_positive_map_label_to_token = None
    start_training_time = time.time()
    end = time.time()
    num_tasks = len(data_loader)
    for iteration, task_loader in enumerate(zip(*data_loader), start_iter):
        data_time = time.time() - end
        iteration = iteration + 1
        arguments["iteration"] = iteration

        selected_loss_dict = None
        selected_task = None
        task_batches = list(task_loader)
        start_task_idx = (iteration - 1) % max(num_tasks, 1)
        for offset in range(len(task_batches)):
            task = (start_task_idx + offset) % len(task_batches) + 1
            batch = task_batches[task - 1]
            if not isinstance(batch, (list, tuple)) or len(batch) < 2:
                logger.warning("Unexpected batch format in alternative training: %r", type(batch))
                continue
            images, targets = batch[:2]
            idxs = batch[2] if len(batch) > 2 else [0]
            positive_map = batch[3] if len(batch) > 3 else None
            greenlight_map = batch[5] if len(batch) > 5 else None
            if all(len(target) < 1 for target in targets):
                logger.warning('Sampled all negative batches, skip')
                continue

            images = images.to(device)
            targets = [target.to(device) for target in targets]
            captions = [t.get_field("caption") for t in targets if "caption" in t.fields()]

            if len(captions) > 0 and cfg.MODEL.RPN_ONLY and cfg.MODEL.META_ARCHITECTURE != "GeneralizedRCNN":
                idx0 = idxs[0] if isinstance(idxs, (list, tuple)) and len(idxs) > 0 else 0
                loss_dict = model(
                    images,
                    targets,
                    captions,
                    positive_map,
                    greenlight_map=greenlight_map,
                    reference_map=all_positive_map_label_to_token,
                    idx=idx0,
                )
            else:
                loss_dict = model(images, targets)

            selected_loss_dict = loss_dict
            selected_task = task
            break

        if selected_loss_dict is None:
            logger.warning("All grouped tasks skipped at iter %s", iteration)
            continue

        optimizer.zero_grad()
        losses = sum(loss for loss in selected_loss_dict.values())
        if debug_anomaly:
            logger.warning("Backward on alt task=%s iter=%s loss_keys=%s", selected_task, iteration, list(selected_loss_dict.keys()))
        losses.backward()
        optimizer.step()
        scheduler.step()

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = reduce_loss_dict([{k: v.detach() for k, v in selected_loss_dict.items()}])
        losses_reduced = sum(loss for loss in loss_dict_reduced.values())
        meters.update(loss=losses_reduced, task=float(selected_task), **loss_dict_reduced)

        batch_time = time.time() - end
        end = time.time()
        meters.update(time=batch_time, data=data_time)

        eta_seconds = meters.time.global_avg * (max_iter - iteration)
        eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))

        if iteration % 20 == 0 or iteration == max_iter:
            logger.info(
                meters.delimiter.join(
                    [
                        "eta: {eta}",
                        "iter: {iter}",
                        "{meters}",
                        "lr: {lr:.6f}",
                        "max mem: {memory:.0f}",
                    ]
                ).format(
                    eta=eta_string,
                    iter=iteration,
                    meters=str(meters),
                    lr=optimizer.param_groups[0]["lr"],
                    memory=torch.cuda.max_memory_allocated() / 1024.0 / 1024.0,
                )
            )
        if iteration % checkpoint_period == 0:
            checkpointer.save("model_{:07d}".format(iteration), **arguments)
        if iteration == max_iter:
            checkpointer.save("model_final", **arguments)

    total_training_time = time.time() - start_training_time
    total_time_str = str(datetime.timedelta(seconds=total_training_time))
    logger.info(
        "Total training time: {} ({:.4f} s / it)".format(
            total_time_str, total_training_time / (max_iter)
        )
    )
