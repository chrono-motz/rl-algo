"""
Parallel self-play coordinator for ProbZero.

Design:
- One PBS job owns exactly one GPU allocation.
- The coordinator launches N independent Python subprocesses.
- Every worker loads its own copy of the current checkpoint.
- All workers intentionally use the SAME visible GPU.
- Each worker plays exactly one game and saves its TrainingSample list.
- The coordinator waits for all workers, loads the datasets, and trains.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch

from config import Config
from network.model import ProbZeroNet
from training.self_play import TrainingSample
from training.trainer import ReplayBuffer, train_network


def _build_model(config: Config, device: str) -> ProbZeroNet:
    model = ProbZeroNet(
        board_size=config.board_size,
        num_channels=config.num_channels,
        num_res_blocks=config.num_res_blocks,
        head_channels=config.head_channels,
    ).to(device)
    return model


def _checkpoint_payload(model, optimizer, config, cycle, loss_history):
    return {
        "cycle": cycle,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "loss_history": loss_history,
    }


def _atomic_torch_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)



class ParallelTrainingLoop:
    """
    Same cycle semantics as SynchronousTrainingLoop, but self-play is shell-
    parallelized inside one PBS GPU allocation.

    Required final configuration:
        games_per_cycle == num_workers

    Each worker:
        - is one independent Python process
        - loads its own model copy
        - plays one complete game
        - uses the same selected GPU
        - writes one dataset file
    """

    def __init__(self, config: Config):
        self.config = config
        self.device = config.resolve_device()

        if self.device == "cpu":
            raise ValueError(
                "Parallel GPU self-play requires a CUDA-capable device. "
                "Use synchronous mode for CPU-only testing."
            )

        self.num_workers = int(getattr(config, "num_workers", 16))
        self.gpu_id = int(getattr(config, "gpu_id", 0))
        self.store_cycle_data = bool(getattr(config, "store_cycle_data", False))
        self.checkpoint_every = int(getattr(config, "checkpoint_every", 10))
        self.resume = bool(getattr(config, "resume", False))
        self.base_seed = int(getattr(config, "seed", 12345))

        if self.num_workers <= 0:
            raise ValueError("--workers must be >= 1")

        if config.games_per_cycle != self.num_workers:
            raise ValueError(
                "In multi-worker mode, --games must equal --workers because "
                "each worker plays exactly one game. "
                f"Got games={config.games_per_cycle}, workers={self.num_workers}."
            )

        if self.checkpoint_every <= 0:
            raise ValueError("--checkpoint-every must be >= 1")

        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.cycle_data_dir = Path(
            getattr(config, "cycle_data_dir", "cycle_data")
        )
        self.worker_log_dir = Path(
            getattr(config, "worker_log_dir", "worker_logs")
        )

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.cycle_data_dir.mkdir(parents=True, exist_ok=True)
        self.worker_log_dir.mkdir(parents=True, exist_ok=True)

        self.model = _build_model(config, self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.replay_buffer = (
            ReplayBuffer(config.replay_buffer_size)
            if config.use_replay_buffer else None
        )
        self.loss_history: List[dict] = []

        self.start_cycle = 1
        self._load_resume_state_if_requested()

    @property
    def latest_checkpoint(self) -> Path:
        return self.checkpoint_dir / "model_latest.pt"

    def _load_resume_state_if_requested(self) -> None:
        if not self.resume:
            # Initial weights are cycle 0. Keep both names:
            # model_latest.pt is consumed by workers; model_cycle_0.pt is archival.
            payload = _checkpoint_payload(
                self.model,
                self.optimizer,
                self.config,
                0,
                self.loss_history,
            )
            _atomic_torch_save(payload, self.latest_checkpoint)
            _atomic_torch_save(
                payload, self.checkpoint_dir / "model_cycle_0.pt"
            )
            return

        if not self.latest_checkpoint.exists():
            raise FileNotFoundError(
                f"--resume requested, but checkpoint does not exist: "
                f"{self.latest_checkpoint}"
            )

        checkpoint = torch.load(
            self.latest_checkpoint,
            map_location=self.device,
            weights_only=False,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])

        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        self.loss_history = list(checkpoint.get("loss_history", []))
        last_cycle = int(checkpoint.get("cycle", 0))
        self.start_cycle = last_cycle + 1

        print(f"Resuming from cycle {last_cycle}; starting cycle {self.start_cycle}")

    def _worker_command(
        self,
        cycle: int,
        worker_id: int,
        output_path: Path,
        seed: int,
    ) -> List[str]:
        main_py = Path(__file__).resolve().parents[1] / "main.py"

        return [
            sys.executable,
            str(main_py),
            "self-play-worker",
            "--board-size",
            str(self.config.board_size),
            "--model",
            str(self.latest_checkpoint.resolve()),
            "--output",
            str(output_path.resolve()),
            "--particles",
            str(self.config.num_particles),
            "--batches",
            str(self.config.num_batches),
            "--device",
            "cuda",
            "--channels",
            str(self.config.num_channels),
            "--res-blocks",
            str(self.config.num_res_blocks),
            "--head-channels",
            str(self.config.head_channels),
            "--seed",
            str(seed),
            "--gpu-id",
            str(self.gpu_id),
            "--worker-id",
            str(worker_id),
            "--cycle",
            str(cycle),
            *(["--outcome-value-bootstrap"] if self.config.outcome_value_bootstrap else []),
            *(["--explored-policy-targets"] if self.config.explored_policy_targets else []),
            *(["--binary-hex-targets"] if self.config.binary_hex_targets else []),
        ]

    def _run_parallel_self_play(self, cycle: int) -> List[TrainingSample]:
        cycle_dir = self.cycle_data_dir / f"cycle_{cycle:04d}"
        cycle_dir.mkdir(parents=True, exist_ok=True)

        processes = []

        print(
            f"[Cycle {cycle}/{self.config.num_cycles}] "
            f"Launching {self.num_workers} self-play workers on GPU {self.gpu_id}..."
        )

        for worker_id in range(self.num_workers):
            output_path = cycle_dir / f"worker_{worker_id:02d}.pt"
            log_path = (
                self.worker_log_dir
                / f"cycle_{cycle:04d}_worker_{worker_id:02d}.log"
            )

            env = os.environ.copy()
            # All workers intentionally use the same GPU.
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)
            # One CPU thread per worker: 16 workers -> 16 requested cores.
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["NUMEXPR_NUM_THREADS"] = "1"

            seed = self.base_seed + cycle * 100000 + worker_id
            command = self._worker_command(
                cycle=cycle,
                worker_id=worker_id,
                output_path=output_path,
                seed=seed,
            )

            log_file = open(log_path, "w", buffering=1)
            proc = subprocess.Popen(
                command,
                cwd=str(Path(__file__).resolve().parents[1]),
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
            processes.append((worker_id, proc, log_file, output_path, log_path))

        failures = []

        for worker_id, proc, log_file, output_path, log_path in processes:
            return_code = proc.wait()
            log_file.close()

            if return_code != 0:
                failures.append(
                    (worker_id, return_code, str(log_path))
                )

        if failures:
            details = "\n".join(
                f"worker {wid}: exit={code}, log={log}"
                for wid, code, log in failures
            )
            raise RuntimeError(
                "One or more self-play workers failed:\n" + details
            )

        cycle_samples: List[TrainingSample] = []

        for worker_id in range(self.num_workers):
            output_path = cycle_dir / f"worker_{worker_id:02d}.pt"

            if not output_path.exists():
                raise FileNotFoundError(
                    f"Worker {worker_id} finished successfully but did not "
                    f"produce {output_path}"
                )

            samples = torch.load(
                output_path,
                map_location="cpu",
                weights_only=False,
            )

            if not isinstance(samples, list):
                raise TypeError(
                    f"{output_path} does not contain a list of TrainingSample"
                )

            cycle_samples.extend(samples)

        print(
            f"[Cycle {cycle}/{self.config.num_cycles}] "
            f"Self-play complete: {len(cycle_samples)} samples from "
            f"{self.num_workers} games."
        )

        return cycle_samples

    def _save_checkpoints(self, cycle: int) -> None:
        payload = _checkpoint_payload(
            self.model,
            self.optimizer,
            self.config,
            cycle,
            self.loss_history,
        )

        _atomic_torch_save(payload, self.latest_checkpoint)

        if cycle % self.checkpoint_every == 0 or cycle == self.config.num_cycles:
            archival = self.checkpoint_dir / f"model_cycle_{cycle}.pt"
            _atomic_torch_save(payload, archival)
            print(f"  -> Checkpoint saved: {archival}")

    def run(self):
        print("=" * 66)
        print(
            f"ProbZero Multi-Worker Training — "
            f"{self.config.board_size}x{self.config.board_size} Hex"
        )
        print("=" * 66)
        print(f"Device:              {self.device}")
        print(f"Selected GPU:        {self.gpu_id}")
        print(f"Workers:             {self.num_workers}")
        print(f"Games/cycle:         {self.config.games_per_cycle}")
        print(f"Particles:           {self.config.num_particles}")
        print(f"Batches:             {self.config.num_batches}")
        print(f"Cycles:              {self.config.num_cycles}")
        print(f"Checkpoint every:    {self.checkpoint_every}")
        print(f"Store cycle data:    {self.store_cycle_data}")
        print(
            "Replay buffer:       "
            + (
                f"on (max {self.config.replay_buffer_size:,})"
                if self.config.use_replay_buffer
                else "off (fresh data only)"
            )
        )
        print("=" * 66)

        for cycle in range(self.start_cycle, self.config.num_cycles + 1):
            cycle_start = time.time()

            cycle_samples = self._run_parallel_self_play(cycle)

            if self.config.use_replay_buffer:
                assert self.replay_buffer is not None
                self.replay_buffer.add_samples(cycle_samples)
                train_data = self.replay_buffer
            else:
                # Fresh per-cycle dataset only; nothing survives to next cycle.
                train_data = ReplayBuffer(capacity=max(1, len(cycle_samples)))
                train_data.add_samples(cycle_samples)

            print(
                f"[Cycle {cycle}/{self.config.num_cycles}] "
                f"Training on {len(train_data)} samples..."
            )

            losses = train_network(
                self.model,
                train_data,
                self.config,
                self.optimizer,
            )
            self.loss_history.append(losses)

            cycle_time = time.time() - cycle_start

            if cycle % self.config.log_interval == 0:
                print(
                    f"L_pol={losses['policy_loss']:.4f}  "
                    f"L_val={losses['value_loss']:.4f}  "
                    f"L_out={losses['outcome_loss']:.4f}  "
                    f"L_tot={losses['total_loss']:.4f}  "
                    f"buf={len(self.replay_buffer) if self.replay_buffer is not None else 0}  "
                    f"t={cycle_time:.1f}s"
                )

            self._save_checkpoints(cycle)

            if not self.store_cycle_data:
                cycle_dir = (
                    self.cycle_data_dir / f"cycle_{cycle:04d}"
                )
                if cycle_dir.exists():
                    shutil.rmtree(cycle_dir)

        print("\nTraining complete.")
        return self.model
