"""Parallel opening-based bot-vs-bot evaluation."""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from config import Config

class ParallelBotVsBot:
    def __init__(self, args, config: Config):
        self.args = args
        self.config = config
        self.workers = int(args.workers)
        self.gpu_id = int(args.gpu_id)
        if self.workers < 1:
            raise ValueError("--workers must be >= 1")
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _specs(self):
        n = self.config.board_size
        game_num = 0
        for opening in range(n*n):
            r,c = divmod(opening,n)
            game_num += 1
            yield dict(game_num=game_num, opening_action=opening,
                       opening_row=r, opening_col=c, model_x=1, model_o=2)
            game_num += 1
            yield dict(game_num=game_num, opening_action=opening,
                       opening_row=r, opening_col=c, model_x=2, model_o=1)

    def _command(self, s, result):
        main_py = Path(__file__).resolve().parents[1] / "main.py"
        return [sys.executable, str(main_py), "bot-vs-bot-worker",
                "--board-size", str(self.config.board_size),
                "--model1", str(Path(self.args.model1).resolve()),
                "--model2", str(Path(self.args.model2).resolve()),
                "--particles", str(self.config.num_particles),
                "--batches", str(self.config.num_batches),
                *(["--binary-hex-targets"] if self.config.binary_hex_targets else []),
                "--device", "cuda", "--gpu-id", str(self.gpu_id),
                "--opening-action", str(s["opening_action"]),
                "--game-num", str(s["game_num"]),
                "--model-x", str(s["model_x"]),
                "--model-o", str(s["model_o"]),
                "--output", str(result.resolve())]

    def run(self):
        specs = list(self._specs())
        total = len(specs)
        active = []
        results: Dict[int,dict] = {}
        next_i = 0
        start = time.time()

        print(f"Parallel Bot-vs-Bot — {self.config.board_size}x{self.config.board_size} Hex")
        print(f"Games: {total} (= 2 × N²), workers: {self.workers}, GPU: {self.gpu_id}")
        print(f"Search: V={self.config.num_particles}, B={self.config.num_batches}")

        while next_i < total or active:
            while next_i < total and len(active) < self.workers:
                s = specs[next_i]
                result = self.output_dir / f"game_{s['game_num']:03d}.json"
                log = self.output_dir / f"game_{s['game_num']:03d}.log"
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)
                env["OMP_NUM_THREADS"] = "1"
                env["MKL_NUM_THREADS"] = "1"
                env["OPENBLAS_NUM_THREADS"] = "1"
                env["NUMEXPR_NUM_THREADS"] = "1"
                f = open(log, "w", buffering=1)
                p = subprocess.Popen(self._command(s, result), cwd=str(Path(__file__).resolve().parent), env=env,
                                     stdout=f, stderr=subprocess.STDOUT, text=True)
                active.append((s,p,f,result,log))
                next_i += 1

            remaining=[]
            for s,p,f,result,log in active:
                rc=p.poll()
                if rc is None:
                    remaining.append((s,p,f,result,log)); continue
                f.close()
                if rc != 0:
                    raise RuntimeError(f"Game {s['game_num']} failed with exit code {rc}; see {log}")
                if not result.exists():
                    raise RuntimeError(f"Game {s['game_num']} produced no result: {result}")
                d=json.loads(result.read_text())
                results[s['game_num']]=d
                print(f"[{len(results):>3}/{total}] game {s['game_num']:>3}: {d['winner_label']} ({d['moves']} moves, {d['elapsed_sec']:.2f}s)")
            active=remaining
            if active: time.sleep(0.05)

        m1=sum(r["winner_model"]==1 for r in results.values())
        m2=sum(r["winner_model"]==2 for r in results.values())
        lengths=[r["moves"] for r in results.values()]
        elapsed=time.time()-start
        summary={"board_size":self.config.board_size,"model1":self.args.model1,"model2":self.args.model2,
                 "total_games":total,"workers":self.workers,"m1_wins":m1,"m2_wins":m2,
                 "avg_game_length":float(np.mean(lengths)),"wall_time_sec":elapsed}
        (self.output_dir/"summary.json").write_text(json.dumps(summary,indent=2))
        print("="*60)
        print(f"{Path(self.args.model1).name}: {m1}/{total} ({m1/total:.1%})")
        print(f"{Path(self.args.model2).name}: {m2}/{total} ({m2/total:.1%})")
        print(f"Avg game length: {np.mean(lengths):.1f} moves")
        print(f"Wall time: {elapsed:.2f}s")
        print("="*60)
        return summary
