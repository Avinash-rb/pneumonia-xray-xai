"""
src/utils/logger.py
-------------------
Lightweight logger that writes to console AND optionally to Weights & Biases.

W&B (wandb.ai) gives you:
  - Beautiful loss/accuracy curves in a web dashboard
  - Hyperparameter comparison across runs
  - Saved model artifacts
  - Shareable run URL — paste it in your report/README

To enable: set USE_WANDB=True in configs/config.py and run `wandb login`
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from datetime import datetime
from configs.config import USE_WANDB, WANDB_PROJECT, WANDB_ENTITY


class Logger:
    """
    Thin wrapper around W&B (optional) + stdout logging.

    Usage:
        logger = Logger(config_dict=vars(config))
        logger.log({"epoch": 1, "train_loss": 0.45, "val_acc": 0.87})
        logger.log_metrics(metrics, prefix="test")
        logger.finish()
    """

    def __init__(self, config_dict: dict = None, run_name: str = None):
        self.use_wandb = USE_WANDB
        self.run_name  = run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self._wandb    = None

        if self.use_wandb:
            try:
                import wandb
                self._wandb = wandb
                wandb.init(
                    project=WANDB_PROJECT,
                    entity=WANDB_ENTITY,
                    name=self.run_name,
                    config=config_dict or {},
                )
                print(f"\n  W&B run → {wandb.run.get_url()}")
            except ImportError:
                print("  wandb not installed — logging to console only")
                self.use_wandb = False
            except Exception as e:
                print(f"  W&B init failed ({e}) — logging to console only")
                self.use_wandb = False
        else:
            print(f"  W&B disabled. Set USE_WANDB=True in config to enable.")

    def log(self, data: dict, step: int = None):
        """Log a dict of key-value pairs."""
        if self.use_wandb and self._wandb:
            self._wandb.log(data, step=step)

    def log_metrics(self, metrics: dict, prefix: str = ""):
        """Log a metrics dict (add prefix to each key)."""
        tagged = {f"{prefix}/{k}" if prefix else k: v
                  for k, v in metrics.items()
                  if isinstance(v, (int, float))}
        self.log(tagged)

    def log_image(self, key: str, image_path: Path):
        """Log an image to W&B."""
        if self.use_wandb and self._wandb:
            self._wandb.log({key: self._wandb.Image(str(image_path))})

    def finish(self):
        """Close the W&B run."""
        if self.use_wandb and self._wandb:
            self._wandb.finish()
            print("  W&B run finished.")