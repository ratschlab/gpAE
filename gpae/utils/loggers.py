import os
import wandb

class CombinedLogger:
    def __init__(self, wandb_config):
        print("Initializing wandb with config:", wandb_config)
        if "dir" in wandb_config and wandb_config["dir"]:
            os.makedirs(wandb_config["dir"], exist_ok=True)
        wandb_config.setdefault("settings", wandb.Settings(init_timeout=300))
        try:
            self.run = wandb.init(**wandb_config)
        except Exception as e:
            print(f"[logger] W&B online init failed ({type(e).__name__}) — falling back to offline mode")
            wandb_config["mode"] = "offline"
            try:
                self.run = wandb.init(**wandb_config)
            except Exception as e2:
                print(f"[logger] W&B offline init also failed ({type(e2).__name__}) — using disabled mode")
                wandb_config["mode"] = "disabled"
                self.run = wandb.init(**wandb_config)

    def log(self, metrics: dict) -> None:
        wandb.log(metrics)
        print("Evaluation Metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value}")

    def finish(self):
        self.run.finish()