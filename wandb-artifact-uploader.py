import wandb
import argparse

# Manually upload a model checkpoint as a W&B artifact, becuase sometimes the training doesn't
# complete successfully and we still want to save the model.

def upload(run_id, checkpoint_name="last.ckpt", project="banquet-orch"):
    print(f"Uploading artifact for run ID: {run_id} with checkpoint: {checkpoint_name}")
    wandb.init(project=project, id=run_id, resume=True)
    wandb.log_artifact(f"lightning_logs/{run_id}/checkpoints/{checkpoint_name}", name=f"model-{run_id}", type="model")
    wandb.finish()
    print(f"Artifact uploaded for run ID: {run_id}")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upload a model artifact to Weights & Biases.")
    parser.add_argument("--run_id", type=str, required=True, help="The run ID for the W&B run.")
    parser.add_argument("--checkpoint_name", type=str, default="last.ckpt", help="The checkpoint file name.")
    parser.add_argument("--project", type=str, default="banquet-orch", help="The W&B project name.")
    args = parser.parse_args()
    
    upload(args.run_id, args.checkpoint_name, args.project)