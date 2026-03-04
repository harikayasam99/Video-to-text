import matplotlib.pyplot as plt
import json

log_file = "./logs/trainer_state.json"

with open(log_file) as f:
    data = json.load(f)

losses = []
steps = []

for entry in data["log_history"]:
    if "loss" in entry:
        losses.append(entry["loss"])
        steps.append(entry["step"])

plt.plot(steps, losses)
plt.xlabel("Steps")
plt.ylabel("Training Loss")
plt.title("Training Loss Curve")
plt.show()