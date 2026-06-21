import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# Read labels from train.txt
# ==========================================

labels = []

with open(
    "data/train.txt",
    "r",
    encoding="utf-8"
) as f:

    for line in f:

        line = line.strip()

        if ";" not in line:
            continue

        _, label = line.rsplit(
            ";",
            1
        )

        labels.append(
            label.strip()
        )

# ==========================================
# Count samples per class
# ==========================================

df = pd.DataFrame({
    "Class": labels
})

class_counts = (
    df["Class"]
    .value_counts()
)

# ==========================================
# Plot
# ==========================================

plt.figure(
    figsize=(8,5)
)

bars = plt.bar(
    class_counts.index,
    class_counts.values
)

plt.xlabel(
    "Mental Health Conditions"
)

plt.ylabel(
    "Sample Count Per Class"
)

plt.xticks(
    rotation=45
)

plt.tight_layout()

# Save figure
plt.savefig(
    "results/class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(
    "\nSaved: results/class_distribution.png"
)