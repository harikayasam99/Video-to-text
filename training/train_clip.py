import torch
import open_clip
import json
from PIL import Image
from torch.utils.data import Dataset, DataLoader

DEVICE = "cuda"
BATCH_SIZE = 32
EPOCHS = 10

CLASSES = [
    "theory_explanation",
    "coding_demonstration",
    "slide_presentation",
    "diagram_explanation",
    "hands_on_demo",
    "discussion",
]

class ClipDataset(Dataset):
    def __init__(self, json_path, preprocess):
        with open(json_path) as f:
            self.data = json.load(f)
        self.preprocess = preprocess

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        image = self.preprocess(Image.open(item["image"]))
        label = CLASSES.index(item["label"].replace(" ", "_"))
        return image, label


model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k"
)
tokenizer = open_clip.get_tokenizer("ViT-B-32")

# Freeze vision encoder
for p in model.visual.parameters():
    p.requires_grad = False

model = model.to(DEVICE)

dataset = ClipDataset("datasets/clip/train.json", preprocess)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=1e-4
)
criterion = torch.nn.CrossEntropyLoss()

text_tokens = tokenizer(CLASSES).to(DEVICE)

for epoch in range(EPOCHS):
    total_loss = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        image_features = model.encode_image(images)
        text_features = model.encode_text(text_tokens)

        logits = image_features @ text_features.T
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} | Loss: {total_loss:.3f}")

torch.save(model.state_dict(), "models/clip/clip_finetuned.pt")
