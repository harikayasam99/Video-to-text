import torch
import json
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import BlipProcessor, BlipForConditionalGeneration

DEVICE = "cuda"
BATCH = 8
EPOCHS = 5

processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(DEVICE)

class BlipDataset(Dataset):
    def __init__(self, json_path):
        with open(json_path) as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        image = Image.open(item["image"])
        caption = item["caption"]
        return image, caption


dataset = BlipDataset("datasets/blip/train.json")
loader = DataLoader(dataset, batch_size=BATCH, shuffle=True)

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6)

for epoch in range(EPOCHS):
    total_loss = 0
    for images, captions in loader:
        inputs = processor(
            images=list(images),
            text=list(captions),
            return_tensors="pt",
            padding=True
        ).to(DEVICE)

        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} | Loss: {total_loss:.3f}")

model.save_pretrained("models/blip/domain_blip")
