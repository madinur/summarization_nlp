
texts = [
    "The cat sat on the mat and looked at the window.",
    "Artificial intelligence is changing the world in many ways.",
    "The weather today is sunny with a slight chance of rain in the evening.",
    "Python is a popular programming language used for data science and web development.",
    "A healthy diet and regular exercise are key to maintaining good physical and mental health."
]

summaries = [
    "Cat on the mat.",
    "AI is transforming the world.",
    "Sunny today, rain possible tonight.",
    "Python is widely used for programming.",
    "Diet and exercise maintain health."
]

from transformers import T5Tokenizer
tokenizer = T5Tokenizer.from_pretrained("t5-small")

input_encodings = tokenizer(texts, truncation = True, padding = True)
label_encodings = tokenizer(summaries, truncation = True, padding = True)
label_encodings["input_ids"] = [
    [-100 if token_id == tokenizer.pad_token_id else token_id for token_id in seq]
    for seq in label_encodings["input_ids"]
]

from torch.utils.data import Dataset
import torch

class SummaryDataset(Dataset):
    def __init__(self, input_encodings, label_encodings):
        self.input_encodings = input_encodings
        self.label_encodings = label_encodings

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.input_encodings.items()}
        labels = {key: torch.tensor(val[idx]) for key, val in self.label_encodings.items()}
        item["labels"] = labels["input_ids"]  # берем input_ids как метки
        return item

    def __len__(self):
        return len(self.label_encodings["input_ids"])

train_dataset = SummaryDataset(input_encodings, label_encodings)

from torch.utils.data import DataLoader

train_loader = DataLoader(train_dataset, batch_size = 2, shuffle = True)

from transformers import T5ForConditionalGeneration

model= T5ForConditionalGeneration.from_pretrained("t5-small")

from torch.optim import AdamW
optimizer = AdamW(model.parameters(), lr=5e-5)

model.train()

for epoch in range(2):
  total_loss = 0
  for batch in train_loader:
    optimizer.zero_grad()
    outputs = model(**batch)
    loss=outputs.loss
    loss.backward()
    optimizer.step()
    total_loss +=loss.item()
  print(f"Эпоха: {epoch + 1}, средний лосс: {total_loss/len(train_loader):.4f}")

model.eval()
text = tokenizer(
    "summarize: Almaty, Kazakhstan's largest metropolis, is set in the foothills of the Trans-Ili Alatau mountains. It served as the country's capital until 1997 and remains Kazakhstan's trading and cultural hub. Landmarks include the Central State Museum, displaying thousands of historic Kazakh artifacts. In the center is Panfilov Park, home to the bright-yellow towers of Zenkov Cathedral, a tsarist-era Russian Orthodox church.",
    return_tensors='pt'
)
with torch.no_grad():
  outputs = model.generate(
    **text,
    max_length=100,       # ограничение на длину генерации
    num_beams=3,          # beam search для лучшей последовательности
    early_stopping=True   # остановка, когда модель считает, что завершила мысль
  )

print(tokenizer.decode(outputs[0], skip_special_tokens=True))

