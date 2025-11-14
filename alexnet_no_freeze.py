from __future__ import print_function, division

import time, os, copy, random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import random_split
from torchvision import datasets, models, transforms

# ========= treniranje =========
def train_model(model, dataloaders, dataset_sizes, criterion, optimizer, scheduler=None,
                num_epochs=20, patience=3, device="cuda"):
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    patience_counter = 0

    train_loss_history, val_loss_history = [], []
    train_acc_history, val_acc_history = [], []

    os.makedirs("figs", exist_ok=True)

    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}\n" + "-"*10)

        for phase in ["train", "val"]:
            model.train() if phase == "train" else model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels).item()

            if phase == "train" and scheduler is not None:
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc  = running_corrects / dataset_sizes[phase]
            print(f"{phase} Loss: {epoch_loss:.4f}  Acc: {epoch_acc:.4f}")

            if phase == "train":
                train_loss_history.append(epoch_loss)
                train_acc_history.append(epoch_acc)
            else:
                val_loss_history.append(epoch_loss)
                val_acc_history.append(epoch_acc)

                # early stopping (na osnovu val accuracy)
                if epoch_acc - best_acc >= 1e-4:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1

        print()
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    elapsed = time.time() - since
    print(f"Training complete in {elapsed//60:.0f}m {elapsed%60:.0f}s")
    print(f"Best val Acc: {best_acc:.4f}")

    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), "figs/best_model_alexnet.pth")

    # krive treniranja
    plt.figure()
    plt.plot(train_loss_history, label="Train loss")
    plt.plot(val_loss_history, label="Val loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.title("Loss Curves (AlexNet)")
    plt.savefig("figs/loss_curves_alexnet.png"); plt.close()

    plt.figure()
    plt.plot(train_acc_history, label="Train acc")
    plt.plot(val_acc_history, label="Val acc")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.title("Accuracy Curves (AlexNet)")
    plt.savefig("figs/acc_curves_alexnet.png"); plt.close()

    return model

# ========= evaluacija =========
def evaluate_and_plot_confusion(model, dataloader, class_names, device="cuda"):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    plt.figure(figsize=(6,6))
    disp.plot(cmap="Blues", values_format="d", ax=plt.gca())
    plt.title("Confusion Matrix (Test set, AlexNet)")
    plt.savefig("figs/confusion_matrix_alexnet.png")
    plt.close()

def classification_metrics(model, dataloader, class_names, device="cuda"):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    print(report)
    with open("figs/classification_report_alexnet.txt", "w") as f:
        f.write(report)

def main():
    # set seed
    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)

    data_dir = 'OCT2017'
    TRAIN, VAL, TEST = 'train', 'val', 'test'

    # transformacije (isti ImageNet norm. i 224x224)
    data_transforms = {
        TRAIN: transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ]),
        VAL: transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ]),
        TEST: transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
    }

    # dataset i podela (isti pristup)
    full_train_dataset = datasets.ImageFolder(os.path.join(data_dir, TRAIN),
                                              transform=data_transforms[TRAIN])
    train_size = int(0.9 * len(full_train_dataset))
    val_size   = len(full_train_dataset) - train_size
    train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])

    test_dataset = datasets.ImageFolder(os.path.join(data_dir, TEST),
                                        transform=data_transforms[TEST])

    # dataloaders (isti hiperparametri)
    dataloaders = {
        TRAIN: torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True,  num_workers=4),
        VAL:   torch.utils.data.DataLoader(val_dataset,   batch_size=32, shuffle=False, num_workers=4),
        TEST:  torch.utils.data.DataLoader(test_dataset,  batch_size=32, shuffle=False, num_workers=4),
    }
    dataset_sizes = {TRAIN: len(train_dataset), VAL: len(val_dataset), TEST: len(test_dataset)}
    class_names = full_train_dataset.classes

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Train/Val/Test sizes: {dataset_sizes}")

    # ========= AlexNet (pretrained) =========
    alex = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)

    # zamrzni feature ekstraktor (isti princip)
    for p in alex.features.parameters():
        p.requires_grad = False  # (napomena: ispravno 'requires_grad')

    # zamena poslednjeg sloja klasifikatora
    num_features = alex.classifier[6].in_features  # 4096
    alex.classifier[6] = nn.Linear(num_features, len(class_names))

    alex = alex.to(device)

    # ========= treniranje (isti hiperparametri) =========
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(alex.classifier.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-4)
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    model_ft = train_model(
        alex,
        dataloaders,
        dataset_sizes,
        criterion,
        optimizer,
        scheduler=exp_lr_scheduler,
        num_epochs=20,
        patience=3,
        device=device
    )

    torch.save(model_ft.state_dict(), "figs/alexnet_finetuned.pth")

    # evaluacija
    evaluate_and_plot_confusion(model_ft, dataloaders[TEST], class_names, device=device)
    classification_metrics(model_ft, dataloaders[TEST], class_names, device=device)

if __name__ == "__main__":
    main()
