from __future__ import print_function, division

import time, os, copy
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.autograd import Variable
from torch.utils.data import random_split
import torchvision
from torchvision import datasets, models, transforms

import random

#======== TRAINING FUNCTION ========
def train_model(model, dataloaders, dataset_sizes, criterion, optimizer, scheduler=None,
                num_epochs=25, patience=5, device="cuda"):
    since = time.time()

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    patience_counter = 0

    # to track history
    train_loss_history, val_loss_history = [], []
    train_acc_history, val_acc_history = [], []

    # create figs folder
    os.makedirs("figs", exist_ok=True)

    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        print('-' * 10)

        # Each epoch has training and validation phase
        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            i = 0
            # Iterate over data
            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)

                optimizer.zero_grad()

                # forward
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # backward + optimize only if training
                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                # statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels).item()

            if phase == "train" and scheduler is not None:
                scheduler.step()

            if phase == "train":
                epoch_loss = (running_loss) / dataset_sizes[phase]
                epoch_acc = (running_corrects) / dataset_sizes[phase]
            else:
                epoch_loss = running_loss / dataset_sizes[phase]
                epoch_acc = running_corrects / dataset_sizes[phase]

            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            # track history
            if phase == "train":
                train_loss_history.append(epoch_loss)
                train_acc_history.append(epoch_acc)
            else:
                val_loss_history.append(epoch_loss)
                val_acc_history.append(epoch_acc)

                # check for improvement
                if epoch_acc - best_acc >= 1e-4:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    patience_counter = 0  # reset patience
                else:
                    patience_counter += 1

        print()

        # early stopping check
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    elapsed_time = time.time() - since
    print(f"Training complete in {elapsed_time//60:.0f}m {elapsed_time%60:.0f}s")
    print(f"Best val Acc: {best_acc:.4f}")

    # load best weights
    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), "figs/best_model.pth")
    # -------------------
    # Save training curves
    # -------------------
    plt.figure()
    plt.plot(train_loss_history, label="Train loss")
    plt.plot(val_loss_history, label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss Curves")
    plt.savefig("figs/loss_curves.png")
    plt.close()

    plt.figure()
    plt.plot(train_acc_history, label="Train acc")
    plt.plot(val_acc_history, label="Val acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Accuracy Curves")
    plt.savefig("figs/acc_curves.png")
    plt.close()

    return model


#======== EVALUATION FUNCTION ========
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
    plt.title("Confusion Matrix (Test set)")
    plt.savefig("figs/confusion_matrix.png")
    plt.close()


#======== CLASSIFICATION REPORT ========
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
    with open("figs/classification_report.txt", "w") as f:
        f.write(report)

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    use_gpu = torch.cuda.is_available()
    if use_gpu:
        torch.cuda.manual_seed_all(42)
    if use_gpu:
        print("Using CUDA")
    #======== DEFINING PATHS ========
    data_dir = 'OCT2017'
    TRAIN = 'train'
    VAL = 'val'
    TEST = 'test'

    #======== DATALOADERS ========
    # VGG-16 Takes 224x224 images as input, so we resize all of them
    data_transforms = {
        TRAIN: transforms.Compose([
            # Data augmentation is a good practice for the train set
            # Here, we randomly crop the image to 224x224 and
            # randomly flip it horizontally. 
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

    # Load full train dataset
    full_train_dataset = datasets.ImageFolder(
        os.path.join(data_dir, 'train'), 
        transform=data_transforms[TRAIN]
    )

    # Create new train/val split
    train_size = int(0.9 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])

    # Test dataset
    test_dataset = datasets.ImageFolder(
        os.path.join(data_dir, 'test'),
        transform=data_transforms[TEST]
    )

    # Dataloaders
    dataloaders = {
        'train': torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4),
        'val': torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4),
        'test': torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    }

    # Sizes
    dataset_sizes = {
        'train': len(train_dataset),
        'val': len(val_dataset),
        'test': len(test_dataset)
    }

    print(f"Train set: {dataset_sizes['train']} images")
    print(f"Validation set: {dataset_sizes['val']} images")
    print(f"Test set: {dataset_sizes['test']} images")

    class_names = full_train_dataset.classes


    #======== LOADING THE MODEL ========
    vgg16 = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1)

    # Newly created modules have require_grad=True by default
    num_features = vgg16.classifier[6].in_features
    features = list(vgg16.classifier.children())[:-1] # Remove last layer
    features.extend([nn.Linear(num_features, len(class_names))]) # Add our layer with 4 outputs
    vgg16.classifier = nn.Sequential(*features) # Replace the model classifier

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vgg16 = vgg16.to(device)
        

    #======== FINETUNING THE MODEL ========
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(vgg16.classifier.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-4)
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    model_ft = train_model(
        vgg16,
        dataloaders,
        dataset_sizes,
        criterion,
        optimizer,
        scheduler=exp_lr_scheduler,
        num_epochs=20,   # you can try 15–30
        patience=3,
        device=device
    )

    torch.save(model_ft.state_dict(), "figs/vgg16_finetuned.pth")


    #======== MODEL EVALUATION ========
    evaluate_and_plot_confusion(model_ft, dataloaders[TEST], class_names, device=device)
    classification_metrics(model_ft, dataloaders[TEST], class_names, device=device)

if __name__ == "__main__":
    main()