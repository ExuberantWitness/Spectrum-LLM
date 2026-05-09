import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from Model.AMC_model import ModulationRecognitionGRU, AMC_Net, MSNet, ResNet, VGG, CNN2, DAE, CGDNN, MCNet, Transformer, GRU2
from Model.model import ConformerClassifier, LLMClassifier
from dataset import AMCDataset
from utils import create_lr_lambda, EarlyStopping, standardize_IQ, iq2ap, normalize
import pickle
import argparse
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tqdm import tqdm
from torchsummary import summary
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import h5py
import pickle
import numpy as np
from sklearn.model_selection import train_test_split

def process_data():
    with open("Data/RML2016.10a_dict.pkl", "rb",) as f:
        data = pickle.load(f,encoding="latin1")
    amc_label_dict = {}
    for k in data.keys():
        amc, snr = k
        if amc not in amc_label_dict:
            amc_label_dict[amc] = len(amc_label_dict)
    train_dict = {"value": [], "label": []}
    test_dict = {"value": [], "label": [], "snr": []}

    for k, v in data.items():
        total_len = len(v)
        train_indices, test_indices = train_test_split(np.arange(total_len), test_size=0.1, random_state=42)
        train_values = v[train_indices]
        test_values = v[test_indices]
        train_labels = [amc_label_dict[k[0]]] * len(train_indices)
        test_labels = [amc_label_dict[k[0]]] * len(test_indices)
        test_snrs = [k[1]] * len(test_indices)
        train_dict["value"].append(train_values)
        train_dict["label"].append(train_labels)
        test_dict["value"].append(test_values)
        test_dict["label"].append(test_labels)
        test_dict["snr"].append(test_snrs)

    train_dict["value"] = np.concatenate(train_dict["value"], axis=0)
    train_dict["value"] = np.transpose(train_dict["value"], (0, 2, 1))
    train_dict["value"] = iq2ap(train_dict["value"])
    train_dict["value"] = normalize(train_dict["value"])
    train_dict["label"] = np.concatenate(train_dict["label"], axis=0)
    test_dict["value"] = np.concatenate(test_dict["value"], axis=0)
    test_dict["value"] = np.transpose(test_dict["value"], (0, 2, 1))
    test_dict["value"] = iq2ap(test_dict["value"])
    test_dict["value"] = normalize(test_dict["value"])
    test_dict["label"] = np.concatenate(test_dict["label"], axis=0)
    test_dict["snr"] = np.concatenate(test_dict["snr"], axis=0)
    return train_dict, test_dict


def train(model, train_dataloader, val_dataloader, args):
    optimizer = optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    early_stopping = EarlyStopping(patience=10, verbose=True, path=f'Checkpoint/{args.task_name}/{args.model_name}.pt', monitor="accuracy", pretrain=False)
    for epoch in range(args.epochs):
        model.train()
        train_loss = []
        train_acc = []
        for value, label in tqdm(train_dataloader):
            value, label = value.to(device), label.to(device)
            output = model(value)
            if args.model_name == "DAE":
                output, rec = output
                rec_loss = F.mse_loss(rec, value)
                original_loss = criterion(output, label)
                loss = 0.5 * original_loss  + 0.5 * rec_loss
            else:
                loss = criterion(output, label)
            train_loss.append(loss.item())
            predicted_label = np.argmax(output.detach().cpu().numpy(), axis=1)
            accuracy = accuracy_score(label.cpu().numpy(), predicted_label)
            train_acc.append(accuracy)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Epoch [{epoch+1}/{args.epochs}], TrainLoss: {np.mean(train_loss):.7f}, TrainAcc: {np.mean(train_acc):.7f}")
        test_loss, test_acc = [], []
        model.eval()
        with torch.no_grad():
            for value, label, _ in tqdm(val_dataloader):
                value, label = value.to(device), label.to(device)
                output = model(value)
                if args.model_name == "DAE":
                    output, rec = output
                    rec_loss = F.mse_loss(rec, value)
                    original_loss = criterion(output, label)
                    loss = 0.5 * original_loss  + 0.5 * rec_loss
                else:
                    loss = criterion(output, label)
                test_loss.append(loss.item())
                predicted_label = np.argmax(output.detach().cpu().numpy(), axis=1)
                accuracy = accuracy_score(label.cpu().numpy(), predicted_label)
                test_acc.append(accuracy)
            print(f"Epoch [{epoch+1}/{args.epochs}], TestLoss: {np.mean(test_loss):.7f}, TestAcc: {np.mean(test_acc):.7f}")
            early_stopping(np.mean(test_acc), model)
            if early_stopping.early_stop:
                print("Early stopping")
                break

def test(model, test_dataloader, args):
    model.load_state_dict(torch.load(f'Checkpoint/{args.task_name}/{args.model_name}.pt', weights_only=True))
    all_labels = []
    all_predictions = []
    model.eval()
    with torch.no_grad():
        for value, label, snr in tqdm(test_dataloader):
            value, label = value.to(device), label.to(device)
            output = model(value)
            if args.model_name == "DAE":
                output, rec = output
            predicted_label = np.argmax(output.detach().cpu().numpy(), axis=1)
            all_labels.extend(label.cpu().numpy())
            all_predictions.extend(predicted_label)
        all_labels = np.array(all_labels)
        all_predictions = np.array(all_predictions)
        oa = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, average='weighted')
        recall = recall_score(all_labels, all_predictions, average='weighted')
        f1 = f1_score(all_labels, all_predictions, average='weighted')
        print(f"Overall Accuracy: {oa:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        re = [f"{args.model_name} Overall Accuracy: {oa:.4f}", f"Precision: {precision:.4f}", f"Recall: {recall:.4f}", f"F1 Score: {f1:.4f}"]
    with open(f'Results/{args.task_name}/ov_results.csv', 'a', newline="") as f:
        writer = csv.writer(f)
        writer.writerow(re)

def test_per_snr(model, test_dataloader, args):
    model.load_state_dict(torch.load(f'Checkpoint/{args.task_name}/{args.model_name}.pt', weights_only=True))
    model.eval()
    label = {}
    predict = {}
    results = {}
    with torch.no_grad():
        for data, labels, snrs in tqdm(test_dataloader):
            data, labels, snrs = data.to(device), labels.to(device), snrs.to(device)
            outputs = model(data)
            if args.model_name == "DAE":
                outputs, rec = outputs
            preds = outputs.argmax(dim=1)
            for i in range(len(snrs)):
                snr = snrs[i].item()
                if snr not in predict:
                    predict[snr] = []
                predict[snr].append(preds[i].item())
                if snr not in label:
                    label[snr] = []
                label[snr].append(labels[i].item())
    accs = [f"{args.model_name}"]
    for snr in sorted(label.keys()):
        results[snr] = {}
        results[snr]['accuracy'] = accuracy_score(label[snr], predict[snr])
        print(f'{snr}, {results[snr]["accuracy"]:.4f}')
        accs.append(results[snr]['accuracy'])
    with open(f'Results/{args.task_name}/snr_results.csv', 'a', newline="") as f:
        writer = csv.writer(f)
        writer.writerow(accs)
    return results


if __name__ == '__main__':
    def parse_args():
        parser = argparse.ArgumentParser(description="AMC training with SpectrumFM")
        parser.add_argument('--epochs', type=int, default=100)
        parser.add_argument('--batch_size', type=int, default=256)
        parser.add_argument('--lr', type=float, default=1e-3)
        parser.add_argument('--input_dim', type=int, default=2)
        parser.add_argument('--max_seq_length', type=int, default=1024)
        parser.add_argument('--num_workers', type=int, default=4)
        parser.add_argument('--model_name', type=str, default="Our")
        parser.add_argument('--task_name', type=str, default="amc")
        parser.add_argument('--local_rank', type=int, default=0)
        parser.add_argument('--pretrained', type=str, default=None,
                            help='Path to pretrained encoder checkpoint. If None, trains from scratch.')
        return parser.parse_args()
    args = parse_args()
    device = torch.device(f"cuda:{args.local_rank}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    #################################### Prepare data ####################################
    train_dict, test_dict = process_data()
    print(f"Train: {len(train_dict['value'])}, Test: {len(test_dict['value'])}")
    print(f"Classes: {len(np.unique(train_dict['label']))}")
    print(f"Data shape: {train_dict['value'].shape}")

    train_dataset = AMCDataset(train_dict)
    test_dataset = AMCDataset(test_dict)
    val_dataloader = DataLoader(test_dataset, batch_size=args.batch_size)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size)

    ################################ Model ###################################################
    model = ConformerClassifier(2, 256, 4, 16, 512, 11, 1024,
                                pretrained_path=args.pretrained).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")

    train(model, train_dataloader, val_dataloader, args)
    test_per_snr(model, test_dataloader, args)
