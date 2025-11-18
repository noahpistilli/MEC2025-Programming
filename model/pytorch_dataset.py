import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler


# Help from the PyTorch beginner page
# https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html
class CropYieldDataset(Dataset):
    def __init__(self, dataframe, continuous_cols, categorical_cols, target_col):
        self.dataframe = dataframe
        self.continuous_cols = continuous_cols
        self.categorical_cols = categorical_cols
        self.target_col = target_col

        self.cats = dataframe[categorical_cols].values
        self.conts = dataframe[continuous_cols].values
        self.y = dataframe[target_col].values

        self.scaler = StandardScaler()
        self.conts = self.scaler.fit_transform(self.conts)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.conts[idx], dtype=torch.float32),
            torch.tensor(self.cats[idx], dtype=torch.long),
            torch.tensor(self.y[idx], dtype=torch.float32)
        )


# https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html
class CropRankingModel(nn.Module):
    def __init__(self, embedding_dims, n_continuous_features, hidden_layer_sizes, dropout_rate=0.3):
        super().__init__()
        self.embedding_layers = nn.ModuleList([
            nn.Embedding(cardinality, size) for cardinality, size in embedding_dims
        ])
        n_embedding_outputs = sum([size for _, size in embedding_dims])
        total_input_size = n_embedding_outputs + n_continuous_features

        all_layer_sizes = [total_input_size] + hidden_layer_sizes

        layers = []
        for i in range(len(all_layer_sizes) - 1):
            layers.append(nn.Linear(all_layer_sizes[i], all_layer_sizes[i + 1]))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.BatchNorm1d(all_layer_sizes[i + 1]))
            layers.append(nn.Dropout(dropout_rate))

        layers.append(nn.Linear(all_layer_sizes[-1], 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x_cont, x_cat):
        embedding_outputs = []
        for i, emb_layer in enumerate(self.embedding_layers):
            embedding_outputs.append(emb_layer(x_cat[:, i]))
        x_emb = torch.cat(embedding_outputs, dim=1)
        x = torch.cat([x_emb, x_cont], dim=1)
        return self.network(x)