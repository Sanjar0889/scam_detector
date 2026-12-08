import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .preprocessing import build_vocabulary, encode_sequences, make_tfidf


class SparseFeatureMLP(nn.Module):
    def __init__(self, features, hidden_dims, dropout):
        super().__init__()
        layers = []
        for hidden in hidden_dims:
            layers.extend((nn.Linear(features, hidden), nn.ReLU(), nn.Dropout(dropout)))
            features = hidden
        self.network = nn.Sequential(*layers, nn.Linear(features, 1))

    def forward(self, features):
        return self.network(features).squeeze(-1)


class CharacterCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, channels, kernel_sizes, dropout, conv_layers=1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convolutions = nn.ModuleList(
            nn.Conv1d(embedding_dim, channels, kernel) for kernel in kernel_sizes
        )
        # Each branch has conv_layers sequential convolutions. Parallel kernels are not depth.
        self.extra_convolutions = nn.ModuleList(
            nn.Sequential(*[layer for _ in range(conv_layers - 1)
                            for layer in (nn.Conv1d(channels, channels, kernel, padding=kernel // 2),
                                          nn.ReLU(), nn.Dropout(dropout))])
            for kernel in kernel_sizes
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels * len(kernel_sizes), 1)

    def forward(self, tokens):
        embedded = self.embedding(tokens).transpose(1, 2)
        pooled = [extra(F.relu(convolution(embedded))).amax(dim=2)
                  for convolution, extra in zip(self.convolutions, self.extra_convolutions)]
        return self.classifier(self.dropout(torch.cat(pooled, dim=1))).squeeze(-1)


class SentenceStateLSTM(nn.Module):
    """Parallel gated transitions between word nodes and a global sentence node."""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, state_steps, dropout):
        super().__init__()
        self.state_steps = state_steps
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.input_projection = nn.Linear(embedding_dim, hidden_dim)
        self.word_gates = nn.Linear(hidden_dim * 5, hidden_dim * 6)
        self.word_candidate = nn.Linear(hidden_dim * 4, hidden_dim)
        self.sentence_word_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.sentence_self_gate = nn.Linear(hidden_dim, hidden_dim)
        self.sentence_output_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, 1)

    @staticmethod
    def _neighbors(states):
        return F.pad(states[:, :-1], (0, 0, 1, 0)), F.pad(states[:, 1:], (0, 0, 0, 1))

    def forward(self, tokens):
        mask = tokens.ne(0).unsqueeze(-1)
        word_input = torch.tanh(self.input_projection(self.embedding(tokens)))
        word_h = word_input * mask
        word_c = torch.zeros_like(word_h)
        count = mask.sum(dim=1).clamp_min(1)
        sentence_h = word_h.sum(dim=1) / count
        sentence_c = torch.zeros_like(sentence_h)

        for _ in range(self.state_steps):
            left_h, right_h = self._neighbors(word_h)
            left_c, right_c = self._neighbors(word_c)
            global_h = sentence_h.unsqueeze(1).expand_as(word_h)
            gates = self.word_gates(torch.cat((left_h, word_h, right_h, global_h, word_input), dim=-1))
            add, out, left, own, right, global_gate = torch.sigmoid(gates).chunk(6, dim=-1)
            candidate = torch.tanh(
                self.word_candidate(torch.cat((left_h, word_h, right_h, word_input), dim=-1))
            )
            word_c = (left * left_c + own * word_c + right * right_c
                      + global_gate * sentence_c.unsqueeze(1) + add * candidate) * mask
            word_h = out * torch.tanh(word_c)

            from_words = torch.sigmoid(self.sentence_word_gate(torch.cat((word_h, global_h), dim=-1)))
            sentence_c = (torch.sigmoid(self.sentence_self_gate(sentence_h)) * sentence_c
                          + (from_words * word_c).sum(dim=1) / count)
            pooled = word_h.sum(dim=1) / count
            output = torch.sigmoid(self.sentence_output_gate(torch.cat((sentence_h, pooled), dim=-1)))
            sentence_h = output * torch.tanh(sentence_c)

        representation = torch.cat((word_h.sum(dim=1) / count, sentence_h), dim=-1)
        return self.classifier(self.dropout(representation)).squeeze(-1)


class _SparseRows(Dataset):
    def __init__(self, matrix, labels, weights):
        self.matrix = matrix.tocsr()
        self.labels = labels
        self.weights = weights

    def __len__(self):
        return self.matrix.shape[0]

    def __getitem__(self, index):
        return torch.from_numpy(self.matrix[index].toarray()[0]), self.labels[index], self.weights[index]


class TextModel:
    """Join fitted text features and their estimator at training and inference."""

    def __init__(self, name, options, device, vectorizer=None, vocabulary=None):
        self.name = name
        self.options = options
        self.device = device
        self.vectorizer = vectorizer
        self.vocabulary = vocabulary
        self.estimator = self._make_neural() if self.neural else None
        self.threshold = 0.5

    @property
    def neural(self):
        return "c_values" not in self.options

    @classmethod
    def with_training_features(cls, name, options, device, texts):
        if "analyzer" in options:
            return cls(name, options, device, vectorizer=make_tfidf(options).fit(texts))
        return cls(name, options, device, vocabulary=build_vocabulary(texts, options["level"]))

    def _make_neural(self):
        options = self.options
        if self.name == "char_tfidf_mlp":
            model = SparseFeatureMLP(len(self.vectorizer.vocabulary_), options["hidden_dims"], options["dropout"])
        elif self.name == "char_cnn":
            model = CharacterCNN(
                len(self.vocabulary) + 2, options["embedding_dim"], options["channels"],
                options["kernel_sizes"], options["dropout"], options.get("conv_layers", 1),
            )
        elif self.name == "sentence_state_lstm":
            model = SentenceStateLSTM(
                len(self.vocabulary) + 2, options["embedding_dim"], options["hidden_dim"],
                options["state_steps"], options["dropout"],
            )
        else:
            raise ValueError(f"Unknown neural model: {self.name}")
        return model.to(self.device)

    def fit_logistic(self, matrix, labels, c_value, seed, sample_weight=None):
        self.estimator = LogisticRegression(
            C=c_value, class_weight=self.options["class_weight"], max_iter=self.options["max_iter"],
            random_state=seed,
        ).fit(matrix, labels, sample_weight=sample_weight)

    def features(self, texts):
        if self.vectorizer is not None:
            return self.vectorizer.transform(texts)
        return encode_sequences(texts, self.vocabulary, self.options["level"], self.options["max_length"])

    def loader(self, features, labels=None, *, shuffle=False, weights=None):
        if labels is None:
            labels = np.zeros(features.shape[0], dtype=np.float32)
        targets = torch.as_tensor(labels, dtype=torch.float32)
        weights = torch.ones(len(targets)) if weights is None else torch.as_tensor(weights, dtype=torch.float32)
        if self.vectorizer is not None:
            dataset = _SparseRows(features, targets, weights)
        else:
            dataset = TensorDataset(torch.from_numpy(features), targets, weights)
        return DataLoader(dataset, batch_size=self.options["batch_size"], shuffle=shuffle)

    def logits(self, features):
        if self.vocabulary is not None:
            width = int(features.count_nonzero(dim=1).max())
            # The CNN still sees a fully padded window where one originally existed.
            padding = max(self.options["kernel_sizes"]) if self.name == "char_cnn" else 0
            features = features[:, :max(1, width + padding)].contiguous()
        return self.estimator(features.to(self.device))

    @torch.inference_mode()
    def probabilities(self, features):
        if not self.neural:
            return self.estimator.predict_proba(features)[:, 1]
        self.estimator.eval()
        return np.concatenate([
            torch.sigmoid(self.logits(batch)).cpu().numpy() for batch, _, _ in self.loader(features)
        ])

    def bundle(self):
        estimator = self.estimator
        if self.neural:
            estimator = {key: value.detach().cpu().numpy() for key, value in estimator.state_dict().items()}
        return {
            "name": self.name, "options": self.options, "vectorizer": self.vectorizer,
            "vocabulary": self.vocabulary, "estimator": estimator, "threshold": self.threshold,
        }

    @classmethod
    def from_bundle(cls, bundle, device):
        model = cls(bundle["name"], bundle["options"], device, bundle["vectorizer"], bundle["vocabulary"])
        if model.neural:
            weights = {key: torch.as_tensor(value) for key, value in bundle["estimator"].items()}
            model.estimator.load_state_dict(weights)
        else:
            model.estimator = bundle["estimator"]
        model.threshold = bundle["threshold"]
        return model
